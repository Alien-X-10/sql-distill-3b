"""QLoRA fine-tuning script for sql-distill-3b (Kaggle T4 x2, 16 GB VRAM).

Formats JSONL datasets produced by ``data_pipeline/02_verify_and_filter.py``
(``raw_train.jsonl`` / ``filtered_train.jsonl``) into prompt-completion chat
messages and trains ``Qwen/Qwen2.5-Coder-3B-Instruct`` using 4-bit NF4 QLoRA
and ``trl.SFTTrainer`` with completion-only loss.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
from typing import Any

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct"

LORA_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

SYSTEM_PROMPT = (
    "You are a schema-grounded SQLite assistant. Given a SQLite database schema DDL "
    "and a natural-language question, determine whether the question is answerable "
    "from the schema. Respond ONLY with a valid JSON object containing exactly three "
    'keys: "answerable" (boolean), "reasoning" (string), and "sql" (SQLite query '
    "string or null if unanswerable)."
)


def format_user_prompt(ddl: str, question: str) -> str:
    """Format the schema DDL and natural-language question into the user prompt."""
    return f"### Schema:\n{ddl.strip()}\n\n### Question:\n{question.strip()}"


def format_assistant_completion(
    answerable: bool,
    reasoning: str,
    sql: str | None,
) -> str:
    """Serialize the structured assistant output contract as compact JSON."""
    clean_sql: str | None
    if isinstance(sql, str) and sql.strip():
        clean_sql = sql.strip()
    else:
        clean_sql = None

    payload = {
        "answerable": bool(answerable),
        "reasoning": str(reasoning).strip(),
        "sql": clean_sql,
    }
    return json.dumps(payload, ensure_ascii=False)


def record_to_chat_example(record: dict[str, Any]) -> dict[str, list[dict[str, str]]]:
    """Convert one dataset row into TRL prompt-completion chat message lists."""
    required = ("ddl", "question", "answerable", "reasoning")
    for key in required:
        if key not in record:
            raise KeyError(f"Missing required field {key!r} in training record")

    ddl = str(record["ddl"])
    question = str(record["question"])
    if not ddl.strip() or not question.strip():
        raise ValueError("Training record 'ddl' and 'question' must be non-empty")

    answerable = record["answerable"]
    if not isinstance(answerable, bool):
        raise TypeError(f"Expected boolean 'answerable', got {type(answerable).__name__}")

    sql_val = record.get("sql")
    if sql_val is not None and not isinstance(sql_val, str):
        raise TypeError(f"Expected str | None for 'sql', got {type(sql_val).__name__}")

    user_content = format_user_prompt(ddl=ddl, question=question)
    assistant_content = format_assistant_completion(
        answerable=answerable,
        reasoning=str(record["reasoning"]),
        sql=sql_val,
    )

    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        "completion": [
            {"role": "assistant", "content": assistant_content},
        ],
    }


def load_formatted_records(jsonl_path: Path) -> list[dict[str, list[dict[str, str]]]]:
    """Load and format all JSONL rows from raw_train.jsonl or filtered_train.jsonl."""
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Training JSONL not found: {jsonl_path}")

    examples: list[dict[str, list[dict[str, str]]]] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {jsonl_path}:{line_num}") from exc
            examples.append(record_to_chat_example(rec))

    if not examples:
        raise ValueError(f"No training examples found in {jsonl_path}")
    return examples


def train_single_run(
    run_name: str,
    jsonl_path: Path,
    output_dir: Path,
    base_model: str,
    epochs: int,
    lr: float,
    max_length: int,
    seed: int,
) -> Path:
    """Run one 4-bit NF4 QLoRA fine-tuning job and save the LoRA adapter."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
    from trl import SFTConfig, SFTTrainer

    set_seed(seed)
    examples = load_formatted_records(jsonl_path)
    dataset = Dataset.from_list(examples).shuffle(seed=seed)

    output_dir.mkdir(parents=True, exist_ok=True)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    device_map: dict[str, int] | str
    if torch.cuda.is_available():
        device_map = {"": local_rank if local_rank >= 0 else 0}
    else:
        device_map = "auto"

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        torch_dtype=torch.float16,
        device_map=device_map,
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.config.use_cache = False

    lora_config = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(LORA_TARGET_MODULES),
    )

    sft_config = SFTConfig(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        learning_rate=lr,
        fp16=True,
        completion_only_loss=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        max_length=max_length,
        save_strategy="epoch",
        save_total_limit=1,
        logging_steps=25,
        seed=seed,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset,
        peft_config=lora_config,
        processing_class=tokenizer,
    )

    print(f"[{run_name}] Starting QLoRA training on {len(dataset)} examples -> {output_dir}")
    train_result = trainer.train()

    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    metrics = {
        "run_name": run_name,
        "base_model": base_model,
        "dataset_path": str(jsonl_path),
        "num_examples": len(dataset),
        "epochs": epochs,
        "learning_rate": lr,
        "max_length": max_length,
        "train_loss": float(train_result.training_loss),
        "metrics": train_result.metrics,
    }
    (output_dir / "train_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[{run_name}] Finished (train_loss={train_result.training_loss:.4f}).")

    del trainer
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return output_dir


def resolve_run_plan(args: argparse.Namespace) -> list[tuple[str, Path, Path]]:
    """Build ordered list of (run_name, jsonl_path, output_dir) for the selected mode."""
    plan: list[tuple[str, Path, Path]] = []
    if args.mode in ("raw", "both"):
        plan.append(("ft-3b-raw", args.raw_jsonl, args.output_root / "ft-3b-raw"))
    if args.mode in ("filtered", "both"):
        plan.append(("ft-3b-filtered", args.filtered_jsonl, args.output_root / "ft-3b-filtered"))
    return plan


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Qwen2.5-Coder-3B-Instruct with 4-bit NF4 QLoRA for schema-grounded Text-to-SQL."
    )
    parser.add_argument("--raw-jsonl", type=Path, default=Path("data/raw_train.jsonl"))
    parser.add_argument("--filtered-jsonl", type=Path, default=Path("data/filtered_train.jsonl"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--mode", choices=["raw", "filtered", "both"], default="filtered")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    plan = resolve_run_plan(args)
    for idx, (run_name, jsonl_path, out_dir) in enumerate(plan):
        train_single_run(
            run_name=run_name,
            jsonl_path=jsonl_path,
            output_dir=out_dir,
            base_model=args.base_model,
            epochs=args.epochs,
            lr=args.lr,
            max_length=args.max_length,
            seed=args.seed,
        )
        if idx < len(plan) - 1:
            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

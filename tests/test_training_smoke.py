"""CPU-only smoke tests for the training/ module (no weight downloads)."""

from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_module(name: str, rel_path: str) -> ModuleType:
    path = PROJECT_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


train_mod = _load_module("train_qlora", "training/train_qlora.py")
export_mod = _load_module("export_gguf", "training/export_gguf.py")


def test_requirements_kaggle_pins_without_torch() -> None:
    """Verify training/requirements_kaggle.txt pins core libs without overriding torch."""
    req_path = PROJECT_ROOT / "training" / "requirements_kaggle.txt"
    assert req_path.exists()
    lines = [
        line.strip()
        for line in req_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    pkg_names = [line.split("==", 1)[0].strip().lower() for line in lines]
    expected = {
        "transformers",
        "peft",
        "trl",
        "bitsandbytes",
        "datasets",
        "accelerate",
        "huggingface_hub",
        "sentencepiece",
    }
    assert expected.issubset(set(pkg_names))
    assert "torch" not in pkg_names
    for line in lines:
        assert "==" in line, f"Expected pinned version in {line!r}"


def test_dataset_formatting_matches_filtered_train_jsonl() -> None:
    """Verify formatting of every row in data/filtered_train.jsonl and JSON output validity."""
    filtered_path = PROJECT_ROOT / "data" / "filtered_train.jsonl"
    assert filtered_path.exists()

    raw_rows = [
        json.loads(line)
        for line in filtered_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    formatted = train_mod.load_formatted_records(filtered_path)
    assert len(formatted) == len(raw_rows)
    assert len(formatted) > 0

    seen_answerable = False
    seen_unanswerable = False

    for src, ex in zip(raw_rows, formatted):
        assert set(ex.keys()) == {"prompt", "completion"}
        assert len(ex["prompt"]) == 2
        assert ex["prompt"][0]["role"] == "system"
        assert ex["prompt"][1]["role"] == "user"
        assert ex["prompt"][1]["content"] == (
            f"### Schema:\n{src['ddl'].strip()}\n\n### Question:\n{src['question'].strip()}"
        )

        assert len(ex["completion"]) == 1
        assert ex["completion"][0]["role"] == "assistant"
        parsed_out = json.loads(ex["completion"][0]["content"])
        assert set(parsed_out.keys()) == {"answerable", "reasoning", "sql"}
        assert parsed_out["answerable"] is src["answerable"]
        assert parsed_out["reasoning"] == src["reasoning"].strip()

        if src["answerable"]:
            seen_answerable = True
            assert isinstance(parsed_out["sql"], str) and parsed_out["sql"] == src["sql"].strip()
        else:
            seen_unanswerable = True
            assert parsed_out["sql"] is None

    assert seen_answerable and seen_unanswerable


def test_record_to_chat_example_validation() -> None:
    """Verify helper rejects malformed rows lacking required keys."""
    with pytest.raises(KeyError):
        train_mod.record_to_chat_example({"ddl": "CREATE TABLE t(x INT);", "question": "Q?"})


def test_train_qlora_cli_flags_and_run_plan(tmp_path: Path) -> None:
    """Verify train_qlora CLI parsing, hyperparameters, and sequential mode plan."""
    defaults = train_mod.parse_args([])
    assert defaults.epochs == 2
    assert defaults.lr == pytest.approx(2e-4)
    assert defaults.max_length == 2048
    assert defaults.base_model == "Qwen/Qwen2.5-Coder-3B-Instruct"
    assert train_mod.LORA_TARGET_MODULES == (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )

    custom = train_mod.parse_args(
        [
            "--raw-jsonl",
            str(tmp_path / "raw.jsonl"),
            "--filtered-jsonl",
            str(tmp_path / "filtered.jsonl"),
            "--output-root",
            str(tmp_path / "out"),
            "--epochs",
            "3",
            "--lr",
            "1e-4",
            "--max-length",
            "1024",
            "--mode",
            "both",
        ]
    )
    assert custom.epochs == 3
    assert custom.lr == pytest.approx(1e-4)
    assert custom.max_length == 1024
    assert custom.mode == "both"

    plan = train_mod.resolve_run_plan(custom)
    assert [name for name, _, _ in plan] == ["ft-3b-raw", "ft-3b-filtered"]
    assert plan[0][1] == tmp_path / "raw.jsonl"
    assert plan[0][2] == tmp_path / "out" / "ft-3b-raw"
    assert plan[1][1] == tmp_path / "filtered.jsonl"
    assert plan[1][2] == tmp_path / "out" / "ft-3b-filtered"


def test_export_gguf_cli_flags_and_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify export_gguf CLI parsing and immediate cleanup of temp HF dir and f16.gguf."""
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    out_dir = tmp_path / "gguf_out"
    llama_dir = tmp_path / "llama_cpp"
    llama_dir.mkdir()

    args = export_mod.parse_args(
        [
            "--base-model",
            "Qwen/Qwen2.5-Coder-3B-Instruct",
            "--adapter-dir",
            str(adapter_dir),
            "--out-dir",
            str(out_dir),
            "--name-prefix",
            "sql-distill-3b-filtered",
            "--quant-types",
            "Q4_K_M",
            "Q8_0",
        ]
    )
    assert args.base_model == "Qwen/Qwen2.5-Coder-3B-Instruct"
    assert args.adapter_dir == adapter_dir
    assert args.out_dir == out_dir
    assert args.name_prefix == "sql-distill-3b-filtered"
    assert args.quant_types == ["Q4_K_M", "Q8_0"]

    def fake_merge(base_model: str, adapter_dir: Path, merged_out_dir: Path) -> None:
        (merged_out_dir / "config.json").write_text("{}", encoding="utf-8")

    convert_script = llama_dir / "convert_hf_to_gguf.py"
    convert_script.write_text("# mock", encoding="utf-8")
    quant_bin = llama_dir / "build" / "bin" / "llama-quantize"
    quant_bin.parent.mkdir(parents=True)
    quant_bin.write_text("", encoding="utf-8")

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if str(convert_script) in cmd:
            outfile = Path(cmd[cmd.index("--outfile") + 1])
            outfile.write_bytes(b"GGUF_F16_MOCK")
        elif cmd[0] == str(quant_bin):
            out_gguf = Path(cmd[2])
            out_gguf.write_bytes(b"GGUF_QUANT_MOCK")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(export_mod, "merge_adapter_fp16", fake_merge)
    monkeypatch.setattr(export_mod, "ensure_llama_cpp", lambda _: (convert_script, quant_bin))
    monkeypatch.setattr(subprocess, "run", fake_run)

    produced = export_mod.export_gguf(
        base_model=args.base_model,
        adapter_dir=args.adapter_dir,
        out_dir=args.out_dir,
        name_prefix=args.name_prefix,
        quant_types=args.quant_types,
        llama_cpp_dir=llama_dir,
    )

    assert produced == [
        out_dir / "sql-distill-3b-filtered-Q4_K_M.gguf",
        out_dir / "sql-distill-3b-filtered-Q8_0.gguf",
    ]
    assert all(p.exists() for p in produced)
    assert not (out_dir / "sql-distill-3b-filtered-f16.gguf").exists()
    assert not list(out_dir.glob(".tmp_merged_*"))

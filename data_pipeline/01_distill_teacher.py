"""Teacher distillation script for Phase 1 of sql-distill-3b.

Iterates round-robin over the 15 training SQLite databases in
``schemas/schema_manifest.json``, prompts Gemini Flash (``google-genai`` with
``response_schema``) and/or Groq free-tier models (GPT-OSS-120B / Qwen3.8-27B
with JSON mode) to synthesize schema-grounded SQLite text-to-SQL and
unanswerable refusal examples matching 20/30/30/12/8 stratum ratios, and
persists validated batches crash-safely to ``data/raw_candidates.jsonl`` and
``data/distill_checkpoint.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sqlite3
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
import groq
from groq import Groq
from pydantic import BaseModel, Field, ValidationError, model_validator
from tqdm import tqdm

STRATUM_RATIOS: dict[str, float] = {
    "simple_filter": 0.20,
    "multi_join_agg": 0.30,
    "cte_date_window": 0.30,
    "unanswerable_missing_col": 0.12,
    "unanswerable_ambiguous": 0.08,
}

BATCH_FOCUS_HINTS: tuple[str, ...] = (
    "Emphasize numeric range thresholds, boolean flags, multi-table aggregations, and monthly strftime rollups.",
    "Emphasize LEFT JOIN edge cases, HAVING filters, LAG/LEAD comparisons, and subtle missing-column traps.",
    "Emphasize CASE WHEN conditional aggregations, RANK/DENSE_RANK per partition, julianday date differences, and ambiguous metric traps.",
    "Emphasize top-N per group via ROW_NUMBER, cumulative running sums, distinct counts across 3+ tables, and realistic refusal reasoning.",
    "Emphasize quarterly grouping, rolling window averages, self-joins or multi-FK joins, and questions probing columns absent from the DDL.",
)

GROQ_FALLBACK_MODELS: tuple[str, ...] = (
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
)

SYSTEM_PROMPT = """You are a senior SQLite database engineer creating high-precision text-to-SQL training data.

Strict rules:
1. Use ONLY tables and columns present in the provided SQLite DDL. Never invent columns or tables.
2. Enforce SQLite-only syntax:
   - Allowed: SELECT, WITH ... AS (...), INNER/LEFT JOIN, GROUP BY, HAVING, CASE WHEN, COALESCE, NULLIF, ROUND, CAST, strftime, date, julianday, substr, window functions (ROW_NUMBER, RANK, DENSE_RANK, LAG, LEAD, NTILE, SUM/AVG OVER).
   - Forbidden: ILIKE, DATE_TRUNC, EXTRACT(... FROM ...), TOP N, QUALIFY, RIGHT/FULL OUTER JOIN, INTERVAL '...' syntax, or any DDL/DML (INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, PRAGMA, ATTACH).
3. Every answerable SQL query must be read-only (SELECT or WITH ... SELECT), syntactically valid in SQLite 3, and return 1 to 5,000 rows against realistic data matching the provided enum samples and date bounds (add LIMIT when returning unaggregated detail rows).
4. For unanswerable strata:
   - `unanswerable_missing_col`: plausible domain question requesting an attribute or metric genuinely absent from the DDL.
   - `unanswerable_ambiguous`: plausible question with an undefined threshold, subjective adjective (e.g., "best", "risky", "underperforming"), or ambiguous metric.
   - Both MUST set `"answerable": false`, `"sql": null`, and explain the exact missing columns or ambiguity in `"reasoning"` (at least 25 characters).
5. Ensure natural, diverse English questions without repeating phrasing across examples."""


class DistilledCandidate(BaseModel):
    """Schema-validated distilled training example from a teacher LLM."""

    stratum: Literal[
        "simple_filter",
        "multi_join_agg",
        "cte_date_window",
        "unanswerable_missing_col",
        "unanswerable_ambiguous",
    ]
    question: str = Field(min_length=8)
    answerable: bool
    reasoning: str = Field(min_length=10)
    sql: str | None = None

    @model_validator(mode="after")
    def validate_answerability_consistency(self) -> DistilledCandidate:
        self.question = " ".join(self.question.strip().split())
        self.reasoning = " ".join(self.reasoning.strip().split())
        is_unanswerable = self.stratum.startswith("unanswerable_")

        if is_unanswerable:
            if self.answerable:
                raise ValueError(f"Stratum {self.stratum} requires answerable=False")
            if self.sql is not None:
                cleaned = self.sql.strip().lower()
                if cleaned in ("", "null", "none"):
                    self.sql = None
                else:
                    raise ValueError(f"Stratum {self.stratum} requires sql=None")
            if len(self.reasoning) < 20:
                raise ValueError("Unanswerable reasoning must be at least 20 characters")
        else:
            if not self.answerable:
                raise ValueError(f"Stratum {self.stratum} requires answerable=True")
            if not self.sql or len(self.sql.strip()) < 10:
                raise ValueError(f"Stratum {self.stratum} requires non-empty SQL")
            self.sql = self.sql.strip()
        return self


DistilledCandidate.model_rebuild(_types_namespace=globals())


class RateLimiter:
    """Simple per-provider RPM rate limiter."""

    def __init__(self, rpm: float) -> None:
        self.min_interval = 60.0 / max(0.1, rpm)
        self._last_call: dict[str, float] = {}

    def wait(self, key: str) -> None:
        now = time.monotonic()
        prev = self._last_call.get(key)
        if prev is not None:
            elapsed = now - prev
            if elapsed < self.min_interval:
                time.sleep(self.min_interval - elapsed)
        self._last_call[key] = time.monotonic()


def compute_stratum_counts(batch_size: int) -> dict[str, int]:
    """Allocate exact integer counts per stratum matching 20/30/30/12/8 ratios."""
    raw = {k: ratio * batch_size for k, ratio in STRATUM_RATIOS.items()}
    counts = {k: int(v) for k, v in raw.items()}
    remainder = batch_size - sum(counts.values())
    ranked = sorted(raw.keys(), key=lambda k: raw[k] - counts[k], reverse=True)
    for k in ranked[:remainder]:
        counts[k] += 1
    return counts


def summarize_db_context(db_path: Path) -> str:
    """Inspect small enum/date bounds in read-only mode to ground teacher prompts."""
    if not db_path.exists():
        return ""
    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    lines: list[str] = []
    try:
        tables = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY rowid"
            ).fetchall()
        ]
        for table in tables:
            cols = conn.execute(f"PRAGMA table_info({table})").fetchall()
            hints: list[str] = []
            for col in cols:
                col_name = str(col[1])
                col_type = str(col[2]).upper()
                if col_type != "TEXT":
                    continue
                if any(tok in col_name for tok in ("date", "_ts", "_at")):
                    row = conn.execute(
                        f"SELECT MIN({col_name}), MAX({col_name}) FROM {table} WHERE {col_name} IS NOT NULL"
                    ).fetchone()
                    if row and row[0]:
                        hints.append(f"{col_name}=[{row[0]} .. {row[1]}]")
                elif not any(tok in col_name for tok in ("name", "email", "address", "code", "vin", "number", "ip", "host")):
                    vals = conn.execute(
                        f"SELECT DISTINCT {col_name} FROM {table} WHERE {col_name} IS NOT NULL LIMIT 8"
                    ).fetchall()
                    if 1 <= len(vals) <= 7:
                        joined = ", ".join(repr(str(v[0])) for v in vals)
                        hints.append(f"{col_name} in ({joined})")
            if hints:
                lines.append(f"- {table}: " + "; ".join(hints))
    finally:
        conn.close()
    return "\n".join(lines)


def build_user_prompt(
    db_id: str,
    ddl: str,
    value_hints: str,
    batch_idx: int,
    batch_size: int,
    recent_questions: list[str],
    wrap_json_object: bool,
) -> str:
    """Build the distillation prompt for one (db_id, batch_idx) batch."""
    counts = compute_stratum_counts(batch_size)
    counts_text = ", ".join(f"{k}={v}" for k, v in counts.items())
    focus_hint = BATCH_FOCUS_HINTS[batch_idx % len(BATCH_FOCUS_HINTS)]

    avoid_block = ""
    if recent_questions:
        bullets = "\n".join(f"  - {q}" for q in recent_questions[-25:])
        avoid_block = (
            "\nDo NOT repeat or closely paraphrase any of these already-generated questions:\n"
            f"{bullets}\n"
        )

    hints_block = f"\nObserved value samples & date ranges:\n{value_hints}\n" if value_hints else ""

    if wrap_json_object:
        format_instruction = (
            'Return ONLY a valid JSON object of the exact form {"items": [ ... ]} '
            f"containing {batch_size} candidate objects in the \"items\" array. "
            "Each object must have keys: stratum, question, answerable, reasoning, sql."
        )
    else:
        format_instruction = (
            f"Return ONLY a strict JSON array of {batch_size} candidate objects. "
            "Each object must have keys: stratum, question, answerable, reasoning, sql."
        )

    return (
        f"Database ID: {db_id} (batch #{batch_idx})\n"
        f"SQLite DDL:\n```sql\n{ddl}\n```\n"
        f"{hints_block}"
        f"Batch target counts (20/30/30/12/8 ratios): {counts_text}.\n"
        f"Diversity directive: {focus_hint}\n"
        f"{avoid_block}\n"
        f"{format_instruction}"
    )


def _strip_code_fences(raw_text: str) -> str:
    text = re.sub(r"<think>[\s\S]*?</think>", "", raw_text, flags=re.IGNORECASE).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def parse_teacher_response(raw_text: str) -> list[DistilledCandidate]:
    """Parse raw JSON text from Gemini or Groq into validated DistilledCandidate objects."""
    cleaned = _strip_code_fences(raw_text)
    payload: Any = json.loads(cleaned)

    items_raw: Any
    if isinstance(payload, list):
        items_raw = payload
    elif isinstance(payload, dict):
        items_raw = None
        for key in ("items", "examples", "candidates", "data", "results"):
            if isinstance(payload.get(key), list):
                items_raw = payload[key]
                break
        if items_raw is None:
            for val in payload.values():
                if isinstance(val, list):
                    items_raw = val
                    break
        if items_raw is None:
            raise ValueError("JSON object response did not contain a candidate list")
    else:
        raise ValueError(f"Expected JSON array or object, got {type(payload).__name__}")

    valid: list[DistilledCandidate] = []
    for raw_item in items_raw:
        try:
            valid.append(DistilledCandidate.model_validate(raw_item))
        except ValidationError:
            continue
    if not valid:
        raise ValueError("No valid DistilledCandidate items parsed from response")
    return valid


def _is_rate_limit_error(exc: Exception) -> bool:
    if isinstance(exc, groq.RateLimitError):
        return True
    if isinstance(exc, groq.APIStatusError) and getattr(exc, "status_code", None) == 429:
        return True
    if isinstance(exc, genai_errors.APIError) and getattr(exc, "code", None) == 429:
        return True
    msg = str(exc).lower()
    return "429" in msg or "rate limit" in msg or "resource_exhausted" in msg


def call_gemini_teacher(
    client: genai.Client,
    model_name: str,
    prompt: str,
) -> tuple[list[DistilledCandidate], str]:
    """Call Gemini Flash free tier with strict JSON response_schema."""
    config = genai_types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        temperature=0.8,
        response_mime_type="application/json",
        response_schema=list[DistilledCandidate],
    )
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=config,
    )
    text = response.text or ""
    return parse_teacher_response(text), model_name


def call_groq_teacher(
    client: Groq,
    model_name: str,
    prompt: str,
    max_completion_tokens: int = 4096,
) -> tuple[list[DistilledCandidate], str]:
    """Call Groq free-tier chat model with JSON object mode."""
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0.8,
        max_completion_tokens=max_completion_tokens,
        response_format={"type": "json_object"},
    )
    text = (response.choices[0].message.content or "") if response.choices else ""
    return parse_teacher_response(text), model_name


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def _load_existing_state(
    output_path: Path,
    checkpoint_path: Path,
) -> tuple[set[tuple[str, int]], int, dict[str, int], dict[str, deque[str]]]:
    completed: set[tuple[str, int]] = set()
    per_db_counts: dict[str, int] = defaultdict(int)
    recent_questions: dict[str, deque[str]] = defaultdict(lambda: deque(maxlen=30))
    total_candidates = 0

    if output_path.exists():
        with output_path.open("r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    rec = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                db_id = rec.get("db_id")
                batch_idx = rec.get("batch_idx")
                q = rec.get("question")
                if isinstance(db_id, str):
                    total_candidates += 1
                    per_db_counts[db_id] += 1
                    if isinstance(batch_idx, int):
                        completed.add((db_id, batch_idx))
                    if isinstance(q, str):
                        recent_questions[db_id].append(q)

    if checkpoint_path.exists() and output_path.exists():
        try:
            ckpt = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            for item in ckpt.get("completed_batches", []):
                if isinstance(item, list) and len(item) == 2:
                    completed.add((str(item[0]), int(item[1])))
        except (json.JSONDecodeError, OSError, ValueError):
            pass

    return completed, total_candidates, per_db_counts, recent_questions


def run_distillation(args: argparse.Namespace) -> None:
    """Execute crash-safe teacher distillation loop until target_count is reached."""
    load_dotenv()
    root = Path(__file__).resolve().parent.parent

    manifest_path = args.manifest if args.manifest.is_absolute() else root / args.manifest
    output_path = args.output if args.output.is_absolute() else root / args.output
    checkpoint_path = args.checkpoint if args.checkpoint.is_absolute() else root / args.checkpoint

    manifest: dict[str, dict[str, str]] = json.loads(manifest_path.read_text(encoding="utf-8"))
    train_dbs = [db_id for db_id, meta in manifest.items() if meta.get("split") == "train"]
    if not train_dbs:
        raise RuntimeError(f"No train databases found in {manifest_path}")

    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()

    available_providers: list[str] = []
    if args.provider in ("auto", "gemini") and gemini_key:
        available_providers.append("gemini")
    if args.provider in ("auto", "groq") and groq_key:
        available_providers.append("groq")

    if not available_providers:
        if args.provider == "gemini":
            raise RuntimeError("GEMINI_API_KEY is required when --provider=gemini.")
        if args.provider == "groq":
            raise RuntimeError("GROQ_API_KEY is required when --provider=groq.")
        raise RuntimeError("Set GEMINI_API_KEY and/or GROQ_API_KEY in .env or environment.")

    gemini_client = genai.Client(api_key=gemini_key) if "gemini" in available_providers else None
    groq_client = Groq(api_key=groq_key) if "groq" in available_providers else None

    groq_models = list(dict.fromkeys([args.groq_model, *GROQ_FALLBACK_MODELS]))
    db_contexts = {
        db_id: summarize_db_context(root / manifest[db_id]["db_path"])
        for db_id in train_dbs
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    completed, total_candidates, per_db_counts, recent_questions = _load_existing_state(
        output_path, checkpoint_path
    )

    limiter = RateLimiter(args.rpm)
    rng = random.Random(args.seed)
    provider_cursor = 0
    groq_model_idx = 0
    batch_round = 0
    consecutive_failures = 0
    max_consecutive_failures = 25

    pbar = tqdm(
        total=args.target_count,
        initial=min(total_candidates, args.target_count),
        desc="Distilling teacher batches",
        unit="ex",
    )

    try:
        with output_path.open("a", encoding="utf-8", newline="\n") as out_f:
            while total_candidates < args.target_count:
                progressed_in_round = False
                for db_id in train_dbs:
                    if total_candidates >= args.target_count:
                        break
                    if (db_id, batch_round) in completed:
                        continue

                    ddl = manifest[db_id]["ddl"]
                    value_hints = db_contexts[db_id]
                    recents = list(recent_questions[db_id])

                    batch_result: list[DistilledCandidate] | None = None
                    used_provider = ""
                    used_model = ""

                    for attempt in range(args.max_retries):
                        prov = available_providers[(provider_cursor + attempt) % len(available_providers)]
                        limiter.wait(prov)
                        try:
                            if prov == "gemini":
                                assert gemini_client is not None
                                prompt = build_user_prompt(
                                    db_id=db_id,
                                    ddl=ddl,
                                    value_hints=value_hints,
                                    batch_idx=batch_round,
                                    batch_size=args.batch_size,
                                    recent_questions=recents,
                                    wrap_json_object=False,
                                )
                                batch_result, used_model = call_gemini_teacher(
                                    gemini_client, args.gemini_model, prompt
                                )
                                used_provider = "gemini"
                            else:
                                assert groq_client is not None
                                g_model = groq_models[groq_model_idx % len(groq_models)]
                                prompt = build_user_prompt(
                                    db_id=db_id,
                                    ddl=ddl,
                                    value_hints=value_hints,
                                    batch_idx=batch_round,
                                    batch_size=args.batch_size,
                                    recent_questions=recents,
                                    wrap_json_object=True,
                                )
                                batch_result, used_model = call_groq_teacher(
                                    groq_client,
                                    g_model,
                                    prompt,
                                    max_completion_tokens=args.max_completion_tokens,
                                )
                                used_provider = "groq"
                            break
                        except Exception as exc:
                            is_429 = _is_rate_limit_error(exc)
                            if prov == "groq" and len(groq_models) > 1:
                                groq_model_idx += 1
                            if is_429 and len(available_providers) > 1 and attempt == 0:
                                # Immediately rotate to backup provider before sleeping.
                                continue
                            backoff = min(120.0, (2.0**attempt) * 2.0 + rng.uniform(0.1, 1.0))
                            tqdm.write(
                                f"[{prov}] {db_id} batch {batch_round} failed ({exc!s:.120s}); "
                                f"backing off {backoff:.1f}s"
                            )
                            time.sleep(backoff)

                    provider_cursor = (provider_cursor + 1) % len(available_providers)

                    if batch_result is None:
                        consecutive_failures += 1
                        if consecutive_failures >= max_consecutive_failures:
                            raise RuntimeError(
                                f"Aborting after {max_consecutive_failures} consecutive failed batches."
                            )
                        continue

                    consecutive_failures = 0
                    progressed_in_round = True
                    remaining_needed = args.target_count - total_candidates
                    to_write = batch_result[:remaining_needed]

                    for item_idx, cand in enumerate(to_write, start=1):
                        record = {
                            "id": f"{db_id}__b{batch_round:04d}_{item_idx:02d}",
                            "db_id": db_id,
                            "batch_idx": batch_round,
                            "provider": used_provider,
                            "model": used_model,
                            "stratum": cand.stratum,
                            "question": cand.question,
                            "answerable": cand.answerable,
                            "reasoning": cand.reasoning,
                            "sql": cand.sql,
                        }
                        out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                        recent_questions[db_id].append(cand.question)

                    out_f.flush()
                    completed.add((db_id, batch_round))
                    written_n = len(to_write)
                    total_candidates += written_n
                    per_db_counts[db_id] += written_n
                    pbar.update(written_n)

                    _atomic_write_json(
                        checkpoint_path,
                        {
                            "completed_batches": sorted(
                                [list(pair) for pair in completed],
                                key=lambda x: (x[1], x[0]),
                            ),
                            "total_candidates": total_candidates,
                            "per_db_counts": dict(sorted(per_db_counts.items())),
                        },
                    )

                batch_round += 1
                if not progressed_in_round and total_candidates < args.target_count:
                    # All DBs in this round already skipped in checkpoint; keep advancing round.
                    continue
    finally:
        pbar.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Distill text-to-SQL and unanswerable training examples from free-tier teacher APIs."
    )
    parser.add_argument("--target-count", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=14)
    parser.add_argument("--provider", choices=["auto", "gemini", "groq"], default="auto")
    parser.add_argument("--rpm", type=float, default=10.0)
    parser.add_argument("--manifest", type=Path, default=Path("schemas/schema_manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("data/raw_candidates.jsonl"))
    parser.add_argument("--checkpoint", type=Path, default=Path("data/distill_checkpoint.json"))
    parser.add_argument("--gemini-model", type=str, default="gemini-2.5-flash")
    parser.add_argument("--groq-model", type=str, default="openai/gpt-oss-120b")
    parser.add_argument("--max-completion-tokens", type=int, default=4096)
    parser.add_argument("--max-retries", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_distillation(args)


if __name__ == "__main__":
    main()

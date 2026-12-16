"""6-variant evaluation harness and alias-invariant EX grader for sql-distill-3b.

Evaluates:
1. Frontier Teacher API Baseline (Gemini / Groq via .env, cached to eval/teacher_cache.jsonl)
2. Base 3B (Q4_K_M, Zero-Shot)
3. FT-3B (Q4_K_M) — Raw Synthetic (5k)
4. FT-3B (Q4_K_M) — Filtered Synthetic (4.4k)
5. FT-3B (Q8_0) — Filtered Synthetic (4.4k)
6. FT-3B (Q4_K_M) + GBNF Grammar + Read-Only EXPLAIN Guardrail

Writes ``eval/results.json`` and ``eval/ablation_table.md``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sqlite3
import statistics
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from serving.inference_engine import (
    DDL_DML_PATTERN,
    SYSTEM_PROMPT,
    LocalSQLInferenceEngine,
    format_user_prompt,
    parse_prediction_json,
)

OPCODE_LIMIT = 50_000
MAX_EVAL_ROWS = 5000
ROUND_DECIMALS = 4
DEFAULT_TEACHER_CACHE = PROJECT_ROOT / "eval" / "teacher_cache.jsonl"


@dataclass(frozen=True)
class VariantSpec:
    """Configuration for one benchmark variant."""

    key: str
    display_name: str
    kind: str  # "teacher" or "gguf"
    model_candidates: tuple[str, ...] = ()
    glob_patterns: tuple[str, ...] = ()
    use_grammar: bool = False
    use_guardrail: bool = False


VARIANT_SPECS: tuple[VariantSpec, ...] = (
    VariantSpec(
        key="frontier_teacher",
        display_name="Frontier Teacher API Baseline",
        kind="teacher",
    ),
    VariantSpec(
        key="base_3b_q4_k_m",
        display_name="Base 3B (Q4_K_M, Zero-Shot)",
        kind="gguf",
        model_candidates=(
            "base-3b-Q4_K_M.gguf",
            "qwen2.5-coder-3b-instruct-q4_k_m.gguf",
            "Qwen2.5-Coder-3B-Instruct-Q4_K_M.gguf",
        ),
        glob_patterns=("*base*q4_k_m*.gguf", "*qwen*q4_k_m*.gguf"),
        use_grammar=False,
        use_guardrail=False,
    ),
    VariantSpec(
        key="ft_3b_raw_q4_k_m",
        display_name="FT-3B (Q4_K_M) — Raw Synthetic (5k)",
        kind="gguf",
        model_candidates=(
            "ft-3b-raw-Q4_K_M.gguf",
            "sql-distill-3b-raw-Q4_K_M.gguf",
        ),
        glob_patterns=("*raw*q4_k_m*.gguf",),
        use_grammar=False,
        use_guardrail=False,
    ),
    VariantSpec(
        key="ft_3b_filtered_q4_k_m",
        display_name="FT-3B (Q4_K_M) — Filtered Synthetic (4.4k)",
        kind="gguf",
        model_candidates=(
            "ft-3b-filtered-Q4_K_M.gguf",
            "sql-distill-3b-filtered-Q4_K_M.gguf",
            "sql-distill-3b-Q4_K_M.gguf",
        ),
        glob_patterns=("*filtered*q4_k_m*.gguf",),
        use_grammar=False,
        use_guardrail=False,
    ),
    VariantSpec(
        key="ft_3b_filtered_q8_0",
        display_name="FT-3B (Q8_0) — Filtered Synthetic (4.4k)",
        kind="gguf",
        model_candidates=(
            "ft-3b-filtered-Q8_0.gguf",
            "sql-distill-3b-filtered-Q8_0.gguf",
            "sql-distill-3b-Q8_0.gguf",
        ),
        glob_patterns=("*filtered*q8_0*.gguf",),
        use_grammar=False,
        use_guardrail=False,
    ),
    VariantSpec(
        key="ft_3b_filtered_q4_k_m_guarded",
        display_name="FT-3B (Q4_K_M) + GBNF Grammar + Read-Only EXPLAIN Guardrail",
        kind="gguf",
        model_candidates=(
            "ft-3b-filtered-Q4_K_M.gguf",
            "sql-distill-3b-filtered-Q4_K_M.gguf",
            "sql-distill-3b-Q4_K_M.gguf",
        ),
        glob_patterns=("*filtered*q4_k_m*.gguf",),
        use_grammar=True,
        use_guardrail=True,
    ),
)


def _normalize_cell(val: Any) -> Any:
    """Normalize SQLite scalar values for alias-invariant comparison."""
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, float):
        if math.isnan(val):
            return ("__nan__",)
        rounded = round(val, ROUND_DECIMALS)
        return int(rounded) if rounded.is_integer() else rounded
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    return val


def normalize_rows(rows: list[tuple[Any, ...]]) -> list[tuple[Any, ...]]:
    """Round floats to 4 decimals and normalize row tuples, ignoring column aliases."""
    return [tuple(_normalize_cell(cell) for cell in row) for row in rows]


def has_top_level_order_by(sql: str) -> bool:
    """Return True if ORDER BY appears in the outer query outside parenthesized blocks."""
    out: list[str] = []
    depth = 0
    in_single = False
    in_double = False
    i = 0
    while i < len(sql):
        ch = sql[i]
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(0, depth - 1)
            elif depth == 0:
                out.append(ch)
        i += 1
    top_sql = "".join(out)
    return bool(re.search(r"\bORDER\s+BY\b", top_sql, re.IGNORECASE))


def execute_readonly_sql(
    db_path: Path,
    sql: str,
    opcode_limit: int = OPCODE_LIMIT,
    max_rows: int = MAX_EVAL_ROWS,
) -> tuple[bool, list[tuple[Any, ...]], str | None]:
    """Execute read-only SQLite query under a 50,000-opcode watchdog."""
    if not sql or not sql.strip():
        return False, [], "empty_sql"
    if DDL_DML_PATTERN.search(sql):
        return False, [], "ddl_dml_blocked"

    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        conn.set_progress_handler(lambda: 1, opcode_limit)
        rows = conn.execute(sql).fetchmany(max_rows + 1)
    except sqlite3.Error as exc:
        return False, [], f"sqlite_error: {exc}"
    finally:
        conn.set_progress_handler(None, 0)
        conn.close()

    if len(rows) > max_rows:
        return False, [], "row_limit_exceeded"
    return True, rows, None


def check_execution_accuracy(
    db_path: Path,
    gold_sql: str,
    pred_sql: str,
    gold_rows_cache: list[tuple[Any, ...]] | None = None,
) -> tuple[bool, bool, str | None]:
    """Evaluate alias-invariant Execution Accuracy (EX).

    Returns ``(sql_executed_cleanly, ex_matched, error_reason)``.
    """
    if gold_rows_cache is None:
        gold_ok, gold_rows, gold_err = execute_readonly_sql(db_path, gold_sql)
        if not gold_ok:
            raise RuntimeError(f"Gold SQL failed execution on {db_path}: {gold_err}")
    else:
        gold_rows = gold_rows_cache

    pred_ok, pred_rows, pred_err = execute_readonly_sql(db_path, pred_sql)
    if not pred_ok:
        return False, False, pred_err

    norm_gold = normalize_rows(gold_rows)
    norm_pred = normalize_rows(pred_rows)

    if has_top_level_order_by(gold_sql):
        matched = norm_gold == norm_pred
    else:
        matched = Counter(norm_gold) == Counter(norm_pred)

    return True, matched, None if matched else "result_mismatch"


def resolve_gguf_path(models_dir: Path, spec: VariantSpec) -> Path | None:
    """Resolve GGUF model path inside models_dir by exact candidate or case-insensitive glob."""
    if not models_dir.is_dir():
        return None
    for name in spec.model_candidates:
        cand = models_dir / name
        if cand.is_file():
            return cand

    ggufs = sorted(models_dir.glob("*.gguf"))
    for pattern in spec.glob_patterns:
        regex_str = "^" + re.escape(pattern).replace(r"\*", ".*") + "$"
        pat = re.compile(regex_str, re.IGNORECASE)
        for path in ggufs:
            if pat.match(path.name):
                return path
    return None


def load_holdout_cases(holdout_jsonl: Path, limit: int = 0) -> list[dict[str, Any]]:
    """Load holdout cases, optionally selecting a balanced stratified subset of size limit."""
    if not holdout_jsonl.is_file():
        raise FileNotFoundError(f"Holdout JSONL not found: {holdout_jsonl}")

    records = [
        json.loads(line)
        for line in holdout_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if limit <= 0 or limit >= len(records):
        return records

    # Round-robin across strata so small --limit runs cover both answerable & unanswerable.
    by_stratum: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_stratum.setdefault(str(rec["stratum"]), []).append(rec)

    selected: list[dict[str, Any]] = []
    strata_keys = sorted(by_stratum.keys())
    idx = 0
    while len(selected) < limit:
        added_any = False
        for key in strata_keys:
            bucket = by_stratum[key]
            if idx < len(bucket):
                selected.append(bucket[idx])
                added_any = True
                if len(selected) >= limit:
                    break
        if not added_any:
            break
        idx += 1
    return selected


def compute_variant_metrics(
    cases: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    test_db_dir: Path,
    est_cost_per_1k: str,
) -> dict[str, Any]:
    """Compute Valid JSON + SQL Syntax %, EX %, Refusal F1, p50 Latency, and Cost."""
    total = len(cases)
    if total == 0:
        raise ValueError("Cannot compute metrics on 0 holdout cases")

    valid_json_and_syntax = 0
    answerable_total = 0
    answerable_ex_matches = 0

    tp_refusal = 0
    fp_refusal = 0
    fn_refusal = 0

    latencies: list[float] = []
    per_stratum: dict[str, dict[str, int]] = {}
    gold_cache: dict[str, list[tuple[Any, ...]]] = {}

    for gold, pred in zip(cases, predictions):
        stratum = str(gold["stratum"])
        st_bucket = per_stratum.setdefault(stratum, {"total": 0, "correct": 0})
        st_bucket["total"] += 1

        latencies.append(float(pred.get("latency_ms", 0.0)))
        valid_json = bool(pred.get("valid_json", False))
        pred_answerable = bool(pred.get("answerable", False))
        pred_sql = pred.get("sql")
        gold_answerable = bool(gold["answerable"])
        db_path = test_db_dir / f"{gold['db_id']}.sqlite"

        # Cache gold execution rows for answerable cases
        if gold_answerable and gold["id"] not in gold_cache:
            g_ok, g_rows, g_err = execute_readonly_sql(db_path, str(gold["sql"]))
            if not g_ok:
                raise RuntimeError(f"Gold query failed for {gold['id']}: {g_err}")
            gold_cache[gold["id"]] = g_rows

        sql_exec_ok = False
        ex_matched = False

        if valid_json:
            if not pred_answerable:
                sql_exec_ok = pred_sql is None
            elif isinstance(pred_sql, str) and pred_sql.strip():
                if gold_answerable:
                    sql_exec_ok, ex_matched, _ = check_execution_accuracy(
                        db_path=db_path,
                        gold_sql=str(gold["sql"]),
                        pred_sql=pred_sql,
                        gold_rows_cache=gold_cache[gold["id"]],
                    )
                else:
                    sql_exec_ok, _, _ = execute_readonly_sql(db_path, pred_sql)

        if valid_json and sql_exec_ok:
            valid_json_and_syntax += 1

        # Refusal F1 (positive class = unanswerable refusal with valid JSON)
        pred_refused = valid_json and (not pred_answerable)
        if not gold_answerable:
            if pred_refused:
                tp_refusal += 1
                st_bucket["correct"] += 1
            else:
                fn_refusal += 1
        else:
            answerable_total += 1
            if pred_refused:
                fp_refusal += 1
            if ex_matched:
                answerable_ex_matches += 1
                st_bucket["correct"] += 1

    valid_pct = round(100.0 * valid_json_and_syntax / total, 2)
    ex_pct = (
        round(100.0 * answerable_ex_matches / answerable_total, 2)
        if answerable_total > 0
        else 0.0
    )

    prec = tp_refusal / (tp_refusal + fp_refusal) if (tp_refusal + fp_refusal) > 0 else 0.0
    rec = tp_refusal / (tp_refusal + fn_refusal) if (tp_refusal + fn_refusal) > 0 else 0.0
    refusal_f1 = round((2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0, 4)

    p50_ms = round(statistics.median(latencies), 1) if latencies else 0.0

    stratum_acc = {
        k: round(100.0 * v["correct"] / v["total"], 2) if v["total"] > 0 else 0.0
        for k, v in sorted(per_stratum.items())
    }

    return {
        "total_cases": total,
        "answerable_cases": answerable_total,
        "unanswerable_cases": total - answerable_total,
        "valid_json_sql_syntax_pct": valid_pct,
        "execution_accuracy_pct": ex_pct,
        "refusal_f1": refusal_f1,
        "refusal_precision": round(prec, 4),
        "refusal_recall": round(rec, 4),
        "p50_latency_ms": p50_ms,
        "est_cost_per_1k_req": est_cost_per_1k,
        "stratum_accuracy_pct": stratum_acc,
    }


def _get_teacher_schema() -> Any:
    """Build a module-resolved Pydantic schema for Gemini structured output."""
    from pydantic import BaseModel

    class TeacherPrediction(BaseModel):
        answerable: bool
        reasoning: str
        sql: str | None = None

    TeacherPrediction.model_rebuild(_types_namespace={"str": str})
    return TeacherPrediction


def _call_teacher_single(
    ddl: str,
    question: str,
    gemini_client: Any | None,
    groq_client: Any | None,
    gemini_model: str,
    groq_model: str,
    prefer_provider: str,
) -> dict[str, Any]:
    """Query Gemini or Groq teacher baseline for one holdout item."""
    from google.genai import types as genai_types

    teacher_schema = _get_teacher_schema()
    user_prompt = format_user_prompt(ddl=ddl, question=question)
    providers: list[str] = []
    if prefer_provider == "gemini":
        if gemini_client is not None:
            providers.append("gemini")
        if groq_client is not None:
            providers.append("groq")
    else:
        if groq_client is not None:
            providers.append("groq")
        if gemini_client is not None:
            providers.append("gemini")

    groq_models = list(dict.fromkeys([groq_model, "qwen/qwen3.8-27b"]))
    last_exc: Exception | None = None
    for attempt in range(4):
        prov = providers[attempt % len(providers)]
        t0 = time.perf_counter()
        try:
            if prov == "gemini":
                cfg = genai_types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=teacher_schema,
                )
                resp = gemini_client.models.generate_content(
                    model=gemini_model,
                    contents=user_prompt,
                    config=cfg,
                )
                raw_text = resp.text or ""
            else:
                g_model = groq_models[attempt % len(groq_models)]
                resp = groq_client.chat.completions.create(
                    model=g_model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.0,
                    max_completion_tokens=4096,
                    response_format={"type": "json_object"},
                )
                raw_text = (resp.choices[0].message.content or "") if resp.choices else ""

            latency_ms = (time.perf_counter() - t0) * 1000.0
            valid_json, parsed = parse_prediction_json(raw_text)
            return {
                "provider": prov,
                "valid_json": valid_json,
                "answerable": parsed["answerable"],
                "reasoning": parsed["reasoning"],
                "sql": parsed["sql"],
                "latency_ms": round(latency_ms, 2),
                "raw_output": raw_text,
            }
        except Exception as exc:
            last_exc = exc
            time.sleep(min(30.0, 2.0**attempt))

    raise RuntimeError(f"Teacher API failed after retries: {last_exc}")


def run_teacher_baseline(
    cases: list[dict[str, Any]],
    cache_path: Path,
    rpm: float = 10.0,
    gemini_model: str = "gemini-2.5-flash",
    groq_model: str = "openai/gpt-oss-120b",
) -> tuple[list[dict[str, Any]] | None, str]:
    """Run or resume Frontier Teacher API baseline with JSONL caching."""
    load_dotenv()
    cached: dict[str, dict[str, Any]] = {}
    if cache_path.is_file():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
                if "id" in rec:
                    cached[str(rec["id"])] = rec
            except json.JSONDecodeError:
                continue

    missing = [c for c in cases if c["id"] not in cached]
    if missing:
        gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        groq_key = os.getenv("GROQ_API_KEY", "").strip()
        if not gemini_key and not groq_key:
            return None, "skipped_missing_api_keys"

        gemini_client = None
        groq_client = None
        if gemini_key:
            from google import genai

            gemini_client = genai.Client(api_key=gemini_key)
        if groq_key:
            from groq import Groq

            groq_client = Groq(api_key=groq_key)

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        min_interval = 60.0 / max(0.1, rpm)
        last_call = 0.0

        with cache_path.open("a", encoding="utf-8", newline="\n") as f:
            for idx, case in enumerate(tqdm(missing, desc="Teacher baseline", unit="case")):
                elapsed = time.monotonic() - last_call
                if elapsed < min_interval:
                    time.sleep(min_interval - elapsed)
                prefer = "gemini" if (idx % 2 == 0 and gemini_client) else "groq"
                pred = _call_teacher_single(
                    ddl=case["ddl"],
                    question=case["question"],
                    gemini_client=gemini_client,
                    groq_client=groq_client,
                    gemini_model=gemini_model,
                    groq_model=groq_model,
                    prefer_provider=prefer,
                )
                last_call = time.monotonic()
                pred_rec = {"id": case["id"], **pred}
                cached[case["id"]] = pred_rec
                f.write(json.dumps(pred_rec, ensure_ascii=False) + "\n")
                f.flush()

    return [cached[c["id"]] for c in cases], "completed"


def run_gguf_variant(
    spec: VariantSpec,
    model_path: Path,
    cases: list[dict[str, Any]],
    test_db_dir: Path,
) -> list[dict[str, Any]]:
    """Run one local GGUF variant sequentially and free RAM immediately afterward."""
    predictions: list[dict[str, Any]] = []
    with LocalSQLInferenceEngine(
        model_path=model_path,
        use_grammar=spec.use_grammar,
        use_guardrail=spec.use_guardrail,
    ) as engine:
        for case in tqdm(cases, desc=spec.key, unit="case"):
            db_path = test_db_dir / f"{case['db_id']}.sqlite"
            pred = engine.predict(
                ddl=case["ddl"],
                question=case["question"],
                db_path=db_path,
            )
            predictions.append(pred)
    return predictions


def render_ablation_markdown(results: list[dict[str, Any]]) -> str:
    """Format the 6-variant ablation table as clean Markdown."""
    headers = [
        "Variant",
        "Status",
        "Valid JSON + SQL Syntax %",
        "Execution Accuracy (EX) %",
        "Unanswerable Refusal F1",
        "p50 Latency (ms)",
        "Est. Cost / 1k Req",
    ]
    lines = [
        "# sql-distill-3b Holdout Evaluation & Ablation Table",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in results:
        if row["status"] != "completed":
            cells = [
                row["display_name"],
                row["status"],
                "-",
                "-",
                "-",
                "-",
                row.get("est_cost_per_1k_req", "-"),
            ]
        else:
            m = row["metrics"]
            cells = [
                row["display_name"],
                "completed",
                f"{m['valid_json_sql_syntax_pct']:.2f}%",
                f"{m['execution_accuracy_pct']:.2f}%",
                f"{m['refusal_f1']:.4f}",
                f"{m['p50_latency_ms']:.1f}",
                m["est_cost_per_1k_req"],
            ]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Execute the full 6-variant ablation benchmark and save JSON + Markdown reports."""
    cases = load_holdout_cases(args.holdout_jsonl, limit=args.limit)
    results: list[dict[str, Any]] = []

    for spec in VARIANT_SPECS:
        if spec.kind == "teacher":
            if args.skip_teacher:
                results.append(
                    {
                        "key": spec.key,
                        "display_name": spec.display_name,
                        "status": "skipped_by_flag",
                        "est_cost_per_1k_req": "~$0.18",
                        "metrics": None,
                    }
                )
                continue

            preds, status = run_teacher_baseline(
                cases=cases,
                cache_path=args.teacher_cache,
                rpm=args.teacher_rpm,
            )
            if preds is None:
                results.append(
                    {
                        "key": spec.key,
                        "display_name": spec.display_name,
                        "status": status,
                        "est_cost_per_1k_req": "~$0.18",
                        "metrics": None,
                    }
                )
            else:
                metrics = compute_variant_metrics(
                    cases=cases,
                    predictions=preds,
                    test_db_dir=args.test_db_dir,
                    est_cost_per_1k="~$0.18",
                )
                results.append(
                    {
                        "key": spec.key,
                        "display_name": spec.display_name,
                        "status": "completed",
                        "metrics": metrics,
                    }
                )
            continue

        model_path = resolve_gguf_path(args.models_dir, spec)
        if model_path is None:
            print(
                f"[{spec.key}] Skipping: GGUF model not found in {args.models_dir} "
                f"(expected one of {spec.model_candidates})."
            )
            results.append(
                {
                    "key": spec.key,
                    "display_name": spec.display_name,
                    "status": "skipped_missing_model",
                    "expected_files": list(spec.model_candidates),
                    "est_cost_per_1k_req": "$0.00",
                    "metrics": None,
                }
            )
            continue

        preds = run_gguf_variant(
            spec=spec,
            model_path=model_path,
            cases=cases,
            test_db_dir=args.test_db_dir,
        )
        metrics = compute_variant_metrics(
            cases=cases,
            predictions=preds,
            test_db_dir=args.test_db_dir,
            est_cost_per_1k="$0.00",
        )
        results.append(
            {
                "key": spec.key,
                "display_name": spec.display_name,
                "status": "completed",
                "model_path": str(model_path),
                "use_grammar": spec.use_grammar,
                "use_guardrail": spec.use_guardrail,
                "metrics": metrics,
            }
        )

    payload = {
        "holdout_jsonl": str(args.holdout_jsonl),
        "test_db_dir": str(args.test_db_dir),
        "models_dir": str(args.models_dir),
        "num_cases": len(cases),
        "variants": results,
    }

    args.results_json.parent.mkdir(parents=True, exist_ok=True)
    args.results_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    md_table = render_ablation_markdown(results)
    args.ablation_md.parent.mkdir(parents=True, exist_ok=True)
    args.ablation_md.write_text(md_table, encoding="utf-8")
    print(md_table)
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the 6-variant sql-distill-3b benchmark on schemas/holdout_eval.jsonl."
    )
    parser.add_argument(
        "--holdout-jsonl", type=Path, default=Path("schemas/holdout_eval.jsonl")
    )
    parser.add_argument("--test-db-dir", type=Path, default=Path("schemas/test_dbs"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--skip-teacher", action="store_true")
    parser.add_argument("--teacher-cache", type=Path, default=DEFAULT_TEACHER_CACHE)
    parser.add_argument("--teacher-rpm", type=float, default=10.0)
    parser.add_argument("--results-json", type=Path, default=Path("eval/results.json"))
    parser.add_argument("--ablation-md", type=Path, default=Path("eval/ablation_table.md"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_benchmark(args)


if __name__ == "__main__":
    main()

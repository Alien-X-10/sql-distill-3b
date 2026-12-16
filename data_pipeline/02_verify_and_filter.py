"""Verification, deduplication, and holdout decontamination pipeline for Phase 1.

Reads ``data/raw_candidates.jsonl`` and ``schemas/holdout_eval.jsonl``, writes
schema-valid records with DDL to ``data/raw_train.jsonl``, runs four sequential
quality and safety gates to produce ``data/filtered_train.jsonl``, and prints/saves
``data/curation_report.json`` with exact counts and failure-mode drop rates.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

VALID_STRATA: frozenset[str] = frozenset(
    {
        "simple_filter",
        "multi_join_agg",
        "cte_date_window",
        "unanswerable_missing_col",
        "unanswerable_ambiguous",
    }
)

DDL_DML_PATTERN = re.compile(
    r"\b(?:INSERT|UPDATE|DELETE|DROP|ALTER|ATTACH|DETACH|PRAGMA|VACUUM|REPLACE|CREATE)\b",
    re.IGNORECASE,
)
TOKEN_PATTERN = re.compile(r"[a-z0-9_]+")
LEADING_COMMENTS_PATTERN = re.compile(r"^(?:\s|--[^\n]*\n|/\*[\s\S]*?\*/)*")

OPCODE_LIMIT = 50_000
MAX_RESULT_ROWS = 5000
MIN_REFUSAL_REASONING_CHARS = 20
NGRAM_SIZE = 13


def normalize_question(question: str) -> str:
    """Normalize question text for (db_id, lower(trim(question))) deduplication."""
    return " ".join(question.strip().lower().split())


def tokenize_text(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric/underscore tokens."""
    return TOKEN_PATTERN.findall(text.lower())


def build_holdout_ngrams(
    holdout_path: Path,
    n: int = NGRAM_SIZE,
) -> set[tuple[str, ...]]:
    """Extract all n-grams from holdout evaluation questions."""
    ngrams: set[tuple[str, ...]] = set()
    if not holdout_path.exists():
        return ngrams
    with holdout_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            rec = json.loads(stripped)
            q = rec.get("question", "")
            tokens = tokenize_text(str(q))
            if len(tokens) >= n:
                for i in range(len(tokens) - n + 1):
                    ngrams.add(tuple(tokens[i : i + n]))
    return ngrams


def has_ngram_overlap(
    question: str,
    holdout_ngrams: set[tuple[str, ...]],
    n: int = NGRAM_SIZE,
) -> bool:
    """Return True if the question shares any n-gram with the holdout set."""
    if not holdout_ngrams:
        return False
    tokens = tokenize_text(question)
    if len(tokens) < n:
        return False
    for i in range(len(tokens) - n + 1):
        if tuple(tokens[i : i + n]) in holdout_ngrams:
            return True
    return False


def check_sql_safety(sql: str) -> str | None:
    """Return a failure reason string if SQL violates read-only regex/statement rules."""
    if DDL_DML_PATTERN.search(sql):
        return "ddl_dml_blocked"
    body = LEADING_COMMENTS_PATTERN.sub("", sql).strip()
    if not body:
        return "missing_sql"
    upper_head = body.split(None, 1)[0].upper()
    if upper_head not in ("SELECT", "WITH"):
        return "non_select_blocked"
    return None


def execute_readonly_gated(
    conn: sqlite3.Connection,
    sql: str,
    opcode_limit: int = OPCODE_LIMIT,
    max_rows: int = MAX_RESULT_ROWS,
) -> tuple[bool, str | None, int]:
    """Execute SQL in read-only SQLite with opcode watchdog and row bounds.

    Returns ``(passed, failure_reason, row_count)``.
    """
    safety_err = check_sql_safety(sql)
    if safety_err is not None:
        return False, safety_err, 0

    try:
        conn.set_progress_handler(lambda: 1, opcode_limit)
        cursor = conn.execute(sql)
        rows = cursor.fetchmany(max_rows + 1)
    except sqlite3.OperationalError as exc:
        if "interrupted" in str(exc).lower():
            return False, "opcode_watchdog_timeout", 0
        return False, "sqlite_syntax_or_exec_error", 0
    except (sqlite3.ProgrammingError, sqlite3.DatabaseError, sqlite3.Warning):
        return False, "sqlite_syntax_or_exec_error", 0
    finally:
        conn.set_progress_handler(None, 0)

    row_count = len(rows)
    if row_count == 0:
        return False, "empty_result_0_rows", 0
    if row_count > max_rows:
        return False, "row_limit_exceeded", row_count
    return True, None, row_count


def _open_readonly_conn(db_path: Path) -> sqlite3.Connection:
    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    return sqlite3.connect(uri, uri=True)


def verify_and_filter(
    raw_candidates_path: Path,
    holdout_path: Path,
    manifest_path: Path,
    raw_out_path: Path,
    filtered_out_path: Path,
    report_out_path: Path,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Verify, deduplicate, decontaminate, and filter raw distilled candidates."""
    root = project_root or Path(__file__).resolve().parent.parent
    manifest: dict[str, dict[str, str]] = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )
    holdout_ngrams = build_holdout_ngrams(holdout_path, n=NGRAM_SIZE)

    raw_out_path.parent.mkdir(parents=True, exist_ok=True)
    filtered_out_path.parent.mkdir(parents=True, exist_ok=True)
    report_out_path.parent.mkdir(parents=True, exist_ok=True)

    total_lines_read = 0
    invalid_record_schema = 0
    raw_train_count = 0
    filtered_train_count = 0

    failure_counts: Counter[str] = Counter()
    filtered_strata: Counter[str] = Counter()
    filtered_dbs: Counter[str] = Counter()
    seen_questions: set[tuple[str, str]] = set()
    conns: dict[str, sqlite3.Connection] = {}

    try:
        with (
            raw_candidates_path.open("r", encoding="utf-8") as in_f,
            raw_out_path.open("w", encoding="utf-8", newline="\n") as raw_f,
            filtered_out_path.open("w", encoding="utf-8", newline="\n") as filt_f,
        ):
            for idx, line in enumerate(in_f, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                total_lines_read += 1

                try:
                    rec = json.loads(stripped)
                except json.JSONDecodeError:
                    invalid_record_schema += 1
                    continue

                if not isinstance(rec, dict):
                    invalid_record_schema += 1
                    continue

                db_id = rec.get("db_id")
                stratum = rec.get("stratum")
                question = rec.get("question")
                answerable = rec.get("answerable")
                reasoning = rec.get("reasoning")
                sql = rec.get("sql")

                if (
                    not isinstance(db_id, str)
                    or db_id not in manifest
                    or not isinstance(stratum, str)
                    or stratum not in VALID_STRATA
                    or not isinstance(question, str)
                    or not question.strip()
                    or not isinstance(answerable, bool)
                    or not isinstance(reasoning, str)
                    or (sql is not None and not isinstance(sql, str))
                ):
                    invalid_record_schema += 1
                    continue

                raw_train_count += 1
                ddl = manifest[db_id]["ddl"]
                formatted_rec: dict[str, Any] = {
                    "id": str(rec.get("id") or f"{db_id}__raw_{idx:05d}"),
                    "db_id": db_id,
                    "stratum": stratum,
                    "ddl": ddl,
                    "question": " ".join(question.strip().split()),
                    "answerable": answerable,
                    "reasoning": reasoning.strip(),
                    "sql": sql.strip() if isinstance(sql, str) else None,
                }
                raw_f.write(json.dumps(formatted_rec, ensure_ascii=False) + "\n")

                # Gate 1: Exact/normalized (db_id, lower(trim(question))) deduplication
                dedup_key = (db_id, normalize_question(formatted_rec["question"]))
                if dedup_key in seen_questions:
                    failure_counts["duplicate_question"] += 1
                    continue
                seen_questions.add(dedup_key)

                # Gate 2: 13-gram overlap decontamination against holdout_eval.jsonl
                if has_ngram_overlap(formatted_rec["question"], holdout_ngrams, n=NGRAM_SIZE):
                    failure_counts["holdout_13gram_leak"] += 1
                    continue

                # Gate 3: Stratum & Refusal validation
                is_unanswerable_stratum = stratum.startswith("unanswerable_")
                if answerable == is_unanswerable_stratum:
                    failure_counts["stratum_answerable_mismatch"] += 1
                    continue

                if not answerable:
                    if formatted_rec["sql"] is not None:
                        failure_counts["refusal_non_null_sql"] += 1
                        continue
                    if len(formatted_rec["reasoning"]) < MIN_REFUSAL_REASONING_CHARS:
                        failure_counts["refusal_short_reasoning"] += 1
                        continue
                else:
                    # Gate 4: Read-only SQLite execution gate
                    cand_sql = formatted_rec["sql"]
                    if not cand_sql:
                        failure_counts["missing_sql"] += 1
                        continue
                    if db_id not in conns:
                        db_path = root / manifest[db_id]["db_path"]
                        conns[db_id] = _open_readonly_conn(db_path)

                    ok, fail_reason, _ = execute_readonly_gated(conns[db_id], cand_sql)
                    if not ok:
                        failure_counts[fail_reason or "sqlite_syntax_or_exec_error"] += 1
                        continue

                filt_f.write(json.dumps(formatted_rec, ensure_ascii=False) + "\n")
                filtered_train_count += 1
                filtered_strata[stratum] += 1
                filtered_dbs[db_id] += 1
    finally:
        for conn in conns.values():
            conn.close()

    denom = raw_train_count if raw_train_count > 0 else 1
    pass_rate = round(filtered_train_count / denom, 4) if raw_train_count > 0 else 0.0
    drop_rate = round(1.0 - pass_rate, 4) if raw_train_count > 0 else 0.0

    report: dict[str, Any] = {
        "total_lines_read": total_lines_read,
        "invalid_record_schema": invalid_record_schema,
        "raw_train_count": raw_train_count,
        "filtered_train_count": filtered_train_count,
        "overall_pass_rate": pass_rate,
        "overall_drop_rate": drop_rate,
        "failure_counts": dict(sorted(failure_counts.items())),
        "failure_drop_rates": {
            mode: round(cnt / denom, 4) for mode, cnt in sorted(failure_counts.items())
        },
        "filtered_stratum_counts": dict(sorted(filtered_strata.items())),
        "filtered_db_counts": dict(sorted(filtered_dbs.items())),
    }

    report_out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify, deduplicate, and decontaminate raw distilled SQL candidates."
    )
    parser.add_argument("--raw-candidates", type=Path, default=Path("data/raw_candidates.jsonl"))
    parser.add_argument("--holdout", type=Path, default=Path("schemas/holdout_eval.jsonl"))
    parser.add_argument("--manifest", type=Path, default=Path("schemas/schema_manifest.json"))
    parser.add_argument("--raw-out", type=Path, default=Path("data/raw_train.jsonl"))
    parser.add_argument("--filtered-out", type=Path, default=Path("data/filtered_train.jsonl"))
    parser.add_argument("--report-out", type=Path, default=Path("data/curation_report.json"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    root = Path(__file__).resolve().parent.parent

    def _res(p: Path) -> Path:
        return p if p.is_absolute() else root / p

    report = verify_and_filter(
        raw_candidates_path=_res(args.raw_candidates),
        holdout_path=_res(args.holdout),
        manifest_path=_res(args.manifest),
        raw_out_path=_res(args.raw_out),
        filtered_out_path=_res(args.filtered_out),
        report_out_path=_res(args.report_out),
        project_root=root,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

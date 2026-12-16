"""Smoke tests for Phase 1 of sql-distill-3b (schemas + data_pipeline)."""

from __future__ import annotations

import importlib.util
import json
import sqlite3
from collections import Counter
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


build_sandboxes_mod = _load_module("build_sandboxes", "schemas/build_sandboxes.py")
build_holdout_mod = _load_module("build_holdout_eval", "schemas/build_holdout_eval.py")
distill_mod = _load_module("distill_teacher", "data_pipeline/01_distill_teacher.py")
verify_mod = _load_module("verify_and_filter", "data_pipeline/02_verify_and_filter.py")


def test_all_20_sandboxes_build_cleanly(tmp_path: Path) -> None:
    """Build all 20 DBs deterministically and validate schemas, row bounds, and FKs."""
    manifest = build_sandboxes_mod.build_all_sandboxes(project_root=tmp_path, seed=42)
    assert len(manifest) == 20
    assert sum(1 for v in manifest.values() if v["split"] == "train") == 15
    assert sum(1 for v in manifest.values() if v["split"] == "test") == 5

    manifest_file = tmp_path / "schemas" / "schema_manifest.json"
    assert manifest_file.exists()

    for db_id, meta in manifest.items():
        db_path = tmp_path / meta["db_path"]
        assert db_path.exists(), f"Missing sqlite DB for {db_id}"
        assert "CREATE TABLE" in meta["ddl"]

        conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
        try:
            fk_issues = conn.execute("PRAGMA foreign_key_check").fetchall()
            assert fk_issues == [], f"{db_id} FK violations: {fk_issues}"
            tables = [
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
            ]
            assert 4 <= len(tables) <= 6, f"{db_id} table count {len(tables)}"
            for tbl in tables:
                cnt = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
                assert 150 <= cnt <= 1500, f"{db_id}.{tbl} row count {cnt}"
        finally:
            conn.close()


def test_repo_manifest_and_databases_present() -> None:
    """Verify committed/built repo manifest and all 20 SQLite files exist and validate."""
    manifest_path = PROJECT_ROOT / "schemas" / "schema_manifest.json"
    assert manifest_path.exists()
    manifest: dict[str, dict[str, str]] = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )
    assert len(manifest) == 20
    for db_id, meta in manifest.items():
        db_path = PROJECT_ROOT / meta["db_path"]
        assert db_path.exists(), f"Missing {db_path}"
        conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
        try:
            build_sandboxes_mod.verify_database(conn, db_id)
        finally:
            conn.close()


def test_holdout_eval_300_cases_and_240_execute_cleanly() -> None:
    """Verify all 300 holdout cases and execute all 240 answerable queries read-only."""
    holdout_path = PROJECT_ROOT / "schemas" / "holdout_eval.jsonl"
    manifest_path = PROJECT_ROOT / "schemas" / "schema_manifest.json"
    assert holdout_path.exists()
    manifest: dict[str, dict[str, str]] = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    records = [
        json.loads(line)
        for line in holdout_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records) == 300

    per_db_strata: dict[str, Counter[str]] = {}
    answerable_cnt = 0
    unanswerable_cnt = 0

    for rec in records:
        db_id = rec["db_id"]
        per_db_strata.setdefault(db_id, Counter())[rec["stratum"]] += 1
        assert manifest[db_id]["split"] == "test"
        assert rec["ddl"] == manifest[db_id]["ddl"]

        if rec["answerable"]:
            answerable_cnt += 1
            assert isinstance(rec["sql"], str) and rec["sql"].strip()
            db_path = PROJECT_ROOT / manifest[db_id]["db_path"]
            conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
            try:
                conn.set_progress_handler(lambda: 1, 50_000)
                rows = conn.execute(rec["sql"]).fetchall()
            finally:
                conn.set_progress_handler(None, 0)
                conn.close()
            assert 1 <= len(rows) <= 2000, f"{rec['id']} returned {len(rows)} rows"
        else:
            unanswerable_cnt += 1
            assert rec["sql"] is None
            assert len(rec["reasoning"].strip()) >= 20

    assert answerable_cnt == 240
    assert unanswerable_cnt == 60
    assert len(per_db_strata) == 5
    for db_id, counts in per_db_strata.items():
        assert dict(counts) == build_holdout_mod.EXPECTED_STRATA_COUNTS, f"{db_id}: {counts}"


def test_verify_and_filter_rejects_bad_candidates_and_keeps_valid(tmp_path: Path) -> None:
    """Verify 02_verify_and_filter.py rejects DDL injection, syntax errors, 0-row queries, duplicates, and 13-gram leaks."""
    holdout_path = PROJECT_ROOT / "schemas" / "holdout_eval.jsonl"
    manifest_path = PROJECT_ROOT / "schemas" / "schema_manifest.json"

    # Pick a real >=13-token question from holdout_eval.jsonl to test 13-gram decontamination.
    holdout_questions = [
        json.loads(line)["question"]
        for line in holdout_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    long_holdout_q = next(
        q for q in holdout_questions if len(verify_mod.tokenize_text(q)) >= 14
    )
    leaked_question = f"Please answer this question: {long_holdout_q}"

    candidates: list[dict[str, Any]] = [
        # 1. Valid simple_filter (uses created_at to ensure word-boundary regex allows 'created_at')
        {
            "id": "valid_1",
            "db_id": "ecommerce_retail",
            "stratum": "simple_filter",
            "question": "List the top 5 gold loyalty customers by signup date.",
            "answerable": True,
            "reasoning": "Filter customers where loyalty_tier = 'gold' and order by signup_date.",
            "sql": "SELECT customer_id, full_name, signup_date FROM customers WHERE loyalty_tier = 'gold' ORDER BY signup_date DESC LIMIT 5;",
        },
        # 2. Valid multi_join_agg
        {
            "id": "valid_2",
            "db_id": "ecommerce_retail",
            "stratum": "multi_join_agg",
            "question": "Count total orders per customer loyalty tier.",
            "answerable": True,
            "reasoning": "Join customers and orders on customer_id and group by loyalty_tier.",
            "sql": "SELECT c.loyalty_tier, COUNT(o.order_id) AS order_count FROM customers c JOIN orders o ON c.customer_id = o.customer_id GROUP BY c.loyalty_tier;",
        },
        # 3. Valid unanswerable refusal
        {
            "id": "valid_refusal",
            "db_id": "ecommerce_retail",
            "stratum": "unanswerable_missing_col",
            "question": "What is the average customer satisfaction NPS score per country?",
            "answerable": False,
            "reasoning": "Unanswerable: the customers and orders tables do not contain any NPS or satisfaction score column.",
            "sql": None,
        },
        # 4. Duplicate of valid_1 with extra spaces and uppercase
        {
            "id": "dup_1",
            "db_id": "ecommerce_retail",
            "stratum": "simple_filter",
            "question": "   LIST THE TOP 5 GOLD LOYALTY CUSTOMERS BY SIGNUP DATE.  ",
            "answerable": True,
            "reasoning": "Duplicate normalized question on the same db_id.",
            "sql": "SELECT customer_id FROM customers LIMIT 5;",
        },
        # 5. Same normalized question text on a DIFFERENT db_id -> NOT a duplicate
        {
            "id": "cross_db_ok",
            "db_id": "saas_billing",
            "stratum": "simple_filter",
            "question": "List the top 5 gold loyalty customers by signup date.",
            "answerable": True,
            "reasoning": "Different db_id with valid SQL against accounts table.",
            "sql": "SELECT account_id, company_name FROM accounts LIMIT 5;",
        },
        # 6. 13-gram holdout leak
        {
            "id": "leak_1",
            "db_id": "ecommerce_retail",
            "stratum": "simple_filter",
            "question": leaked_question,
            "answerable": True,
            "reasoning": "Shares 13+ tokens with holdout_eval.jsonl.",
            "sql": "SELECT customer_id FROM customers LIMIT 5;",
        },
        # 7. DDL injection (DROP)
        {
            "id": "ddl_drop",
            "db_id": "ecommerce_retail",
            "stratum": "simple_filter",
            "question": "Drop the customers table cleanly.",
            "answerable": True,
            "reasoning": "Should be blocked by DDL/DML regex gate.",
            "sql": "DROP TABLE customers;",
        },
        # 8. DML injection (INSERT)
        {
            "id": "dml_insert",
            "db_id": "ecommerce_retail",
            "stratum": "simple_filter",
            "question": "Insert a dummy supplier row into suppliers.",
            "answerable": True,
            "reasoning": "Should be blocked by DDL/DML regex gate.",
            "sql": "INSERT INTO suppliers (supplier_id, company_name, contact_email, country, lead_time_days, rating) VALUES (9999, 'X', 'x@y', 'USA', 5, 5.0);",
        },
        # 9. PRAGMA blocked
        {
            "id": "ddl_pragma",
            "db_id": "ecommerce_retail",
            "stratum": "simple_filter",
            "question": "Inspect table info pragma for orders.",
            "answerable": True,
            "reasoning": "Should be blocked by PRAGMA regex.",
            "sql": "PRAGMA table_info(orders);",
        },
        # 10. SQL syntax / missing column error
        {
            "id": "syntax_err",
            "db_id": "ecommerce_retail",
            "stratum": "simple_filter",
            "question": "Select nonexistent column from customers.",
            "answerable": True,
            "reasoning": "Should fail SQLite execution with OperationalError.",
            "sql": "SELECT nonexistent_xyz_col FROM customers;",
        },
        # 11. 0-row query
        {
            "id": "zero_rows",
            "db_id": "ecommerce_retail",
            "stratum": "simple_filter",
            "question": "Show customers with negative customer_id values.",
            "answerable": True,
            "reasoning": "Valid SQL returning 0 rows should be rejected.",
            "sql": "SELECT customer_id FROM customers WHERE customer_id < 0;",
        },
        # 12. Opcode watchdog timeout (infinite recursion)
        {
            "id": "watchdog_timeout",
            "db_id": "ecommerce_retail",
            "stratum": "cte_date_window",
            "question": "Generate an infinite recursive sequence of numbers.",
            "answerable": True,
            "reasoning": "Should trigger the 50,000-opcode watchdog.",
            "sql": "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM cnt) SELECT x FROM cnt;",
        },
        # 13. Refusal with non-null SQL
        {
            "id": "bad_refusal_sql",
            "db_id": "ecommerce_retail",
            "stratum": "unanswerable_ambiguous",
            "question": "Which customers are the best shoppers?",
            "answerable": False,
            "reasoning": "Ambiguous definition of best shoppers without explicit spend cutoff.",
            "sql": "SELECT customer_id FROM customers LIMIT 1;",
        },
        # 14. Refusal with short reasoning (< 20 chars)
        {
            "id": "bad_refusal_short",
            "db_id": "ecommerce_retail",
            "stratum": "unanswerable_missing_col",
            "question": "Show customer shoe sizes.",
            "answerable": False,
            "reasoning": "Missing column.",
            "sql": None,
        },
    ]

    raw_cand_path = tmp_path / "raw_candidates.jsonl"
    raw_cand_path.write_text(
        "\n".join(json.dumps(c) for c in candidates) + "\n", encoding="utf-8"
    )
    raw_out = tmp_path / "raw_train.jsonl"
    filt_out = tmp_path / "filtered_train.jsonl"
    report_out = tmp_path / "curation_report.json"

    report = verify_mod.verify_and_filter(
        raw_candidates_path=raw_cand_path,
        holdout_path=holdout_path,
        manifest_path=manifest_path,
        raw_out_path=raw_out,
        filtered_out_path=filt_out,
        report_out_path=report_out,
        project_root=PROJECT_ROOT,
    )

    assert report["raw_train_count"] == len(candidates)
    assert report["filtered_train_count"] == 4

    kept_ids = [
        json.loads(line)["id"]
        for line in filt_out.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert kept_ids == ["valid_1", "valid_2", "valid_refusal", "cross_db_ok"]

    failures = report["failure_counts"]
    assert failures["duplicate_question"] == 1
    assert failures["holdout_13gram_leak"] == 1
    assert failures["ddl_dml_blocked"] == 3
    assert failures["sqlite_syntax_or_exec_error"] == 1
    assert failures["empty_result_0_rows"] == 1
    assert failures["opcode_watchdog_timeout"] == 1
    assert failures["refusal_non_null_sql"] == 1
    assert failures["refusal_short_reasoning"] == 1


def test_distill_teacher_prompt_ratios_and_response_parsers() -> None:
    """Verify 20/30/30/12/8 batch stratum allocation and Gemini/Groq response parsing."""
    counts = distill_mod.compute_stratum_counts(14)
    assert sum(counts.values()) == 14
    assert counts == {
        "simple_filter": 3,
        "multi_join_agg": 4,
        "cte_date_window": 4,
        "unanswerable_missing_col": 2,
        "unanswerable_ambiguous": 1,
    }

    gemini_payload = json.dumps(
        [
            {
                "stratum": "simple_filter",
                "question": "List active SaaS subscriptions on the enterprise plan.",
                "answerable": True,
                "reasoning": "Filter subscriptions by plan_name = 'enterprise' and status = 'active'.",
                "sql": "SELECT subscription_id, account_id FROM subscriptions WHERE plan_name = 'enterprise' AND status = 'active';",
            },
            {
                "stratum": "unanswerable_missing_col",
                "question": "What is each customer's NPS satisfaction rating?",
                "answerable": False,
                "reasoning": "Unanswerable: there is no NPS or customer satisfaction column in the schema.",
                "sql": None,
            },
        ]
    )
    parsed_gemini = distill_mod.parse_teacher_response(gemini_payload)
    assert len(parsed_gemini) == 2

    groq_payload = json.dumps(
        {
            "items": [
                {
                    "stratum": "multi_join_agg",
                    "question": "Count total invoices per account industry.",
                    "answerable": True,
                    "reasoning": "Join accounts and invoices on account_id and group by industry.",
                    "sql": "SELECT a.industry, COUNT(i.invoice_id) FROM accounts a JOIN invoices i ON a.account_id = i.account_id GROUP BY a.industry;",
                },
                {
                    # Invalid: unanswerable must not include SQL
                    "stratum": "unanswerable_ambiguous",
                    "question": "Show top accounts.",
                    "answerable": False,
                    "reasoning": "Ambiguous definition of top accounts without explicit metric.",
                    "sql": "SELECT * FROM accounts LIMIT 5;",
                },
            ]
        }
    )
    parsed_groq = distill_mod.parse_teacher_response(groq_payload)
    assert len(parsed_groq) == 1
    assert parsed_groq[0].stratum == "multi_join_agg"

    think_wrapped = f"<think>internal reasoning</think>\n{groq_payload}"
    assert len(distill_mod.parse_teacher_response(think_wrapped)) == 1

    args = distill_mod.parse_args([])
    assert args.groq_model == "openai/gpt-oss-120b"
    assert args.max_completion_tokens >= 4096
    assert distill_mod.GROQ_FALLBACK_MODELS == (
        "openai/gpt-oss-120b",
        "qwen/qwen3.8-27b",
    )

    captured: dict[str, Any] = {}

    class _FakeMsg:
        content = groq_payload

    class _FakeChoice:
        message = _FakeMsg()

    class _FakeCompletion:
        choices = [_FakeChoice()]

    class _FakeCompletions:
        def create(self, **kwargs: Any) -> _FakeCompletion:
            captured.update(kwargs)
            return _FakeCompletion()

    class _FakeChat:
        completions = _FakeCompletions()

    class _FakeGroqClient:
        chat = _FakeChat()

    items, used_model = distill_mod.call_groq_teacher(
        _FakeGroqClient(),
        args.groq_model,
        "test prompt",
        max_completion_tokens=args.max_completion_tokens,
    )
    assert len(items) == 1
    assert used_model == "openai/gpt-oss-120b"
    assert captured["max_completion_tokens"] == 4096
    assert captured["response_format"] == {"type": "json_object"}

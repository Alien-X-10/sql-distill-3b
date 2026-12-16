"""CPU-only smoke tests for serving/, eval/, and Makefile (no .gguf weights required)."""

from __future__ import annotations

import http.server
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import eval.benchmark as bench_mod
import serving.inference_engine as inf_mod
import training.train_qlora as train_mod

AGRITECH_DB = PROJECT_ROOT / "schemas" / "test_dbs" / "agritech_farm_ops.sqlite"
PHARMA_DB = PROJECT_ROOT / "schemas" / "test_dbs" / "pharma_clinical_trials.sqlite"


def test_grammar_gbnf_loads_and_matches_training_prompts() -> None:
    """Verify grammar.gbnf loads cleanly and prompts match training/train_qlora.py 1:1."""
    text = inf_mod.load_grammar_text()
    assert "root ::=" in text
    assert '"\\"answerable\\""' in text
    assert '"\\"reasoning\\""' in text
    assert '"\\"sql\\""' in text
    assert "boolean ::=" in text
    assert "string-or-null ::=" in text

    assert inf_mod.SYSTEM_PROMPT == train_mod.SYSTEM_PROMPT
    ddl = "CREATE TABLE t (id INTEGER PRIMARY KEY);"
    q = "Count all rows in t."
    assert inf_mod.format_user_prompt(ddl, q) == train_mod.format_user_prompt(ddl, q)


def test_guardrail_blocks_ddl_dml_and_bad_cols_and_passes_valid_select() -> None:
    """Verify pre-execution DDL/DML + read-only EXPLAIN guardrail against test_dbs."""
    assert AGRITECH_DB.is_file()
    assert PHARMA_DB.is_file()

    # Valid SELECT and CTE queries pass
    ok, reason = inf_mod.apply_sql_guardrail(
        "SELECT farm_id, farm_name FROM farms WHERE region = 'Central Valley' LIMIT 5;",
        AGRITECH_DB,
    )
    assert ok is True and reason is None

    ok_cte, reason_cte = inf_mod.apply_sql_guardrail(
        "WITH c AS (SELECT therapeutic_area, COUNT(*) AS n FROM trials GROUP BY therapeutic_area) SELECT * FROM c;",
        PHARMA_DB,
    )
    assert ok_cte is True and reason_cte is None

    # DDL / DML / PRAGMA keywords blocked
    for bad_sql in (
        "DROP TABLE farms;",
        "UPDATE farms SET region = 'Delta';",
        "DELETE FROM farms WHERE farm_id = 1;",
        "INSERT INTO farms VALUES (9999, 'X', 'Delta', 10.0, 'loam', 'drip');",
        "PRAGMA table_info(farms);",
    ):
        passed, fail_reason = inf_mod.apply_sql_guardrail(bad_sql, AGRITECH_DB)
        assert passed is False
        assert fail_reason == "ddl_dml_keyword_blocked"

    # Empty / whitespace SQL blocked
    assert inf_mod.apply_sql_guardrail("   ", AGRITECH_DB) == (False, "empty_sql")
    assert inf_mod.apply_sql_guardrail(None, AGRITECH_DB) == (False, "empty_sql")

    # Missing column / table caught by read-only EXPLAIN QUERY PLAN
    passed_col, reason_col = inf_mod.apply_sql_guardrail(
        "SELECT nonexistent_column FROM farms;", AGRITECH_DB
    )
    assert passed_col is False
    assert reason_col is not None and reason_col.startswith("explain_query_plan_failed")

    passed_tbl, reason_tbl = inf_mod.apply_sql_guardrail(
        "SELECT * FROM nonexistent_table;", AGRITECH_DB
    )
    assert passed_tbl is False
    assert reason_tbl is not None and reason_tbl.startswith("explain_query_plan_failed")

    # Multi-statement query rejected by sqlite3 EXPLAIN execution
    passed_multi, reason_multi = inf_mod.apply_sql_guardrail(
        "SELECT farm_id FROM farms; SELECT farm_id FROM farms;", AGRITECH_DB
    )
    assert passed_multi is False
    assert reason_multi is not None and reason_multi.startswith("explain_query_plan_failed")


def test_local_inference_engine_mocked_server_and_guardrail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify LocalSQLInferenceEngine spawns llama-server, polls /health, uses /v1/chat/completions, and closes cleanly."""
    fake_gguf = tmp_path / "dummy.gguf"
    fake_gguf.write_bytes(b"GGUF")
    fake_server_bin = tmp_path / "llama-server.exe"
    fake_server_bin.write_bytes(b"EXE")
    monkeypatch.setenv("LLAMA_SERVER_BIN", str(fake_server_bin))
    assert inf_mod.find_llama_server_bin() == fake_server_bin

    expected_grammar = inf_mod.load_grammar_text()
    health_calls = 0
    chat_requests: list[dict[str, Any]] = []
    mock_responses: list[str] = [
        json.dumps(
            {
                "answerable": True,
                "reasoning": "Select nonexistent column.",
                "sql": "SELECT hallucinated_col FROM farms;",
            }
        ),
        json.dumps(
            {
                "answerable": True,
                "reasoning": "Select top 3 farms.",
                "sql": "SELECT farm_id, farm_name FROM farms ORDER BY farm_id LIMIT 3;",
            }
        ),
    ]

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            nonlocal health_calls
            if self.path == "/health":
                health_calls += 1
                code = 503 if health_calls == 1 else 200
                body = b'{"status":"loading"}' if code == 503 else b'{"status":"ok"}'
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def do_POST(self) -> None:
            if self.path == "/v1/chat/completions":
                length = int(self.headers.get("Content-Length", "0"))
                req_json = json.loads(self.rfile.read(length).decode("utf-8"))
                chat_requests.append(req_json)
                content = mock_responses.pop(0)
                resp_bytes = json.dumps(
                    {"choices": [{"message": {"content": content}}]}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp_bytes)))
                self.end_headers()
                self.wfile.write(resp_bytes)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    popen_cmds: list[list[str]] = []
    popen_kwargs: list[dict[str, Any]] = []

    class _FakeProcess:
        def __init__(self, cmd: list[str], **kwargs: Any) -> None:
            popen_cmds.append(cmd)
            popen_kwargs.append(kwargs)
            self.returncode: int | None = None
            self.terminated = False

        def poll(self) -> int | None:
            return self.returncode

        def terminate(self) -> None:
            self.terminated = True
            self.returncode = 0

        def wait(self, timeout: float | None = None) -> int:
            return 0

        def kill(self) -> None:
            self.returncode = -9

    fake_proc_holder: list[_FakeProcess] = []

    def fake_popen(cmd: list[str], **kwargs: Any) -> _FakeProcess:
        proc = _FakeProcess(cmd, **kwargs)
        fake_proc_holder.append(proc)
        return proc

    monkeypatch.setattr(inf_mod, "_find_free_port", lambda: port)
    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    try:
        with inf_mod.LocalSQLInferenceEngine(
            model_path=fake_gguf, use_grammar=True, use_guardrail=True
        ) as engine:
            expected_threads = max(1, (os.cpu_count() or 4) // 2)
            assert popen_cmds[0] == [
                str(fake_server_bin),
                "-m",
                str(fake_gguf),
                "-c",
                "2048",
                "-t",
                str(expected_threads),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ]
            assert popen_kwargs[0]["stdout"] == subprocess.DEVNULL
            assert popen_kwargs[0]["stderr"] == subprocess.DEVNULL
            assert health_calls >= 2

            blocked_pred = engine.predict(
                ddl="CREATE TABLE farms (...);", question="Q1?", db_path=AGRITECH_DB
            )
            assert blocked_pred["valid_json"] is True
            assert blocked_pred["guardrail_blocked"] is True
            assert blocked_pred["answerable"] is False
            assert blocked_pred["sql"] is None

            ok_pred = engine.predict(
                ddl="CREATE TABLE farms (...);", question="Q2?", db_path=AGRITECH_DB
            )
            assert ok_pred["valid_json"] is True
            assert ok_pred["guardrail_blocked"] is False
            assert ok_pred["answerable"] is True
            assert (
                ok_pred["sql"]
                == "SELECT farm_id, farm_name FROM farms ORDER BY farm_id LIMIT 3;"
            )

            assert len(chat_requests) == 2
            for req in chat_requests:
                assert req["temperature"] == 0.0
                assert req["grammar"] == expected_grammar

        assert fake_proc_holder[0].terminated is True
        assert engine._process is None
        with pytest.raises(RuntimeError):
            engine.predict(
                ddl="CREATE TABLE t(x INT);", question="Q3?", db_path=AGRITECH_DB
            )

        # Verify use_grammar=False omits "grammar" from payload
        mock_responses.append(
            json.dumps(
                {
                    "answerable": True,
                    "reasoning": "Simple select.",
                    "sql": "SELECT farm_id FROM farms LIMIT 1;",
                }
            )
        )
        with inf_mod.LocalSQLInferenceEngine(
            model_path=fake_gguf, use_grammar=False, use_guardrail=False
        ) as raw_engine:
            raw_pred = raw_engine.predict(ddl="CREATE TABLE farms (...);", question="Q4?")
            assert raw_pred["answerable"] is True
            assert "grammar" not in chat_requests[-1]

        # Verify recursive search under llama-cpp dir
        monkeypatch.delenv("LLAMA_SERVER_BIN", raising=False)
        nested_dir = tmp_path / "llama_root"
        nested_bin = nested_dir / "build" / "bin" / "llama-server.exe"
        nested_bin.parent.mkdir(parents=True)
        nested_bin.write_bytes(b"EXE")
        monkeypatch.setattr(inf_mod, "DEFAULT_LLAMA_SERVER_DIR", nested_dir)
        monkeypatch.setattr(inf_mod, "DEFAULT_LLAMA_SERVER_PATH", nested_dir / "llama-server.exe")
        assert inf_mod.find_llama_server_bin() == nested_bin

        # Verify premature exit raises RuntimeError
        class _DeadProcess(_FakeProcess):
            def poll(self) -> int | None:
                return 1

        monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: _DeadProcess(cmd, **kw))
        with pytest.raises(RuntimeError, match="exited prematurely"):
            inf_mod.LocalSQLInferenceEngine(model_path=fake_gguf, use_grammar=False)
    finally:
        server.shutdown()
        server.server_close()


def test_alias_invariant_ex_grading_and_metrics() -> None:
    """Verify alias-invariant EX comparison, ORDER BY sensitivity, float rounding, and metrics."""
    # 1. Alias-invariant unordered match (different aliases & row order)
    exec_ok, matched, err = bench_mod.check_execution_accuracy(
        db_path=AGRITECH_DB,
        gold_sql="SELECT region, COUNT(*) AS cnt FROM farms GROUP BY region",
        pred_sql="SELECT region AS farm_region, COUNT(*) AS total_n FROM farms GROUP BY region ORDER BY total_n ASC",
    )
    assert exec_ok is True and matched is True and err is None

    # 2. Float rounding to 4 decimals
    exec_ok2, matched2, _ = bench_mod.check_execution_accuracy(
        db_path=AGRITECH_DB,
        gold_sql="SELECT region, ROUND(AVG(total_hectares), 4) AS avg_ha FROM farms GROUP BY region",
        pred_sql="SELECT region, AVG(total_hectares) AS mean_ha FROM farms GROUP BY region",
    )
    assert exec_ok2 is True and matched2 is True

    # 3. Top-level ORDER BY enforced when gold_sql has ORDER BY
    exec_ok3, matched3, err3 = bench_mod.check_execution_accuracy(
        db_path=AGRITECH_DB,
        gold_sql="SELECT farm_id, total_hectares FROM farms ORDER BY total_hectares DESC LIMIT 5",
        pred_sql="SELECT farm_id, total_hectares FROM farms ORDER BY total_hectares ASC LIMIT 5",
    )
    assert exec_ok3 is True and matched3 is False and err3 == "result_mismatch"

    # 4. ORDER BY only inside window OVER(...) does not trigger ordered list comparison
    assert bench_mod.has_top_level_order_by(
        "SELECT farm_id, RANK() OVER (ORDER BY total_hectares DESC) AS rnk FROM farms"
    ) is False
    assert bench_mod.has_top_level_order_by(
        "SELECT farm_id FROM farms ORDER BY total_hectares DESC"
    ) is True

    # 5. Missing column query fails EX cleanly
    exec_ok4, matched4, _ = bench_mod.check_execution_accuracy(
        db_path=AGRITECH_DB,
        gold_sql="SELECT farm_id FROM farms LIMIT 5",
        pred_sql="SELECT unknown_col FROM farms LIMIT 5",
    )
    assert exec_ok4 is False and matched4 is False

    # 6. Metrics & ablation table aggregation
    cases = [
        {
            "id": "c1",
            "db_id": "agritech_farm_ops",
            "stratum": "simple_filter",
            "answerable": True,
            "sql": "SELECT region, COUNT(*) FROM farms GROUP BY region",
        },
        {
            "id": "c2",
            "db_id": "agritech_farm_ops",
            "stratum": "simple_filter",
            "answerable": True,
            "sql": "SELECT farm_id FROM farms ORDER BY farm_id LIMIT 5",
        },
        {
            "id": "c3",
            "db_id": "agritech_farm_ops",
            "stratum": "unanswerable_missing_col",
            "answerable": False,
            "sql": None,
        },
        {
            "id": "c4",
            "db_id": "agritech_farm_ops",
            "stratum": "unanswerable_ambiguous",
            "answerable": False,
            "sql": None,
        },
    ]
    preds = [
        {
            "valid_json": True,
            "answerable": True,
            "sql": "SELECT region AS r, COUNT(*) AS n FROM farms GROUP BY region",
            "latency_ms": 100.0,
        },
        {
            "valid_json": False,
            "answerable": False,
            "sql": None,
            "latency_ms": 200.0,
        },
        {
            "valid_json": True,
            "answerable": False,
            "sql": None,
            "latency_ms": 150.0,
        },
        {
            "valid_json": True,
            "answerable": True,
            "sql": "SELECT farm_id FROM farms LIMIT 1",
            "latency_ms": 250.0,
        },
    ]
    metrics = bench_mod.compute_variant_metrics(
        cases=cases,
        predictions=preds,
        test_db_dir=PROJECT_ROOT / "schemas" / "test_dbs",
        est_cost_per_1k="$0.00",
    )
    assert metrics["valid_json_sql_syntax_pct"] == 75.0
    assert metrics["execution_accuracy_pct"] == 50.0
    assert metrics["refusal_f1"] == pytest.approx(0.6667, abs=1e-4)
    assert metrics["p50_latency_ms"] == 175.0

    md = bench_mod.render_ablation_markdown(
        [{"display_name": "Test Variant", "status": "completed", "metrics": metrics}]
    )
    assert "Valid JSON + SQL Syntax %" in md
    assert "75.00%" in md


def test_makefile_targets_and_tabs() -> None:
    """Verify Makefile contains required targets and valid tab-indented recipes."""
    makefile_path = PROJECT_ROOT / "Makefile"
    assert makefile_path.is_file()
    content = makefile_path.read_text(encoding="utf-8")
    for target in ("sandboxes", "distill", "filter", "eval", "test"):
        assert f"{target}:" in content

    recipe_lines = [
        line
        for line in content.splitlines()
        if line.startswith("\t")
    ]
    assert len(recipe_lines) >= 6

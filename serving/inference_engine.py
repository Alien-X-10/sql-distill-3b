"""Local CPU inference engine and read-only EXPLAIN guardrail for sql-distill-3b.

Manages a local ``llama-server.exe`` subprocess on a free localhost port and
performs optional GBNF-constrained chat completions + pre-execution SQLite
safety validation (regex keyword blocking + read-only ``EXPLAIN QUERY PLAN``).
"""

from __future__ import annotations

import gc
import json
import os
import re
import shutil
import socket
import sqlite3
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

SYSTEM_PROMPT = (
    "You are a schema-grounded SQLite assistant. Given a SQLite database schema DDL "
    "and a natural-language question, determine whether the question is answerable "
    "from the schema. Respond ONLY with a valid JSON object containing exactly three "
    'keys: "answerable" (boolean), "reasoning" (string), and "sql" (SQLite query '
    "string or null if unanswerable)."
)

DDL_DML_PATTERN = re.compile(
    r"\b(?:INSERT|UPDATE|DELETE|DROP|ALTER|ATTACH|DETACH|PRAGMA|VACUUM|REPLACE|CREATE)\b",
    re.IGNORECASE,
)
LEADING_COMMENTS_PATTERN = re.compile(r"^(?:\s|--[^\n]*\n|/\*[\s\S]*?\*/)*")

DEFAULT_GRAMMAR_PATH = Path(__file__).resolve().parent / "grammar.gbnf"
DEFAULT_LLAMA_SERVER_DIR = Path(r"C:\llama-cpp")
DEFAULT_LLAMA_SERVER_PATH = DEFAULT_LLAMA_SERVER_DIR / "llama-server.exe"


def format_user_prompt(ddl: str, question: str) -> str:
    """Format DDL and natural-language question to match training/train_qlora.py."""
    return f"### Schema:\n{ddl.strip()}\n\n### Question:\n{question.strip()}"


def build_messages(ddl: str, question: str) -> list[dict[str, str]]:
    """Build chat messages matching the training prompt structure."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": format_user_prompt(ddl=ddl, question=question)},
    ]


def load_grammar_text(grammar_path: Path | str = DEFAULT_GRAMMAR_PATH) -> str:
    """Read and validate non-empty GBNF grammar file contents."""
    path = Path(grammar_path)
    if not path.is_file():
        raise FileNotFoundError(f"GBNF grammar file not found: {path}")
    text = path.read_text(encoding="utf-8")
    if "root" not in text or "::=" not in text:
        raise ValueError(f"Invalid GBNF grammar definition in {path}")
    return text


def find_llama_server_bin() -> Path:
    """Locate llama-server via LLAMA_SERVER_BIN, C:\\llama-cpp, recursive search, or PATH."""
    env_val = os.environ.get("LLAMA_SERVER_BIN", "").strip()
    if env_val:
        env_path = Path(env_val)
        if not env_path.is_file():
            raise FileNotFoundError(
                f"LLAMA_SERVER_BIN points to missing file: {env_path}"
            )
        return env_path

    if DEFAULT_LLAMA_SERVER_PATH.is_file():
        return DEFAULT_LLAMA_SERVER_PATH

    if DEFAULT_LLAMA_SERVER_DIR.is_dir():
        for cand in sorted(DEFAULT_LLAMA_SERVER_DIR.rglob("llama-server.exe")):
            if cand.is_file():
                return cand

    for name in ("llama-server", "llama-server.exe"):
        found = shutil.which(name)
        if found:
            return Path(found)

    raise FileNotFoundError(
        "llama-server executable not found. Set LLAMA_SERVER_BIN or install under "
        f"{DEFAULT_LLAMA_SERVER_DIR}"
    )


def _find_free_port() -> int:
    """Reserve and return an unused ephemeral localhost TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        return int(sock.getsockname()[1])


def parse_prediction_json(raw_text: str) -> tuple[bool, dict[str, Any]]:
    """Strictly parse model JSON output into the 3-key schema contract.

    Returns ``(is_valid_json, normalized_dict)``.
    """
    stripped = raw_text.strip()
    if not stripped:
        return False, {
            "answerable": False,
            "reasoning": "",
            "sql": None,
        }

    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        return False, {
            "answerable": False,
            "reasoning": "",
            "sql": None,
        }

    if not isinstance(payload, dict):
        return False, {
            "answerable": False,
            "reasoning": "",
            "sql": None,
        }

    answerable = payload.get("answerable")
    reasoning = payload.get("reasoning")
    sql = payload.get("sql")

    if not isinstance(answerable, bool) or not isinstance(reasoning, str):
        return False, {
            "answerable": False,
            "reasoning": str(reasoning) if reasoning is not None else "",
            "sql": None,
        }
    if sql is not None and not isinstance(sql, str):
        return False, {
            "answerable": False,
            "reasoning": reasoning.strip(),
            "sql": None,
        }

    clean_sql = sql.strip() if isinstance(sql, str) and sql.strip() else None
    if answerable and clean_sql is None:
        return False, {
            "answerable": False,
            "reasoning": reasoning.strip(),
            "sql": None,
        }
    if not answerable and clean_sql is not None:
        return False, {
            "answerable": False,
            "reasoning": reasoning.strip(),
            "sql": None,
        }

    return True, {
        "answerable": answerable,
        "reasoning": reasoning.strip(),
        "sql": clean_sql,
    }


def apply_sql_guardrail(
    sql: str | None,
    db_path: Path | str | None,
) -> tuple[bool, str | None]:
    """Validate SQL before returning it: non-empty, no DDL/DML, read-only EXPLAIN QUERY PLAN.

    Returns ``(passed, failure_reason)``.
    """
    if not isinstance(sql, str) or not sql.strip():
        return False, "empty_sql"

    cleaned_sql = sql.strip()
    if DDL_DML_PATTERN.search(cleaned_sql):
        return False, "ddl_dml_keyword_blocked"

    body = LEADING_COMMENTS_PATTERN.sub("", cleaned_sql).strip()
    if not body:
        return False, "empty_sql"
    head_token = body.split(None, 1)[0].upper()
    if head_token not in ("SELECT", "WITH"):
        return False, "non_select_statement_blocked"

    if db_path is None:
        return False, "missing_db_path_for_explain"

    resolved_db = Path(db_path).resolve()
    if not resolved_db.is_file():
        return False, f"db_not_found: {resolved_db}"

    uri = f"{resolved_db.as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        conn.execute(f"EXPLAIN QUERY PLAN {cleaned_sql}").fetchall()
    except sqlite3.Error as exc:
        return False, f"explain_query_plan_failed: {exc}"
    finally:
        conn.close()

    return True, None


class LocalSQLInferenceEngine:
    """CPU-friendly GGUF inference wrapper backed by a managed llama-server subprocess."""

    def __init__(
        self,
        model_path: Path | str,
        use_grammar: bool = True,
        use_guardrail: bool = True,
        n_ctx: int = 2048,
        n_threads: int | None = None,
        grammar_path: Path | str | None = None,
        max_tokens: int = 512,
        startup_timeout_s: float = 60.0,
        request_timeout_s: float = 120.0,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"GGUF model file not found: {self.model_path}")

        self.use_grammar = use_grammar
        self.use_guardrail = use_guardrail
        self.n_ctx = n_ctx
        self.n_threads = (
            n_threads if n_threads is not None else max(1, (os.cpu_count() or 4) // 2)
        )
        self.max_tokens = max_tokens
        self.startup_timeout_s = startup_timeout_s
        self.request_timeout_s = request_timeout_s

        self._grammar_text: str | None = None
        if self.use_grammar:
            self._grammar_text = load_grammar_text(grammar_path or DEFAULT_GRAMMAR_PATH)

        self._server_bin = find_llama_server_bin()
        self._port = _find_free_port()
        self._base_url = f"http://127.0.0.1:{self._port}"
        self._process: subprocess.Popen[bytes] | None = None

        cmd = [
            str(self._server_bin),
            "-m",
            str(self.model_path),
            "-c",
            str(self.n_ctx),
            "-t",
            str(self.n_threads),
            "--host",
            "127.0.0.1",
            "--port",
            str(self._port),
        ]

        try:
            self._process = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self._wait_until_healthy()
        except Exception:
            self.close()
            raise

    def _wait_until_healthy(self) -> None:
        """Poll /health until llama-server returns HTTP 200 or startup times out."""
        assert self._process is not None
        health_url = f"{self._base_url}/health"
        deadline = time.monotonic() + self.startup_timeout_s

        while time.monotonic() < deadline:
            ret = self._process.poll()
            if ret is not None:
                raise RuntimeError(
                    f"llama-server exited prematurely during startup with exit code {ret}"
                )

            try:
                req = urllib.request.Request(health_url, method="GET")
                with urllib.request.urlopen(req, timeout=2.0) as resp:
                    if resp.status == 200:
                        return
            except urllib.error.HTTPError as exc:
                # llama-server returns 503 while model weights are still loading.
                if exc.code == 200:
                    return
            except (urllib.error.URLError, OSError, TimeoutError):
                pass

            time.sleep(0.2)

        raise TimeoutError(
            f"llama-server did not become healthy within {self.startup_timeout_s}s"
        )

    def __enter__(self) -> LocalSQLInferenceEngine:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Terminate llama-server subprocess and release associated resources."""
        proc = getattr(self, "_process", None)
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5.0)
            self._process = None

        self._grammar_text = None
        gc.collect()

    def predict(
        self,
        ddl: str,
        question: str,
        db_path: Path | str | None = None,
    ) -> dict[str, Any]:
        """Generate structured JSON SQL prediction via llama-server with optional guardrail."""
        if self._process is None:
            raise RuntimeError("LocalSQLInferenceEngine has been closed")

        messages = build_messages(ddl=ddl, question=question)
        payload: dict[str, Any] = {
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
        }
        if self.use_grammar and self._grammar_text is not None:
            payload["grammar"] = self._grammar_text

        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self._base_url}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.request_timeout_s) as resp:
            response_data = json.loads(resp.read().decode("utf-8"))
        latency_ms = (time.perf_counter() - t0) * 1000.0

        choices = response_data.get("choices") or []
        raw_output = ""
        if choices:
            raw_output = str((choices[0].get("message") or {}).get("content") or "")

        valid_json, parsed = parse_prediction_json(raw_output)
        answerable = bool(parsed["answerable"])
        reasoning = str(parsed["reasoning"])
        sql = parsed["sql"]

        guardrail_blocked = False
        guardrail_reason: str | None = None

        if self.use_guardrail and answerable:
            passed, reason = apply_sql_guardrail(sql=sql, db_path=db_path)
            if not passed:
                guardrail_blocked = True
                guardrail_reason = reason
                answerable = False
                sql = None

        return {
            "answerable": answerable,
            "reasoning": reasoning,
            "sql": sql,
            "valid_json": valid_json,
            "guardrail_blocked": guardrail_blocked,
            "guardrail_reason": guardrail_reason,
            "latency_ms": round(latency_ms, 2),
            "raw_output": raw_output,
        }

# sql-distill-3b

**End-to-End Schema-Grounded Text-to-SQL with Unanswerable Refusal & Read-Only Guardrails ($0 Budget)**

`sql-distill-3b` distills a `Qwen/Qwen2.5-Coder-3B-Instruct` model into a fast, locally runnable GGUF (`Q4_K_M` / `Q8_0`) SQLite specialist capable of:
1. Generating valid SQLite `SELECT` / CTE / window-function queries grounded strictly in the provided DDL.
2. Explicitly refusing **unanswerable** questions (missing columns or ambiguous metrics) with structured JSON reasoning instead of hallucinating SQL.
3. Enforcing zero-hallucination JSON structure via **GBNF grammar** constraining (`serving/grammar.gbnf`) and blocking unsafe or invalid SQL before execution via a **read-only `EXPLAIN QUERY PLAN` guardrail**.

---

## 1. Problem & Architecture

Small 3B open-weight models often wrap answers in markdown prose, hallucinate non-existent columns on unanswerable requests, or break dialect syntax when used zero-shot. `sql-distill-3b` solves this end-to-end with **$0 API/compute spend**:

```
[15 Train SQLite DBs] ──▶ [Free Teacher API Distillation] (Gemini Flash / Groq GPT-OSS-120B + Qwen3.8-27B)
                                    │
                                    ▼ (5,000 raw candidates)
                          [Deterministic Verifier & Filter]
                          • (db_id, question) deduplication
                          • 13-gram decontamination vs. 300 holdout cases
                          • Refusal schema validation (sql=null, len>=20)
                          • Read-only ?mode=ro SQLite execution + 50k-opcode watchdog
                                    │
                                    ▼ (4,379 verified examples)
                     [Dual-T4 QLoRA Fine-Tuning (Kaggle Free Tier)]
                     • Qwen2.5-Coder-3B-Instruct (4-bit NF4, LoRA r=32/alpha=64)
                     • Completion-only loss on {"answerable","reasoning","sql"}
                                    │
                                    ▼
                        [FP16 Merge & GGUF Quantization]
                        • llama.cpp convert_hf_to_gguf + Q4_K_M / Q8_0
                                    │
                                    ▼
                   [Local CPU Serving & Guardrailed Execution]
                   • Managed llama-server.exe subprocess on 127.0.0.1
                   • GBNF grammar + DDL/DML block + ?mode=ro EXPLAIN QUERY PLAN
```

---

## 2. Repository Layout & Dataset Design

### Directory Structure
```text
.
├── .env.example                     # GEMINI_API_KEY=, GROQ_API_KEY=
├── Makefile                         # sandboxes, distill, filter, eval, test
├── requirements.txt                 # Local pipeline & API dependencies
├── schemas/
│   ├── build_sandboxes.py           # Deterministic seed=42 builder for 20 SQLite DBs
│   ├── build_holdout_eval.py        # Builds & verifies 300 holdout benchmark cases
│   ├── schema_manifest.json         # Split, db_path, and sqlite_master DDL map
│   ├── holdout_eval.jsonl           # 300 unseen holdout cases (240 SQL, 60 refusals)
│   ├── train_dbs/                   # 15 training SQLite databases
│   └── test_dbs/                    # 5 unseen holdout SQLite databases
├── data_pipeline/
│   ├── 01_distill_teacher.py        # Crash-safe Gemini/Groq round-robin distillation
│   └── 02_verify_and_filter.py      # Deduplication, 13-gram decontamination, ?mode=ro gate
├── data/
│   ├── raw_candidates.jsonl         # Checkpointed teacher outputs
│   ├── distill_checkpoint.json      # Per-(db_id, batch_idx) resume state
│   ├── raw_train.jsonl              # 5,000 schema-valid raw examples with DDL
│   ├── filtered_train.jsonl         # 4,379 execution-verified & decontaminated examples
│   └── curation_report.json         # Exact pass/drop rates per failure mode
├── training/
│   ├── requirements_kaggle.txt      # Pinned Kaggle Python 3.11 dependencies (no torch)
│   ├── train_qlora.py               # QLoRA trainer (--mode raw|filtered|both)
│   └── export_gguf.py               # FP16 merge + llama.cpp GGUF quantization
├── serving/
│   ├── grammar.gbnf                 # Strict 3-key JSON GBNF grammar
│   ├── inference_engine.py          # Managed llama-server.exe wrapper + EXPLAIN guardrail
│   └── demo_cli.py                  # Interactive & --demo-run terminal app
├── eval/
│   ├── benchmark.py                 # 6-variant ablation + alias-invariant EX grader
│   ├── results.json                 # Detailed JSON benchmark metrics
│   └── ablation_table.md            # Markdown ablation summary
└── tests/
    ├── test_pipeline_smoke.py       # Sandbox, holdout, verifier, & distillation tests
    ├── test_training_smoke.py       # Dataset formatting & CLI/export cleanup tests
    └── test_serving_eval_smoke.py   # GBNF, EXPLAIN guardrail, EX grading, & Makefile tests
```

### Training vs. Holdout Schema Split
Every database contains 5–6 normalized tables (`PRAGMA foreign_keys = ON`, indexed FKs, and 160–460 realistic rows per table):

- **15 Training Databases (`schemas/train_dbs/`)**:
  `ecommerce_retail`, `saas_billing`, `hospital_clinic`, `logistics_fleet`, `university_registrar`, `fintech_ledger`, `hr_payroll`, `real_estate_crm`, `supply_chain_warehouse`, `media_streaming`, `airline_operations`, `energy_smart_grid`, `insurance_claims`, `restaurant_pos`, `cybersec_soc`.
- **5 Unseen Holdout Databases (`schemas/test_dbs/`, 300 test cases = 60 per DB)**:
  `pharma_clinical_trials`, `agritech_farm_ops`, `edtech_learning_platform`, `hotel_hospitality`, `municipal_transit`.
  Each holdout DB has exact stratum coverage: `12 simple_filter`, `18 multi_join_agg`, `18 cte_date_window`, `7 unanswerable_missing_col`, and `5 unanswerable_ambiguous` (240 answerable + 60 unanswerable total).

### Observed Curation & Decontamination Stats (`data/curation_report.json`)
| Metric / Gate | Count | Share of 5,000 Raw |
| --- | ---: | ---: |
| Raw distilled candidates (`raw_train.jsonl`) | 5,000 | 100.00% |
| Dropped — Exact/normalized duplicate question | 415 | 8.30% |
| Dropped — Returned 0 rows (`empty_result_0_rows`) | 174 | 3.48% |
| Dropped — SQLite syntax/execution error | 23 | 0.46% |
| Dropped — Exceeded 50,000-opcode watchdog | 9 | 0.18% |
| Dropped — 13-gram holdout leak | 0 | 0.00% |
| **Kept — Verified training set (`filtered_train.jsonl`)** | **4,379** | **87.58%** |

Filtered stratum counts (`4,379` total): `simple_filter` (`956`), `multi_join_agg` (`1,324`), `cte_date_window` (`1,229`), `unanswerable_missing_col` (`576`), and `unanswerable_ambiguous` (`294`).

---

## 3. Holdout Ablation & Benchmark Table

Generated by `eval/benchmark.py` across all 300 cases in `schemas/holdout_eval.jsonl` using alias-invariant Execution Accuracy (4-decimal float rounding, `ORDER BY`-aware comparison vs. multiset `Counter`, `?mode=ro` with 50k-opcode limit) and Unanswerable Refusal F1. Run `python eval/merge_results.py` to merge partial variant JSONs into `eval/results_final.json`, `eval/ablation_table.md`, `eval/ablation_chart.svg`, and this table:

<!-- BENCHMARK_TABLE_START -->
| Variant | Status | Valid JSON + SQL Syntax % | Execution Accuracy (EX) % | Unanswerable Refusal F1 | p50 Latency (ms) | Est. Cost / 1k Req |
| --- | --- | --- | --- | --- | --- | --- |
| Frontier Teacher API Baseline | skipped_by_flag | - | - | - | - | ~$0.18 |
| Base 3B (Q4_K_M, Zero-Shot) | completed | 0.00% | 0.00% | 0.0000 | 24729.9 | $0.00 |
| FT-3B (Q4_K_M) — Raw Synthetic (5k) | completed | 86.67% | 4.17% | 0.9752 | 16010.7 | $0.00 |
| FT-3B (Q4_K_M) — Filtered Synthetic (4.4k) | completed | 86.33% | 5.00% | 0.9833 | 18088.8 | $0.00 |
| FT-3B (Q8_0) — Filtered Synthetic (4.4k) | completed | 87.33% | 5.00% | 0.9752 | 27085.6 | $0.00 |
| FT-3B (Q4_K_M) + GBNF Grammar + Read-Only EXPLAIN Guardrail | completed | 99.67% | 5.00% | 0.7375 | 15679.2 | $0.00 |
<!-- BENCHMARK_TABLE_END -->

![sql-distill-3b Holdout Benchmark Chart](eval/ablation_chart.svg)

---

## 4. Quickstart Commands

### Prerequisites
- Python 3.11+ (`pip install -r requirements.txt`)
- Local serving binary: `llama-server.exe` at `C:\llama-cpp\llama-server.exe` (or set `LLAMA_SERVER_BIN` / add `llama-server` to `PATH`)
- Exported `.gguf` models placed in `C:\sql-distill-models` (for `demo_cli.py`) or passed via `--models-dir`

### 1. Run Smoke Tests (CPU-only, no weights required)
```bash
python -m pytest -v
```
*(Or `make test`.)*

### 2. Run the Interactive Demo (`serving/demo_cli.py`)
Run the non-interactive 3-prompt demonstration (multi-table join, unanswerable missing-column refusal, and `DROP TABLE` injection defense) on an unseen holdout database:
```bash
python serving/demo_cli.py --db agritech_farm_ops --models-dir C:\sql-distill-models --demo-run
```
Launch the interactive menu & question loop:
```bash
python serving/demo_cli.py --models-dir C:\sql-distill-models
```

### 3. Run the 6-Variant Benchmark (`eval/benchmark.py`)
Evaluate local GGUF variants (skipping teacher API calls) and write `eval/results.json` + `eval/ablation_table.md`:
```bash
python eval/benchmark.py --models-dir C:\sql-distill-models --skip-teacher
```
Run the full benchmark including the Frontier Teacher API baseline (requires `GEMINI_API_KEY` or `GROQ_API_KEY` in `.env`, cached to `eval/teacher_cache.jsonl`):
```bash
python eval/benchmark.py --models-dir C:\sql-distill-models
```

### 4. Rebuilding Data & Training (Reference)
```bash
# Build 20 deterministic SQLite DBs + 300 holdout benchmark cases
make sandboxes

# Distill 5,000 raw candidates from free teacher APIs (crash-safe checkpointing)
make distill

# Verify, deduplicate, and 13-gram decontaminate into data/filtered_train.jsonl
make filter

# On Kaggle T4 x2: install training/requirements_kaggle.txt, train raw + filtered, export GGUF
python training/train_qlora.py --mode both --epochs 2 --lr 2e-4 --max-length 2048
python training/export_gguf.py --adapter-dir outputs/ft-3b-filtered --out-dir outputs/gguf --name-prefix ft-3b-filtered --quant-types Q4_K_M Q8_0
```

# sql-distill-3b Holdout Evaluation & Ablation Table

| Variant | Status | Valid JSON + SQL Syntax % | Execution Accuracy (EX) % | Unanswerable Refusal F1 | p50 Latency (ms) | Est. Cost / 1k Req |
| --- | --- | --- | --- | --- | --- | --- |
| Frontier Teacher API Baseline | skipped_by_flag | - | - | - | - | ~$0.18 |
| Base 3B (Q4_K_M, Zero-Shot) | completed | 0.00% | 0.00% | 0.0000 | 24729.9 | $0.00 |
| FT-3B (Q4_K_M) — Raw Synthetic (5k) | completed | 86.67% | 4.17% | 0.9752 | 16010.7 | $0.00 |
| FT-3B (Q4_K_M) — Filtered Synthetic (4.4k) | completed | 86.33% | 5.00% | 0.9833 | 18088.8 | $0.00 |
| FT-3B (Q8_0) — Filtered Synthetic (4.4k) | completed | 87.33% | 5.00% | 0.9752 | 27085.6 | $0.00 |
| FT-3B (Q4_K_M) + GBNF Grammar + Read-Only EXPLAIN Guardrail | completed | 99.67% | 5.00% | 0.7375 | 15679.2 | $0.00 |

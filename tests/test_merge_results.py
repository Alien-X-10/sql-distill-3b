"""Unit tests for eval/merge_results.py."""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import eval.merge_results as merge_mod


def _make_metrics(valid_pct: float, ex_pct: float, ref_f1: float, lat_ms: float) -> dict[str, Any]:
    return {
        "total_cases": 300,
        "answerable_cases": 240,
        "unanswerable_cases": 60,
        "valid_json_sql_syntax_pct": valid_pct,
        "execution_accuracy_pct": ex_pct,
        "refusal_f1": ref_f1,
        "refusal_precision": ref_f1,
        "refusal_recall": ref_f1,
        "p50_latency_ms": lat_ms,
        "est_cost_per_1k_req": "$0.00",
    }


def _make_variants_template() -> list[dict[str, Any]]:
    return [
        {
            "key": "frontier_teacher",
            "display_name": "Frontier Teacher API Baseline",
            "status": "skipped_by_flag",
            "est_cost_per_1k_req": "~$0.18",
            "metrics": None,
        },
        {
            "key": "base_3b_q4_k_m",
            "display_name": "Base 3B (Q4_K_M, Zero-Shot)",
            "status": "skipped_missing_model",
            "est_cost_per_1k_req": "$0.00",
            "metrics": None,
        },
        {
            "key": "ft_3b_raw_q4_k_m",
            "display_name": "FT-3B (Q4_K_M) — Raw Synthetic (5k)",
            "status": "skipped_missing_model",
            "est_cost_per_1k_req": "$0.00",
            "metrics": None,
        },
        {
            "key": "ft_3b_filtered_q4_k_m",
            "display_name": "FT-3B (Q4_K_M) — Filtered Synthetic (4.4k)",
            "status": "skipped_missing_model",
            "est_cost_per_1k_req": "$0.00",
            "metrics": None,
        },
        {
            "key": "ft_3b_filtered_q8_0",
            "display_name": "FT-3B (Q8_0) — Filtered Synthetic (4.4k)",
            "status": "skipped_missing_model",
            "est_cost_per_1k_req": "$0.00",
            "metrics": None,
        },
        {
            "key": "ft_3b_filtered_q4_k_m_guarded",
            "display_name": "FT-3B (Q4_K_M) + GBNF Grammar + Read-Only EXPLAIN Guardrail",
            "status": "skipped_missing_model",
            "est_cost_per_1k_req": "$0.00",
            "metrics": None,
        },
    ]


def test_merge_results_preserves_completed_and_updates_markdown_and_svg(tmp_path: Path) -> None:
    """Verify completed runs merge cleanly without being overwritten by skipped runs."""
    base_variants = _make_variants_template()
    base_variants[1]["status"] = "completed"
    base_variants[1]["metrics"] = _make_metrics(12.5, 5.0, 0.10, 24000.0)

    raw_variants = _make_variants_template()
    # Base is skipped_missing_model in this partial run and MUST NOT clobber base_variants[1]
    raw_variants[2]["status"] = "completed"
    raw_variants[2]["metrics"] = _make_metrics(92.0, 61.5, 0.78, 18500.0)

    results_base = tmp_path / "results_base.json"
    results_ft_raw = tmp_path / "results_ft_raw.json"
    results_final = tmp_path / "results_final.json"
    ablation_md = tmp_path / "ablation_table.md"
    ablation_svg = tmp_path / "ablation_chart.svg"
    readme_path = tmp_path / "README.md"

    results_base.write_text(
        json.dumps({"num_cases": 300, "variants": base_variants}), encoding="utf-8"
    )
    results_ft_raw.write_text(
        json.dumps({"num_cases": 300, "variants": raw_variants}), encoding="utf-8"
    )
    readme_path.write_text(
        "# Header\n\n<!-- BENCHMARK_TABLE_START -->\nOLD_TABLE\n<!-- BENCHMARK_TABLE_END -->\n\nFooter\n",
        encoding="utf-8",
    )

    # Confirm default discovery ignores results_final.json if it already exists
    results_final.write_text("{}", encoding="utf-8")
    discovered = merge_mod.resolve_input_paths(
        None, output_json=results_final, default_eval_dir=tmp_path
    )
    assert discovered == [results_base, results_ft_raw]

    out = merge_mod.run_merge(
        inputs=[str(results_base), str(results_ft_raw)],
        output_json=results_final,
        output_md=ablation_md,
        output_svg=ablation_svg,
        readme_path=readme_path,
    )

    assert out["readme_updated"] is True
    merged_data = json.loads(results_final.read_text(encoding="utf-8"))
    by_key = {v["key"]: v for v in merged_data["variants"]}

    # (a) Completed variants preserved & merged; unrun variants preserved as skipped
    assert by_key["base_3b_q4_k_m"]["status"] == "completed"
    assert by_key["base_3b_q4_k_m"]["metrics"]["execution_accuracy_pct"] == 5.0
    assert by_key["ft_3b_raw_q4_k_m"]["status"] == "completed"
    assert by_key["ft_3b_raw_q4_k_m"]["metrics"]["execution_accuracy_pct"] == 61.5
    assert by_key["frontier_teacher"]["status"] == "skipped_by_flag"
    assert by_key["ft_3b_filtered_q4_k_m"]["status"] == "skipped_missing_model"

    # (b) ablation_table.md and README.md updated properly
    md_text = ablation_md.read_text(encoding="utf-8")
    assert "| Variant | Status | Valid JSON + SQL Syntax % | Execution Accuracy (EX) % | Unanswerable Refusal F1 | p50 Latency (ms) | Est. Cost / 1k Req |" in md_text
    assert "| Base 3B (Q4_K_M, Zero-Shot) | completed | 12.50% | 5.00% | 0.1000 | 24000.0 | $0.00 |" in md_text
    assert "| FT-3B (Q4_K_M) — Raw Synthetic (5k) | completed | 92.00% | 61.50% | 0.7800 | 18500.0 | $0.00 |" in md_text

    readme_text = readme_path.read_text(encoding="utf-8")
    assert readme_text.startswith("# Header\n")
    assert readme_text.endswith("\nFooter\n")
    assert "OLD_TABLE" not in readme_text
    assert "61.50%" in readme_text

    # (c) ablation_chart.svg is valid XML/SVG containing both completed variants
    svg_text = ablation_svg.read_text(encoding="utf-8")
    root = ET.fromstring(svg_text)
    assert root.tag.endswith("svg")
    assert "Base 3B" in svg_text
    assert "Raw (5k)" in svg_text


def test_later_completed_file_overrides_earlier_completed_and_empty_svg_is_valid(tmp_path: Path) -> None:
    """Verify later completed runs override earlier ones and empty completed list renders valid SVG."""
    v1 = _make_variants_template()
    v1[2]["status"] = "completed"
    v1[2]["metrics"] = _make_metrics(80.0, 50.0, 0.70, 20000.0)

    v2 = _make_variants_template()
    v2[2]["status"] = "completed"
    v2[2]["metrics"] = _make_metrics(90.0, 65.0, 0.80, 17000.0)

    p1 = tmp_path / "results_1.json"
    p2 = tmp_path / "results_2.json"
    p1.write_text(json.dumps({"num_cases": 100, "variants": v1}), encoding="utf-8")
    p2.write_text(json.dumps({"num_cases": 300, "variants": v2}), encoding="utf-8")

    merged = merge_mod.merge_benchmark_results([p1, p2])
    by_key = {v["key"]: v for v in merged["variants"]}
    assert merged["num_cases"] == 300
    assert by_key["ft_3b_raw_q4_k_m"]["metrics"]["execution_accuracy_pct"] == 65.0

    empty_svg = merge_mod.render_ablation_svg(_make_variants_template())
    root = ET.fromstring(empty_svg)
    assert root.tag.endswith("svg")

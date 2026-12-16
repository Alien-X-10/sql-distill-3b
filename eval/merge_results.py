"""Merge partial benchmark result JSONs and generate ablation artifacts.

Reads one or more ``eval/results_*.json`` files (excluding ``results_final.json``),
merges ``status == "completed"`` variants cleanly without letting later skipped runs
clobber earlier completed results, writes ``eval/results_final.json``, renders
``eval/ablation_table.md``, updates ``README.md`` between benchmark markers, and
writes a dependency-free SVG comparison chart to ``eval/ablation_chart.svg``.
"""

from __future__ import annotations

import argparse
import copy
import glob
import html
import json
import re
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent

BENCHMARK_START_MARKER = "<!-- BENCHMARK_TABLE_START -->"
BENCHMARK_END_MARKER = "<!-- BENCHMARK_TABLE_END -->"

CANONICAL_VARIANT_ORDER: tuple[str, ...] = (
    "frontier_teacher",
    "base_3b_q4_k_m",
    "ft_3b_raw_q4_k_m",
    "ft_3b_filtered_q4_k_m",
    "ft_3b_filtered_q8_0",
    "ft_3b_filtered_q4_k_m_guarded",
)

SHORT_CHART_LABELS: dict[str, tuple[str, str]] = {
    "frontier_teacher": ("Frontier Teacher", "API Baseline"),
    "base_3b_q4_k_m": ("Base 3B", "(Q4_K_M, Zero-Shot)"),
    "ft_3b_raw_q4_k_m": ("FT-3B Q4_K_M", "Raw (5k)"),
    "ft_3b_filtered_q4_k_m": ("FT-3B Q4_K_M", "Filtered (4.4k)"),
    "ft_3b_filtered_q8_0": ("FT-3B Q8_0", "Filtered (4.4k)"),
    "ft_3b_filtered_q4_k_m_guarded": ("FT-3B Q4_K_M", "+GBNF +Guardrail"),
}


def resolve_input_paths(
    raw_inputs: list[str] | None,
    output_json: Path,
    default_eval_dir: Path | None = None,
) -> list[Path]:
    """Resolve input JSON paths from explicit args/globs or default eval/results_*.json."""
    eval_dir = default_eval_dir or (PROJECT_ROOT / "eval")
    out_resolved = output_json.resolve()
    resolved: list[Path] = []
    seen: set[Path] = set()

    if not raw_inputs:
        candidates = sorted(eval_dir.glob("results_*.json"))
        for cand in candidates:
            c_res = cand.resolve()
            if cand.name == "results_final.json" or c_res == out_resolved:
                continue
            if c_res not in seen and cand.is_file():
                seen.add(c_res)
                resolved.append(cand)
        return resolved

    for item in raw_inputs:
        if any(ch in item for ch in ("*", "?", "[")):
            matches = sorted(Path(m) for m in glob.glob(item))
            if not matches and not Path(item).is_absolute():
                matches = sorted(Path(m) for m in glob.glob(str(PROJECT_ROOT / item)))
        else:
            p = Path(item)
            if not p.is_file() and not p.is_absolute():
                alt = PROJECT_ROOT / p
                if alt.is_file():
                    p = alt
            matches = [p]

        for m in matches:
            m_res = m.resolve()
            if m.name == "results_final.json" or m_res == out_resolved:
                continue
            if not m.is_file():
                raise FileNotFoundError(f"Benchmark input JSON not found: {m}")
            if m_res not in seen:
                seen.add(m_res)
                resolved.append(m)

    return resolved


def merge_benchmark_results(input_paths: list[Path]) -> dict[str, Any]:
    """Merge partial benchmark result JSON files while preserving completed runs."""
    if not input_paths:
        raise ValueError("No input benchmark JSON files found to merge")

    base_meta: dict[str, Any] = {}
    merged_by_key: dict[str, dict[str, Any]] = {}
    seen_order: list[str] = []
    best_num_cases = 0

    for path in input_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not base_meta:
            base_meta = {
                "holdout_jsonl": payload.get("holdout_jsonl", "schemas/holdout_eval.jsonl"),
                "test_db_dir": payload.get("test_db_dir", "schemas/test_dbs"),
                "models_dir": payload.get("models_dir", "models"),
                "num_cases": payload.get("num_cases", 0),
            }

        file_cases = int(payload.get("num_cases") or 0)
        for var in payload.get("variants", []):
            key = str(var["key"])
            if key not in merged_by_key:
                seen_order.append(key)
                merged_by_key[key] = copy.deepcopy(var)
                if var.get("status") == "completed":
                    best_num_cases = max(best_num_cases, file_cases)
                continue

            existing = merged_by_key[key]
            if var.get("status") == "completed":
                merged_by_key[key] = copy.deepcopy(var)
                best_num_cases = max(best_num_cases, file_cases)
            elif existing.get("status") != "completed":
                # Keep earlier non-completed metadata, updating any missing cost fields.
                if "est_cost_per_1k_req" not in existing and "est_cost_per_1k_req" in var:
                    existing["est_cost_per_1k_req"] = var["est_cost_per_1k_req"]

    ordered_keys = [k for k in CANONICAL_VARIANT_ORDER if k in merged_by_key]
    for k in seen_order:
        if k not in ordered_keys:
            ordered_keys.append(k)

    return {
        "holdout_jsonl": base_meta["holdout_jsonl"],
        "test_db_dir": base_meta["test_db_dir"],
        "models_dir": base_meta["models_dir"],
        "num_cases": best_num_cases if best_num_cases > 0 else base_meta["num_cases"],
        "merged_from": [str(p) for p in input_paths],
        "variants": [merged_by_key[k] for k in ordered_keys],
    }


def render_table_markdown(variants: list[dict[str, Any]]) -> str:
    """Render the 6-row Markdown ablation table without top heading."""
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
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in variants:
        if row.get("status") != "completed" or not isinstance(row.get("metrics"), dict):
            cells = [
                str(row.get("display_name", row.get("key", ""))),
                str(row.get("status", "skipped")),
                "-",
                "-",
                "-",
                "-",
                str(row.get("est_cost_per_1k_req", "-")),
            ]
        else:
            m = row["metrics"]
            cells = [
                str(row.get("display_name", row.get("key", ""))),
                "completed",
                f"{float(m['valid_json_sql_syntax_pct']):.2f}%",
                f"{float(m['execution_accuracy_pct']):.2f}%",
                f"{float(m['refusal_f1']):.4f}",
                f"{float(m['p50_latency_ms']):.1f}",
                str(m.get("est_cost_per_1k_req", row.get("est_cost_per_1k_req", "$0.00"))),
            ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_ablation_document(variants: list[dict[str, Any]]) -> str:
    """Render full eval/ablation_table.md document."""
    return "# sql-distill-3b Holdout Evaluation & Ablation Table\n\n" + render_table_markdown(variants) + "\n"


def update_readme_benchmark_table(readme_path: Path, table_md: str) -> bool:
    """Replace content between BENCHMARK_TABLE_START/END markers in README.md if present."""
    if not readme_path.is_file():
        return False
    content = readme_path.read_text(encoding="utf-8")
    pattern = re.compile(
        rf"({re.escape(BENCHMARK_START_MARKER)})(.*?)({re.escape(BENCHMARK_END_MARKER)})",
        re.DOTALL,
    )
    if not pattern.search(content):
        return False

    updated = pattern.sub(rf"\1\n{table_md}\n\3", content, count=1)
    readme_path.write_text(updated, encoding="utf-8")
    return True


def _split_variant_label(var: dict[str, Any]) -> tuple[str, str]:
    key = str(var.get("key", ""))
    if key in SHORT_CHART_LABELS:
        return SHORT_CHART_LABELS[key]
    name = str(var.get("display_name", key))
    if len(name) <= 18:
        return name, ""
    mid = len(name) // 2
    split_idx = name.rfind(" ", 0, mid + 4)
    if split_idx == -1:
        split_idx = mid
    return name[:split_idx].strip(), name[split_idx:].strip()


def render_ablation_svg(variants: list[dict[str, Any]]) -> str:
    """Generate a dependency-free SVG grouped bar chart for completed variants."""
    completed = [
        v for v in variants if v.get("status") == "completed" and isinstance(v.get("metrics"), dict)
    ]

    if not completed:
        return (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 220" width="760" height="220" role="img" aria-label="sql-distill-3b benchmark chart">\n'
            '  <rect x="0" y="0" width="760" height="220" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>\n'
            '  <text x="380" y="96" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="18" font-weight="600" fill="#0f172a">sql-distill-3b Holdout Benchmark Comparison</text>\n'
            '  <text x="380" y="128" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="14" fill="#64748b">No completed variants available yet. Run eval/benchmark.py to populate results.</text>\n'
            "</svg>\n"
        )

    n_groups = len(completed)
    margin_left = 72
    margin_right = 32
    margin_top = 88
    margin_bottom = 82
    plot_height = 250
    group_width = 165
    plot_width = max(560, n_groups * group_width)
    total_width = margin_left + plot_width + margin_right
    total_height = margin_top + plot_height + margin_bottom
    baseline_y = margin_top + plot_height

    series = (
        ("Valid JSON + SQL Syntax %", "#2563eb"),
        ("Execution Accuracy (EX) %", "#10b981"),
        ("Unanswerable Refusal F1 (x100)", "#f59e0b"),
    )

    parts: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total_width} {total_height}" '
            f'width="{total_width}" height="{total_height}" role="img" '
            'aria-label="sql-distill-3b Holdout Benchmark Comparison">'
        ),
        f'  <rect x="0" y="0" width="{total_width}" height="{total_height}" rx="12" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>',
        '  <text x="32" y="34" font-family="Segoe UI, Arial, sans-serif" font-size="18" font-weight="700" fill="#0f172a">sql-distill-3b Holdout Benchmark Comparison</text>',
        '  <text x="32" y="54" font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="#64748b">Completed Variants — Higher is Better (0–100 Scale)</text>',
    ]

    # Legend row
    legend_x = 32
    legend_y = 70
    for idx, (label, color) in enumerate(series):
        lx = legend_x + idx * 215
        parts.append(f'  <rect x="{lx}" y="{legend_y - 10}" width="12" height="12" rx="2" fill="{color}"/>')
        parts.append(
            f'  <text x="{lx + 18}" y="{legend_y}" font-family="Segoe UI, Arial, sans-serif" font-size="11" fill="#334155">{html.escape(label)}</text>'
        )

    # Horizontal gridlines & Y-axis labels (0, 25, 50, 75, 100)
    for tick in (0, 25, 50, 75, 100):
        gy = baseline_y - (tick / 100.0) * plot_height
        stroke_col = "#94a3b8" if tick == 0 else "#e2e8f0"
        parts.append(
            f'  <line x1="{margin_left}" y1="{gy:.1f}" x2="{margin_left + plot_width}" y2="{gy:.1f}" stroke="{stroke_col}" stroke-width="1"/>'
        )
        parts.append(
            f'  <text x="{margin_left - 10}" y="{gy + 4:.1f}" text-anchor="end" font-family="Segoe UI, Arial, sans-serif" font-size="11" fill="#64748b">{tick}%</text>'
        )

    bar_width = 28
    bar_gap = 8
    cluster_width = 3 * bar_width + 2 * bar_gap
    slot_width = plot_width / n_groups

    for g_idx, var in enumerate(completed):
        m = var["metrics"]
        vals = (
            max(0.0, min(100.0, float(m.get("valid_json_sql_syntax_pct", 0.0)))),
            max(0.0, min(100.0, float(m.get("execution_accuracy_pct", 0.0)))),
            max(0.0, min(100.0, float(m.get("refusal_f1", 0.0)) * 100.0)),
        )
        center_x = margin_left + slot_width * (g_idx + 0.5)
        cluster_x = center_x - cluster_width / 2.0

        for s_idx, (val, (_, color)) in enumerate(zip(vals, series)):
            bx = cluster_x + s_idx * (bar_width + bar_gap)
            bh = (val / 100.0) * plot_height
            draw_h = max(2.0, bh) if val > 0.0 else 2.0
            by = baseline_y - draw_h
            opacity = "1.0" if val > 0.0 else "0.35"
            parts.append(
                f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_width}" height="{draw_h:.1f}" rx="3" fill="{color}" fill-opacity="{opacity}"/>'
            )
            label_y = by - 6.0
            parts.append(
                f'  <text x="{bx + bar_width / 2.0:.1f}" y="{label_y:.1f}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="10" font-weight="600" fill="#1e293b">{val:.1f}</text>'
            )

        line1, line2 = _split_variant_label(var)
        parts.append(
            f'  <text x="{center_x:.1f}" y="{baseline_y + 20}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="11" font-weight="600" fill="#0f172a">{html.escape(line1)}</text>'
        )
        if line2:
            parts.append(
                f'  <text x="{center_x:.1f}" y="{baseline_y + 35}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="10" fill="#475569">{html.escape(line2)}</text>'
            )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def run_merge(
    inputs: list[str] | None,
    output_json: Path,
    output_md: Path,
    output_svg: Path,
    readme_path: Path,
) -> dict[str, Any]:
    """Execute end-to-end merge, table sync, and SVG chart export."""
    input_paths = resolve_input_paths(inputs, output_json=output_json)
    merged = merge_benchmark_results(input_paths)

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")

    table_md = render_table_markdown(merged["variants"])
    doc_md = render_ablation_document(merged["variants"])
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(doc_md, encoding="utf-8")

    readme_updated = update_readme_benchmark_table(readme_path, table_md)

    svg_text = render_ablation_svg(merged["variants"])
    output_svg.parent.mkdir(parents=True, exist_ok=True)
    output_svg.write_text(svg_text, encoding="utf-8")

    return {
        "inputs": [str(p) for p in input_paths],
        "output_json": str(output_json),
        "output_md": str(output_md),
        "output_svg": str(output_svg),
        "readme_updated": readme_updated,
        "merged": merged,
    }


def _resolve_cli_path(p: Path) -> Path:
    if p.is_absolute() or p.exists():
        return p
    return PROJECT_ROOT / p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge partial eval/results_*.json files into final ablation artifacts."
    )
    parser.add_argument(
        "--inputs",
        nargs="*",
        default=None,
        help="Input JSON files or globs (default: eval/results_*.json excluding results_final.json).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("eval/results_final.json"),
        help="Output merged JSON path (default: eval/results_final.json).",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=Path("eval/ablation_table.md"),
        help="Output Markdown ablation table path (default: eval/ablation_table.md).",
    )
    parser.add_argument(
        "--output-svg",
        type=Path,
        default=Path("eval/ablation_chart.svg"),
        help="Output SVG chart path (default: eval/ablation_chart.svg).",
    )
    parser.add_argument(
        "--readme",
        type=Path,
        default=Path("README.md"),
        help="README.md path to update between BENCHMARK_TABLE markers (default: README.md).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    result = run_merge(
        inputs=args.inputs,
        output_json=_resolve_cli_path(args.output_json),
        output_md=_resolve_cli_path(args.output_md),
        output_svg=_resolve_cli_path(args.output_svg),
        readme_path=_resolve_cli_path(args.readme),
    )
    print(f"Merged {len(result['inputs'])} result file(s) -> {result['output_json']}")
    print(f"Updated Markdown table -> {result['output_md']}")
    print(f"Generated SVG chart -> {result['output_svg']}")
    print(f"README.md updated: {result['readme_updated']}")


if __name__ == "__main__":
    main()

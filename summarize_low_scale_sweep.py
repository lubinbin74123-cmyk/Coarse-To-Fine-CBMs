#!/usr/bin/env python
"""Summarize low_scale sweep around rb_a70_s10."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Any


OLD_BEST = 79.6686
RB_A70_S10 = 80.60062130607733
RUNS = [
    ("ls_a70_s06", 0.70, 0.60),
    ("ls_a70_s08", 0.70, 0.80),
    ("ls_a70_s09", 0.70, 0.90),
    ("ls_a70_s10", 0.70, 1.00),
    ("ls_a70_s11", 0.70, 1.10),
]
COLUMNS = [
    "run_tag",
    "alpha",
    "low_scale",
    "high_acc",
    "low_acc",
    "fusion_acc",
    "delta_vs_old_best",
    "delta_vs_rb_a70_s10",
    "corrected_case_count",
    "harmed_case_count",
    "high_low_disagree_total",
    "conflict_fusion_correct_count",
    "conflict_subset_acc",
    "source_file",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize low scale sweep.")
    parser.add_argument("--root", type=Path, default=Path("."))
    return parser.parse_args()


def parse_float(value: Any) -> float | None:
    if value is None:
        return None
    match = re.search(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", str(value))
    return float(match.group(0)) if match else None


def read_kv(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        values[key.strip()] = value.strip()
    return values


def fmt(value: Any, digits: int = 4) -> str:
    number = parse_float(value)
    return "missing" if number is None else f"{number:.{digits}f}"


def collect(root: Path) -> list[dict[str, Any]]:
    output_root = root / "analysis_outputs" / "low_scale_sweep"
    rows: list[dict[str, Any]] = []
    for run_tag, alpha, scale in RUNS:
        source = output_root / run_tag / "fusion_results.txt"
        values = read_kv(source)
        fusion = parse_float(values.get("fusion_acc"))
        rows.append({
            "run_tag": run_tag,
            "alpha": alpha,
            "low_scale": scale,
            "high_acc": values.get("high_acc", "missing"),
            "low_acc": values.get("low_acc", "missing"),
            "fusion_acc": values.get("fusion_acc", "missing"),
            "delta_vs_old_best": fusion - OLD_BEST if fusion is not None else "missing",
            "delta_vs_rb_a70_s10": fusion - RB_A70_S10 if fusion is not None else "missing",
            "corrected_case_count": values.get("corrected_case_count", "missing"),
            "harmed_case_count": values.get("harmed_case_count", "missing"),
            "high_low_disagree_total": values.get("high_low_disagree_total", "missing"),
            "conflict_fusion_correct_count": values.get("conflict_fusion_correct_count", "missing"),
            "conflict_subset_acc": values.get("conflict_subset_acc", "missing"),
            "source_file": str(source) if source.exists() else "missing",
        })
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "missing") for key in COLUMNS})


def write_report(root: Path, rows: list[dict[str, Any]]) -> None:
    valid = [row for row in rows if parse_float(row.get("fusion_acc")) is not None]
    sorted_rows = sorted(valid, key=lambda row: float(row["fusion_acc"]), reverse=True)
    best = sorted_rows[0] if sorted_rows else {}
    base = next((row for row in valid if row.get("run_tag") == "ls_a70_s10"), {})
    lower_than_one = [row for row in valid if float(row["low_scale"]) < 1.0]
    best_lower = max(lower_than_one, key=lambda row: float(row["fusion_acc"])) if lower_than_one else {}
    harm_base = parse_float(base.get("harmed_case_count"))
    corr_base = parse_float(base.get("corrected_case_count"))
    lines = [
        "Low-scale sweep report",
        "",
        f"reference_rb_a70_s10: {RB_A70_S10:.4f}",
        f"old_best: {OLD_BEST:.4f}",
        f"best_run: {best.get('run_tag', 'missing')} low_scale={best.get('low_scale', 'missing')} fusion={fmt(best.get('fusion_acc'))}",
        f"best_lower_than_1: {best_lower.get('run_tag', 'missing')} low_scale={best_lower.get('low_scale', 'missing')} fusion={fmt(best_lower.get('fusion_acc'))}",
        "",
        "all_runs:",
    ]
    for row in sorted_rows:
        harm = parse_float(row.get("harmed_case_count"))
        corr = parse_float(row.get("corrected_case_count"))
        lines.append(
            "  {} scale={} fusion={} corrected={} harmed={} delta_harm_vs_s10={} delta_corrected_vs_s10={} conflict_correct={}".format(
                row["run_tag"],
                row["low_scale"],
                fmt(row["fusion_acc"]),
                row.get("corrected_case_count", "missing"),
                row.get("harmed_case_count", "missing"),
                fmt(harm - harm_base if harm is not None and harm_base is not None else None, 0),
                fmt(corr - corr_base if corr is not None and corr_base is not None else None, 0),
                row.get("conflict_fusion_correct_count", "missing"),
            )
        )
    lines.extend([
        "",
        "interpretation:",
        "该 sweep 固定 stronger high anchor、low-preserving branch 与 alpha=0.70，仅改变 low_scale。",
        "若 best_run 的 low_scale 低于 1.0，可解释为降低低层证据全局注入强度有助于减少 harm；若 best_run 仍为 1.0，则说明 rb_a70_s10 已处于当前下探网格的最佳平衡点。",
        "论文中应将该结果写成局部网格证据，不应推广为所有 low_scale 或所有数据集上的普遍规律。",
    ])
    report_path = root / "analysis_outputs" / "low_scale_sweep" / "low_scale_sweep_report.txt"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    best_value = str(best.get("low_scale", "1.0"))
    (root / "analysis_outputs" / "low_scale_sweep" / "best_low_scale_value.txt").write_text(
        best_value + "\n", encoding="utf-8-sig"
    )


def main() -> None:
    root = parse_args().root.resolve()
    rows = collect(root)
    summary_path = root / "analysis_outputs" / "low_scale_sweep" / "low_scale_sweep_summary.csv"
    write_csv(summary_path, rows)
    write_report(root, rows)
    print(f"summary: {summary_path}")


if __name__ == "__main__":
    main()

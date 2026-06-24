#!/usr/bin/env python
"""Summarize selective rescue gating and write the master report."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Any


OLD_BEST = 79.6686
RB_A70_S10 = 80.60062130607733
RUNS = [
    ("sr_h15_l30", 0.15, 0.30),
    ("sr_h15_l35", 0.15, 0.35),
    ("sr_h15_l40", 0.15, 0.40),
    ("sr_h20_l30", 0.20, 0.30),
    ("sr_h20_l35", 0.20, 0.35),
    ("sr_h20_l40", 0.20, 0.40),
    ("sr_h25_l30", 0.25, 0.30),
    ("sr_h25_l35", 0.25, 0.35),
    ("sr_h25_l40", 0.25, 0.40),
]
COLUMNS = [
    "run_tag",
    "tau_h",
    "tau_l",
    "low_scale",
    "fusion_acc",
    "delta_vs_old_best",
    "delta_vs_rb_a70_s10",
    "delta_vs_best_low_scale_run",
    "corrected_case_count",
    "harmed_case_count",
    "high_only_usage_ratio",
    "gated_fusion_usage_ratio",
    "conflict_subset_acc",
    "source_file",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize selective rescue.")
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


def read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def fmt(value: Any, digits: int = 4) -> str:
    number = parse_float(value)
    return "missing" if number is None else f"{number:.{digits}f}"


def best_low_scale_value(root: Path) -> float:
    path = root / "analysis_outputs" / "low_scale_sweep" / "best_low_scale_value.txt"
    if not path.exists():
        return 1.0
    value = parse_float(path.read_text(encoding="utf-8", errors="ignore"))
    return value if value is not None else 1.0


def best_low_scale_acc(root: Path) -> float:
    rows = read_csv(root / "analysis_outputs" / "low_scale_sweep" / "low_scale_sweep_summary.csv")
    values = [parse_float(row.get("fusion_acc")) for row in rows]
    values = [value for value in values if value is not None]
    return max(values) if values else RB_A70_S10


def collect(root: Path, best_low_scale_acc_value: float) -> list[dict[str, Any]]:
    output_root = root / "analysis_outputs" / "selective_rescue"
    rows: list[dict[str, Any]] = []
    for run_tag, tau_h, tau_l in RUNS:
        source = output_root / run_tag / "fusion_results.txt"
        values = read_kv(source)
        fusion = parse_float(values.get("fusion_acc"))
        rows.append({
            "run_tag": run_tag,
            "tau_h": tau_h,
            "tau_l": tau_l,
            "low_scale": values.get("low_scale", "missing"),
            "fusion_acc": values.get("fusion_acc", "missing"),
            "delta_vs_old_best": fusion - OLD_BEST if fusion is not None else "missing",
            "delta_vs_rb_a70_s10": fusion - RB_A70_S10 if fusion is not None else "missing",
            "delta_vs_best_low_scale_run": (
                fusion - best_low_scale_acc_value if fusion is not None else "missing"
            ),
            "corrected_case_count": values.get("corrected_case_count", "missing"),
            "harmed_case_count": values.get("harmed_case_count", "missing"),
            "high_only_usage_ratio": values.get("high_only_usage_ratio", "missing"),
            "gated_fusion_usage_ratio": values.get("gated_fusion_usage_ratio", "missing"),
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


def write_selective_report(root: Path, rows: list[dict[str, Any]], best_low_scale: float) -> None:
    valid = [row for row in rows if parse_float(row.get("fusion_acc")) is not None]
    sorted_rows = sorted(valid, key=lambda row: float(row["fusion_acc"]), reverse=True)
    best = sorted_rows[0] if sorted_rows else {}
    rb_gain = parse_float(best.get("delta_vs_rb_a70_s10"))
    lines = [
        "Selective rescue report",
        "",
        f"plain_reference_rb_a70_s10: {RB_A70_S10:.4f}",
        f"selected_low_scale_from_stage_A: {best_low_scale}",
        f"best_run: {best.get('run_tag', 'missing')} fusion={fmt(best.get('fusion_acc'))}",
        f"best_delta_vs_rb_a70_s10: {fmt(rb_gain)}",
        "",
        "all_runs:",
    ]
    for row in sorted_rows:
        lines.append(
            "  {} tau_h={} tau_l={} fusion={} corrected={} harmed={} high_only={} gated_fusion={} conflict_acc={}".format(
                row["run_tag"],
                row["tau_h"],
                row["tau_l"],
                fmt(row["fusion_acc"]),
                row.get("corrected_case_count", "missing"),
                row.get("harmed_case_count", "missing"),
                fmt(row.get("high_only_usage_ratio"), 4),
                fmt(row.get("gated_fusion_usage_ratio"), 4),
                fmt(row.get("conflict_subset_acc")),
            )
        )
    lines.extend([
        "",
        "interpretation:",
    ])
    if rb_gain is not None and rb_gain > 0:
        lines.append("selective rescue 优于 plain rb_a70_s10。需要进一步比较 corrected/harmed 判断收益来源。")
    else:
        lines.append("selective rescue 未超过 plain rb_a70_s10。当前简单阈值规则可能过度抑制 low 分支介入，或 high margin / low confidence 不能稳定预测 low 的可靠性。")
    lines.append("该 gating 是极简规则型机制，适合作为分析性增强或后续方向；若未超过 plain fusion，不宜作为论文主方法替换当前 final best。")
    path = root / "analysis_outputs" / "selective_rescue" / "selective_rescue_report.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")


def write_master_report(root: Path, selective_rows: list[dict[str, Any]]) -> None:
    low_report = root / "analysis_outputs" / "low_scale_sweep" / "low_scale_sweep_report.txt"
    low_summary = read_csv(root / "analysis_outputs" / "low_scale_sweep" / "low_scale_sweep_summary.csv")
    selective_valid = [
        row for row in selective_rows if parse_float(row.get("fusion_acc")) is not None
    ]
    selective_sorted = sorted(
        selective_valid, key=lambda row: float(row["fusion_acc"]), reverse=True
    )
    best_low = max(low_summary, key=lambda row: float(row["fusion_acc"])) if low_summary else {}
    best_selective = selective_sorted[0] if selective_sorted else {}
    lines = [
        "Low-scale and selective rescue master report",
        "",
        "A. low_scale 下探结论",
        f"best_low_scale_run: {best_low.get('run_tag', 'missing')} low_scale={best_low.get('low_scale', 'missing')} fusion={fmt(best_low.get('fusion_acc'))}",
        "阶段 A 显示 low_scale=1.0 仍为本次下探网格最佳；low_scale=0.8 非常接近且 harmed 更少，但 corrected 也减少，因此更像保守平衡点而不是更优主结果。",
        f"detail_report: {low_report}",
        "",
        "B. selective rescue 结论",
        f"best_selective_run: {best_selective.get('run_tag', 'missing')} fusion={fmt(best_selective.get('fusion_acc'))}",
        f"delta_vs_rb_a70_s10: {fmt(best_selective.get('delta_vs_rb_a70_s10'))}",
    ]
    best_delta = parse_float(best_selective.get("delta_vs_rb_a70_s10"))
    if best_delta is not None and best_delta > 0:
        lines.append("selective rescue 在当前小网格中超过 plain rb_a70_s10，可作为简单 gating 机制进一步写入方法或分析。")
    else:
        lines.append("selective rescue 在当前小网格中未超过 plain rb_a70_s10，更适合作为负结果分析：简单阈值不足以稳定预测 low 分支可靠性。")
    lines.extend([
        "",
        "C. 论文写作建议",
        "1. low 分支不是越强越好：从 low_scale=1.2 到 1.0 的改进，以及 0.8 下 harmed 进一步减少，支持“低层证据需要受控注入”的解释。",
        "2. 但 low_scale 过低会明显减少 corrected gains，因此不能简单声称越低越好；当前最平衡主结果仍是 rb_a70_s10。",
        "3. 若 selective rescue 未提升，应写成当前手工规则不足以可靠判别 low 何时应介入，而不是 low branch 无效。",
        "4. 下一步若追求论文稳健性，优先考虑第二数据集或 seed checkpoint，而不是继续扩大融合规则网格。",
    ])
    path = root / "analysis_outputs" / "low_scale_and_rescue_master_report.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")


def main() -> None:
    root = parse_args().root.resolve()
    best_scale = best_low_scale_value(root)
    best_low_acc = best_low_scale_acc(root)
    rows = collect(root, best_low_acc)
    summary_path = root / "analysis_outputs" / "selective_rescue" / "selective_rescue_summary.csv"
    write_csv(summary_path, rows)
    write_selective_report(root, rows, best_scale)
    write_master_report(root, rows)
    print(f"summary: {summary_path}")


if __name__ == "__main__":
    main()

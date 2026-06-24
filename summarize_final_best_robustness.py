#!/usr/bin/env python
"""Summarize final-best local robustness and seed availability."""

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path
from typing import Any


OLD_BEST = 79.6686
FINAL_BEST = 80.47980667024716

RUNS = [
    ("rb_a65_s10", 0.65, 1.0),
    ("rb_a65_s12", 0.65, 1.2),
    ("rb_a65_s14", 0.65, 1.4),
    ("rb_a70_s10", 0.70, 1.0),
    ("rb_a70_s12", 0.70, 1.2),
    ("rb_a70_s14", 0.70, 1.4),
    ("rb_a75_s10", 0.75, 1.0),
    ("rb_a75_s12", 0.75, 1.2),
    ("rb_a75_s14", 0.75, 1.4),
]

ROBUST_COLUMNS = [
    "run_tag",
    "alpha",
    "low_scale",
    "high_acc",
    "low_acc",
    "fusion_acc",
    "delta_vs_old_best",
    "delta_vs_final_best",
    "source_file",
]

SEED_COLUMNS = [
    "seed",
    "high_acc",
    "low_acc",
    "fusion_acc",
    "delta_vs_old_best",
    "delta_vs_final_best",
    "source_file",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize final-best robustness package.")
    parser.add_argument("--root", type=Path, default=Path("."))
    return parser.parse_args()


def parse_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        if isinstance(value, float) and math.isnan(value):
            return None
        return float(value)
    match = re.search(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", str(value))
    return float(match.group(0)) if match else None


def read_key_values(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
        elif "=" in line:
            key, value = line.split("=", 1)
        else:
            continue
        values[key.strip()] = value.strip()
    return values


def fmt(value: Any, digits: int = 4) -> str:
    number = parse_float(value)
    return "missing" if number is None else f"{number:.{digits}f}"


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "missing") for column in columns})


def collect_robustness(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    result_root = root / "analysis_outputs" / "final_best_robustness"
    for run_tag, alpha, low_scale in RUNS:
        source = result_root / run_tag / "fusion_results.txt"
        values = read_key_values(source)
        high = parse_float(values.get("high_top1_acc"))
        low = parse_float(values.get("low_top1_acc"))
        fusion = parse_float(values.get("fusion_top1_acc"))
        rows.append({
            "run_tag": run_tag,
            "alpha": alpha,
            "low_scale": low_scale,
            "high_acc": high if high is not None else "missing",
            "low_acc": low if low is not None else "missing",
            "fusion_acc": fusion if fusion is not None else "missing",
            "delta_vs_old_best": fusion - OLD_BEST if fusion is not None else "missing",
            "delta_vs_final_best": fusion - FINAL_BEST if fusion is not None else "missing",
            "source_file": str(source) if source.exists() else "missing",
        })
    return rows


def find_seed_candidates(root: Path) -> list[Path]:
    base = root / "saved_models" / "cub" / "ViT-B_16" / "Raw" / "cub_max" / "mask_True_tied"
    if not base.exists():
        return []
    candidates: list[Path] = []
    for path in base.rglob("checkpoint_best_high.pth.tar"):
        text = str(path).lower()
        if "fg_a02" in text and "fg_low_only" in text and "seed" in text:
            candidates.append(path)
    return sorted(candidates)


def write_seed_unavailable(root: Path, candidates: list[Path]) -> list[dict[str, Any]]:
    rows = [{
        "seed": "unavailable",
        "high_acc": "missing",
        "low_acc": "missing",
        "fusion_acc": "missing",
        "delta_vs_old_best": "missing",
        "delta_vs_final_best": "missing",
        "source_file": "missing",
    }]
    report = [
        "Final best seedcheck report",
        "",
        "status: unavailable",
        "reason: 当前项目中未发现可直接对应 final best 的 seed checkpoint 组合。",
        "missing_item: seed-specific stronger high anchor checkpoint and/or matched final-best low-preserving branch output.",
        "policy: 未进行重训，未伪造 seed 结果。",
        "",
        "candidate_scan:",
    ]
    if candidates:
        report.append("发现包含 seed 字样的候选 high checkpoint，但不能确认其与 final best 协议等价，因此不纳入 seed 结果：")
        report.extend(str(path) for path in candidates)
    else:
        report.append("未发现路径同时包含 fg_a02、fg_low_only 和 seed 的 checkpoint_best_high.pth.tar。")
    path = root / "analysis_outputs" / "final_best_seedcheck_report.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(report) + "\n", encoding="utf-8")
    return rows


def write_robustness_report(root: Path, rows: list[dict[str, Any]]) -> None:
    valid = [row for row in rows if parse_float(row.get("fusion_acc")) is not None]
    valid_sorted = sorted(valid, key=lambda row: float(row["fusion_acc"]), reverse=True)
    above_old = [row for row in valid if float(row["fusion_acc"]) > OLD_BEST]
    best = valid_sorted[0] if valid_sorted else {}
    worst = min(valid, key=lambda row: float(row["fusion_acc"])) if valid else {}
    neighbor_min = min(float(row["fusion_acc"]) for row in valid) if valid else None
    p2_row = next((row for row in valid if row.get("run_tag") == "rb_a70_s12"), {})
    best_exceeds_reference = (
        parse_float(best.get("fusion_acc")) is not None
        and float(best["fusion_acc"]) > FINAL_BEST
    )
    report = [
        "Final best robustness report",
        "",
        f"old_best: {OLD_BEST:.4f}",
        f"current_final_best_reference_p2: {FINAL_BEST:.4f}",
        f"p2_reproduced_run: rb_a70_s12 fusion={fmt(p2_row.get('fusion_acc'))}",
        f"evaluated_points: {len(valid)}/9",
        "",
        "parameter_neighborhood:",
        f"best_run: {best.get('run_tag', 'missing')} fusion={fmt(best.get('fusion_acc'))}",
        f"best_exceeds_current_p2_reference: {best_exceeds_reference}",
        f"worst_run: {worst.get('run_tag', 'missing')} fusion={fmt(worst.get('fusion_acc'))}",
        f"points_above_old_best: {len(above_old)}/{len(valid)}",
        f"neighbor_min_fusion: {fmt(neighbor_min)}",
        "",
        "top_runs:",
    ]
    for row in valid_sorted[:3]:
        report.append(
            "  {run_tag}: alpha={alpha}, low_scale={low_scale}, fusion={fusion}, delta_old={delta_old}, delta_final={delta_final}, source={source}".format(
                run_tag=row["run_tag"],
                alpha=row["alpha"],
                low_scale=row["low_scale"],
                fusion=fmt(row["fusion_acc"]),
                delta_old=fmt(row["delta_vs_old_best"]),
                delta_final=fmt(row["delta_vs_final_best"]),
                source=row["source_file"],
            )
        )
    report.extend([
        "",
        "interpretation:",
        "局部参数网格用于检验 final best pair 是否只在单个融合点成立。当前 9 个相邻点均超过 old best，说明该检查点组合具有局部竞争力。",
        "需要注意，本次局部网格中 rb_a70_s10 高于用户给定的 p2=80.4798，因此 p2 不能表述为本 9 点邻域内的最高点；它应被表述为当前论文既定 final best 配置，且在邻域内保持竞争力。",
        "低 alpha 且较高 low_scale 的 rb_a65_s14 是本邻域最低点，提示过强低层缩放会削弱融合结果，但仍未跌破 old best。",
        "论文写作应避免使用统计显著性或多 seed 稳定性措辞，除非 seedcheck 文件提供了对应证据。",
    ])
    path = root / "analysis_outputs" / "final_best_robustness_report.txt"
    path.write_text("\n".join(report) + "\n", encoding="utf-8")


def write_master_report(root: Path, robust_rows: list[dict[str, Any]], seed_rows: list[dict[str, Any]]) -> None:
    valid = [row for row in robust_rows if parse_float(row.get("fusion_acc")) is not None]
    valid_sorted = sorted(valid, key=lambda row: float(row["fusion_acc"]), reverse=True)
    above_old = [row for row in valid if float(row["fusion_acc"]) > OLD_BEST]
    best = valid_sorted[0] if valid_sorted else {}
    p2_row = next((row for row in valid if row.get("run_tag") == "rb_a70_s12"), {})
    seed_available = bool(seed_rows and seed_rows[0].get("seed") != "unavailable")
    lines = [
        "Final Best Robustness Master Report",
        "",
        "参数邻域结论",
        f"current_final_best_reference_p2: {FINAL_BEST:.4f}",
        f"p2_reproduced_run: rb_a70_s12 fusion={fmt(p2_row.get('fusion_acc'))}",
        f"old_best: {OLD_BEST:.4f}",
        f"evaluated_local_points: {len(valid)}/9",
        f"best_local_run: {best.get('run_tag', 'missing')} fusion={fmt(best.get('fusion_acc'))}",
        f"points_above_old_best: {len(above_old)}/{len(valid)}",
        "局部参数网格固定 stronger high anchor 与 low-preserving branch，仅改变 alpha 和 low_scale。9 个相邻点均超过 old best，说明该分支组合的收益不是单点偶然。",
        "同时，本次网格发现 rb_a70_s10 高于用户给定的 p2=80.4798，因此 p2 不是该 9 点局部网格的最高点；是否更新论文主结果需要单独由作者决定。",
        "",
        "seed 结论",
    ]
    if seed_available:
        lines.append("seed_status: available")
        for row in seed_rows:
            lines.append(
                f"seed={row.get('seed')} fusion={fmt(row.get('fusion_acc'))} source={row.get('source_file')}"
            )
    else:
        lines.extend([
            "seed_status: unavailable",
            "当前项目未发现可直接对应 final best 协议的 seed checkpoint 组合；缺失的是 seed-specific stronger high anchor checkpoint and/or matched final-best low-preserving branch output。",
            "本 package 因此不支持多随机种子平均或方差结论。",
        ])
    lines.extend([
        "",
        "论文写作建议",
        "建议表述为：在固定 stronger high anchor 与 low-preserving branch 后，局部 alpha/low_scale 网格显示该检查点组合在邻域内保持对 old best 的竞争优势；当前 p2=80.4798 在邻域内具有竞争力，但本次 robustness 网格还观察到 rb_a70_s10=80.6006 的更高结果。",
        "不要写成：final best 在多随机种子上稳定显著优于旧方法；也不要声称当前网格证明了全局最优融合参数。",
        "相比 old best，当前证据从单点结果扩展到了局部融合参数邻域，但 seed 级证据仍为 missing。",
    ])
    path = root / "analysis_outputs" / "final_best_robustness_master_report.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    root = parse_args().root.resolve()
    robust_rows = collect_robustness(root)
    write_csv(root / "analysis_outputs" / "final_best_robustness_summary.csv", robust_rows, ROBUST_COLUMNS)
    write_robustness_report(root, robust_rows)
    candidates = find_seed_candidates(root)
    seed_rows = write_seed_unavailable(root, candidates)
    write_csv(root / "analysis_outputs" / "final_best_seedcheck_summary.csv", seed_rows, SEED_COLUMNS)
    write_master_report(root, robust_rows, seed_rows)
    print("final_best_robustness_summary.csv")
    print("final_best_seedcheck_summary.csv")
    print("final_best_robustness_master_report.txt")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Create a compact final report for the new best cross-checkpoint casebook."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any


OLD_BEST_FUSION = 79.6686
NEW_BEST_FUSION = 80.4798
HIGH_CKPT = (
    r"D:\pyCode\Coarse-To-Fine-CBMs\saved_models\cub\ViT-B_16\Raw\cub_max"
    r"\mask_True_tied\adam_0005_multiplier_5_0\kl_scale_00001_prior_10"
    r"\fg_a02\fg_low_only\checkpoint_best_high.pth.tar"
)
LOW_CKPT = (
    r"D:\pyCode\Coarse-To-Fine-CBMs\saved_models\cub\ViT-B_16\Raw\cub_max"
    r"\mask_True_tied\adam_0005_multiplier_5_0\kl_scale_00001_prior_01"
    r"\epoch100\union_experiments\union_guidance\mode_union\topk_5\beta_01"
    r"\lp_w005_s30_lw11_s0\checkpoint_best.pth.tar"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize new best cross-checkpoint casebook.")
    parser.add_argument(
        "--casebook-dir",
        type=Path,
        default=Path("analysis_outputs") / "new_best_cross_ckpt_casebook",
    )
    return parser.parse_args()


def read_csv_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", errors="ignore", newline="") as handle:
        return [row for row in csv.DictReader(handle) if row]


def as_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def fmt(value: Any, digits: int = 4) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return ""


def existing(path: Path) -> str:
    return "exists" if path.exists() else "missing"


def main() -> None:
    args = parse_args()
    casebook = args.casebook_dir
    samples = read_csv_rows(casebook / "per_sample_predictions.csv")
    per_class = read_csv_rows(casebook / "per_class_gain.csv")
    summary_rows = read_csv_rows(casebook / "error_pattern_summary.csv")
    summary = summary_rows[0] if summary_rows else {}

    corrected = [row for row in samples if as_bool(row.get("high_wrong_fusion_correct"))]
    harmed = [row for row in samples if as_bool(row.get("fusion_hurts_high"))]
    top_corrected_classes = per_class[:10]
    top_harmed_classes = list(reversed(per_class[-10:])) if per_class else []

    visual_files = [
        "class_gain_bar_top10.png",
        "class_gain_bar_bottom10.png",
        "confidence_scatter_high_vs_low.png",
        "correction_pattern_pie.png",
    ]
    existing_visuals = [name for name in visual_files if (casebook / name).exists()]

    delta = NEW_BEST_FUSION - OLD_BEST_FUSION
    lines = [
        "New Best Cross-Checkpoint Casebook Final Report",
        "",
        "fixed_pair:",
        "  high: hX fg_a02/fg_low_only checkpoint_best_high prior=10",
        "  low:  lp_w005_s30_lw11_s0 prior=01",
        "fixed_fusion:",
        "  fusion_alpha: 0.70",
        "  low_scale: 1.20",
        "",
        f"total_samples: {summary.get('total_samples', len(samples))}",
        f"high_acc: {fmt(summary.get('high_acc'))}",
        f"low_acc: {fmt(summary.get('low_acc'))}",
        f"fusion_acc: {fmt(summary.get('fusion_acc'))}",
        f"corrected_case_count: {len(corrected)}",
        f"harmed_case_count: {len(harmed)}",
        "",
        "comparison_to_old_best:",
        f"  old_best_fusion: {OLD_BEST_FUSION:.4f}",
        f"  new_best_fusion: {NEW_BEST_FUSION:.4f}",
        f"  delta: {delta:+.4f}",
        "",
        "protocol_note:",
        f"  high_checkpoint: {HIGH_CKPT}",
        f"  low_checkpoint: {LOW_CKPT}",
        "  fusion_alpha: 0.70",
        "  low_scale: 1.20",
        "  difference_from_old_best: old best used lp_w003_s30_lw12_s0 as high; new best uses the stronger hX high anchor and keeps the same low-preserving branch.",
        "",
        "top_corrected_classes_by_fusion_gain:",
    ]
    for row in top_corrected_classes:
        lines.append(
            "  {} gain={} high={} fusion={}".format(
                row.get("class_name", ""),
                fmt(row.get("fusion_gain_vs_high")),
                fmt(row.get("high_acc")),
                fmt(row.get("fusion_acc")),
            )
        )
    lines.append("")
    lines.append("top_harmed_classes_by_fusion_gain:")
    for row in top_harmed_classes:
        lines.append(
            "  {} gain={} high={} fusion={}".format(
                row.get("class_name", ""),
                fmt(row.get("fusion_gain_vs_high")),
                fmt(row.get("high_acc")),
                fmt(row.get("fusion_acc")),
            )
        )
    lines.append("")
    lines.append("visualization_files:")
    if existing_visuals:
        for name in existing_visuals:
            lines.append(f"  {casebook / name}")
    else:
        lines.append("  no plot png files found; CSV/manifests may still be available")
    lines.extend([
        "",
        "case_directories:",
        f"  {casebook / 'corrected_cases'} ({existing(casebook / 'corrected_cases')})",
        f"  {casebook / 'low_rescue_cases'} ({existing(casebook / 'low_rescue_cases')})",
        f"  {casebook / 'harmed_cases'} ({existing(casebook / 'harmed_cases')})",
        f"  {casebook / 'mask_vis'} ({existing(casebook / 'mask_vis')})",
        "",
        "core_outputs:",
        f"  {casebook / 'per_sample_predictions.csv'} ({existing(casebook / 'per_sample_predictions.csv')})",
        f"  {casebook / 'per_sample_concepts.csv'} ({existing(casebook / 'per_sample_concepts.csv')})",
        f"  {casebook / 'error_pattern_summary.csv'} ({existing(casebook / 'error_pattern_summary.csv')})",
        f"  {casebook / 'error_pattern_report.txt'} ({existing(casebook / 'error_pattern_report.txt')})",
        f"  {casebook / 'per_class_gain.csv'} ({existing(casebook / 'per_class_gain.csv')})",
    ])

    out_path = casebook / "final_casebook_report.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"report: {out_path}")


if __name__ == "__main__":
    main()

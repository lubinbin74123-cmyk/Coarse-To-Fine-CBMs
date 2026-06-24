#!/usr/bin/env python
"""Summarize the high replacement control experiment."""

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path
from typing import Any


CURRENT_BEST_FUSION = 79.6686
CURRENT_H1_HIGH = 78.3914
HX_STANDALONE_HIGH = 79.77217864990234

HIGH_H1_TAG = "lp_w003_s30_lw12_s0"
HIGH_HX_TAG = "fg_a02_fg_low_only"
LOW_TAG = "lp_w005_s30_lw11_s0"

HIGH_H1_CKPT = (
    r"D:\pyCode\Coarse-To-Fine-CBMs\saved_models\cub\ViT-B_16\Raw\cub_max"
    r"\mask_True_tied\adam_0005_multiplier_5_0\kl_scale_00001_prior_10"
    r"\epoch100\union_experiments\union_guidance\mode_union\topk_5\beta_01"
    r"\lp_w003_s30_lw12_s0\checkpoint_best.pth.tar"
)
HIGH_HX_CKPT = (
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

RUNS = {
    "ctrl_h1_p1": {
        "high_run_tag": HIGH_H1_TAG,
        "high_checkpoint": HIGH_H1_CKPT,
        "high_acc_standalone": CURRENT_H1_HIGH,
        "fusion_profile": "p1",
        "fusion_alpha": 0.65,
        "low_scale": 1.0,
    },
    "ctrl_h1_p2": {
        "high_run_tag": HIGH_H1_TAG,
        "high_checkpoint": HIGH_H1_CKPT,
        "high_acc_standalone": CURRENT_H1_HIGH,
        "fusion_profile": "p2",
        "fusion_alpha": 0.70,
        "low_scale": 1.2,
    },
    "ctrl_hx_p1": {
        "high_run_tag": HIGH_HX_TAG,
        "high_checkpoint": HIGH_HX_CKPT,
        "high_acc_standalone": HX_STANDALONE_HIGH,
        "fusion_profile": "p1",
        "fusion_alpha": 0.65,
        "low_scale": 1.0,
    },
    "ctrl_hx_p2": {
        "high_run_tag": HIGH_HX_TAG,
        "high_checkpoint": HIGH_HX_CKPT,
        "high_acc_standalone": HX_STANDALONE_HIGH,
        "fusion_profile": "p2",
        "fusion_alpha": 0.70,
        "low_scale": 1.2,
    },
}

COLUMNS = [
    "run_tag",
    "high_run_tag",
    "high_checkpoint",
    "high_acc_standalone",
    "low_run_tag",
    "low_checkpoint",
    "fusion_profile",
    "fusion_alpha",
    "low_scale",
    "fusion_top1_acc",
    "fusion_top5_acc",
    "delta_vs_current_best",
    "high_wrong_total",
    "high_wrong_but_low_correct",
    "high_wrong_but_fusion_correct",
    "high_wrong_but_fusion_correct_pct",
    "avg_high_confidence_when_correct",
    "avg_high_confidence_when_wrong",
    "avg_confidence_of_corrected_samples",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize high replacement control results.")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("analysis_outputs") / "high_replacement_control",
    )
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=Path("analysis_outputs") / "high_replacement_control_summary.csv",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=Path("analysis_outputs") / "high_replacement_control_report.txt",
    )
    return parser.parse_args()


def parse_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        if isinstance(value, float) and math.isnan(value):
            return None
        return float(value)
    text = str(value).strip()
    if not text or text.lower() == "none":
        return None
    match = re.search(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", text)
    if not match:
        return None
    return float(match.group(0))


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


def read_correction(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8-sig", errors="ignore", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row]
    return rows[-1] if rows else {}


def fmt(value: Any, digits: int = 4) -> str:
    number = parse_float(value)
    return "" if number is None else f"{number:.{digits}f}"


def collect_rows(input_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run_tag, meta in RUNS.items():
        run_dir = input_dir / run_tag
        results = read_key_values(run_dir / "fusion_results.txt")
        correction = read_correction(run_dir / "high_correction_analysis.txt")
        row: dict[str, Any] = {
            "run_tag": results.get("run_tag", run_tag),
            "low_run_tag": LOW_TAG,
            "low_checkpoint": results.get("low_checkpoint", LOW_CKPT),
            **meta,
        }
        row["high_checkpoint"] = results.get("high_checkpoint", meta["high_checkpoint"])
        row.update(results)
        row.update(correction)
        fusion = parse_float(row.get("fusion_top1_acc"))
        row["delta_vs_current_best"] = (
            fusion - CURRENT_BEST_FUSION if fusion is not None else ""
        )
        for key in COLUMNS:
            row.setdefault(key, "")
        rows.append(row)

    rows.sort(
        key=lambda item: (
            parse_float(item.get("fusion_top1_acc")) is not None,
            parse_float(item.get("fusion_top1_acc")) or -1.0,
        ),
        reverse=True,
    )
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in COLUMNS})


def best_fusion(rows: list[dict[str, Any]], high_tag: str) -> float | None:
    values = [
        value
        for row in rows
        if row.get("high_run_tag") == high_tag
        for value in [parse_float(row.get("fusion_top1_acc"))]
        if value is not None
    ]
    return max(values) if values else None


def write_report(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    hx_higher = HX_STANDALONE_HIGH > CURRENT_H1_HIGH
    hx_best = best_fusion(rows, HIGH_HX_TAG)
    h1_best = best_fusion(rows, HIGH_H1_TAG)
    hx_exceeds = hx_best is not None and hx_best > CURRENT_BEST_FUSION

    lines = [
        "High replacement control report",
        f"current_best_fusion: {CURRENT_BEST_FUSION:.4f}",
        f"current_h1_standalone_high: {CURRENT_H1_HIGH:.4f}",
        f"hx_standalone_high: {HX_STANDALONE_HIGH:.4f}",
        f"hx_higher_than_h1: {hx_higher}",
        f"h1_best_control_fusion: {fmt(h1_best)}",
        f"hx_best_control_fusion: {fmt(hx_best)}",
        f"hx_exceeds_current_best: {hx_exceeds if hx_best is not None else 'pending'}",
        "",
        "Selected hX checkpoint:",
        HIGH_HX_CKPT,
        "",
        "Answer:",
    ]
    lines.append(
        "1. The selected hX standalone high is higher than current h1."
        if hx_higher
        else "1. The selected hX standalone high is not higher than current h1."
    )
    if hx_best is None:
        lines.append("2. hX + current low fusion is pending because eval outputs are missing.")
        lines.append("3. The complementarity conclusion is pending until the 4 control runs finish.")
    elif hx_exceeds:
        lines.append("2. hX + current low fusion exceeds the current best.")
        lines.append("3. This control does not support the negative version of the claim.")
    else:
        lines.append("2. hX + current low fusion does not exceed the current best 79.6686.")
        lines.append(
            "3. This supports: higher standalone high does not necessarily imply better cross-checkpoint fusion; complementarity matters more."
        )
    lines.append("")

    for index, row in enumerate(rows, 1):
        missing = " missing" if not row.get("fusion_top1_acc") else ""
        lines.append(
            "#{:02d} run={} high={} high_acc={} profile={} alpha={} scale={} fusion_top1={} delta={} fusion_top5={}{}".format(
                index,
                row.get("run_tag", ""),
                row.get("high_run_tag", ""),
                fmt(row.get("high_acc_standalone")),
                row.get("fusion_profile", ""),
                fmt(row.get("fusion_alpha")),
                fmt(row.get("low_scale")),
                fmt(row.get("fusion_top1_acc")),
                fmt(row.get("delta_vs_current_best")),
                fmt(row.get("fusion_top5_acc")),
                missing,
            )
        )
        lines.append(
            "    high_wrong={} fusion_corrected={} fusion_corrected_pct={} avg_corrected_conf={}".format(
                row.get("high_wrong_total", ""),
                row.get("high_wrong_but_fusion_correct", ""),
                fmt(row.get("high_wrong_but_fusion_correct_pct")),
                fmt(row.get("avg_confidence_of_corrected_samples")),
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    input_dir = args.input_dir if args.input_dir.is_absolute() else root / args.input_dir
    csv_path = args.csv_path if args.csv_path.is_absolute() else root / args.csv_path
    report_path = args.report_path if args.report_path.is_absolute() else root / args.report_path
    rows = collect_rows(input_dir)
    write_csv(csv_path, rows)
    write_report(report_path, rows)
    print(f"runs: {len(rows)}")
    print(f"csv: {csv_path}")
    print(f"report: {report_path}")


if __name__ == "__main__":
    main()

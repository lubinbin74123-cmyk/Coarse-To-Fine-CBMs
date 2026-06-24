#!/usr/bin/env python
"""Summarize long dual-route cross-checkpoint fusion eval outputs."""

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path
from typing import Any


CURRENT_BEST_FUSION = 79.6686

LONG_RUNS = {
    "ccl_33": ("hh300_s0", "ll300_s0", 300, 300),
    "ccl_35": ("hh300_s0", "ll500_s0", 300, 500),
    "ccl_53": ("hh500_s0", "ll300_s0", 500, 300),
    "ccl_55": ("hh500_s0", "ll500_s0", 500, 500),
}

COLUMNS = [
    "run_tag",
    "high_run_tag",
    "low_run_tag",
    "high_epoch_target",
    "low_epoch_target",
    "high_top1_acc",
    "low_top1_acc",
    "fusion_top1_acc",
    "fusion_top5_acc",
    "delta_vs_current_best",
    "high_wrong_total",
    "high_wrong_but_low_correct",
    "high_wrong_but_fusion_correct",
    "high_wrong_but_low_correct_pct",
    "high_wrong_but_fusion_correct_pct",
    "avg_high_confidence_when_correct",
    "avg_high_confidence_when_wrong",
    "avg_confidence_of_corrected_samples",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize long cross-checkpoint fusion eval.")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("analysis_outputs") / "cross_ckpt_eval",
    )
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=Path("analysis_outputs") / "cross_ckpt_long_summary.csv",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=Path("analysis_outputs") / "cross_ckpt_long_report.txt",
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
    for run_tag, meta in LONG_RUNS.items():
        high_tag, low_tag, high_epoch, low_epoch = meta
        run_dir = input_dir / run_tag
        results = read_key_values(run_dir / "fusion_results.txt")
        correction = read_correction(run_dir / "high_correction_analysis.txt")
        row: dict[str, Any] = {
            "run_tag": results.get("run_tag", run_tag),
            "high_run_tag": high_tag,
            "low_run_tag": low_tag,
            "high_epoch_target": high_epoch,
            "low_epoch_target": low_epoch,
        }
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


def write_report(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "Cross-checkpoint long dual-route report",
        f"current_best_fusion: {CURRENT_BEST_FUSION:.4f}",
        "",
    ]
    for index, row in enumerate(rows, 1):
        missing = " missing" if not row.get("fusion_top1_acc") else ""
        lines.append(
            "#{:02d} run={} high_run={} low_run={} high_epoch={} low_epoch={} fusion_top1={} delta_vs_current_best={} fusion_top5={} high={} low={}{}".format(
                index,
                row.get("run_tag", ""),
                row.get("high_run_tag", ""),
                row.get("low_run_tag", ""),
                row.get("high_epoch_target", ""),
                row.get("low_epoch_target", ""),
                fmt(row.get("fusion_top1_acc")),
                fmt(row.get("delta_vs_current_best")),
                fmt(row.get("fusion_top5_acc")),
                fmt(row.get("high_top1_acc")),
                fmt(row.get("low_top1_acc")),
                missing,
            )
        )
        lines.append(
            "    high_wrong={} low_corrected={} fusion_corrected={} fusion_corrected_pct={} avg_corrected_conf={}".format(
                row.get("high_wrong_total", ""),
                row.get("high_wrong_but_low_correct", ""),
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

#!/usr/bin/env python
"""Summarize cross-checkpoint seed check eval outputs."""

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path
from statistics import mean, pstdev
from typing import Any


SEED_RUNS = {
    "ccs_s1": 1,
    "ccs_s2": 2,
}

COLUMNS = [
    "run_tag",
    "seed",
    "high_top1_acc",
    "low_top1_acc",
    "fusion_top1_acc",
    "fusion_top5_acc",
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
    parser = argparse.ArgumentParser(description="Summarize cross-checkpoint seed check results.")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("analysis_outputs") / "cross_ckpt_eval",
    )
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=Path("analysis_outputs") / "cross_ckpt_seedcheck_summary.csv",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=Path("analysis_outputs") / "cross_ckpt_seedcheck_report.txt",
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
    for run_tag, seed in SEED_RUNS.items():
        run_dir = input_dir / run_tag
        results = read_key_values(run_dir / "fusion_results.txt")
        correction = read_correction(run_dir / "high_correction_analysis.txt")
        row: dict[str, Any] = {"run_tag": results.get("run_tag", run_tag), "seed": seed}
        row.update(results)
        row.update(correction)
        for key in COLUMNS:
            row.setdefault(key, "")
        rows.append(row)
    return rows


def numeric_values(rows: list[dict[str, Any]], key: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        value = parse_float(row.get(key))
        if value is not None:
            values.append(value)
    return values


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in COLUMNS})


def write_report(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fusion_values = numeric_values(rows, "fusion_top1_acc")
    high_values = numeric_values(rows, "high_top1_acc")
    low_values = numeric_values(rows, "low_top1_acc")

    lines = ["Cross-checkpoint seed check report", ""]
    lines.append(f"fusion_top1_mean: {mean(fusion_values):.4f}" if fusion_values else "fusion_top1_mean: ")
    lines.append(f"fusion_top1_std: {pstdev(fusion_values):.4f}" if len(fusion_values) > 1 else "fusion_top1_std: ")
    lines.append(f"high_top1_mean: {mean(high_values):.4f}" if high_values else "high_top1_mean: ")
    lines.append(f"low_top1_mean: {mean(low_values):.4f}" if low_values else "low_top1_mean: ")
    lines.append("")

    sorted_rows = sorted(
        rows,
        key=lambda row: (
            parse_float(row.get("fusion_top1_acc")) is not None,
            parse_float(row.get("fusion_top1_acc")) or -1.0,
        ),
        reverse=True,
    )
    for index, row in enumerate(sorted_rows, 1):
        missing = " missing" if not row.get("fusion_top1_acc") else ""
        lines.append(
            "#{:02d} run={} seed={} fusion_top1={} fusion_top5={} high={} low={}{}".format(
                index,
                row.get("run_tag", ""),
                row.get("seed", ""),
                fmt(row.get("fusion_top1_acc")),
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

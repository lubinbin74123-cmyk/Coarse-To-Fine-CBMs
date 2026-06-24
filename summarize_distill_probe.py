#!/usr/bin/env python
"""Summarize 100-epoch low-to-high distillation probe runs."""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
from pathlib import Path
from typing import Any


RUN_TAG_PATTERN = re.compile(
    r"^distill_(?P<mode>kl_low_to_high|ce_pseudo_low)_w(?P<weight>0\.01|0\.03|0\.05)_e100_seed(?P<seed>\d+)$"
)

SUMMARY_COLUMNS = [
    "mode",
    "distill_weight",
    "seed",
    "prior",
    "run_tag",
    "experiment_dir",
    "best_acc_high",
    "best_acc_low",
    "best_acc_high_corresponding_low",
    "best_acc_low_corresponding_high",
    "final_high",
    "final_low",
    "final_distill_loss",
    "missing_files",
]

EXPECTED_FILES = [
    "best_acc_high.txt",
    "best_acc_low.txt",
    "log.txt",
]


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Summarize distillation probe results.")
    parser.add_argument("--project-root", type=Path, default=script_dir)
    parser.add_argument("--saved-models-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""


def parse_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        if isinstance(value, float) and math.isnan(value):
            return None
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    match = re.search(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", text)
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def fmt(value: Any, digits: int = 4) -> str:
    number = parse_float(value)
    if number is None:
        return ""
    return f"{number:.{digits}f}"


def parse_prior(path: Path) -> str:
    match = re.search(r"kl_scale_[^\\/]+_prior_([^\\/]+)", str(path))
    return match.group(1) if match else ""


def parse_best_acc_files(run_dir: Path) -> dict[str, Any]:
    values: dict[str, Any] = {}

    high_text = read_text(run_dir / "best_acc_high.txt")
    match = re.search(
        r"Best acc high:\s*([-+0-9.eE]+),\s*corresponding low:\s*([-+0-9.eE]+)",
        high_text,
    )
    if match:
        values["best_acc_high"] = parse_float(match.group(1))
        values["best_acc_high_corresponding_low"] = parse_float(match.group(2))

    low_text = read_text(run_dir / "best_acc_low.txt")
    match = re.search(
        r"Best acc low:\s*([-+0-9.eE]+),\s*corresponding high:\s*([-+0-9.eE]+)",
        low_text,
    )
    if match:
        values["best_acc_low"] = parse_float(match.group(1))
        values["best_acc_low_corresponding_high"] = parse_float(match.group(2))

    return values


def parse_final_log(run_dir: Path) -> dict[str, Any]:
    text = read_text(run_dir / "log.txt")
    final_values: dict[str, Any] = {}
    matches = list(re.finditer(
        r"Val Acc Low:\s*([-+0-9.eE]+),\s*Val Acc High:\s*([-+0-9.eE]+)",
        text,
    ))
    if matches:
        final_values["final_low"] = parse_float(matches[-1].group(1))
        final_values["final_high"] = parse_float(matches[-1].group(2))

    distill_matches = list(re.finditer(r"Distill Loss:\s*([-+0-9.eE]+)", text))
    if distill_matches:
        final_values["final_distill_loss"] = parse_float(distill_matches[-1].group(1))
    return final_values


def find_run_dirs(saved_models_dir: Path) -> list[Path]:
    run_dirs: list[Path] = []
    if not saved_models_dir.exists():
        return run_dirs
    for root, dirnames, filenames in os.walk(saved_models_dir):
        root_path = Path(root)
        if RUN_TAG_PATTERN.match(root_path.name):
            if set(EXPECTED_FILES).intersection(filenames):
                run_dirs.append(root_path)
            dirnames[:] = []
    return sorted(run_dirs, key=lambda path: str(path).lower())


def summarize_run(run_dir: Path) -> dict[str, Any]:
    run_tag = run_dir.name
    match = RUN_TAG_PATTERN.match(run_tag)
    row: dict[str, Any] = {column: None for column in SUMMARY_COLUMNS}
    if match:
        row.update(
            {
                "mode": match.group("mode"),
                "distill_weight": parse_float(match.group("weight")),
                "seed": int(match.group("seed")),
            }
        )
    row.update(
        {
            "prior": parse_prior(run_dir),
            "run_tag": run_tag,
            "experiment_dir": str(run_dir),
        }
    )
    row.update(parse_best_acc_files(run_dir))
    row.update(parse_final_log(run_dir))
    row["missing_files"] = ";".join(
        name for name in EXPECTED_FILES if not (run_dir / name).exists()
    )
    return row


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column) for column in SUMMARY_COLUMNS})


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        str(row.get("mode") or ""),
        parse_float(row.get("distill_weight")) or 0.0,
        str(row.get("prior") or ""),
    )


def top_rows(rows: list[dict[str, Any]], key: str, n: int = 10) -> list[dict[str, Any]]:
    return sorted(
        [row for row in rows if parse_float(row.get(key)) is not None],
        key=lambda row: parse_float(row.get(key)) or -math.inf,
        reverse=True,
    )[:n]


def write_report(path: Path, rows: list[dict[str, Any]]) -> None:
    lines: list[str] = [
        "Distill Probe 100 Summary",
        "=========================",
        f"Total rows: {len(rows)}",
        "",
        "Top by best_acc_high",
        "--------------------",
    ]
    for row in top_rows(rows, "best_acc_high"):
        lines.append(
            "mode={mode} weight={weight} prior={prior} "
            "best_high={best_high} best_low={best_low} "
            "final_high={final_high} final_low={final_low} run_tag={run_tag}".format(
                mode=row.get("mode"),
                weight=fmt(row.get("distill_weight"), 2),
                prior=row.get("prior"),
                best_high=fmt(row.get("best_acc_high")),
                best_low=fmt(row.get("best_acc_low")),
                final_high=fmt(row.get("final_high")),
                final_low=fmt(row.get("final_low")),
                run_tag=row.get("run_tag"),
            )
        )

    lines.extend(["", "Top by final_high", "-----------------"])
    for row in top_rows(rows, "final_high"):
        lines.append(
            "mode={mode} weight={weight} prior={prior} "
            "final_high={final_high} final_low={final_low} "
            "best_high={best_high} best_low={best_low} distill={distill}".format(
                mode=row.get("mode"),
                weight=fmt(row.get("distill_weight"), 2),
                prior=row.get("prior"),
                final_high=fmt(row.get("final_high")),
                final_low=fmt(row.get("final_low")),
                best_high=fmt(row.get("best_acc_high")),
                best_low=fmt(row.get("best_acc_low")),
                distill=fmt(row.get("final_distill_loss")),
            )
        )

    missing = [row for row in rows if str(row.get("missing_files") or "").strip()]
    lines.extend(["", "Missing", "-------"])
    if not missing:
        lines.append("(none)")
    for row in missing:
        lines.append(
            "{run_tag} prior={prior}: {missing}".format(
                run_tag=row.get("run_tag"),
                prior=row.get("prior"),
                missing=row.get("missing_files"),
            )
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    saved_models_dir = (args.saved_models_dir or (project_root / "saved_models")).resolve()
    output_dir = (args.output_dir or (project_root / "analysis_outputs")).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    run_dirs = find_run_dirs(saved_models_dir)
    rows = sorted([summarize_run(run_dir) for run_dir in run_dirs], key=sort_key)

    summary_path = output_dir / "distill_probe_100_summary.csv"
    report_path = output_dir / "distill_probe_100_report.txt"
    write_csv(summary_path, rows)
    write_report(report_path, rows)

    print(f"Found {len(run_dirs)} distill probe run directories.")
    print(f"Summary: {summary_path}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Summarize high/low fusion eval outputs for union b=0.1 seed runs.

The script is read-only with respect to experiment folders. It scans
saved_models for union_k5_b01_e1000_seed{0,1,2} directories, reads fusion eval
artifacts, and writes compact CSV/report outputs under analysis_outputs.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
from pathlib import Path
from typing import Any


RUN_TAG_PATTERN = re.compile(r"^union_k5_b01_e1000_seed(?P<seed>[0-2])$")
REPORTED_HIGH_ACC = 79.5

SUMMARY_COLUMNS = [
    "seed",
    "prior",
    "run_tag",
    "experiment_dir",
    "best_acc_high",
    "best_acc_low",
    "best_acc_high_corresponding_low",
    "best_acc_low_corresponding_high",
    "fusion_top1_acc",
    "fusion_top5_acc",
    "routing_top1_acc",
    "soft_routing_top1_acc",
    "agreement_routing_top1_acc",
    "soft_agreement_routing_top1_acc",
    "routing_gain_over_high",
    "high_wrong_total",
    "high_wrong_but_low_correct",
    "high_wrong_but_fusion_correct",
    "high_wrong_but_routing_correct",
    "high_wrong_but_soft_routing_correct",
    "high_wrong_but_agreement_routing_correct",
    "high_wrong_but_soft_agreement_routing_correct",
    "high_wrong_but_low_correct_pct",
    "high_wrong_but_fusion_correct_pct",
    "high_wrong_but_routing_correct_pct",
    "high_wrong_but_soft_routing_correct_pct",
    "high_wrong_but_agreement_routing_correct_pct",
    "high_wrong_but_soft_agreement_routing_correct_pct",
    "agreement_corrected_count",
    "soft_agreement_corrected_count",
    "avg_high_confidence_when_correct",
    "avg_high_confidence_when_wrong",
    "avg_confidence_of_corrected_samples",
    "fusion_exceeds_reported_high",
    "routing_exceeds_reported_high",
    "soft_routing_exceeds_reported_high",
    "agreement_routing_exceeds_reported_high",
    "soft_agreement_routing_exceeds_reported_high",
    "missing_files",
]

EXPECTED_FILES = [
    "fusion_results.txt",
    "high_correction_analysis.txt",
    "best_acc_high.txt",
    "best_acc_low.txt",
]


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Summarize fusion eval results.")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=script_dir,
        help="Project root. Defaults to the directory containing this script.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to PROJECT_ROOT/analysis_outputs.",
    )
    parser.add_argument(
        "--saved-models-dir",
        type=Path,
        default=None,
        help="Saved models directory. Defaults to PROJECT_ROOT/saved_models.",
    )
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
    if not text or text.lower() == "none":
        return None
    match = re.search(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", text)
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def parse_int(value: Any) -> int | None:
    number = parse_float(value)
    if number is None:
        return None
    return int(number)


def fmt(value: Any, digits: int = 4) -> str:
    number = parse_float(value)
    if number is None:
        return ""
    return f"{number:.{digits}f}"


def parse_prior(path: Path) -> str:
    match = re.search(r"kl_scale_[^\\/]+_prior_([^\\/]+)", str(path))
    return match.group(1) if match else ""


def parse_key_value_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in read_text(path).splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
        elif "=" in line:
            key, value = line.split("=", 1)
        else:
            continue
        key = key.strip().lower().replace(" ", "_")
        values[key] = value.strip()
    return values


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


def parse_fusion_results(run_dir: Path) -> dict[str, Any]:
    raw = parse_key_value_file(run_dir / "fusion_results.txt")
    return {
        "fusion_top1_acc": parse_float(raw.get("best_fusion_acc")),
        "fusion_top5_acc": parse_float(raw.get("best_fusion_top5_acc")),
        "routing_top1_acc": parse_float(raw.get("best_routing_acc")),
        "soft_routing_top1_acc": parse_float(raw.get("soft_routing_top1_acc")),
        "agreement_routing_top1_acc": parse_float(raw.get("agreement_routing_top1_acc")),
        "soft_agreement_routing_top1_acc": parse_float(
            raw.get("soft_agreement_routing_top1_acc")),
        "agreement_corrected_count": parse_int(raw.get("agreement_corrected_count")),
        "soft_agreement_corrected_count": parse_int(raw.get("soft_agreement_corrected_count")),
        "routing_gain_over_high": parse_float(raw.get("best_routing_gain_over_high")),
    }


def parse_high_correction(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "high_correction_analysis.txt"
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8-sig", errors="ignore", newline="") as handle:
            rows = list(csv.DictReader(handle))
    except OSError:
        return {}
    rows = [row for row in rows if row]
    if not rows:
        return {}
    row = rows[-1]
    return {
        "high_wrong_total": parse_int(row.get("high_wrong_total")),
        "high_wrong_but_low_correct": parse_int(row.get("high_wrong_but_low_correct")),
        "high_wrong_but_fusion_correct": parse_int(row.get("high_wrong_but_fusion_correct")),
        "high_wrong_but_routing_correct": parse_int(row.get("high_wrong_but_routing_correct")),
        "high_wrong_but_soft_routing_correct": parse_int(
            row.get("high_wrong_but_soft_routing_correct")),
        "high_wrong_but_agreement_routing_correct": parse_int(
            row.get("high_wrong_but_agreement_routing_correct")),
        "high_wrong_but_soft_agreement_routing_correct": parse_int(
            row.get("high_wrong_but_soft_agreement_routing_correct")),
        "high_wrong_but_low_correct_pct": parse_float(row.get("high_wrong_but_low_correct_pct")),
        "high_wrong_but_fusion_correct_pct": parse_float(row.get("high_wrong_but_fusion_correct_pct")),
        "high_wrong_but_routing_correct_pct": parse_float(row.get("high_wrong_but_routing_correct_pct")),
        "high_wrong_but_soft_routing_correct_pct": parse_float(
            row.get("high_wrong_but_soft_routing_correct_pct")),
        "high_wrong_but_agreement_routing_correct_pct": parse_float(
            row.get("high_wrong_but_agreement_routing_correct_pct")),
        "high_wrong_but_soft_agreement_routing_correct_pct": parse_float(
            row.get("high_wrong_but_soft_agreement_routing_correct_pct")),
        "agreement_corrected_count": parse_int(row.get("agreement_corrected_count")),
        "soft_agreement_corrected_count": parse_int(row.get("soft_agreement_corrected_count")),
        "avg_high_confidence_when_correct": parse_float(row.get("avg_high_confidence_when_correct")),
        "avg_high_confidence_when_wrong": parse_float(row.get("avg_high_confidence_when_wrong")),
        "avg_confidence_of_corrected_samples": parse_float(row.get("avg_confidence_of_corrected_samples")),
        "fusion_top1_acc": parse_float(row.get("fusion_top1_acc")),
        "fusion_top5_acc": parse_float(row.get("fusion_top5_acc")),
        "routing_top1_acc": parse_float(row.get("routing_top1_acc")),
        "soft_routing_top1_acc": parse_float(row.get("soft_routing_top1_acc")),
        "agreement_routing_top1_acc": parse_float(row.get("agreement_routing_top1_acc")),
        "soft_agreement_routing_top1_acc": parse_float(
            row.get("soft_agreement_routing_top1_acc")),
        "routing_gain_over_high": parse_float(row.get("routing_gain_over_high")),
    }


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
    seed = parse_int(match.group("seed")) if match else None
    row: dict[str, Any] = {column: None for column in SUMMARY_COLUMNS}
    row.update(
        {
            "seed": seed,
            "prior": parse_prior(run_dir),
            "run_tag": run_tag,
            "experiment_dir": str(run_dir),
        }
    )
    row.update(parse_best_acc_files(run_dir))
    row.update(parse_fusion_results(run_dir))

    correction_values = parse_high_correction(run_dir)
    for key, value in correction_values.items():
        if value is not None:
            row[key] = value

    fusion_acc = parse_float(row.get("fusion_top1_acc"))
    routing_acc = parse_float(row.get("routing_top1_acc"))
    soft_routing_acc = parse_float(row.get("soft_routing_top1_acc"))
    agreement_routing_acc = parse_float(row.get("agreement_routing_top1_acc"))
    soft_agreement_routing_acc = parse_float(row.get("soft_agreement_routing_top1_acc"))
    row["fusion_exceeds_reported_high"] = (
        "" if fusion_acc is None else fusion_acc > REPORTED_HIGH_ACC
    )
    row["routing_exceeds_reported_high"] = (
        "" if routing_acc is None else routing_acc > REPORTED_HIGH_ACC
    )
    row["soft_routing_exceeds_reported_high"] = (
        "" if soft_routing_acc is None else soft_routing_acc > REPORTED_HIGH_ACC
    )
    row["agreement_routing_exceeds_reported_high"] = (
        "" if agreement_routing_acc is None else agreement_routing_acc > REPORTED_HIGH_ACC
    )
    row["soft_agreement_routing_exceeds_reported_high"] = (
        "" if soft_agreement_routing_acc is None
        else soft_agreement_routing_acc > REPORTED_HIGH_ACC
    )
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


def best_per_seed(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    best: dict[int, dict[str, Any]] = {}
    for row in rows:
        seed = parse_int(row.get("seed"))
        if seed is None:
            continue
        score_candidates = [
            parse_float(row.get("fusion_top1_acc")),
            parse_float(row.get("routing_top1_acc")),
            parse_float(row.get("soft_routing_top1_acc")),
            parse_float(row.get("agreement_routing_top1_acc")),
            parse_float(row.get("soft_agreement_routing_top1_acc")),
        ]
        score_candidates = [score for score in score_candidates if score is not None]
        score = max(score_candidates) if score_candidates else None
        if score is None:
            score = parse_float(row.get("best_acc_high"))
        current = best.get(seed)
        current_score = None
        if current:
            current_candidates = [
                parse_float(current.get("fusion_top1_acc")),
                parse_float(current.get("routing_top1_acc")),
                parse_float(current.get("soft_routing_top1_acc")),
                parse_float(current.get("agreement_routing_top1_acc")),
                parse_float(current.get("soft_agreement_routing_top1_acc")),
            ]
            current_candidates = [value for value in current_candidates if value is not None]
            current_score = max(current_candidates) if current_candidates else None
        if current is None or (score is not None and (current_score is None or score > current_score)):
            best[seed] = row
    return [best[seed] for seed in sorted(best)]


def write_report(path: Path, rows: list[dict[str, Any]]) -> None:
    selected = best_per_seed(rows)
    lines: list[str] = [
        "Fusion Eval Summary",
        "===================",
        f"Total evaluated rows: {len(rows)}",
        f"Reported high acc: {REPORTED_HIGH_ACC:.2f}",
        "",
        "Best row per seed",
        "-----------------",
    ]
    if not selected:
        lines.append("(none)")
    for row in selected:
        fusion_acc = parse_float(row.get("fusion_top1_acc"))
        routing_acc = parse_float(row.get("routing_top1_acc"))
        soft_routing_acc = parse_float(row.get("soft_routing_top1_acc"))
        agreement_routing_acc = parse_float(row.get("agreement_routing_top1_acc"))
        soft_agreement_routing_acc = parse_float(row.get("soft_agreement_routing_top1_acc"))
        lines.append(
            "seed={seed} prior={prior} run_tag={run_tag} "
            "best_high={best_high} best_low={best_low} "
            "fusion_top1={fusion} routing_top1={routing} soft_routing_top1={soft_routing} "
            "agreement_routing_top1={agreement_routing} "
            "soft_agreement_routing_top1={soft_agreement_routing} "
            "routing_gain={gain} low_fix={low_fix} fusion_fix={fusion_fix} "
            "routing_fix={routing_fix} soft_routing_fix={soft_fix} "
            "agreement_fix={agreement_fix} soft_agreement_fix={soft_agreement_fix} "
            "conf_correct={conf_correct} conf_wrong={conf_wrong} conf_corrected={conf_corrected}".format(
                seed=row.get("seed"),
                prior=row.get("prior"),
                run_tag=row.get("run_tag"),
                best_high=fmt(row.get("best_acc_high")),
                best_low=fmt(row.get("best_acc_low")),
                fusion=fmt(fusion_acc),
                routing=fmt(routing_acc),
                soft_routing=fmt(soft_routing_acc),
                agreement_routing=fmt(agreement_routing_acc),
                soft_agreement_routing=fmt(soft_agreement_routing_acc),
                gain=fmt(row.get("routing_gain_over_high")),
                low_fix=row.get("high_wrong_but_low_correct"),
                fusion_fix=row.get("high_wrong_but_fusion_correct"),
                routing_fix=row.get("high_wrong_but_routing_correct"),
                soft_fix=row.get("high_wrong_but_soft_routing_correct"),
                agreement_fix=row.get("agreement_corrected_count"),
                soft_agreement_fix=row.get("soft_agreement_corrected_count"),
                conf_correct=fmt(row.get("avg_high_confidence_when_correct"), 6),
                conf_wrong=fmt(row.get("avg_high_confidence_when_wrong"), 6),
                conf_corrected=fmt(row.get("avg_confidence_of_corrected_samples"), 6),
            )
        )
        lines.append(
            "  fusion>{:.1f}: {}; routing>{:.1f}: {}; soft_routing>{:.1f}: {}; "
            "agreement_routing>{:.1f}: {}; soft_agreement>{:.1f}: {}".format(
                REPORTED_HIGH_ACC,
                bool(fusion_acc is not None and fusion_acc > REPORTED_HIGH_ACC),
                REPORTED_HIGH_ACC,
                bool(routing_acc is not None and routing_acc > REPORTED_HIGH_ACC),
                REPORTED_HIGH_ACC,
                bool(soft_routing_acc is not None and soft_routing_acc > REPORTED_HIGH_ACC),
                REPORTED_HIGH_ACC,
                bool(agreement_routing_acc is not None and agreement_routing_acc > REPORTED_HIGH_ACC),
                REPORTED_HIGH_ACC,
                bool(soft_agreement_routing_acc is not None
                     and soft_agreement_routing_acc > REPORTED_HIGH_ACC),
            )
        )

    lines.extend(["", "All evaluated rows", "------------------"])
    for row in rows:
        lines.append(
            "seed={seed} prior={prior} fusion={fusion} routing={routing} soft_routing={soft_routing} "
            "agreement_routing={agreement_routing} soft_agreement={soft_agreement} "
            "gain={gain} high={high} low={low}".format(
                seed=row.get("seed"),
                prior=row.get("prior"),
                fusion=fmt(row.get("fusion_top1_acc")),
                routing=fmt(row.get("routing_top1_acc")),
                soft_routing=fmt(row.get("soft_routing_top1_acc")),
                agreement_routing=fmt(row.get("agreement_routing_top1_acc")),
                soft_agreement=fmt(row.get("soft_agreement_routing_top1_acc")),
                gain=fmt(row.get("routing_gain_over_high")),
                high=fmt(row.get("best_acc_high")),
                low=fmt(row.get("best_acc_low")),
            )
        )

    missing = [row for row in rows if str(row.get("missing_files") or "").strip()]
    missing_seeds = sorted({0, 1, 2} - {parse_int(row.get("seed")) for row in rows})
    lines.extend(["", "Missing", "-------"])
    if not missing and not missing_seeds:
        lines.append("(none)")
    for seed in missing_seeds:
        lines.append(f"seed={seed}: no eval rows found")
    for row in missing:
        lines.append(
            "seed={seed} prior={prior}: {missing}".format(
                seed=row.get("seed"),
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
    rows = [summarize_run(run_dir) for run_dir in run_dirs]

    summary_path = output_dir / "fusion_eval_summary.csv"
    report_path = output_dir / "fusion_eval_report.txt"
    write_csv(summary_path, rows)
    write_report(report_path, rows)

    print(f"Found {len(run_dirs)} fusion eval run directories.")
    print(f"Summary: {summary_path}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()

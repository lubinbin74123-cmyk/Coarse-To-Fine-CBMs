#!/usr/bin/env python
"""Summarize relaxed selective pseudo-distillation 100-epoch probe runs."""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
from pathlib import Path
from typing import Any


RUN_TAG_PATTERN = re.compile(
    r"^(?:"
    r"spr_w(?P<weight>\d+)_m(?P<margin>\d{3})_l(?P<minconf>\d{2})_s(?P<seed>\d+)"
    r"|selective_pseudo_relaxed_w(?P<legacy_weight>\d+)_m(?P<legacy_margin>\d{3})_"
    r"min(?P<legacy_minconf>\d{2})_e100_seed(?P<legacy_seed>\d+)"
    r")$"
)

SUMMARY_COLUMNS = [
    "run_tag",
    "prior",
    "distill_weight",
    "pseudo_margin",
    "pseudo_min_low_conf",
    "pseudo_max_high_conf",
    "best_acc_high",
    "best_acc_low",
    "final_high",
    "final_low",
    "best_pseudo_selected_ratio",
    "avg_pseudo_selected_ratio",
    "avg_distill_loss",
    "pseudo_avg_in_target_range",
    "experiment_dir",
    "seed",
    "missing_files",
]

EXPECTED_FILES = [
    "best_acc_high.txt",
    "best_acc_low.txt",
    "log.txt",
    "args.txt",
]


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Summarize relaxed selective pseudo probe results."
    )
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


def parse_weight_code(text: str) -> float | None:
    if text == "0005":
        return 0.005
    value = parse_float(text)
    if value is None:
        return None
    return value / 100.0


def parse_cent_tag(text: str) -> float:
    return int(text) / 100.0


def match_group(match: re.Match[str], key: str) -> str:
    value = match.group(key)
    if value is not None:
        return value
    return match.group("legacy_" + key)


def parse_prior(path: Path) -> str:
    match = re.search(r"kl_scale_[^\\/]+_prior_([^\\/]+)", str(path))
    return match.group(1) if match else ""


def parse_key_values(path: Path) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for line in read_text(path).splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if key:
            values[key] = value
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

    low_text = read_text(run_dir / "best_acc_low.txt")
    match = re.search(
        r"Best acc low:\s*([-+0-9.eE]+),\s*corresponding high:\s*([-+0-9.eE]+)",
        low_text,
    )
    if match:
        values["best_acc_low"] = parse_float(match.group(1))

    return values


def parse_log_file(run_dir: Path) -> dict[str, Any]:
    text = read_text(run_dir / "log.txt")
    values: dict[str, Any] = {}

    val_matches = list(
        re.finditer(
            r"Val Acc Low:\s*([-+0-9.eE]+),\s*Val Acc High:\s*([-+0-9.eE]+)",
            text,
        )
    )
    if val_matches:
        values["final_low"] = parse_float(val_matches[-1].group(1))
        values["final_high"] = parse_float(val_matches[-1].group(2))

    ratios = [
        parse_float(match.group(1))
        for match in re.finditer(r"Pseudo Selected Ratio:\s*([-+0-9.eE]+)", text)
    ]
    ratios = [ratio for ratio in ratios if ratio is not None]
    if ratios:
        values["best_pseudo_selected_ratio"] = max(ratios)
        values["avg_pseudo_selected_ratio"] = sum(ratios) / len(ratios)

    distill_losses = [
        parse_float(match.group(1))
        for match in re.finditer(r"Distill Loss:\s*([-+0-9.eE]+)", text)
    ]
    distill_losses = [loss for loss in distill_losses if loss is not None]
    if distill_losses:
        values["avg_distill_loss"] = sum(distill_losses) / len(distill_losses)

    return values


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


def pseudo_avg_in_target(row: dict[str, Any]) -> str:
    avg_ratio = parse_float(row.get("avg_pseudo_selected_ratio"))
    if avg_ratio is None:
        return ""
    return "yes" if 0.01 <= avg_ratio <= 0.05 else "no"


def summarize_run(run_dir: Path) -> dict[str, Any]:
    run_tag = run_dir.name
    match = RUN_TAG_PATTERN.match(run_tag)
    row: dict[str, Any] = {column: None for column in SUMMARY_COLUMNS}
    row.update(
        {
            "run_tag": run_tag,
            "prior": parse_prior(run_dir),
            "experiment_dir": str(run_dir),
        }
    )
    if match:
        row["distill_weight"] = parse_weight_code(match_group(match, "weight"))
        row["pseudo_margin"] = parse_cent_tag(match_group(match, "margin"))
        row["pseudo_min_low_conf"] = int(match_group(match, "minconf")) / 10.0
        row["seed"] = int(match_group(match, "seed"))

    arg_values = parse_key_values(run_dir / "args.txt")
    for key in (
        "distill_weight",
        "pseudo_margin",
        "pseudo_min_low_conf",
        "pseudo_max_high_conf",
    ):
        if arg_values.get(key) is not None:
            row[key] = parse_float(arg_values.get(key))

    row.update(parse_best_acc_files(run_dir))
    row.update(parse_log_file(run_dir))
    row["pseudo_avg_in_target_range"] = pseudo_avg_in_target(row)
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


def ranked_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        rows,
        key=lambda row: parse_float(row.get("best_acc_high")) or -math.inf,
        reverse=True,
    )


def write_report(path: Path, rows: list[dict[str, Any]]) -> None:
    ranked = ranked_rows(rows)
    lines: list[str] = [
        "Relaxed Selective Pseudo Probe 100 Summary",
        "===========================================",
        f"Total rows: {len(rows)}",
        "Target pseudo_avg range: 0.01 to 0.05",
        "",
        "Ranked by best_acc_high",
        "-----------------------",
    ]
    for rank, row in enumerate(ranked, 1):
        lines.append(
            "#{rank:02d} best_high={best_high} best_low={best_low} "
            "final_high={final_high} final_low={final_low} weight={weight} "
            "margin={margin} min_low_conf={min_low} max_high_conf={max_high} "
            "pseudo_avg={pseudo_avg} pseudo_best={pseudo_best} in_target={in_target} "
            "prior={prior} run={run}".format(
                rank=rank,
                best_high=fmt(row.get("best_acc_high")),
                best_low=fmt(row.get("best_acc_low")),
                final_high=fmt(row.get("final_high")),
                final_low=fmt(row.get("final_low")),
                weight=fmt(row.get("distill_weight"), 3),
                margin=fmt(row.get("pseudo_margin"), 2),
                min_low=fmt(row.get("pseudo_min_low_conf"), 2),
                max_high=fmt(row.get("pseudo_max_high_conf"), 2),
                pseudo_avg=fmt(row.get("avg_pseudo_selected_ratio"), 6),
                pseudo_best=fmt(row.get("best_pseudo_selected_ratio"), 6),
                in_target=row.get("pseudo_avg_in_target_range"),
                prior=row.get("prior"),
                run=row.get("run_tag"),
            )
        )

    missing = [row for row in rows if str(row.get("missing_files") or "").strip()]
    lines.extend(["", "Missing", "-------"])
    if not missing:
        lines.append("(none)")
    for row in missing:
        lines.append(f"{row.get('run_tag')} prior={row.get('prior')}: {row.get('missing_files')}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        parse_float(row.get("distill_weight")) or 0.0,
        parse_float(row.get("pseudo_margin")) or 0.0,
        parse_float(row.get("pseudo_min_low_conf")) or 0.0,
        str(row.get("prior") or ""),
    )


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    saved_models_dir = (args.saved_models_dir or (project_root / "saved_models")).resolve()
    output_dir = (args.output_dir or (project_root / "analysis_outputs")).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    run_dirs = find_run_dirs(saved_models_dir)
    rows = sorted([summarize_run(run_dir) for run_dir in run_dirs], key=sort_key)

    summary_path = output_dir / "selective_pseudo_probe_100_relaxed_summary.csv"
    report_path = output_dir / "selective_pseudo_probe_100_relaxed_report.txt"
    write_csv(summary_path, rows)
    write_report(report_path, rows)

    print(f"Found {len(run_dirs)} relaxed selective pseudo probe run directories.")
    print(f"Summary: {summary_path}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()

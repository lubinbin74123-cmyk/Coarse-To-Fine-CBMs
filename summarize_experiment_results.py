#!/usr/bin/env python
"""Summarize CFCBM uncertainty-routing experiment results.

This script is read-only with respect to experiment directories. It recursively
finds run folders, extracts best/final metrics, and writes summary tables plus a
short report under analysis_outputs by default.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
from pathlib import Path
from typing import Any


EXPECTED_FILES = [
    "best_acc_high.txt",
    "best_acc_low.txt",
    "best_acc.txt",
    "log.txt",
    "uncertainty_routing_stats.csv",
    "coarse_error_analysis.csv",
    "args.txt",
]

SUMMARY_COLUMNS = [
    "run_tag",
    "prior",
    "experiment_dir",
    "union_beta",
    "uncertainty_beta",
    "union_topk",
    "uncertainty_topk",
    "uncertainty_temperature",
    "uncertainty_source",
    "union_guidance_mode",
    "best_acc_high",
    "best_acc_high_corresponding_low",
    "best_acc_low",
    "best_acc_low_corresponding_high",
    "best_joint_low",
    "best_joint_high",
    "final_epoch",
    "final_epoch_high_acc",
    "final_epoch_low_acc",
    "final_candidate_weight_entropy",
    "final_candidate_weight_max_mean",
    "final_raw_topk_contains_gt",
    "final_prompt_topk_contains_gt",
    "final_actual_candidate_contains_gt",
    "final_avg_candidate_size",
    "final_original_nested_mask_mean",
    "final_candidate_attr_guide_mean",
    "final_fused_nested_mask_mean",
    "final_high_wrong_ratio",
    "final_high_wrong_but_raw_topk_has_gt",
    "final_high_wrong_but_prompt_topk_has_gt",
    "final_high_wrong_but_union_topk_has_gt",
    "missing_files",
    "batch_console_log",
]

BEST_PER_RUN_TAG_COLUMNS = [
    "run_tag",
    "prior",
    "experiment_dir",
    "union_beta",
    "uncertainty_beta",
    "union_topk",
    "uncertainty_topk",
    "uncertainty_temperature",
    "uncertainty_source",
    "union_guidance_mode",
    "best_acc_low",
    "best_acc_low_corresponding_high",
    "best_acc_high",
    "best_acc_high_corresponding_low",
    "final_epoch_low_acc",
    "final_epoch_high_acc",
]


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Summarize CFCBM experiment results.")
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
        "--search-dir",
        type=Path,
        action="append",
        default=None,
        help=(
            "Directory to search. Can be passed multiple times. "
            "Defaults to PROJECT_ROOT/saved_models and PROJECT_ROOT/batch_logs."
        ),
    )
    parser.add_argument(
        "--run-tag-regex",
        type=str,
        default=None,
        help=(
            "Optional regex filter applied to the original summary outputs. "
            "Defaults to '^ur_beta' unless --include-all-runs is set."
        ),
    )
    parser.add_argument(
        "--include-all-runs",
        action="store_true",
        help="Disable the default '^ur_beta' filter for experiment_summary*.csv.",
    )
    parser.add_argument(
        "--clean-run-tag-prefix",
        type=str,
        default="ur_beta",
        help="Prefix used for clean sweep outputs. Defaults to 'ur_beta'.",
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
    if not text:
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
    if number is None or math.isnan(number):
        return None
    return int(number)


def extract_arg_value(args_text: str, key: str) -> str | None:
    patterns = [
        rf"{re.escape(key)}='([^']*)'",
        rf'{re.escape(key)}="([^"]*)"',
        rf"{re.escape(key)}=([^,\)\n]+)",
        rf"^{re.escape(key)}=(.+)$",
    ]
    for pattern in patterns:
        match = re.search(pattern, args_text, flags=re.MULTILINE)
        if match:
            value = match.group(1).strip()
            return value.strip("'\"") or None
    return None


def parse_compact_decimal(token: str) -> float | None:
    digits = re.sub(r"[^0-9]", "", token)
    if not digits:
        return None
    if len(digits) == 1:
        return float(digits)
    return float(f"{digits[:-1]}.{digits[-1]}")


def parse_values_from_path(run_dir: Path) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for part in run_dir.parts:
        lower = part.lower()
        prior_match = re.search(r"kl_scale_[^\\\/]+_prior_([^\\\/]+)", lower)
        if prior_match:
            values.setdefault("prior", prior_match.group(1))
        if re.fullmatch(r"k\d+", lower):
            values.setdefault("uncertainty_topk", parse_int(lower[1:]))
            values.setdefault("union_topk", parse_int(lower[1:]))
        elif re.fullmatch(r"t\d+", lower):
            values.setdefault("uncertainty_temperature", parse_compact_decimal(lower[1:]))
        elif re.fullmatch(r"b\d+", lower):
            values.setdefault("uncertainty_beta", parse_compact_decimal(lower[1:]))
            values.setdefault("union_beta", parse_compact_decimal(lower[1:]))
        elif lower.startswith("s_") and len(lower) > 2:
            values.setdefault("uncertainty_source", lower[2:])
        elif lower.startswith("mode_") and len(lower) > 5:
            values.setdefault("union_guidance_mode", lower[5:])
    return values


def parse_args_file(args_path: Path) -> dict[str, Any]:
    text = read_text(args_path)
    if not text:
        return {}

    fields = {
        "run_tag": str,
        "union_beta": parse_float,
        "uncertainty_beta": parse_float,
        "union_topk": parse_int,
        "uncertainty_topk": parse_int,
        "uncertainty_temperature": parse_float,
        "uncertainty_source": str,
        "union_guidance_mode": str,
    }

    parsed: dict[str, Any] = {}
    for key, converter in fields.items():
        raw = extract_arg_value(text, key)
        if raw is None:
            continue
        parsed[key] = converter(raw) if converter is not str else raw
    return parsed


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

    joint_text = read_text(run_dir / "best_acc.txt")
    match = re.search(
        r"Best acc low:\s*([-+0-9.eE]+),\s*Best acc high:\s*([-+0-9.eE]+)",
        joint_text,
    )
    if match:
        values["best_joint_low"] = parse_float(match.group(1))
        values["best_joint_high"] = parse_float(match.group(2))
        values.setdefault("best_acc_low", values["best_joint_low"])
        values.setdefault("best_acc_high", values["best_joint_high"])

    return values


def parse_final_log_metrics(log_path: Path) -> dict[str, Any]:
    values: dict[str, Any] = {}
    pattern = re.compile(
        r"Epoch:\s*(?P<epoch>\d+).*?"
        r"Val Acc Low:\s*(?P<low>[-+0-9.eE]+).*?"
        r"Val Acc High:\s*(?P<high>[-+0-9.eE]+)",
    )

    for line in read_text(log_path).splitlines():
        match = pattern.search(line)
        if not match:
            continue
        values["final_epoch"] = parse_int(match.group("epoch"))
        values["final_epoch_low_acc"] = parse_float(match.group("low"))
        values["final_epoch_high_acc"] = parse_float(match.group("high"))
    return values


def read_final_csv_row(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8-sig", errors="ignore", newline="") as handle:
            rows = list(csv.DictReader(handle))
    except OSError:
        return {}
    if not rows:
        return {}

    cleaned_rows = []
    for row in rows:
        stripped = {str(key).strip(): value for key, value in row.items() if key is not None}
        if "epoch" in stripped and parse_float(stripped.get("epoch")) is None:
            continue
        cleaned_rows.append(stripped)
    if not cleaned_rows:
        return {}
    return cleaned_rows[-1]


def parse_uncertainty_stats(run_dir: Path) -> dict[str, Any]:
    row = read_final_csv_row(run_dir / "uncertainty_routing_stats.csv")
    if not row:
        return {}

    mapping = {
        "candidate_weight_entropy": "final_candidate_weight_entropy",
        "candidate_weight_max_mean": "final_candidate_weight_max_mean",
        "raw_topk_contains_gt": "final_raw_topk_contains_gt",
        "prompt_topk_contains_gt": "final_prompt_topk_contains_gt",
        "actual_candidate_contains_gt": "final_actual_candidate_contains_gt",
        "avg_candidate_size": "final_avg_candidate_size",
        "original_nested_mask_mean": "final_original_nested_mask_mean",
        "candidate_attr_guide_mean": "final_candidate_attr_guide_mean",
        "fused_nested_mask_mean": "final_fused_nested_mask_mean",
    }
    return {target: parse_float(row.get(source)) for source, target in mapping.items()}


def parse_coarse_error(run_dir: Path) -> dict[str, Any]:
    row = read_final_csv_row(run_dir / "coarse_error_analysis.csv")
    if not row:
        return {}

    mapping = {
        "high_wrong_ratio": "final_high_wrong_ratio",
        "high_wrong_but_raw_topk_has_gt": "final_high_wrong_but_raw_topk_has_gt",
        "high_wrong_but_prompt_topk_has_gt": "final_high_wrong_but_prompt_topk_has_gt",
        "high_wrong_but_union_topk_has_gt": "final_high_wrong_but_union_topk_has_gt",
    }
    values = {target: parse_float(row.get(source)) for source, target in mapping.items()}
    values.setdefault("final_epoch_high_acc", parse_float(row.get("high_top1_acc")))
    return values


def find_run_dirs(search_dirs: list[Path]) -> list[Path]:
    run_dirs: set[Path] = set()
    expected = set(EXPECTED_FILES)
    for search_dir in search_dirs:
        if not search_dir.exists():
            continue
        for root, _, filenames in os.walk(search_dir):
            if expected.intersection(filenames):
                run_dirs.add(Path(root))
    return sorted(run_dirs, key=lambda path: str(path).lower())


def find_batch_console_logs(batch_logs_dir: Path) -> dict[str, str]:
    logs: dict[str, str] = {}
    if not batch_logs_dir.exists():
        return logs
    for path in batch_logs_dir.rglob("*.log"):
        stem = path.name
        for suffix in [".console.log", ".log"]:
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                break
        logs.setdefault(stem, str(path))
    return logs


def summarize_run(run_dir: Path, batch_log_lookup: dict[str, str]) -> dict[str, Any]:
    row: dict[str, Any] = {col: None for col in SUMMARY_COLUMNS}
    row["experiment_dir"] = str(run_dir)

    path_values = parse_values_from_path(run_dir)
    row.update(path_values)

    row.update(parse_args_file(run_dir / "args.txt"))
    if not row.get("run_tag"):
        row["run_tag"] = run_dir.name

    row.update(parse_best_acc_files(run_dir))
    row.update(parse_final_log_metrics(run_dir / "log.txt"))
    row.update(parse_uncertainty_stats(run_dir))
    row.update(parse_coarse_error(run_dir))

    missing = [name for name in EXPECTED_FILES if not (run_dir / name).exists()]
    row["missing_files"] = ";".join(missing)
    row["batch_console_log"] = batch_log_lookup.get(str(row["run_tag"]))

    return {col: row.get(col) for col in SUMMARY_COLUMNS}


def filter_rows(rows: list[dict[str, Any]], run_tag_regex: str | None) -> list[dict[str, Any]]:
    if not run_tag_regex:
        return rows
    pattern = re.compile(run_tag_regex)
    return [row for row in rows if pattern.search(str(row.get("run_tag") or ""))]


def filter_rows_by_prefix(rows: list[dict[str, Any]], prefix: str) -> list[dict[str, Any]]:
    return [row for row in rows if str(row.get("run_tag") or "").startswith(prefix)]


def fmt(value: Any, digits: int = 4) -> str:
    number = parse_float(value)
    if number is None or math.isnan(number):
        return ""
    return f"{number:.{digits}f}"


def is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str) and not value.strip():
        return True
    return False


def format_experiment_line(row: dict[str, Any]) -> str:
    beta = row.get("uncertainty_beta")
    if is_missing(beta):
        beta = row.get("union_beta")
    topk = row.get("uncertainty_topk")
    if is_missing(topk):
        topk = row.get("union_topk")
    return (
        f"- {row.get('run_tag', '')} | "
        f"beta={fmt(beta, 3)} | "
        f"topk={fmt(topk, 0)} | "
        f"t={fmt(row.get('uncertainty_temperature'), 3)} | "
        f"source={row.get('uncertainty_source', '')} | "
        f"mode={row.get('union_guidance_mode', '')} | "
        f"best_high={fmt(row.get('best_acc_high'))} | "
        f"best_low={fmt(row.get('best_acc_low'))} | "
        f"high_corr_low={fmt(row.get('best_acc_high_corresponding_low'))} | "
        f"low_corr_high={fmt(row.get('best_acc_low_corresponding_high'))}"
    )


def top_n_by(rows: list[dict[str, Any]], column: str, n: int = 10) -> list[dict[str, Any]]:
    valid = [row for row in rows if parse_float(row.get(column)) is not None]
    return sorted(valid, key=lambda row: parse_float(row.get(column)) or -math.inf, reverse=True)[:n]


def balanced_top_n(rows: list[dict[str, Any]], n: int = 10) -> list[dict[str, Any]]:
    scored = []
    for row in rows:
        low = parse_float(row.get("best_acc_low"))
        high = parse_float(row.get("best_acc_high"))
        if low is None or high is None:
            continue
        scored.append(
            (
                min(low, high),
                (low + high) / 2.0,
                -abs(low - high),
                row,
            )
        )
    scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    return [item[3] for item in scored[:n]]


def best_per_run_tag(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    best_rows: dict[str, dict[str, Any]] = {}
    for row in rows:
        run_tag = str(row.get("run_tag") or "")
        if not run_tag:
            continue
        low = parse_float(row.get("best_acc_low"))
        high = parse_float(row.get("best_acc_high"))
        if low is None:
            continue

        current = best_rows.get(run_tag)
        if current is None:
            best_rows[run_tag] = row
            continue

        current_low = parse_float(current.get("best_acc_low"))
        current_high = parse_float(current.get("best_acc_high"))
        current_key = (
            current_low if current_low is not None else -math.inf,
            current_high if current_high is not None else -math.inf,
        )
        new_key = (
            low,
            high if high is not None else -math.inf,
        )
        if new_key > current_key:
            best_rows[run_tag] = row

    return sorted(
        best_rows.values(),
        key=lambda row: (
            parse_float(row.get("best_acc_low")) or -math.inf,
            parse_float(row.get("best_acc_high")) or -math.inf,
        ),
        reverse=True,
    )


def write_report(
    rows: list[dict[str, Any]],
    report_path: Path,
    clean_rows: list[dict[str, Any]],
    best_per_tag_rows: list[dict[str, Any]],
    clean_prefix: str,
) -> None:
    lines: list[str] = []
    lines.append("CFCBM Experiment Summary Report")
    lines.append("=" * 34)
    lines.append(f"Total runs: {len(rows)}")
    lines.append("")

    sections = [
        ("Top 10 by best_acc_low", top_n_by(rows, "best_acc_low")),
        ("Top 10 by best_acc_high", top_n_by(rows, "best_acc_high")),
        ("Top 10 balanced low/high", balanced_top_n(rows)),
    ]
    for title, sub in sections:
        lines.append(title)
        lines.append("-" * len(title))
        if not sub:
            lines.append("(none)")
        else:
            for row in sub:
                lines.append(format_experiment_line(row))
        lines.append("")

    lines.append(f"Current {clean_prefix} sweep only")
    lines.append("-" * (len(clean_prefix) + 24))
    lines.append("Best acc low top 10")
    if clean_rows:
        for row in top_n_by(clean_rows, "best_acc_low"):
            lines.append(format_experiment_line(row))
    else:
        lines.append("(none)")
    lines.append("")
    lines.append("Best acc high top 10")
    if clean_rows:
        for row in top_n_by(clean_rows, "best_acc_high"):
            lines.append(format_experiment_line(row))
    else:
        lines.append("(none)")
    lines.append("")
    lines.append("Best prior per run_tag top 10")
    if best_per_tag_rows:
        for row in top_n_by(best_per_tag_rows, "best_acc_low"):
            lines.append(format_experiment_line(row) + f" | prior={row.get('prior', '')}")
    else:
        lines.append("(none)")
    lines.append("")

    missing_rows = [row for row in rows if str(row.get("missing_files") or "").strip()]
    lines.append("Missing Files")
    lines.append("-------------")
    if not missing_rows:
        lines.append("(none)")
    else:
        for row in missing_rows:
            lines.append(f"- {row.get('run_tag', '')}: {row.get('missing_files', '')}")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    fieldnames = fieldnames or SUMMARY_COLUMNS
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col) for col in fieldnames})


def sort_rows_by_float(rows: list[dict[str, Any]], column: str) -> list[dict[str, Any]]:
    def sort_key(row: dict[str, Any]) -> tuple[int, float]:
        value = parse_float(row.get(column))
        if value is None:
            return (1, -math.inf)
        return (0, -value)

    return sorted(rows, key=sort_key)


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    output_dir = (args.output_dir or (project_root / "analysis_outputs")).resolve()

    if args.search_dir:
        search_dirs = [path if path.is_absolute() else project_root / path for path in args.search_dir]
    else:
        search_dirs = [project_root / "saved_models", project_root / "batch_logs"]

    batch_log_lookup = find_batch_console_logs(project_root / "batch_logs")
    run_dirs = find_run_dirs([path.resolve() for path in search_dirs])
    all_rows = [summarize_run(run_dir, batch_log_lookup) for run_dir in run_dirs]

    active_regex = args.run_tag_regex
    if active_regex is None and not args.include_all_runs:
        active_regex = rf"^{re.escape(args.clean_run_tag_prefix)}"
    rows = filter_rows(all_rows, active_regex)
    clean_rows = filter_rows_by_prefix(all_rows, args.clean_run_tag_prefix)
    best_per_tag_rows = best_per_run_tag(clean_rows)

    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_dir / "experiment_summary.csv"
    low_path = output_dir / "experiment_summary_sorted_by_low.csv"
    high_path = output_dir / "experiment_summary_sorted_by_high.csv"
    clean_summary_path = output_dir / f"{args.clean_run_tag_prefix}_clean_summary.csv"
    clean_low_path = output_dir / f"{args.clean_run_tag_prefix}_clean_sorted_by_low.csv"
    clean_high_path = output_dir / f"{args.clean_run_tag_prefix}_clean_sorted_by_high.csv"
    best_per_tag_path = output_dir / f"{args.clean_run_tag_prefix}_best_per_run_tag.csv"
    report_path = output_dir / "top_experiments_report.txt"

    write_csv(summary_path, rows)
    write_csv(low_path, sort_rows_by_float(rows, "best_acc_low"))
    write_csv(high_path, sort_rows_by_float(rows, "best_acc_high"))
    write_csv(clean_summary_path, clean_rows)
    write_csv(clean_low_path, sort_rows_by_float(clean_rows, "best_acc_low"))
    write_csv(clean_high_path, sort_rows_by_float(clean_rows, "best_acc_high"))
    write_csv(best_per_tag_path, best_per_tag_rows, BEST_PER_RUN_TAG_COLUMNS)
    write_report(rows, report_path, clean_rows, best_per_tag_rows, args.clean_run_tag_prefix)

    print(f"Found {len(run_dirs)} candidate run directories.")
    print(f"Wrote {len(rows)} summarized runs.")
    print(f"Summary: {summary_path}")
    print(f"Sorted by low: {low_path}")
    print(f"Sorted by high: {high_path}")
    print(f"Clean summary: {clean_summary_path}")
    print(f"Clean sorted by low: {clean_low_path}")
    print(f"Clean sorted by high: {clean_high_path}")
    print(f"Best per run_tag: {best_per_tag_path}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()

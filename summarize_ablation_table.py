#!/usr/bin/env python
"""Collect completed experiment results for the paper ablation table."""

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path
from typing import Any, Iterable


COLUMNS = ["setting", "high_acc", "low_acc", "fusion_acc", "notes", "source_file"]
MISSING = "missing"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize existing ablation results.")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=Path("analysis_outputs") / "ablation_table_summary.csv",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=Path("analysis_outputs") / "ablation_table_report.txt",
    )
    return parser.parse_args()


def parse_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def first_value(row: dict[str, Any], keys: Iterable[str]) -> Any:
    for key in keys:
        value = row.get(key)
        if value is not None and str(value).strip() != "":
            return value
    return None


def normalize_metrics(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "high_acc": first_value(row, ("high_top1_acc", "high_acc", "high_acc_standalone", "high")),
        "low_acc": first_value(row, ("low_top1_acc", "low_acc", "low")),
        "fusion_acc": first_value(row, ("fusion_top1_acc", "fusion_acc", "fusion_top1")),
    }


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", errors="ignore", newline="") as handle:
        return [row for row in csv.DictReader(handle) if row]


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


def parse_ranked_report(path: Path) -> list[dict[str, str]]:
    """Parse '#01 ... key=value' rows used by the existing report scripts."""
    if not path.exists():
        return []
    rows: list[dict[str, str]] = []
    token_pattern = re.compile(r"([A-Za-z0-9_]+)=([^\s]+)")
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.lstrip().startswith("#"):
            continue
        row = {key: value for key, value in token_pattern.findall(line)}
        if row:
            rows.append(row)
    return rows


def best_row(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    candidates = [
        (parse_float(normalize_metrics(row)["fusion_acc"]), index, row)
        for index, row in enumerate(rows)
    ]
    candidates = [item for item in candidates if item[0] is not None]
    if not candidates:
        return None
    # Preserve file order when multiple configurations have the same best score.
    return max(candidates, key=lambda item: (item[0], -item[1]))[2]


def relative_source(root: Path, paths: Iterable[Path]) -> str:
    names: list[str] = []
    for path in paths:
        try:
            names.append(str(path.resolve().relative_to(root.resolve())))
        except ValueError:
            names.append(str(path))
    return "; ".join(names)


def missing_row(setting: str, notes: str, searched: Iterable[Path], root: Path) -> dict[str, str]:
    return {
        "setting": setting,
        "high_acc": MISSING,
        "low_acc": MISSING,
        "fusion_acc": MISSING,
        "notes": notes,
        "source_file": relative_source(root, searched),
    }


def make_row(
    setting: str,
    source_row: dict[str, Any],
    notes: str,
    sources: Iterable[Path],
    root: Path,
) -> dict[str, Any]:
    metrics = normalize_metrics(source_row)
    return {
        "setting": setting,
        "high_acc": metrics["high_acc"] if metrics["high_acc"] not in (None, "") else MISSING,
        "low_acc": metrics["low_acc"] if metrics["low_acc"] not in (None, "") else MISSING,
        "fusion_acc": metrics["fusion_acc"] if metrics["fusion_acc"] not in (None, "") else MISSING,
        "notes": notes,
        "source_file": relative_source(root, sources),
    }


def collect_best(
    root: Path,
    setting: str,
    summary_names: list[str],
    report_names: list[str],
    note_prefix: str,
) -> dict[str, Any]:
    analysis_dir = root / "analysis_outputs"
    summary_paths = [analysis_dir / name for name in summary_names]
    report_paths = [analysis_dir / name for name in report_names]

    for path in summary_paths:
        row = best_row(read_csv_rows(path))
        if row is not None:
            run_tag = first_value(row, ("run_tag", "source_pair_run_tag")) or MISSING
            return make_row(
                setting,
                row,
                f"{note_prefix}; selected highest fusion row; run_tag={run_tag}",
                [path],
                root,
            )

    for path in report_paths:
        row = best_row(parse_ranked_report(path))
        if row is not None:
            run_tag = first_value(row, ("run", "run_tag")) or MISSING
            return make_row(
                setting,
                row,
                f"{note_prefix}; summary CSV unavailable, parsed report; run_tag={run_tag}",
                [path],
                root,
            )

    return missing_row(
        setting,
        f"{note_prefix}; no usable completed result found",
        [*summary_paths, *report_paths],
        root,
    )


def collect_high_replacement(root: Path, profile: str) -> dict[str, Any]:
    setting = f"High replacement control ({profile})"
    run_tag = f"ctrl_hx_{profile}"
    analysis_dir = root / "analysis_outputs"
    summary_path = analysis_dir / "high_replacement_control_summary.csv"
    report_path = analysis_dir / "high_replacement_control_report.txt"
    run_result_path = (
        analysis_dir / "high_replacement_control" / run_tag / "fusion_results.txt"
    )

    source_row: dict[str, Any] | None = None
    sources: list[Path] = []
    source_kind = ""

    summary_rows = read_csv_rows(summary_path)
    for row in summary_rows:
        if row.get("run_tag") == run_tag:
            source_row = dict(row)
            sources.append(summary_path)
            source_kind = "summary CSV"
            break

    if source_row is None:
        for row in parse_ranked_report(report_path):
            if first_value(row, ("run", "run_tag")) == run_tag:
                source_row = dict(row)
                sources.append(report_path)
                source_kind = "report fallback"
                break

    if source_row is None:
        return missing_row(
            setting,
            f"expected run_tag={run_tag}; no usable completed result found",
            [summary_path, report_path, run_result_path],
            root,
        )

    # The high-replacement summary intentionally omits low_top1_acc. Supplement
    # only missing fields from this run's own fusion_results.txt, never constants.
    run_values = read_key_values(run_result_path)
    supplemented: list[str] = []
    for key in ("high_top1_acc", "low_top1_acc", "fusion_top1_acc"):
        if first_value(source_row, (key,)) in (None, "") and run_values.get(key):
            source_row[key] = run_values[key]
            supplemented.append(key)
    if supplemented:
        sources.append(run_result_path)

    notes = f"run_tag={run_tag}; profile={profile}; primary source={source_kind}"
    if supplemented:
        notes += f"; supplemented {','.join(supplemented)} from per-run result"
    return make_row(setting, source_row, notes, sources, root)


def collect_rows(root: Path) -> list[dict[str, Any]]:
    old_best = collect_best(
        root,
        "Ours-old best",
        ["cross_ckpt_fusion_refine_summary.csv", "cross_ckpt_fusion_summary.csv"],
        ["cross_ckpt_fusion_refine_report.txt", "cross_ckpt_fusion_report.txt"],
        "old h1+l1 fixed-fusion best",
    )
    pair_best = collect_best(
        root,
        "Pair search best",
        ["cross_ckpt_pair_search_summary.csv"],
        ["cross_ckpt_pair_search_report.txt"],
        "checkpoint pair search",
    )
    dynamic_best = collect_best(
        root,
        "Dynamic fusion best",
        ["cross_ckpt_dynamic_summary.csv"],
        ["cross_ckpt_dynamic_report.txt"],
        "rule-based dynamic fusion",
    )
    temperature_best = collect_best(
        root,
        "Temperature calibration best",
        ["cross_ckpt_temp_summary.csv"],
        ["cross_ckpt_temp_report.txt"],
        "temperature-calibrated fixed fusion",
    )
    return [
        old_best,
        pair_best,
        dynamic_best,
        temperature_best,
        collect_high_replacement(root, "p1"),
        collect_high_replacement(root, "p2"),
    ]


def format_metric(value: Any) -> str:
    number = parse_float(value)
    return MISSING if number is None else f"{number:.4f}"


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            output = dict(row)
            for key in ("high_acc", "low_acc", "fusion_acc"):
                output[key] = format_metric(output.get(key))
            writer.writerow({key: output.get(key, "") for key in COLUMNS})


def write_report(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["Ablation table summary", ""]
    for row in rows:
        lines.append(
            "{} | high={} | low={} | fusion={} | source={}".format(
                row["setting"],
                format_metric(row.get("high_acc")),
                format_metric(row.get("low_acc")),
                format_metric(row.get("fusion_acc")),
                row.get("source_file", ""),
            )
        )

    found = [
        row["setting"]
        for row in rows
        if all(parse_float(row.get(key)) is not None for key in ("high_acc", "low_acc", "fusion_acc"))
    ]
    missing = [
        "{}: {}".format(
            row["setting"],
            ", ".join(
                key
                for key in ("high_acc", "low_acc", "fusion_acc")
                if parse_float(row.get(key)) is None
            ),
        )
        for row in rows
        if any(parse_float(row.get(key)) is None for key in ("high_acc", "low_acc", "fusion_acc"))
    ]

    lines.extend(["", "Result availability:"])
    lines.append("found: " + (", ".join(found) if found else "none"))
    lines.append("missing: " + ("; ".join(missing) if missing else "none"))
    lines.append(
        "ready_for_paper_table_2: "
        + ("yes" if len(found) == len(rows) and not missing else "no; resolve missing fields first")
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    csv_path = args.csv_path if args.csv_path.is_absolute() else root / args.csv_path
    report_path = args.report_path if args.report_path.is_absolute() else root / args.report_path
    rows = collect_rows(root)
    write_csv(csv_path, rows)
    write_report(report_path, rows)
    complete = sum(
        all(parse_float(row.get(key)) is not None for key in ("high_acc", "low_acc", "fusion_acc"))
        for row in rows
    )
    print(f"rows: {len(rows)}")
    print(f"complete_rows: {complete}")
    print(f"csv: {csv_path}")
    print(f"report: {report_path}")


if __name__ == "__main__":
    main()

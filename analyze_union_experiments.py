#!/usr/bin/env python
"""Batch analysis for Coarse-to-Fine CBM union-guidance experiments.

The script is intentionally read-only with respect to experiment folders. It
recursively scans a parent directory, loads epoch-based metric files, merges
files from the same run directory on ``epoch``, and writes all plots/tables to a
separate output directory.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import re
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


EPOCH_COL = "epoch"

TOP1_CANDIDATES = {
    "High": [
        "high_top1_acc",
        "top1_high",
        "test_acc_high",
        "val_high_top1_acc",
        "high_acc",
        "high_branch_top1_acc",
    ],
    "Low": [
        "low_top1_acc",
        "top1_low",
        "test_acc_low",
        "val_low_top1_acc",
        "low_acc",
        "low_branch_top1_acc",
    ],
}

COVERAGE_CANDIDATES = {
    "Raw": [
        "high_wrong_but_raw_topk_has_gt",
        "raw_topk_contains_gt",
        "raw_top5",
        "raw_top10",
    ],
    "Prompt": [
        "high_wrong_but_prompt_topk_has_gt",
        "prompt_topk_contains_gt",
        "prompt_top5",
        "prompt_top10",
    ],
    "Union": [
        "high_wrong_but_union_topk_has_gt",
        "actual_candidate_contains_gt",
        "union_topk_contains_gt",
        "union_top5",
        "union_top10",
    ],
}

MASK_COLUMNS = {
    "Candidate Attr Guide": "candidate_attr_guide_mean",
    "Fused Nested Mask": "fused_nested_mask_mean",
}

SUPPORTED_ANALYSIS_COLUMNS = sorted(
    {
        col
        for candidates in [*TOP1_CANDIDATES.values(), *COVERAGE_CANDIDATES.values()]
        for col in candidates
    }
    | set(MASK_COLUMNS.values())
    | {
        "high_wrong_ratio",
        "high_wrong_but_raw_topk_has_gt",
        "high_wrong_but_prompt_topk_has_gt",
        "high_wrong_but_union_topk_has_gt",
    }
)

CORRELATION_TARGET = "high_wrong_but_union_topk_has_gt"
CORRELATION_INPUTS = [
    "fused_nested_mask_mean",
    "candidate_attr_guide_mean",
]

SOURCE_FILE_PRIORITY = {
    "coarse_error_analysis.csv": 0,
    "uncertainty_routing_stats.csv": 1,
    "union_guidance_stats.csv": 2,
    "union_guidance_stats.txt": 3,
}


@dataclass
class RunData:
    run_dir: Path
    run_tag: str
    run_label: str
    run_slug: str
    source_files: list[Path]
    data: pd.DataFrame


def import_analysis_dependencies() -> None:
    """Import plotting/data dependencies only when analysis actually runs."""
    global ConstantInputWarning, pd, pearsonr, plt, sns

    import matplotlib

    matplotlib.use("Agg")

    import pandas as _pd
    import seaborn as _sns
    from scipy.stats import pearsonr as _pearsonr
    try:
        from scipy.stats import ConstantInputWarning as _ConstantInputWarning
    except ImportError:
        _ConstantInputWarning = RuntimeWarning

    import matplotlib.pyplot as _plt

    pd = _pd
    sns = _sns
    plt = _plt
    pearsonr = _pearsonr
    ConstantInputWarning = _ConstantInputWarning


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze Coarse-to-Fine CBM experiment CSV files and generate "
            "per-run plus cross-run summary plots."
        )
    )
    parser.add_argument(
        "--parent-dir",
        type=Path,
        required=True,
        help="Parent directory that contains one or more experiment run folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where plots and summary CSV files will be written.",
    )
    add_boolean_argument(
        parser,
        "--include-txt-stats",
        default=True,
        help=(
            "Also load comma-separated *stats.txt files such as "
            "union_guidance_stats.txt. Enabled by default."
        ),
    )
    parser.add_argument(
        "--label-depth",
        type=int,
        default=4,
        help=(
            "When run tags repeat, use this many trailing path components in "
            "summary legends."
        ),
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=180,
        help="DPI for saved PNG figures.",
    )
    parser.add_argument(
        "--min-pearson-n",
        type=int,
        default=2,
        help="Minimum paired non-null epochs required for Pearson correlation.",
    )
    add_boolean_argument(
        parser,
        "--write-merged-csv",
        default=True,
        help="Write merged per-run metric CSV files to output_dir/per_run.",
    )
    return parser.parse_args()


def add_boolean_argument(
    parser: argparse.ArgumentParser,
    name: str,
    default: bool,
    help: str,
) -> None:
    if hasattr(argparse, "BooleanOptionalAction"):
        parser.add_argument(name, action=argparse.BooleanOptionalAction, default=default, help=help)
        return

    dest = name.lstrip("-").replace("-", "_")
    parser.add_argument(name, dest=dest, action="store_true", default=default, help=help)
    parser.add_argument(
        "--no-" + name.lstrip("-"),
        dest=dest,
        action="store_false",
        help=argparse.SUPPRESS,
    )


def is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def sanitize_filename(text: str, max_len: int = 120) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")
    safe = re.sub(r"_+", "_", safe)
    if not safe:
        safe = "run"
    return safe[:max_len].rstrip("_.-") or "run"


def short_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]


def parse_run_tag_from_args(args_path: Path) -> str | None:
    if not args_path.exists():
        return None
    try:
        text = args_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None

    patterns = [
        r"run_tag='([^']+)'",
        r'run_tag="([^"]+)"',
        r"run_tag=([^,\s\)]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            tag = match.group(1).strip("'\"")
            return tag or None
    return None


def should_consider_file(path: Path, include_txt_stats: bool) -> bool:
    name = path.name.lower()
    if name.endswith(".csv"):
        return True
    if include_txt_stats and name.endswith("_stats.txt"):
        return True
    return False


def find_metric_files(parent_dir: Path, output_dir: Path, include_txt_stats: bool) -> list[Path]:
    parent_dir = parent_dir.resolve()
    output_dir = output_dir.resolve()
    files: list[Path] = []

    for root, dirnames, filenames in os.walk(parent_dir, onerror=lambda err: None):
        root_path = Path(root)

        # Prevent accidental re-ingestion when output_dir is inside parent_dir.
        kept_dirnames = []
        for dirname in dirnames:
            child = (root_path / dirname).resolve()
            if is_relative_to(child, output_dir):
                continue
            kept_dirnames.append(dirname)
        dirnames[:] = kept_dirnames

        for filename in filenames:
            path = root_path / filename
            if is_relative_to(path.resolve(), output_dir):
                continue
            if should_consider_file(path, include_txt_stats):
                files.append(path)

    return sorted(files, key=lambda p: str(p).lower())


def read_epoch_table(path: Path) -> pd.DataFrame | None:
    """Load one epoch-based CSV/stat file and coerce numeric metric columns."""
    try:
        df = pd.read_csv(path)
    except Exception as exc:  # noqa: BLE001 - keep batch mode resilient.
        warnings.warn(f"Skip unreadable file {path}: {exc}")
        return None

    df.columns = [str(col).strip() for col in df.columns]
    if EPOCH_COL not in df.columns:
        return None

    df = df.loc[:, ~df.columns.duplicated()].copy()
    df[EPOCH_COL] = pd.to_numeric(df[EPOCH_COL], errors="coerce")
    df = df.dropna(subset=[EPOCH_COL])
    if df.empty:
        return None

    for col in df.columns:
        if col == EPOCH_COL:
            continue
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.notna().any():
            df[col] = converted

    df = df.sort_values(EPOCH_COL)
    df = df.drop_duplicates(subset=[EPOCH_COL], keep="last")
    return df


def supported_metric_columns(df: pd.DataFrame) -> list[str]:
    return [col for col in SUPPORTED_ANALYSIS_COLUMNS if col in df.columns]


def source_priority(path: Path) -> tuple[int, str]:
    return SOURCE_FILE_PRIORITY.get(path.name.lower(), 100), path.name.lower()


def values_equal(left: pd.Series, right: pd.Series) -> bool:
    merged = pd.concat([left, right], axis=1)
    merged = merged.dropna(how="all")
    if merged.empty:
        return True
    return bool(merged.iloc[:, 0].equals(merged.iloc[:, 1]))


def merge_on_epoch(frames: list[tuple[Path, pd.DataFrame]]) -> pd.DataFrame:
    """Merge all usable metric tables from one run directory by epoch."""
    frames = sorted(frames, key=lambda item: source_priority(item[0]))
    merged: pd.DataFrame | None = None

    for path, df in frames:
        current = df.copy()
        if merged is None:
            merged = current
            continue

        rename_map: dict[str, str] = {}
        drop_cols: list[str] = []
        overlap = [col for col in current.columns if col in merged.columns and col != EPOCH_COL]

        if overlap:
            aligned = merged.set_index(EPOCH_COL)
            incoming = current.set_index(EPOCH_COL)
            for col in overlap:
                joined = aligned[[col]].join(incoming[[col]], how="outer", lsuffix="_old", rsuffix="_new")
                if values_equal(joined[f"{col}_old"], joined[f"{col}_new"]):
                    drop_cols.append(col)
                else:
                    rename_map[col] = f"{path.stem}_{col}"

        if drop_cols:
            current = current.drop(columns=drop_cols)
        if rename_map:
            current = current.rename(columns=rename_map)

        merged = pd.merge(merged, current, on=EPOCH_COL, how="outer")

    if merged is None:
        return pd.DataFrame()

    return merged.sort_values(EPOCH_COL).reset_index(drop=True)


def build_runs(
    parent_dir: Path,
    files: Iterable[Path],
    label_depth: int,
) -> tuple[list[RunData], list[str]]:
    warnings_list: list[str] = []
    grouped: dict[Path, list[Path]] = {}

    for path in files:
        grouped.setdefault(path.parent, []).append(path)

    loaded: list[tuple[Path, list[Path], pd.DataFrame]] = []
    for run_dir, paths in grouped.items():
        frames: list[tuple[Path, pd.DataFrame]] = []
        for path in sorted(paths, key=source_priority):
            df = read_epoch_table(path)
            if df is None:
                continue
            frames.append((path, df))

        if not frames:
            warnings_list.append(f"No epoch-based metric file found in {run_dir}")
            continue

        merged = merge_on_epoch(frames)
        if merged.empty:
            warnings_list.append(f"All epoch rows were empty in {run_dir}")
            continue
        if not supported_metric_columns(merged):
            warnings_list.append(f"No supported analysis columns found in {run_dir}")
            continue

        loaded.append((run_dir, [path for path, _ in frames], merged))

    tag_counts = Counter(
        parse_run_tag_from_args(run_dir / "args.txt") or run_dir.name
        for run_dir, _, _ in loaded
    )

    runs: list[RunData] = []
    for run_dir, source_files, data in loaded:
        base_tag = parse_run_tag_from_args(run_dir / "args.txt") or run_dir.name
        rel = safe_relative(run_dir, parent_dir)

        if tag_counts[base_tag] > 1:
            rel_parts = rel.parts[-max(1, label_depth) :]
            label = "/".join(rel_parts)
            slug_base = sanitize_filename("_".join(rel.parts), max_len=100)
            slug = f"{slug_base}_{short_hash(str(rel))}"
        else:
            label = base_tag
            slug = sanitize_filename(base_tag)

        runs.append(
            RunData(
                run_dir=run_dir,
                run_tag=base_tag,
                run_label=label,
                run_slug=slug,
                source_files=source_files,
                data=data,
            )
        )

    runs.sort(key=lambda run: run.run_label.lower())
    return runs, warnings_list


def safe_relative(path: Path, parent: Path) -> Path:
    try:
        return path.resolve().relative_to(parent.resolve())
    except ValueError:
        return Path(path.name)


def select_first_existing(df: pd.DataFrame, candidates: list[str]) -> str | None:
    return next((col for col in candidates if col in df.columns), None)


def set_common_axes(ax: plt.Axes, title: str, y_label: str) -> None:
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(y_label)
    ax.grid(True, alpha=0.25)


def save_figure(fig: plt.Figure, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_metric_lines(
    df: pd.DataFrame,
    columns: dict[str, str],
    title: str,
    y_label: str,
    output_path: Path,
    dpi: int,
) -> bool:
    existing = {label: col for label, col in columns.items() if col in df.columns}
    if not existing:
        return False

    plot_df = df[[EPOCH_COL, *existing.values()]].copy()
    long_df = plot_df.melt(id_vars=EPOCH_COL, var_name="metric_column", value_name="value")
    reverse_map = {col: label for label, col in existing.items()}
    long_df["metric"] = long_df["metric_column"].map(reverse_map)
    long_df["value"] = pd.to_numeric(long_df["value"], errors="coerce")
    long_df = long_df.dropna(subset=["value"])
    if long_df.empty:
        return False

    fig, ax = plt.subplots(figsize=(9, 5.2))
    sns.lineplot(data=long_df, x=EPOCH_COL, y="value", hue="metric", marker="o", ax=ax)
    set_common_axes(ax, title, y_label)
    ax.legend(title=None)
    save_figure(fig, output_path, dpi)
    return True


def plot_per_run_figures(run: RunData, per_run_dir: Path, dpi: int) -> list[str]:
    messages: list[str] = []
    df = run.data

    top1_cols = {}
    for branch, candidates in TOP1_CANDIDATES.items():
        col = select_first_existing(df, candidates)
        if col:
            top1_cols[branch] = col

    ok = plot_metric_lines(
        df=df,
        columns=top1_cols,
        title=f"Top1 Accuracy vs Epoch - {run.run_label}",
        y_label="Top1 Accuracy (%)",
        output_path=per_run_dir / f"top1_acc_vs_epoch_{run.run_slug}.png",
        dpi=dpi,
    )
    if not ok:
        messages.append(f"{run.run_label}: skipped top1 plot; no supported top1 columns.")

    coverage_cols = {}
    for source, candidates in COVERAGE_CANDIDATES.items():
        col = select_first_existing(df, candidates)
        if col:
            coverage_cols[source] = col

    ok = plot_metric_lines(
        df=df,
        columns=coverage_cols,
        title=f"Top-k Coverage vs Epoch - {run.run_label}",
        y_label="Coverage (%)",
        output_path=per_run_dir / f"topk_coverage_{run.run_slug}.png",
        dpi=dpi,
    )
    if not ok:
        messages.append(f"{run.run_label}: skipped top-k coverage plot; no supported coverage columns.")

    ok = plot_metric_lines(
        df=df,
        columns=MASK_COLUMNS,
        title=f"Low Branch Mask Analysis - {run.run_label}",
        y_label="Mean Value",
        output_path=per_run_dir / f"low_branch_mask_analysis_{run.run_slug}.png",
        dpi=dpi,
    )
    if not ok:
        messages.append(f"{run.run_label}: skipped mask analysis plot; no mask/guide columns.")

    return messages


def pearson_summary_for_run(run: RunData, min_n: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    df = run.data

    for input_col in CORRELATION_INPUTS:
        row: dict[str, object] = {
            "run_tag": run.run_tag,
            "run_label": run.run_label,
            "run_dir": str(run.run_dir),
            "x": input_col,
            "y": CORRELATION_TARGET,
            "n": 0,
            "pearson_r": math.nan,
            "p_value": math.nan,
            "status": "ok",
        }

        missing = [col for col in [input_col, CORRELATION_TARGET] if col not in df.columns]
        if missing:
            row["status"] = "missing columns: " + ", ".join(missing)
            rows.append(row)
            continue

        pair = df[[input_col, CORRELATION_TARGET]].apply(pd.to_numeric, errors="coerce").dropna()
        row["n"] = int(len(pair))
        if len(pair) < min_n:
            row["status"] = f"not enough paired epochs (< {min_n})"
            rows.append(row)
            continue

        if pair[input_col].nunique(dropna=True) < 2 or pair[CORRELATION_TARGET].nunique(dropna=True) < 2:
            row["status"] = "constant input"
            rows.append(row)
            continue

        with warnings.catch_warnings():
            warnings.simplefilter("error", ConstantInputWarning)
            try:
                r_value, p_value = pearsonr(pair[input_col], pair[CORRELATION_TARGET])
            except ConstantInputWarning:
                row["status"] = "constant input"
            else:
                row["pearson_r"] = float(r_value)
                row["p_value"] = float(p_value)

        rows.append(row)

    return pd.DataFrame(rows)


def best_epoch_summary_for_run(run: RunData) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    df = run.data.copy()

    metric_specs: list[tuple[str, str]] = []
    high_col = select_first_existing(df, TOP1_CANDIDATES["High"])
    low_col = select_first_existing(df, TOP1_CANDIDATES["Low"])
    if high_col:
        metric_specs.append((high_col, "max"))
    if low_col:
        metric_specs.append((low_col, "max"))
    metric_specs.extend(
        [
            ("high_wrong_ratio", "min"),
            ("high_wrong_but_union_topk_has_gt", "max"),
            ("candidate_attr_guide_mean", "max"),
            ("fused_nested_mask_mean", "max"),
        ]
    )

    context_cols = [
        col for col in [high_col, low_col] if col
    ] + [
        "high_wrong_ratio",
        "high_wrong_but_raw_topk_has_gt",
        "high_wrong_but_prompt_topk_has_gt",
        "high_wrong_but_union_topk_has_gt",
        "candidate_attr_guide_mean",
        "fused_nested_mask_mean",
    ]
    context_cols = [col for col in context_cols if col in df.columns]

    seen_metrics: set[str] = set()
    for metric, direction in metric_specs:
        if metric in seen_metrics:
            continue
        seen_metrics.add(metric)
        if metric not in df.columns:
            continue

        values = pd.to_numeric(df[metric], errors="coerce")
        if values.dropna().empty:
            continue

        idx = values.idxmax() if direction == "max" else values.idxmin()
        selected = df.loc[idx]
        row: dict[str, object] = {
            "run_tag": run.run_tag,
            "run_label": run.run_label,
            "run_dir": str(run.run_dir),
            "selection_metric": metric,
            "direction": direction,
            "epoch": selected[EPOCH_COL],
            "selection_value": selected[metric],
        }

        for col in context_cols:
            row[col] = selected[col]

        rows.append(row)

    return pd.DataFrame(rows)


def add_best_and_last_values(
    row: dict[str, object],
    df: pd.DataFrame,
    prefix: str,
    col: str | None,
    direction: str,
) -> None:
    """Append best and last non-null values for one metric into a wide row."""
    row[f"{prefix}_column"] = col or ""
    row[f"{prefix}_best_epoch"] = math.nan
    row[f"{prefix}_best_value"] = math.nan
    row[f"{prefix}_last_epoch"] = math.nan
    row[f"{prefix}_last_value"] = math.nan

    if col is None or col not in df.columns:
        return

    values = pd.to_numeric(df[col], errors="coerce").dropna()
    if values.empty:
        return

    best_idx = values.idxmax() if direction == "max" else values.idxmin()
    last_idx = values.index[-1]
    row[f"{prefix}_best_epoch"] = df.loc[best_idx, EPOCH_COL]
    row[f"{prefix}_best_value"] = values.loc[best_idx]
    row[f"{prefix}_last_epoch"] = df.loc[last_idx, EPOCH_COL]
    row[f"{prefix}_last_value"] = values.loc[last_idx]


def build_comparison_summary(runs: list[RunData], all_corr: pd.DataFrame) -> pd.DataFrame:
    """Create a one-row-per-run table for quick cross-experiment comparison."""
    corr_lookup: dict[tuple[str, str], pd.Series] = {}
    if not all_corr.empty:
        for _, corr_row in all_corr.iterrows():
            corr_lookup[(str(corr_row["run_label"]), str(corr_row["x"]))] = corr_row

    rows: list[dict[str, object]] = []
    for run in runs:
        df = run.data
        row: dict[str, object] = {
            "run_tag": run.run_tag,
            "run_label": run.run_label,
            "run_dir": str(run.run_dir),
            "num_epochs": int(df[EPOCH_COL].nunique()),
            "first_epoch": df[EPOCH_COL].min(),
            "last_epoch": df[EPOCH_COL].max(),
            "source_files": ";".join(str(path) for path in run.source_files),
        }

        metric_plan = [
            ("high_top1", select_first_existing(df, TOP1_CANDIDATES["High"]), "max"),
            ("low_top1", select_first_existing(df, TOP1_CANDIDATES["Low"]), "max"),
            ("high_wrong_ratio", "high_wrong_ratio", "min"),
            ("raw_topk_coverage", select_first_existing(df, COVERAGE_CANDIDATES["Raw"]), "max"),
            ("prompt_topk_coverage", select_first_existing(df, COVERAGE_CANDIDATES["Prompt"]), "max"),
            ("union_topk_coverage", select_first_existing(df, COVERAGE_CANDIDATES["Union"]), "max"),
            ("candidate_attr_guide_mean", "candidate_attr_guide_mean", "max"),
            ("fused_nested_mask_mean", "fused_nested_mask_mean", "max"),
        ]
        for prefix, col, direction in metric_plan:
            add_best_and_last_values(row, df, prefix, col, direction)

        for input_col in CORRELATION_INPUTS:
            corr_row = corr_lookup.get((run.run_label, input_col))
            corr_prefix = input_col.replace("_mean", "")
            row[f"{corr_prefix}_pearson_r"] = math.nan
            row[f"{corr_prefix}_pearson_p_value"] = math.nan
            row[f"{corr_prefix}_pearson_n"] = 0
            row[f"{corr_prefix}_pearson_status"] = "missing"
            if corr_row is not None:
                row[f"{corr_prefix}_pearson_r"] = corr_row.get("pearson_r", math.nan)
                row[f"{corr_prefix}_pearson_p_value"] = corr_row.get("p_value", math.nan)
                row[f"{corr_prefix}_pearson_n"] = corr_row.get("n", 0)
                row[f"{corr_prefix}_pearson_status"] = corr_row.get("status", "unknown")

        rows.append(row)

    return pd.DataFrame(rows)


def write_per_run_tables(
    run: RunData,
    per_run_dir: Path,
    min_pearson_n: int,
    write_merged_csv: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_run_dir.mkdir(parents=True, exist_ok=True)

    corr_df = pearson_summary_for_run(run, min_pearson_n)
    best_df = best_epoch_summary_for_run(run)

    corr_df.to_csv(per_run_dir / f"correlation_summary_{run.run_slug}.csv", index=False)
    best_df.to_csv(per_run_dir / f"best_epoch_summary_{run.run_slug}.csv", index=False)

    if write_merged_csv:
        merged = run.data.copy()
        merged.insert(0, "run_label", run.run_label)
        merged.insert(0, "run_tag", run.run_tag)
        merged.to_csv(per_run_dir / f"merged_metrics_{run.run_slug}.csv", index=False)

    return corr_df, best_df


def collect_summary_lines(
    runs: list[RunData],
    metric_groups: dict[str, list[str]],
) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for run in runs:
        for metric_label, candidates in metric_groups.items():
            col = select_first_existing(run.data, candidates)
            if col is None:
                continue

            part = run.data[[EPOCH_COL, col]].copy()
            part[col] = pd.to_numeric(part[col], errors="coerce")
            part = part.dropna(subset=[col])
            if part.empty:
                continue

            part = part.rename(columns={col: "value"})
            part["run_label"] = run.run_label
            part["run_tag"] = run.run_tag
            part["metric"] = metric_label
            part["source_column"] = col
            rows.append(part)

    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def plot_summary_lineplot(
    data: pd.DataFrame,
    title: str,
    y_label: str,
    output_path: Path,
    dpi: int,
    style_by_metric: bool = True,
) -> bool:
    if data.empty:
        return False

    fig, ax = plt.subplots(figsize=(11, 6))
    style = "metric" if style_by_metric and data["metric"].nunique() > 1 else None
    sns.lineplot(
        data=data,
        x=EPOCH_COL,
        y="value",
        hue="run_label",
        style=style,
        marker=False,
        ax=ax,
    )
    set_common_axes(ax, title, y_label)
    ax.legend(title=None, bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0)
    save_figure(fig, output_path, dpi)
    return True


def plot_mask_summary(runs: list[RunData], summary_dir: Path, dpi: int) -> bool:
    mask_data = collect_summary_lines(
        runs,
        {
            "Candidate Attr Guide": ["candidate_attr_guide_mean"],
            "Fused Nested Mask": ["fused_nested_mask_mean"],
        },
    )
    if mask_data.empty:
        return False

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), sharex=True)
    for ax, metric in zip(axes, ["Candidate Attr Guide", "Fused Nested Mask"]):
        sub = mask_data[mask_data["metric"] == metric]
        if sub.empty:
            ax.set_visible(False)
            continue
        sns.lineplot(data=sub, x=EPOCH_COL, y="value", hue="run_label", marker=False, ax=ax)
        set_common_axes(ax, metric, "Mean Value")
        if ax.get_legend() is not None:
            ax.get_legend().remove()

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, title=None, bbox_to_anchor=(1.02, 0.95), loc="upper left")
    fig.suptitle("Mask Metrics vs Epoch")
    save_figure(fig, summary_dir / "summary_low_branch_mask_analysis.png", dpi)
    return True


def plot_best_metric_comparison(comparison: pd.DataFrame, summary_dir: Path, dpi: int) -> bool:
    """Plot compact bar charts for the most useful best-epoch comparisons."""
    metric_specs = [
        ("high_top1_best_value", "Best High Top1 Accuracy (%)"),
        ("union_topk_coverage_best_value", "Best Union Top-k Coverage (%)"),
    ]
    available = [
        (col, title)
        for col, title in metric_specs
        if col in comparison.columns and pd.to_numeric(comparison[col], errors="coerce").notna().any()
    ]
    if not available:
        return False

    fig, axes = plt.subplots(len(available), 1, figsize=(12, 4.2 * len(available)), squeeze=False)
    for ax, (col, title) in zip(axes.ravel(), available):
        plot_df = comparison[["run_label", col]].copy()
        plot_df[col] = pd.to_numeric(plot_df[col], errors="coerce")
        plot_df = plot_df.dropna(subset=[col]).sort_values(col, ascending=False)
        sns.barplot(data=plot_df, x="run_label", y=col, ax=ax, color="#4C72B0")
        ax.set_title(title)
        ax.set_xlabel("Run")
        ax.set_ylabel(title)
        ax.tick_params(axis="x", rotation=45)
        ax.grid(True, axis="y", alpha=0.25)

    save_figure(fig, summary_dir / "summary_best_metric_comparison.png", dpi)
    return True


def write_summary_outputs(
    runs: list[RunData],
    summary_dir: Path,
    all_corr: pd.DataFrame,
    all_best: pd.DataFrame,
    manifest: pd.DataFrame,
    dpi: int,
) -> list[str]:
    summary_dir.mkdir(parents=True, exist_ok=True)
    messages: list[str] = []

    manifest.to_csv(summary_dir / "analysis_manifest.csv", index=False)
    all_corr.to_csv(summary_dir / "all_correlation_summary.csv", index=False)
    all_best.to_csv(summary_dir / "all_best_epoch_summary.csv", index=False)
    comparison = build_comparison_summary(runs, all_corr)
    comparison.to_csv(summary_dir / "experiment_comparison_summary.csv", index=False)

    top1_data = collect_summary_lines(runs, TOP1_CANDIDATES)
    if not plot_summary_lineplot(
        data=top1_data,
        title="Top1 Accuracy vs Epoch",
        y_label="Top1 Accuracy (%)",
        output_path=summary_dir / "summary_top1_acc_vs_epoch.png",
        dpi=dpi,
        style_by_metric=True,
    ):
        messages.append("Skipped summary top1 plot; no supported top1 columns.")

    coverage_data = collect_summary_lines(runs, COVERAGE_CANDIDATES)
    if not plot_summary_lineplot(
        data=coverage_data,
        title="Top-k Coverage vs Epoch",
        y_label="Coverage (%)",
        output_path=summary_dir / "summary_topk_coverage_vs_epoch.png",
        dpi=dpi,
        style_by_metric=True,
    ):
        messages.append("Skipped summary top-k coverage plot; no supported coverage columns.")

    if not plot_mask_summary(runs, summary_dir, dpi):
        messages.append("Skipped summary mask plot; no mask/guide columns.")

    if not plot_best_metric_comparison(comparison, summary_dir, dpi):
        messages.append("Skipped best metric comparison plot; no supported best metrics.")

    if not all_corr.empty and "pearson_r" in all_corr.columns:
        ok_corr = all_corr[all_corr["status"].eq("ok")].copy()
        if not ok_corr.empty:
            fig, ax = plt.subplots(figsize=(11, 5.8))
            sns.barplot(data=ok_corr, x="run_label", y="pearson_r", hue="x", ax=ax)
            ax.axhline(0.0, color="black", linewidth=0.8)
            ax.set_title("Pearson Correlation Summary")
            ax.set_xlabel("Run")
            ax.set_ylabel(f"Pearson r vs {CORRELATION_TARGET}")
            ax.tick_params(axis="x", rotation=45)
            ax.legend(title=None)
            save_figure(fig, summary_dir / "summary_pearson_correlation.png", dpi)

    return messages


def build_manifest(runs: list[RunData], parent_dir: Path) -> pd.DataFrame:
    rows = []
    for run in runs:
        rows.append(
            {
                "run_tag": run.run_tag,
                "run_label": run.run_label,
                "run_slug": run.run_slug,
                "run_dir": str(run.run_dir),
                "relative_run_dir": str(safe_relative(run.run_dir, parent_dir)),
                "num_epochs": int(run.data[EPOCH_COL].nunique()),
                "source_files": ";".join(str(path) for path in run.source_files),
                "columns": ";".join(run.data.columns),
                "supported_columns": ";".join(supported_metric_columns(run.data)),
            }
        )
    return pd.DataFrame(rows)


def write_warnings(output_dir: Path, messages: list[str]) -> None:
    if not messages:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    warning_path = output_dir / "analysis_warnings.txt"
    warning_path.write_text("\n".join(messages) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    import_analysis_dependencies()

    parent_dir = args.parent_dir.resolve()
    output_dir = args.output_dir.resolve()
    per_run_dir = output_dir / "per_run"
    summary_dir = output_dir / "summary"

    if not parent_dir.exists():
        raise FileNotFoundError(f"Parent directory does not exist: {parent_dir}")

    sns.set_theme(style="whitegrid", context="notebook")

    metric_files = find_metric_files(parent_dir, output_dir, args.include_txt_stats)
    if not metric_files:
        raise RuntimeError(f"No CSV/stat files found under {parent_dir}")

    runs, messages = build_runs(parent_dir, metric_files, args.label_depth)
    if not runs:
        raise RuntimeError("Metric files were found, but none contained a usable epoch column.")

    all_corr_parts: list[pd.DataFrame] = []
    all_best_parts: list[pd.DataFrame] = []

    for run in runs:
        messages.extend(plot_per_run_figures(run, per_run_dir, args.dpi))
        corr_df, best_df = write_per_run_tables(
            run=run,
            per_run_dir=per_run_dir,
            min_pearson_n=args.min_pearson_n,
            write_merged_csv=args.write_merged_csv,
        )
        all_corr_parts.append(corr_df)
        all_best_parts.append(best_df)

    all_corr = pd.concat(all_corr_parts, ignore_index=True) if all_corr_parts else pd.DataFrame()
    all_best = pd.concat(all_best_parts, ignore_index=True) if all_best_parts else pd.DataFrame()
    manifest = build_manifest(runs, parent_dir)

    messages.extend(
        write_summary_outputs(
            runs=runs,
            summary_dir=summary_dir,
            all_corr=all_corr,
            all_best=all_best,
            manifest=manifest,
            dpi=args.dpi,
        )
    )
    write_warnings(output_dir, messages)

    print(f"Analyzed {len(runs)} run(s).")
    print(f"Per-run outputs: {per_run_dir}")
    print(f"Summary outputs: {summary_dir}")
    if messages:
        print(f"Warnings: {output_dir / 'analysis_warnings.txt'}")


if __name__ == "__main__":
    main()

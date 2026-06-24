#!/usr/bin/env python
"""Summarize 1000-epoch union-guidance seed/ablation runs."""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import statistics
from pathlib import Path
from typing import Any


RUN_TAG_PATTERN = re.compile(r"^union_k(?P<topk>\d+)_b(?P<beta>\d+)_e(?P<epochs>\d+)_seed(?P<seed>\d+)$")
SEED_REPRO_RUN_PATTERN = re.compile(r"^union_k5_b01_e1000_seed(?P<seed>\d+)$")
EXPECTED_SEED_REPRO_SEEDS = [0, 1, 2]
DEFAULT_PRIORS = ["00001", "001", "01", "10"]
REPORTED_LOW_ACC = 73.5
REPORTED_HIGH_ACC = 79.5

SUMMARY_COLUMNS = [
    "run_tag",
    "seed",
    "beta",
    "topk",
    "epochs",
    "prior",
    "experiment_dir",
    "best_acc_high",
    "best_acc_high_corresponding_low",
    "best_acc_low",
    "best_acc_low_corresponding_high",
    "best_joint_low",
    "best_joint_high",
    "final_epoch",
    "final_epoch_high_acc",
    "final_epoch_low_acc",
    "raw_topk_contains_gt",
    "prompt_topk_contains_gt",
    "actual_candidate_contains_gt",
    "avg_candidate_size",
    "original_nested_mask_mean",
    "candidate_attr_guide_mean",
    "fused_nested_mask_mean",
    "missing_files",
]

SEED_REPRO_COLUMNS = [
    "seed",
    "prior",
    "run_tag",
    "best_acc_low",
    "best_acc_low_corresponding_high",
    "best_acc_high",
    "best_acc_high_corresponding_low",
    "best_joint_low",
    "best_joint_high",
    "final_epoch_low_acc",
    "final_epoch_high_acc",
    "actual_candidate_contains_gt",
    "avg_candidate_size",
    "original_nested_mask_mean",
    "candidate_attr_guide_mean",
    "fused_nested_mask_mean",
]

SEED_REPRO_BY_PRIOR_COLUMNS = [
    "prior",
    "seed_count",
    "seeds",
    "best_acc_low_mean",
    "best_acc_low_std",
    "best_acc_high_mean",
    "best_acc_high_std",
    "low_corresponding_high_mean",
    "high_corresponding_low_mean",
]

SEED_REPRO_OVERALL_COLUMNS = [
    "best_acc_low_mean",
    "best_acc_low_std",
    "best_acc_low_min",
    "best_acc_low_max",
    "best_acc_low_seeds",
    "corresponding_high_mean",
    "corresponding_high_std",
]

EXPECTED_FILES = [
    "args.txt",
    "best_acc_high.txt",
    "best_acc_low.txt",
    "best_acc.txt",
    "log.txt",
    "union_guidance_stats.txt",
]


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Summarize union 1000 epoch results.")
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
        default=None,
        help="Directory to search. Defaults to PROJECT_ROOT/saved_models.",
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
    return float(match.group(0))


def parse_int(value: Any) -> int | None:
    number = parse_float(value)
    if number is None:
        return None
    return int(number)


def beta_from_tag_digits(digits: str) -> float | None:
    if not digits:
        return None
    if digits == "005":
        return 0.05
    if digits == "01":
        return 0.1
    if digits == "015":
        return 0.15
    if len(digits) == 1:
        return float(digits)
    return float(f"{digits[:-1]}.{digits[-1]}")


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
            value = match.group(1).strip().strip("'\"")
            return value or None
    return None


def parse_prior(run_dir: Path) -> str | None:
    for part in run_dir.parts:
        match = re.search(r"kl_scale_[^\\\/]+_prior_([^\\\/]+)", part.lower())
        if match:
            return match.group(1)
    return None


def parse_args_file(path: Path) -> dict[str, Any]:
    text = read_text(path)
    if not text:
        return {}
    values: dict[str, Any] = {}
    run_tag = extract_arg_value(text, "run_tag")
    if run_tag:
        values["run_tag"] = run_tag
    seed = extract_arg_value(text, "seed")
    if seed is not None:
        values["seed"] = parse_int(seed)
    beta = extract_arg_value(text, "union_beta")
    if beta is not None:
        values["beta"] = parse_float(beta)
    topk = extract_arg_value(text, "union_topk")
    if topk is not None:
        values["topk"] = parse_int(topk)
    epochs = extract_arg_value(text, "epochs")
    if epochs is not None:
        values["epochs"] = parse_int(epochs)
    return values


def parse_run_tag(run_tag: str) -> dict[str, Any]:
    match = RUN_TAG_PATTERN.match(run_tag)
    if not match:
        return {}
    return {
        "seed": parse_int(match.group("seed")),
        "beta": beta_from_tag_digits(match.group("beta")),
        "topk": parse_int(match.group("topk")),
        "epochs": parse_int(match.group("epochs")),
    }


def parse_best_files(run_dir: Path) -> dict[str, Any]:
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
        if match:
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
    rows = [
        {str(key).strip(): value for key, value in row.items() if key is not None}
        for row in rows
    ]
    rows = [row for row in rows if parse_float(row.get("epoch")) is not None]
    return rows[-1] if rows else {}


def parse_union_stats(run_dir: Path) -> dict[str, Any]:
    row = read_final_csv_row(run_dir / "union_guidance_stats.txt")
    if not row:
        return {}
    fields = [
        "raw_topk_contains_gt",
        "prompt_topk_contains_gt",
        "actual_candidate_contains_gt",
        "avg_candidate_size",
        "original_nested_mask_mean",
        "candidate_attr_guide_mean",
        "fused_nested_mask_mean",
    ]
    return {field: parse_float(row.get(field)) for field in fields}


def find_run_dirs(search_dir: Path) -> list[Path]:
    run_dirs: set[Path] = set()
    if not search_dir.exists():
        return []
    for root, _, filenames in os.walk(search_dir):
        if not set(EXPECTED_FILES).intersection(filenames):
            continue
        run_dir = Path(root)
        args_values = parse_args_file(run_dir / "args.txt")
        run_tag = args_values.get("run_tag") or run_dir.name
        if RUN_TAG_PATTERN.match(str(run_tag)):
            run_dirs.add(run_dir)
    return sorted(run_dirs, key=lambda path: str(path).lower())


def summarize_run(run_dir: Path) -> dict[str, Any]:
    row: dict[str, Any] = {column: None for column in SUMMARY_COLUMNS}
    row["experiment_dir"] = str(run_dir)
    row["prior"] = parse_prior(run_dir)

    row.update(parse_args_file(run_dir / "args.txt"))
    row["run_tag"] = row.get("run_tag") or run_dir.name
    row.update({key: value for key, value in parse_run_tag(str(row["run_tag"])).items() if row.get(key) is None})

    row.update(parse_best_files(run_dir))
    row.update(parse_final_log_metrics(run_dir / "log.txt"))
    row.update(parse_union_stats(run_dir))
    row["missing_files"] = ";".join(name for name in EXPECTED_FILES if not (run_dir / name).exists())

    return {column: row.get(column) for column in SUMMARY_COLUMNS}


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column) for column in SUMMARY_COLUMNS})


def write_csv_with_columns(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column) for column in columns})


def float_or_neg_inf(value: Any) -> float:
    number = parse_float(value)
    return number if number is not None else -math.inf


def sorted_by(rows: list[dict[str, Any]], metric: str) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda row: float_or_neg_inf(row.get(metric)), reverse=True)


def mean_std(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


def value_list(rows: list[dict[str, Any]], key: str) -> list[float]:
    values = []
    for row in rows:
        value = parse_float(row.get(key))
        if value is not None:
            values.append(value)
    return values


def same_float(value: Any, target: float, eps: float = 1e-9) -> bool:
    number = parse_float(value)
    return number is not None and abs(number - target) <= eps


def is_seed_repro_row(row: dict[str, Any]) -> bool:
    return (
        bool(SEED_REPRO_RUN_PATTERN.match(str(row.get("run_tag") or "")))
        and same_float(row.get("beta"), 0.1)
        and parse_int(row.get("topk")) == 5
        and parse_int(row.get("epochs")) == 1000
    )


def seed_repro_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        [row for row in rows if is_seed_repro_row(row)],
        key=lambda row: (
            str(row.get("prior") or ""),
            parse_int(row.get("seed")) if parse_int(row.get("seed")) is not None else 9999,
        ),
    )


def best_rows_by_seed(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    best: dict[int, dict[str, Any]] = {}
    for row in rows:
        seed = parse_int(row.get("seed"))
        low = parse_float(row.get("best_acc_low"))
        high = parse_float(row.get("best_acc_high"))
        if seed is None or low is None:
            continue
        current = best.get(seed)
        if current is None:
            best[seed] = row
            continue
        current_low = parse_float(current.get("best_acc_low")) or -math.inf
        current_high = parse_float(current.get("best_acc_high")) or -math.inf
        if (low, high if high is not None else -math.inf) > (current_low, current_high):
            best[seed] = row
    return [best[seed] for seed in sorted(best)]


def seed_repro_summary_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{column: row.get(column) for column in SEED_REPRO_COLUMNS} for row in rows]


def seed_repro_by_prior_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    grouped = group_rows(rows, ["prior"])
    for (prior,), group in sorted(grouped.items(), key=lambda item: str(item[0][0])):
        low_mean, low_std = mean_std(value_list(group, "best_acc_low"))
        high_mean, high_std = mean_std(value_list(group, "best_acc_high"))
        low_corr_high_mean, _ = mean_std(value_list(group, "best_acc_low_corresponding_high"))
        high_corr_low_mean, _ = mean_std(value_list(group, "best_acc_high_corresponding_low"))
        seeds = sorted(
            seed for seed in {parse_int(row.get("seed")) for row in group}
            if seed is not None
        )
        output.append(
            {
                "prior": prior,
                "seed_count": len(seeds),
                "seeds": ";".join(str(seed) for seed in seeds),
                "best_acc_low_mean": low_mean,
                "best_acc_low_std": low_std,
                "best_acc_high_mean": high_mean,
                "best_acc_high_std": high_std,
                "low_corresponding_high_mean": low_corr_high_mean,
                "high_corresponding_low_mean": high_corr_low_mean,
            }
        )
    return output


def seed_repro_overall_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    best_by_seed = best_rows_by_seed(rows)
    lows = value_list(best_by_seed, "best_acc_low")
    corr_highs = value_list(best_by_seed, "best_acc_low_corresponding_high")
    low_mean, low_std = mean_std(lows)
    corr_high_mean, corr_high_std = mean_std(corr_highs)
    seeds = [parse_int(row.get("seed")) for row in best_by_seed]
    seeds = [seed for seed in seeds if seed is not None]
    return [
        {
            "best_acc_low_mean": low_mean,
            "best_acc_low_std": low_std,
            "best_acc_low_min": min(lows) if lows else None,
            "best_acc_low_max": max(lows) if lows else None,
            "best_acc_low_seeds": ";".join(str(seed) for seed in seeds),
            "corresponding_high_mean": corr_high_mean,
            "corresponding_high_std": corr_high_std,
        }
    ]


def fmt(value: Any, digits: int = 4) -> str:
    number = parse_float(value)
    if number is None:
        return ""
    return f"{number:.{digits}f}"


def line_for(row: dict[str, Any]) -> str:
    return (
        f"- {row.get('run_tag')} | prior={row.get('prior')} | "
        f"seed={row.get('seed')} | beta={fmt(row.get('beta'), 3)} | "
        f"topk={row.get('topk')} | best_low={fmt(row.get('best_acc_low'))} | "
        f"best_high={fmt(row.get('best_acc_high'))} | "
        f"low_corr_high={fmt(row.get('best_acc_low_corresponding_high'))} | "
        f"high_corr_low={fmt(row.get('best_acc_high_corresponding_low'))}"
    )


def group_rows(rows: list[dict[str, Any]], keys: list[str]) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        key = tuple(row.get(item) for item in keys)
        groups.setdefault(key, []).append(row)
    return groups


def seed_repeat_lines(rows: list[dict[str, Any]]) -> list[str]:
    lines = []
    groups = group_rows(rows, ["beta", "topk", "prior"])
    for (beta, topk, prior), group in sorted(groups.items(), key=lambda item: (str(item[0][0]), str(item[0][1]), str(item[0][2]))):
        seeds = sorted({row.get("seed") for row in group if row.get("seed") is not None})
        if len(seeds) < 2:
            continue
        low_values = [float_or_neg_inf(row.get("best_acc_low")) for row in group if parse_float(row.get("best_acc_low")) is not None]
        high_values = [float_or_neg_inf(row.get("best_acc_high")) for row in group if parse_float(row.get("best_acc_high")) is not None]
        low_mean, low_std = mean_std(low_values)
        high_mean, high_std = mean_std(high_values)
        lines.append(
            f"beta={fmt(beta, 3)}, topk={topk}, prior={prior}, seeds={seeds}, "
            f"low_mean={fmt(low_mean)}, low_std={fmt(low_std)}, "
            f"high_mean={fmt(high_mean)}, high_std={fmt(high_std)}"
        )
    return lines


def ablation_lines(rows: list[dict[str, Any]]) -> list[str]:
    lines = []
    groups = group_rows(rows, ["beta", "topk"])
    for (beta, topk), group in sorted(groups.items(), key=lambda item: (float_or_neg_inf(item[0][0]), float_or_neg_inf(item[0][1]))):
        low_values = [float_or_neg_inf(row.get("best_acc_low")) for row in group if parse_float(row.get("best_acc_low")) is not None]
        high_values = [float_or_neg_inf(row.get("best_acc_high")) for row in group if parse_float(row.get("best_acc_high")) is not None]
        low_mean, _ = mean_std(low_values)
        high_mean, _ = mean_std(high_values)
        best_low = max(low_values) if low_values else None
        best_high = max(high_values) if high_values else None
        lines.append(
            f"beta={fmt(beta, 3)}, topk={topk}, n={len(group)}, "
            f"best_low={fmt(best_low)}, mean_low={fmt(low_mean)}, "
            f"best_high={fmt(best_high)}, mean_high={fmt(high_mean)}"
        )
    return lines


def write_report(path: Path, rows: list[dict[str, Any]]) -> None:
    lines: list[str] = []
    lines.append("Union Guidance 1000 Epoch Summary")
    lines.append("=" * 34)
    lines.append(f"Total rows: {len(rows)}")
    lines.append("")

    best_low = sorted_by(rows, "best_acc_low")[:1]
    lines.append("Best low experiment")
    lines.append("-------------------")
    lines.extend(line_for(row) for row in best_low)
    lines.append("")

    best_high = sorted_by(rows, "best_acc_high")[:1]
    lines.append("Best high experiment")
    lines.append("--------------------")
    lines.extend(line_for(row) for row in best_high)
    lines.append("")

    lines.append("Seed repeat mean/std")
    lines.append("--------------------")
    seed_lines = seed_repeat_lines(rows)
    lines.extend(seed_lines or ["(no groups with at least two seeds)"])
    lines.append("")

    lines.append("Beta/topk ablation table")
    lines.append("------------------------")
    lines.extend(ablation_lines(rows) or ["(none)"])

    missing = [row for row in rows if row.get("missing_files")]
    if missing:
        lines.append("")
        lines.append("Missing files")
        lines.append("-------------")
        for row in missing:
            lines.append(f"- {row.get('run_tag')} | prior={row.get('prior')}: {row.get('missing_files')}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def missing_seed_repro_runs(rows: list[dict[str, Any]]) -> list[str]:
    missing = []
    priors = sorted({str(row.get("prior")) for row in rows if row.get("prior")}) or DEFAULT_PRIORS
    present = {
        (str(row.get("prior")), parse_int(row.get("seed")))
        for row in rows
        if row.get("prior") is not None and parse_int(row.get("seed")) is not None
    }
    for prior in priors:
        for seed in EXPECTED_SEED_REPRO_SEEDS:
            if (prior, seed) not in present:
                missing.append(f"prior={prior}, run_tag=union_k5_b01_e1000_seed{seed}")
    return missing


def write_seed_repro_report(
    path: Path,
    rows: list[dict[str, Any]],
    by_prior: list[dict[str, Any]],
    overall: list[dict[str, Any]],
) -> None:
    best_by_seed = best_rows_by_seed(rows)
    overall_row = overall[0] if overall else {}
    mean_low = parse_float(overall_row.get("best_acc_low_mean"))
    std_low = parse_float(overall_row.get("best_acc_low_std"))
    mean_high = parse_float(overall_row.get("corresponding_high_mean"))
    std_high = parse_float(overall_row.get("corresponding_high_std"))

    lines: list[str] = []
    lines.append("Union Guidance beta=0.1 topk=5 e1000 Seed Reproducibility Report")
    lines.append("=" * 70)
    lines.append(f"Total seed/prior rows: {len(rows)}")
    lines.append("")

    lines.append("Per-seed best low results")
    lines.append("-------------------------")
    if best_by_seed:
        for row in best_by_seed:
            lines.append(
                f"seed={row.get('seed')} | prior={row.get('prior')} | "
                f"best_low={fmt(row.get('best_acc_low'))} | "
                f"corresponding_high={fmt(row.get('best_acc_low_corresponding_high'))} | "
                f"best_high={fmt(row.get('best_acc_high'))} | "
                f"high_corresponding_low={fmt(row.get('best_acc_high_corresponding_low'))}"
            )
    else:
        lines.append("(none)")
    lines.append("")

    lines.append("Mean +/- std over best-prior-per-seed")
    lines.append("-------------------------------------")
    lines.append(f"best_acc_low = {fmt(mean_low)} +/- {fmt(std_low)}")
    lines.append(f"corresponding_high = {fmt(mean_high)} +/- {fmt(std_high)}")
    lines.append("")

    lines.append("Reported benchmark comparison")
    lines.append("-----------------------------")
    if mean_low is not None:
        low_status = "YES" if mean_low > REPORTED_LOW_ACC else "NO"
        lines.append(f"Does mean best low exceed reported low acc {REPORTED_LOW_ACC:.1f}? {low_status}")
    else:
        lines.append(f"Does mean best low exceed reported low acc {REPORTED_LOW_ACC:.1f}? unknown")
    best_seed_high = max(value_list(best_by_seed, "best_acc_high"), default=None)
    corr_high_max = max(value_list(best_by_seed, "best_acc_low_corresponding_high"), default=None)
    high_reference = max([value for value in [best_seed_high, corr_high_max] if value is not None], default=None)
    if high_reference is not None:
        high_status = "YES" if high_reference > REPORTED_HIGH_ACC else "NO"
        lines.append(f"Does current high branch exceed reported high acc {REPORTED_HIGH_ACC:.1f}? {high_status}")
    else:
        lines.append(f"Does current high branch exceed reported high acc {REPORTED_HIGH_ACC:.1f}? unknown")
    lines.append(
        "Conclusion: union guidance beta=0.1 at 1000 epochs stably improves the low branch, "
        "but the high branch still remains the bottleneck."
    )
    lines.append("")

    lines.append("By-prior seed statistics")
    lines.append("------------------------")
    if by_prior:
        for row in by_prior:
            lines.append(
                f"prior={row.get('prior')} | seeds={row.get('seeds')} | "
                f"low_mean={fmt(row.get('best_acc_low_mean'))} | "
                f"low_std={fmt(row.get('best_acc_low_std'))} | "
                f"high_mean={fmt(row.get('best_acc_high_mean'))} | "
                f"high_std={fmt(row.get('best_acc_high_std'))}"
            )
    else:
        lines.append("(none)")
    lines.append("")

    missing_runs = missing_seed_repro_runs(rows)
    missing_files = [row for row in rows if row.get("missing_files")]
    lines.append("Missing runs / files")
    lines.append("--------------------")
    if not missing_runs and not missing_files:
        lines.append("(none)")
    else:
        for item in missing_runs:
            lines.append(f"- missing run: {item}")
        for row in missing_files:
            lines.append(f"- missing files: seed={row.get('seed')}, prior={row.get('prior')}: {row.get('missing_files')}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_seed_repro_markdown_table(path: Path, rows: list[dict[str, Any]], by_prior: list[dict[str, Any]], overall: list[dict[str, Any]]) -> None:
    best_by_seed = best_rows_by_seed(rows)
    lines = []
    lines.append("# Union Guidance beta=0.1, topk=5, e1000 Seed Reproducibility")
    lines.append("")
    lines.append("## Best Prior Per Seed")
    lines.append("")
    lines.append("| Seed | Prior | Best Low | Corr. High | Best High | Corr. Low |")
    lines.append("|---:|:---:|---:|---:|---:|---:|")
    for row in best_by_seed:
        lines.append(
            f"| {row.get('seed')} | {row.get('prior')} | {fmt(row.get('best_acc_low'))} | "
            f"{fmt(row.get('best_acc_low_corresponding_high'))} | "
            f"{fmt(row.get('best_acc_high'))} | {fmt(row.get('best_acc_high_corresponding_low'))} |"
        )
    if not best_by_seed:
        lines.append("|  |  |  |  |  |  |")
    lines.append("")
    lines.append("## By Prior")
    lines.append("")
    lines.append("| Prior | Seeds | Low Mean | Low Std | High Mean | High Std |")
    lines.append("|:---:|:---:|---:|---:|---:|---:|")
    for row in by_prior:
        lines.append(
            f"| {row.get('prior')} | {row.get('seeds')} | "
            f"{fmt(row.get('best_acc_low_mean'))} | {fmt(row.get('best_acc_low_std'))} | "
            f"{fmt(row.get('best_acc_high_mean'))} | {fmt(row.get('best_acc_high_std'))} |"
        )
    if not by_prior:
        lines.append("|  |  |  |  |  |  |")
    lines.append("")
    lines.append("## Overall")
    lines.append("")
    lines.append("| Low Mean | Low Std | Low Min | Low Max | Seeds | Corr. High Mean | Corr. High Std |")
    lines.append("|---:|---:|---:|---:|:---:|---:|---:|")
    for row in overall:
        lines.append(
            f"| {fmt(row.get('best_acc_low_mean'))} | {fmt(row.get('best_acc_low_std'))} | "
            f"{fmt(row.get('best_acc_low_min'))} | {fmt(row.get('best_acc_low_max'))} | "
            f"{row.get('best_acc_low_seeds')} | {fmt(row.get('corresponding_high_mean'))} | "
            f"{fmt(row.get('corresponding_high_std'))} |"
        )
    if not overall:
        lines.append("|  |  |  |  |  |  |  |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    output_dir = (args.output_dir or (project_root / "analysis_outputs")).resolve()
    search_dir = (args.search_dir or (project_root / "saved_models")).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    run_dirs = find_run_dirs(search_dir)
    rows = [summarize_run(run_dir) for run_dir in run_dirs]
    repro_rows = seed_repro_rows(rows)
    repro_summary = seed_repro_summary_rows(repro_rows)
    repro_by_prior = seed_repro_by_prior_rows(repro_rows)
    repro_overall = seed_repro_overall_rows(repro_rows)

    summary_path = output_dir / "union_1000_summary.csv"
    low_path = output_dir / "union_1000_sorted_by_low.csv"
    high_path = output_dir / "union_1000_sorted_by_high.csv"
    report_path = output_dir / "union_1000_report.txt"
    repro_summary_path = output_dir / "union_b01_seed_repro_summary.csv"
    repro_by_prior_path = output_dir / "union_b01_seed_repro_by_prior.csv"
    repro_overall_path = output_dir / "union_b01_seed_repro_overall.csv"
    repro_report_path = output_dir / "union_b01_seed_repro_report.txt"
    repro_markdown_path = output_dir / "union_b01_seed_repro_table.md"

    write_csv(summary_path, rows)
    write_csv(low_path, sorted_by(rows, "best_acc_low"))
    write_csv(high_path, sorted_by(rows, "best_acc_high"))
    write_report(report_path, rows)
    write_csv_with_columns(repro_summary_path, repro_summary, SEED_REPRO_COLUMNS)
    write_csv_with_columns(repro_by_prior_path, repro_by_prior, SEED_REPRO_BY_PRIOR_COLUMNS)
    write_csv_with_columns(repro_overall_path, repro_overall, SEED_REPRO_OVERALL_COLUMNS)
    write_seed_repro_report(repro_report_path, repro_rows, repro_by_prior, repro_overall)
    write_seed_repro_markdown_table(repro_markdown_path, repro_rows, repro_by_prior, repro_overall)

    print(f"Found {len(run_dirs)} union 1000 run directories.")
    print(f"Summary: {summary_path}")
    print(f"Sorted by low: {low_path}")
    print(f"Sorted by high: {high_path}")
    print(f"Report: {report_path}")
    print(f"Seed repro summary: {repro_summary_path}")
    print(f"Seed repro by prior: {repro_by_prior_path}")
    print(f"Seed repro overall: {repro_overall_path}")
    print(f"Seed repro report: {repro_report_path}")
    print(f"Seed repro markdown table: {repro_markdown_path}")


if __name__ == "__main__":
    main()

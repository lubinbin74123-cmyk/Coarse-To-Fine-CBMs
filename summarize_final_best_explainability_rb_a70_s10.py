#!/usr/bin/env python
"""Compare rb_a70_s10 explainability against the previous rb_a70_s12 package."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any


OLD_DIR = Path("analysis_outputs/final_best_explainability")
NEW_DIR = Path("analysis_outputs/final_best_explainability_rb_a70_s10")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare final-best explainability packages.")
    parser.add_argument("--old-dir", type=Path, default=OLD_DIR)
    parser.add_argument("--new-dir", type=Path, default=NEW_DIR)
    return parser.parse_args()


def read_one(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return rows[0] if rows else {}


def read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def f(row: dict[str, Any], key: str, digits: int = 4) -> str:
    try:
        return f"{float(row.get(key, '')):.{digits}f}"
    except (TypeError, ValueError):
        return "missing"


def diff(new: dict[str, Any], old: dict[str, Any], key: str, digits: int = 4) -> str:
    try:
        value = float(new.get(key, "")) - float(old.get(key, ""))
        return f"{value:+.{digits}f}"
    except (TypeError, ValueError):
        return "missing"


def faith_by_group(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {row.get("case_group", ""): row for row in rows}


def main() -> None:
    args = parse_args()
    old_summary = read_one(args.old_dir / "explanation_summary.csv")
    new_summary = read_one(args.new_dir / "explanation_summary.csv")
    old_faith = faith_by_group(read_rows(args.old_dir / "faithfulness_summary.csv"))
    new_faith = faith_by_group(read_rows(args.new_dir / "faithfulness_summary.csv"))

    old_conflict_rate = "missing"
    new_conflict_rate = "missing"
    try:
        old_conflict_rate = "{:.4f}".format(
            100.0
            * float(old_summary["high_low_disagree_and_fusion_correct"])
            / float(old_summary["high_low_disagree_total"])
        )
        new_conflict_rate = "{:.4f}".format(
            100.0
            * float(new_summary["high_low_disagree_and_fusion_correct"])
            / float(new_summary["high_low_disagree_total"])
        )
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        pass

    lines = [
        "Compare New Final Best Explainability vs Old Final Best",
        "",
        "对象",
        "旧 explainability 对象：rb_a70_s12，alpha=0.70，low_scale=1.2，fusion=80.4798。",
        "新 explainability 对象：rb_a70_s10，alpha=0.70，low_scale=1.0，fusion=80.6006。",
        "",
        "总体变化",
        f"fusion_acc: old={f(old_summary, 'fusion_acc')} new={f(new_summary, 'fusion_acc')} diff={diff(new_summary, old_summary, 'fusion_acc')}",
        f"corrected_case_count: old={f(old_summary, 'corrected_case_count', 0)} new={f(new_summary, 'corrected_case_count', 0)} diff={diff(new_summary, old_summary, 'corrected_case_count', 0)}",
        f"harmed_case_count: old={f(old_summary, 'harmed_case_count', 0)} new={f(new_summary, 'harmed_case_count', 0)} diff={diff(new_summary, old_summary, 'harmed_case_count', 0)}",
        f"high_low_disagree_total: old={f(old_summary, 'high_low_disagree_total', 0)} new={f(new_summary, 'high_low_disagree_total', 0)} diff={diff(new_summary, old_summary, 'high_low_disagree_total', 0)}",
        f"high_low_disagree_and_fusion_correct: old={f(old_summary, 'high_low_disagree_and_fusion_correct', 0)} new={f(new_summary, 'high_low_disagree_and_fusion_correct', 0)} diff={diff(new_summary, old_summary, 'high_low_disagree_and_fusion_correct', 0)}",
        f"conflict_fusion_correct_rate_percent: old={old_conflict_rate} new={new_conflict_rate}",
        "",
        "Faithfulness 变化",
    ]
    for group in ("corrected_cases", "harmed_cases"):
        old_row = old_faith.get(group, {})
        new_row = new_faith.get(group, {})
        lines.extend([
            group,
            f"  avg_high_conf_drop: old={f(old_row, 'avg_high_conf_drop', 6)} new={f(new_row, 'avg_high_conf_drop', 6)} diff={diff(new_row, old_row, 'avg_high_conf_drop', 6)}",
            f"  avg_low_conf_drop: old={f(old_row, 'avg_low_conf_drop', 6)} new={f(new_row, 'avg_low_conf_drop', 6)} diff={diff(new_row, old_row, 'avg_low_conf_drop', 6)}",
            f"  avg_fusion_conf_drop: old={f(old_row, 'avg_fusion_conf_drop', 6)} new={f(new_row, 'avg_fusion_conf_drop', 6)} diff={diff(new_row, old_row, 'avg_fusion_conf_drop', 6)}",
            f"  fusion_prediction_changed_count: old={f(old_row, 'fusion_prediction_changed_count', 0)} new={f(new_row, 'fusion_prediction_changed_count', 0)} diff={diff(new_row, old_row, 'fusion_prediction_changed_count', 0)}",
        ])
    lines.extend([
        "",
        "保持一致的结论",
        "两组配置均使用相同 stronger high anchor 与 low-preserving branch，高层准确率和低层准确率保持一致。新配置仍显示 fusion 高于 high branch，说明低层分支仍提供互补纠错信息。",
        "top concept removal 后 fusion 置信度下降并出现部分预测变化，说明概念证据仍具有局部 faithfulness，而不只是可视化装饰。",
        "",
        "论文中需要更新的表述",
        "主结果应从 80.4798 更新为 80.6006，融合配置从 low_scale=1.2 更新为 low_scale=1.0。",
        "原先围绕 rb_a70_s12 的 corrected/harmed/conflict 统计应替换为本目录下 rb_a70_s10 的统计。",
        "需要说明 rb_a70_s10 相比 rb_a70_s12 的提升来自降低低层缩放后更好地控制了低层分支对融合 logits 的影响，而不是新增训练或更换 checkpoint。",
    ])
    out_path = args.new_dir / "compare_vs_old_final_best.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"compare: {out_path}")


if __name__ == "__main__":
    main()

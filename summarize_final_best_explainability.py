#!/usr/bin/env python
"""Create formal Chinese reports for the final-best explainability package."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize final-best explainability.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("analysis_outputs/final_best_explainability"),
    )
    parser.add_argument("--run-tag", default="rb_a70_s12")
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--low-scale", type=float, default=1.2)
    parser.add_argument("--config-name", default="p2")
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def value(row: dict[str, Any], key: str, digits: int = 4) -> str:
    raw = row.get(key, "missing")
    try:
        return f"{float(raw):.{digits}f}"
    except (TypeError, ValueError):
        return "missing"


def integer(row: dict[str, Any], key: str) -> str:
    raw = row.get(key, "missing")
    try:
        return str(int(float(raw)))
    except (TypeError, ValueError):
        return "missing"


def pct(count: str, total: str) -> str:
    try:
        return f"{100.0 * int(count) / int(total):.4f}%"
    except (TypeError, ValueError, ZeroDivisionError):
        return "missing"


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    summary_rows = read_rows(output_dir / "explanation_summary.csv")
    faith_rows = read_rows(output_dir / "faithfulness_summary.csv")
    summary = summary_rows[0] if summary_rows else {}
    total = integer(summary, "total_samples")
    corrected = integer(summary, "corrected_case_count")
    harmed = integer(summary, "harmed_case_count")
    disagree = integer(summary, "high_low_disagree_total")
    disagree_correct = integer(summary, "high_low_disagree_and_fusion_correct")

    report = [
        "Final Best Explainability Report",
        "",
        "一、总体表现",
        (
            "本分析严格采用 final best 配置，即 stronger high anchor（hX）、"
            "current low-preserving branch 以及 {} 固定融合参数 "
            "run_tag={}、alpha={:.2f}、low_scale={:.1f}。共评估 {} 个样本，高层、低层和融合分支"
            "的 Top-1 准确率分别为 {}%、{}% 和 {}%。"
        ).format(
            args.config_name,
            args.run_tag,
            args.alpha,
            args.low_scale,
            total,
            value(summary, "high_acc"),
            value(summary, "low_acc"),
            value(summary, "fusion_acc"),
        ),
        "",
        "二、纠正与损害",
        (
            "融合纠正高层错误 {} 个，占全部样本的 {}；同时使高层原本正确的"
            "样本发生错误 {} 个，占全部样本的 {}。该净效应解释了融合结果为何"
            "能够超过 stronger high anchor，也说明 fixed-weight post-hoc fusion "
            "仍存在低层证据干扰正确高层判断的风险。"
        ).format(corrected, pct(corrected, total), harmed, pct(harmed, total)),
        "",
        "三、高低层冲突",
        (
            "高、低层预测不一致的样本共有 {} 个，其中融合预测正确 {} 个，"
            "对应冲突样本正确率为 {}。冲突区域是 low-preserving branch 发挥"
            "互补作用和产生负面干扰的共同来源，因此是解释 final best 决策机制"
            "时最具信息量的样本子集。"
        ).format(disagree, disagree_correct, pct(disagree_correct, disagree)),
        "",
        "四、分支作用证据",
        (
            "高层分支在预测正确和错误时的平均置信度分别为 {} 和 {}；低层分支"
            "对应数值为 {} 和 {}。结合高层准确率高于低层、融合仍能纠正部分高层"
            "错误的结果，现有统计支持“high anchor 决定主要性能上限，low branch "
            "提供互补纠错”的解释。该结论限定于当前 final best 检查点与验证集。"
        ).format(
            value(summary, "avg_high_conf_when_correct"),
            value(summary, "avg_high_conf_when_wrong"),
            value(summary, "avg_low_conf_when_correct"),
            value(summary, "avg_low_conf_when_wrong"),
        ),
        "",
        "五、解释边界",
        (
            "高层 mask 与 nested mask 是概念维度门控，而非像素级空间定位；"
            "低层分支保留 4×4 patch 空间结构。案例图据此分别展示概念掩码"
            "和门控后的低层空间证据，即 |low similarity × low mask| 在概念维的"
            "最大响应，避免将非空间证据误解为空间注意图。"
        ),
    ]
    (output_dir / "explanation_report.txt").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )

    faith_by_group = {row.get("case_group", ""): row for row in faith_rows}
    faith_report = [
        "Final Best Explanation Faithfulness Report",
        "",
        "干预方式：top concept removal。",
        (
            "对 corrected_cases 与 harmed_cases 各选取最多 20 个代表样本，移除对"
            "原始 fusion 获胜类别正向贡献最大的高层概念和低层概念，并重新计算两个分类头"
            "及当前 final-best 融合输出。该干预直接发生在概念瓶颈处，不涉及训练或参数更新。"
        ),
        "",
    ]
    for group in ("corrected_cases", "harmed_cases"):
        row = faith_by_group.get(group, {})
        faith_report.extend([
            group,
            "  样本数：{}".format(integer(row, "sample_count")),
            "  平均 high confidence drop：{}".format(value(row, "avg_high_conf_drop", 6)),
            "  平均 low confidence drop：{}".format(value(row, "avg_low_conf_drop", 6)),
            "  平均 fusion confidence drop：{}".format(value(row, "avg_fusion_conf_drop", 6)),
            "  high prediction changed：{}".format(integer(row, "high_prediction_changed_count")),
            "  low prediction changed：{}".format(integer(row, "low_prediction_changed_count")),
            "  fusion prediction changed：{}".format(integer(row, "fusion_prediction_changed_count")),
            "",
        ])
    faith_report.extend([
        "解释：confidence drop 均针对原始 fusion 获胜类别计算。若移除最重要概念后",
        "相应分支或融合对该类别的置信度下降，或预测类别发生变化，",
        "则说明导出的概念证据与模型决策具有干预层面的关联，而不仅是事后可视化。",
        "该检查属于局部、最小 faithfulness 分析，不等价于对全部概念解释性质的完整证明。",
    ])
    (output_dir / "faithfulness_report.txt").write_text(
        "\n".join(faith_report) + "\n", encoding="utf-8"
    )

    required = [
        "per_sample_predictions.csv",
        "per_sample_evidence.csv",
        "explanation_summary.csv",
        "explanation_report.txt",
        "per_class_gain.csv",
        "corrected_cases/manifest.csv",
        "harmed_cases/manifest.csv",
        "stable_cases/manifest.csv",
        "faithfulness_summary.csv",
        "faithfulness_report.txt",
    ]
    status_lines = ["Final Best Explainability Output Status", ""]
    for relative in required:
        path = output_dir / relative
        status_lines.append(f"{relative}: {'generated' if path.exists() else 'missing'}")
    visual_count = len(list((output_dir / "visual_cases").rglob("*.png")))
    status_lines.append(f"visual_cases_png_count: {visual_count}")
    (output_dir / "output_status.txt").write_text(
        "\n".join(status_lines) + "\n", encoding="utf-8"
    )
    print(f"reports: {output_dir}")


if __name__ == "__main__":
    main()

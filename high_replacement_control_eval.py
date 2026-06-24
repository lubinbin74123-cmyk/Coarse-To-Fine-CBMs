#!/usr/bin/env python
"""Output-dir wrapper for the high replacement control eval."""

from __future__ import annotations

from pathlib import Path

from cross_checkpoint_fusion_eval import evaluate, parse_args


def main() -> None:
    args = parse_args()
    if len(args.run_tag) >= 20:
        raise ValueError("run_tag must be shorter than 20 characters.")

    output_dir = Path("analysis_outputs") / "high_replacement_control" / args.run_tag
    print(f"output_dir: {output_dir}")
    metrics = evaluate(args, output_dir)

    cross_log = output_dir / "log_eval_cross_ckpt.txt"
    control_log = output_dir / "log_eval_high_replacement.txt"
    if cross_log.exists():
        cross_log.replace(control_log)

    print(
        "Done. high={:.4f} low={:.4f} fusion={:.4f} top5={:.4f}".format(
            metrics["high_top1_acc"],
            metrics["low_top1_acc"],
            metrics["fusion_top1_acc"],
            metrics["fusion_top5_acc"],
        )
    )


if __name__ == "__main__":
    main()

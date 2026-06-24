#!/usr/bin/env python
"""Detailed casebook analysis for the new best cross-checkpoint fusion pair."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

import analyze_best_cross_ckpt_cases as base


HIGH_CKPT = (
    Path("saved_models") / "cub" / "ViT-B_16" / "Raw" / "cub_max" / "mask_True_tied"
    / "adam_0005_multiplier_5_0" / "kl_scale_00001_prior_10"
    / "fg_a02" / "fg_low_only" / "checkpoint_best_high.pth.tar"
)
LOW_CKPT = (
    Path("saved_models") / "cub" / "ViT-B_16" / "Raw" / "cub_max" / "mask_True_tied"
    / "adam_0005_multiplier_5_0" / "kl_scale_00001_prior_01" / "epoch100"
    / "union_experiments" / "union_guidance" / "mode_union" / "topk_5" / "beta_01"
    / "lp_w005_s30_lw11_s0" / "checkpoint_best.pth.tar"
)
OUTPUT_DIR = Path("analysis_outputs") / "new_best_cross_ckpt_casebook"


def safe_save_case_image(row: dict[str, Any], out_path: Path, plt: Any, image_module: Any) -> bool:
    image_path = row.get("image_id_or_path")
    if not image_path or not Path(str(image_path)).exists() or plt is None or image_module is None:
        return False
    fig = None
    try:
        img = image_module.open(str(image_path)).convert("RGB")
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.imshow(img)
        ax.axis("off")
        title = (
            f"idx {row['sample_index']} | gt {row['gt_name']}\n"
            f"H {row['high_name']} ({float(row['high_conf']):.2f}) | "
            f"L {row['low_name']} ({float(row['low_conf']):.2f})\n"
            f"F {row['fusion_name']} ({float(row['fusion_conf']):.2f})"
        )
        ax.set_title(title, fontsize=8)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(out_path, dpi=160)
        return True
    except Exception:
        return False
    finally:
        if fig is not None:
            plt.close(fig)


def safe_save_vector_heatmap(values: np.ndarray, out_path: Path, title: str, plt: Any) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(out_path.with_suffix(".csv"), values.reshape(1, -1), delimiter=",")
    np.save(out_path.with_suffix(".npy"), values)
    if plt is None:
        return
    fig = None
    try:
        fig, ax = plt.subplots(figsize=(8, 1.8))
        ax.imshow(values.reshape(1, -1), aspect="auto", cmap="viridis")
        ax.set_yticks([])
        ax.set_title(title, fontsize=8)
        fig.tight_layout()
        fig.savefig(out_path.with_suffix(".png"), dpi=160)
    except Exception:
        return
    finally:
        if fig is not None:
            plt.close(fig)


def safe_save_spatial_heatmap(values: np.ndarray, out_path: Path, title: str, plt: Any) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(out_path.with_suffix(".csv"), values, delimiter=",")
    np.save(out_path.with_suffix(".npy"), values)
    if plt is None:
        return
    fig = None
    try:
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(values, cmap="magma")
        ax.set_title(title, fontsize=8)
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(out_path.with_suffix(".png"), dpi=160)
    except Exception:
        return
    finally:
        if fig is not None:
            plt.close(fig)


def safe_plot_outputs(
    output_dir: Path,
    per_sample: list[dict[str, Any]],
    per_class: list[dict[str, Any]],
) -> None:
    plt = base.optional_matplotlib()
    if plt is None:
        return

    top10 = per_class[:10]
    bottom10 = per_class[-10:]
    for filename, rows in [
        ("class_gain_bar_top10.png", top10),
        ("class_gain_bar_bottom10.png", bottom10),
    ]:
        if not rows:
            continue
        fig = None
        try:
            fig, ax = plt.subplots(figsize=(9, 4))
            labels = [str(row["class_name"])[:28] for row in rows]
            gains = [float(row["fusion_gain_vs_high"]) for row in rows]
            ax.bar(range(len(rows)), gains)
            ax.set_xticks(range(len(rows)))
            ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
            ax.set_ylabel("Fusion gain vs high")
            fig.tight_layout()
            fig.savefig(output_dir / filename, dpi=180)
        except Exception:
            pass
        finally:
            if fig is not None:
                plt.close(fig)

    fig = None
    try:
        xs = [float(row["high_conf"]) for row in per_sample]
        ys = [float(row["low_conf"]) for row in per_sample]
        colors = []
        for row in per_sample:
            if row["high_wrong_fusion_correct"]:
                colors.append("tab:green")
            elif row["fusion_hurts_high"]:
                colors.append("tab:red")
            else:
                colors.append("tab:gray")
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.scatter(xs, ys, c=colors, s=10, alpha=0.7)
        ax.set_xlabel("high_conf")
        ax.set_ylabel("low_conf")
        ax.set_title("Confidence: high vs low")
        fig.tight_layout()
        fig.savefig(output_dir / "confidence_scatter_high_vs_low.png", dpi=180)
    except Exception:
        pass
    finally:
        if fig is not None:
            plt.close(fig)

    fig = None
    try:
        labels = ["high wrong fusion correct", "high correct fusion wrong", "other"]
        values = [
            sum(1 for row in per_sample if row["high_wrong_fusion_correct"]),
            sum(1 for row in per_sample if row["fusion_hurts_high"]),
            sum(
                1
                for row in per_sample
                if not row["high_wrong_fusion_correct"] and not row["fusion_hurts_high"]
            ),
        ]
        if sum(values) > 0:
            fig, ax = plt.subplots(figsize=(5, 5))
            ax.pie(values, labels=labels, autopct="%1.1f%%")
            fig.tight_layout()
            fig.savefig(output_dir / "correction_pattern_pie.png", dpi=180)
    except Exception:
        pass
    finally:
        if fig is not None:
            plt.close(fig)


def patch_safe_plotting() -> None:
    base.save_case_image = safe_save_case_image
    base.save_vector_heatmap = safe_save_vector_heatmap
    base.save_spatial_heatmap = safe_save_spatial_heatmap
    base.plot_outputs = safe_plot_outputs


def main() -> None:
    patch_safe_plotting()
    args = base.parse_args()
    args.high_checkpoint = HIGH_CKPT
    args.low_checkpoint = LOW_CKPT
    args.fusion_alpha = 0.70
    args.low_scale = 1.20
    args.run_tag = "best80_casebook"
    args.output_dir = OUTPUT_DIR
    base.analyze(args)
    print(f"output_dir: {args.output_dir}")


if __name__ == "__main__":
    main()

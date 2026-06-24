#!/usr/bin/env python
"""Detailed casebook analysis for the best cross-checkpoint fusion pair."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cross_checkpoint_fusion_eval import (
    build_models,
    compute_union_nested_mask,
    load_branch_weights,
    load_text_features,
    load_union_text_features,
    metric_to_float,
    prior_tag_to_float,
)
from data_utils import get_concept_indicators, get_concepts, get_loaders
from utils import accuracy


HIGH_CKPT = (
    Path("saved_models") / "cub" / "ViT-B_16" / "Raw" / "cub_max" / "mask_True_tied"
    / "adam_0005_multiplier_5_0" / "kl_scale_00001_prior_10" / "epoch100"
    / "union_experiments" / "union_guidance" / "mode_union" / "topk_5" / "beta_01"
    / "lp_w003_s30_lw12_s0" / "checkpoint_best.pth.tar"
)
LOW_CKPT = (
    Path("saved_models") / "cub" / "ViT-B_16" / "Raw" / "cub_max" / "mask_True_tied"
    / "adam_0005_multiplier_5_0" / "kl_scale_00001_prior_01" / "epoch100"
    / "union_experiments" / "union_guidance" / "mode_union" / "topk_5" / "beta_01"
    / "lp_w005_s30_lw11_s0" / "checkpoint_best.pth.tar"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze best cross-checkpoint fusion cases.")
    parser.add_argument("--dataset", type=str, default="cub")
    parser.add_argument("--clip_version", type=str, default="ViT-B/16")
    parser.add_argument("--concept_name", type=str, default="cub")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--high_checkpoint", type=Path, default=HIGH_CKPT)
    parser.add_argument("--low_checkpoint", type=Path, default=LOW_CKPT)
    parser.add_argument("--high_prior", type=str, default="10")
    parser.add_argument("--low_prior", type=str, default="01")
    parser.add_argument("--high_text_mode", type=str, default="raw", choices=["raw", "prompt", "dual"])
    parser.add_argument("--union_topk", type=int, default=5)
    parser.add_argument("--union_beta", type=float, default=0.1)
    parser.add_argument("--union_guidance_mode", type=str, default="union")
    parser.add_argument("--union_prompt_template", type=str, default="a photo of a bird called {}")
    parser.add_argument("--fusion_alpha", type=float, default=0.65)
    parser.add_argument("--low_scale", type=float, default=1.0)
    parser.add_argument("--run_tag", type=str, default="best_casebook")
    parser.add_argument("--save_dir", type=str, default="saved_models")
    parser.add_argument("--patch_size", type=int, nargs=2, default=[4, 4])
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("analysis_outputs") / "best_cross_ckpt_casebook",
    )
    parser.add_argument("--top-k-concepts", type=int, default=8)
    parser.add_argument("--case-limit", type=int, default=20)
    parser.add_argument("--mask-vis-limit", type=int, default=10)
    return parser.parse_args()


def optional_matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        return plt
    except Exception:
        return None


def optional_pil():
    try:
        from PIL import Image

        return Image
    except Exception:
        return None


def get_val_image_paths(dataset: str) -> list[str]:
    if dataset != "cub":
        return []
    try:
        from torchvision import datasets

        ds = datasets.ImageFolder(str(Path("data") / "CUB" / "val"))
        return [path for path, _ in ds.samples]
    except Exception:
        return []


def class_name(classes: list[str], index: int) -> str:
    return classes[index] if 0 <= index < len(classes) else str(index)


def top2_info(logits: torch.Tensor, names: list[str]) -> tuple[list[int], list[str], list[float]]:
    top2 = logits.topk(2, dim=1)
    second_idx = top2.indices[:, 1].detach().cpu().tolist()
    second_names = [class_name(names, int(idx)) for idx in second_idx]
    margins = (top2.values[:, 0] - top2.values[:, 1]).detach().cpu().tolist()
    return second_idx, second_names, [float(v) for v in margins]


def concept_topk(scores: torch.Tensor, names: list[str], top_k: int) -> tuple[list[str], list[float]]:
    k = min(top_k, scores.numel())
    vals, inds = scores.topk(k)
    out_names = [names[int(i)] if int(i) < len(names) else str(int(i)) for i in inds.detach().cpu()]
    out_vals = [float(v) for v in vals.detach().cpu()]
    return out_names, out_vals


def join_list(values: list[Any]) -> str:
    return "|".join(str(v) for v in values)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def save_case_image(row: dict[str, Any], out_path: Path, plt: Any, image_module: Any) -> bool:
    image_path = row.get("image_id_or_path")
    if not image_path or not Path(str(image_path)).exists() or plt is None or image_module is None:
        return False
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
        plt.close(fig)
        return True
    except Exception:
        return False


def save_vector_heatmap(values: np.ndarray, out_path: Path, title: str, plt: Any) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(out_path.with_suffix(".csv"), values.reshape(1, -1), delimiter=",")
    np.save(out_path.with_suffix(".npy"), values)
    if plt is None:
        return
    try:
        fig, ax = plt.subplots(figsize=(8, 1.8))
        ax.imshow(values.reshape(1, -1), aspect="auto", cmap="viridis")
        ax.set_yticks([])
        ax.set_title(title, fontsize=8)
        fig.tight_layout()
        fig.savefig(out_path.with_suffix(".png"), dpi=160)
        plt.close(fig)
    except Exception:
        pass


def save_spatial_heatmap(values: np.ndarray, out_path: Path, title: str, plt: Any) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(out_path.with_suffix(".csv"), values, delimiter=",")
    np.save(out_path.with_suffix(".npy"), values)
    if plt is None:
        return
    try:
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(values, cmap="magma")
        ax.set_title(title, fontsize=8)
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(out_path.with_suffix(".png"), dpi=160)
        plt.close(fig)
    except Exception:
        pass


def plot_outputs(output_dir: Path, per_sample: list[dict[str, Any]], per_class: list[dict[str, Any]]) -> None:
    plt = optional_matplotlib()
    if plt is None:
        return

    try:
        top10 = per_class[:10]
        bottom10 = per_class[-10:]
        for filename, rows in [
            ("class_gain_bar_top10.png", top10),
            ("class_gain_bar_bottom10.png", bottom10),
        ]:
            if not rows:
                continue
            fig, ax = plt.subplots(figsize=(9, 4))
            labels = [str(row["class_name"])[:28] for row in rows]
            gains = [float(row["fusion_gain_vs_high"]) for row in rows]
            ax.bar(range(len(rows)), gains)
            ax.set_xticks(range(len(rows)))
            ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
            ax.set_ylabel("Fusion gain vs high")
            fig.tight_layout()
            fig.savefig(output_dir / filename, dpi=180)
            plt.close(fig)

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
        plt.close(fig)

        labels = ["high wrong fusion correct", "high correct fusion wrong", "other"]
        values = [
            sum(1 for row in per_sample if row["high_wrong_fusion_correct"]),
            sum(1 for row in per_sample if row["fusion_hurts_high"]),
            sum(1 for row in per_sample if not row["high_wrong_fusion_correct"] and not row["fusion_hurts_high"]),
        ]
        if sum(values) > 0:
            fig, ax = plt.subplots(figsize=(5, 5))
            ax.pie(values, labels=labels, autopct="%1.1f%%")
            fig.tight_layout()
            fig.savefig(output_dir / "correction_pattern_pie.png", dpi=180)
            plt.close(fig)
    except Exception:
        return


def analyze(args: argparse.Namespace) -> None:
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    args.compute_similarities = False
    args.patchify = True
    args.low_level_only = False
    args.discovery = True
    args.only_images = False
    args.tie_indicators = True
    args.use_test = False
    args.reduction = "max"

    _, val_loader, classes = get_loaders(args, batch_size=args.batch_size, dual_data=True, use_test=False)
    image_paths = get_val_image_paths(args.dataset)
    high_concepts = get_concepts(args.concept_name, False)
    low_concepts = get_concepts(args.concept_name, True)
    binary_inds = get_concept_indicators(args.concept_name).to(device)
    high_text, low_text = load_text_features(args, device)
    raw_union_text, prompt_union_text = load_union_text_features(args, device)

    models = build_models(
        len(high_concepts),
        len(low_concepts),
        len(classes),
        prior_tag_to_float(args.high_prior),
        prior_tag_to_float(args.low_prior),
        device,
    )
    load_branch_weights(
        args.high_checkpoint,
        args.low_checkpoint,
        models[0],
        models[1],
        models[2],
        models[3],
        models[4],
        models[5],
        device,
    )
    (
        high_path_classifier,
        high_path_discoverer,
        _low_path_high_classifier,
        low_path_high_discoverer,
        low_path_classifier,
        low_path_discoverer,
    ) = models
    for model in models:
        model.eval()

    high_text = high_text / (high_text.norm(dim=-1, keepdim=True) + 1e-8)
    low_text = low_text / (low_text.norm(dim=-1, keepdim=True) + 1e-8)

    per_sample: list[dict[str, Any]] = []
    per_concepts: list[dict[str, Any]] = []
    masks_for_vis: dict[int, dict[str, np.ndarray]] = {}
    sample_index = 0

    with torch.no_grad():
        for batch_idx, data in enumerate(val_loader):
            whole_images = data[0].to(device, non_blocking=True)
            labels = data[1].type(torch.LongTensor).to(device, non_blocking=True)
            patches = data[2].to(device, non_blocking=True)

            whole_features = whole_images / (whole_images.norm(dim=-1, keepdim=True) + 1e-8)
            high_similarity = whole_features @ high_text.T
            high_path_mask, _ = high_path_discoverer(whole_images, probs_only=True)
            high_logits = high_path_classifier(high_similarity, high_path_mask)

            low_path_high_mask, _ = low_path_high_discoverer(whole_images, probs_only=True)
            original_nested_mask = low_path_high_mask @ binary_inds / binary_inds.shape[0]
            nested_mask_flat = compute_union_nested_mask(
                args,
                whole_images,
                labels,
                original_nested_mask,
                binary_inds,
                raw_union_text,
                prompt_union_text,
            )
            nested_mask = nested_mask_flat.view(nested_mask_flat.shape[0], 1, 1, nested_mask_flat.shape[-1])

            low_features = patches / (patches.norm(dim=-1, keepdim=True) + 1e-8)
            low_similarity = low_features @ low_text.T
            low_mask_raw, _ = low_path_discoverer(patches, probs_only=True)
            low_mask = low_mask_raw * nested_mask
            low_logits_patch = low_path_classifier(low_similarity, low_mask)
            low_logits = torch.amax(low_logits_patch, dim=[1, 2])

            fusion_logits = (
                args.fusion_alpha * high_logits
                + (1.0 - args.fusion_alpha) * args.low_scale * low_logits
            )

            high_probs = torch.softmax(high_logits, dim=1)
            low_probs = torch.softmax(low_logits, dim=1)
            fusion_probs = torch.softmax(fusion_logits, dim=1)
            high_conf, high_pred = high_probs.max(dim=1)
            low_conf, low_pred = low_probs.max(dim=1)
            fusion_conf, fusion_pred = fusion_probs.max(dim=1)
            _, high_top2_names, high_margins = top2_info(high_logits, classes)
            _, low_top2_names, low_margins = top2_info(low_logits, classes)

            high_concept_scores = high_similarity * high_path_mask
            low_concept_scores = (low_similarity * low_mask).amax(dim=[1, 2])

            for i in range(labels.shape[0]):
                gt = int(labels[i].item())
                hp = int(high_pred[i].item())
                lp = int(low_pred[i].item())
                fp = int(fusion_pred[i].item())
                high_correct = hp == gt
                low_correct = lp == gt
                fusion_correct = fp == gt
                image_path = image_paths[sample_index] if sample_index < len(image_paths) else ""

                row = {
                    "sample_index": sample_index,
                    "image_id_or_path": image_path,
                    "gt_label": gt,
                    "gt_name": class_name(classes, gt),
                    "high_pred": hp,
                    "high_name": class_name(classes, hp),
                    "high_conf": float(high_conf[i].item()),
                    "low_pred": lp,
                    "low_name": class_name(classes, lp),
                    "low_conf": float(low_conf[i].item()),
                    "fusion_pred": fp,
                    "fusion_name": class_name(classes, fp),
                    "fusion_conf": float(fusion_conf[i].item()),
                    "high_correct": high_correct,
                    "low_correct": low_correct,
                    "fusion_correct": fusion_correct,
                    "high_wrong_low_correct": (not high_correct) and low_correct,
                    "high_wrong_fusion_correct": (not high_correct) and fusion_correct,
                    "fusion_hurts_high": high_correct and (not fusion_correct),
                    "high_top2_name": high_top2_names[i],
                    "high_margin_top1_top2": high_margins[i],
                    "low_top2_name": low_top2_names[i],
                    "low_margin_top1_top2": low_margins[i],
                    "high_low_agree": hp == lp,
                    "high_low_same_as_gt": hp == lp == gt,
                }
                per_sample.append(row)

                top_high_names, top_high_scores = concept_topk(
                    high_concept_scores[i].detach().cpu(), high_concepts, args.top_k_concepts)
                top_low_names, top_low_scores = concept_topk(
                    low_concept_scores[i].detach().cpu(), low_concepts, args.top_k_concepts)
                per_concepts.append({
                    "sample_index": sample_index,
                    "top_high_concept_names": join_list(top_high_names),
                    "top_high_concept_scores": join_list([f"{v:.6f}" for v in top_high_scores]),
                    "top_low_concept_names": join_list(top_low_names),
                    "top_low_concept_scores": join_list([f"{v:.6f}" for v in top_low_scores]),
                    "mean_high_mask": float(high_path_mask[i].mean().item()),
                    "mean_nested_mask": float(nested_mask_flat[i].mean().item()),
                    "mean_low_mask": float(low_mask[i].mean().item()),
                })

                if row["high_wrong_fusion_correct"] and len(masks_for_vis) < args.mask_vis_limit:
                    masks_for_vis[sample_index] = {
                        "high_path_mask": high_path_mask[i].detach().cpu().numpy(),
                        "nested_mask": nested_mask_flat[i].detach().cpu().numpy(),
                        "low_mask_spatial": low_mask[i].detach().cpu().numpy().mean(axis=-1),
                    }
                sample_index += 1

            print(f"Analyzed batch {batch_idx + 1}/{len(val_loader)}")

    write_csv(output_dir / "per_sample_predictions.csv", per_sample, [
        "sample_index", "image_id_or_path", "gt_label", "gt_name",
        "high_pred", "high_name", "high_conf", "low_pred", "low_name", "low_conf",
        "fusion_pred", "fusion_name", "fusion_conf", "high_correct", "low_correct",
        "fusion_correct", "high_wrong_low_correct", "high_wrong_fusion_correct",
        "fusion_hurts_high", "high_top2_name", "high_margin_top1_top2",
        "low_top2_name", "low_margin_top1_top2", "high_low_agree", "high_low_same_as_gt",
    ])
    write_csv(output_dir / "per_sample_concepts.csv", per_concepts, [
        "sample_index", "top_high_concept_names", "top_high_concept_scores",
        "top_low_concept_names", "top_low_concept_scores",
        "mean_high_mask", "mean_nested_mask", "mean_low_mask",
    ])

    write_error_summaries(output_dir, per_sample, classes)
    export_cases(output_dir, per_sample, args.case_limit)
    export_mask_vis(output_dir, masks_for_vis)


def write_error_summaries(output_dir: Path, rows: list[dict[str, Any]], classes: list[str]) -> None:
    total = len(rows)
    high_correct = sum(1 for row in rows if row["high_correct"])
    low_correct = sum(1 for row in rows if row["low_correct"])
    fusion_correct = sum(1 for row in rows if row["fusion_correct"])
    high_wrong_low_correct = sum(1 for row in rows if row["high_wrong_low_correct"])
    high_wrong_fusion_correct = sum(1 for row in rows if row["high_wrong_fusion_correct"])
    high_correct_fusion_wrong = sum(1 for row in rows if row["fusion_hurts_high"])
    high_low_disagree = [row for row in rows if not row["high_low_agree"]]
    summary = {
        "total_samples": total,
        "high_acc": 100.0 * high_correct / max(1, total),
        "low_acc": 100.0 * low_correct / max(1, total),
        "fusion_acc": 100.0 * fusion_correct / max(1, total),
        "high_only_correct": sum(1 for row in rows if row["high_correct"] and not row["low_correct"] and not row["fusion_correct"]),
        "low_only_correct": sum(1 for row in rows if row["low_correct"] and not row["high_correct"] and not row["fusion_correct"]),
        "fusion_only_correct": sum(1 for row in rows if row["fusion_correct"] and not row["high_correct"] and not row["low_correct"]),
        "high_wrong_low_correct": high_wrong_low_correct,
        "high_wrong_fusion_correct": high_wrong_fusion_correct,
        "high_correct_fusion_wrong": high_correct_fusion_wrong,
        "high_low_disagree_total": len(high_low_disagree),
        "high_low_disagree_and_low_correct": sum(1 for row in high_low_disagree if row["low_correct"]),
        "high_low_disagree_and_fusion_correct": sum(1 for row in high_low_disagree if row["fusion_correct"]),
        "mean_high_conf_when_high_correct": mean_or_blank([row["high_conf"] for row in rows if row["high_correct"]]),
        "mean_high_conf_when_high_wrong": mean_or_blank([row["high_conf"] for row in rows if not row["high_correct"]]),
        "mean_low_conf_when_low_correct": mean_or_blank([row["low_conf"] for row in rows if row["low_correct"]]),
        "mean_low_conf_when_low_wrong": mean_or_blank([row["low_conf"] for row in rows if not row["low_correct"]]),
    }
    write_csv(output_dir / "error_pattern_summary.csv", [summary], list(summary.keys()))

    lines = ["Best Cross-Checkpoint Error Pattern Report", ""]
    for key, value in summary.items():
        lines.append(f"{key}: {value}")
    (output_dir / "error_pattern_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    per_class = []
    for class_idx, class_label in enumerate(classes):
        cls_rows = [row for row in rows if int(row["gt_label"]) == class_idx]
        n = len(cls_rows)
        if n == 0:
            continue
        high_acc = 100.0 * sum(1 for row in cls_rows if row["high_correct"]) / n
        low_acc = 100.0 * sum(1 for row in cls_rows if row["low_correct"]) / n
        fusion_acc = 100.0 * sum(1 for row in cls_rows if row["fusion_correct"]) / n
        per_class.append({
            "class_index": class_idx,
            "class_name": class_label,
            "num_samples": n,
            "high_acc": high_acc,
            "low_acc": low_acc,
            "fusion_acc": fusion_acc,
            "fusion_gain_vs_high": fusion_acc - high_acc,
        })
    per_class.sort(key=lambda row: float(row["fusion_gain_vs_high"]), reverse=True)
    write_csv(output_dir / "per_class_gain.csv", per_class, [
        "class_index", "class_name", "num_samples",
        "high_acc", "low_acc", "fusion_acc", "fusion_gain_vs_high",
    ])
    plot_outputs(output_dir, rows, per_class)


def mean_or_blank(values: list[float]) -> float | str:
    if not values:
        return ""
    return float(sum(values) / len(values))


def export_cases(output_dir: Path, rows: list[dict[str, Any]], limit: int) -> None:
    plt = optional_matplotlib()
    image_module = optional_pil()
    groups = {
        "corrected_cases": [row for row in rows if row["high_wrong_fusion_correct"]],
        "low_rescue_cases": [row for row in rows if row["high_wrong_low_correct"]],
        "harmed_cases": [row for row in rows if row["fusion_hurts_high"]],
    }
    fields = list(rows[0].keys()) if rows else []
    for group_name, group_rows in groups.items():
        group_dir = output_dir / group_name
        group_dir.mkdir(parents=True, exist_ok=True)
        selected = group_rows[:limit]
        write_csv(group_dir / "manifest.csv", selected, fields)
        for row in selected:
            out_path = group_dir / f"sample_{int(row['sample_index']):05d}.png"
            save_case_image(row, out_path, plt, image_module)


def export_mask_vis(output_dir: Path, masks_for_vis: dict[int, dict[str, np.ndarray]]) -> None:
    plt = optional_matplotlib()
    mask_dir = output_dir / "mask_vis"
    manifest = []
    for sample_index, masks in masks_for_vis.items():
        prefix = mask_dir / f"sample_{sample_index:05d}"
        save_vector_heatmap(masks["high_path_mask"], prefix.with_name(prefix.name + "_high_path_mask"), "high_path_mask", plt)
        save_vector_heatmap(masks["nested_mask"], prefix.with_name(prefix.name + "_nested_mask"), "nested_mask", plt)
        save_spatial_heatmap(masks["low_mask_spatial"], prefix.with_name(prefix.name + "_low_mask_spatial"), "low_mask_spatial", plt)
        manifest.append({
            "sample_index": sample_index,
            "high_path_mask_csv": str(prefix.with_name(prefix.name + "_high_path_mask.csv")),
            "nested_mask_csv": str(prefix.with_name(prefix.name + "_nested_mask.csv")),
            "low_mask_spatial_csv": str(prefix.with_name(prefix.name + "_low_mask_spatial.csv")),
        })
    if manifest:
        write_csv(mask_dir / "manifest.csv", manifest, list(manifest[0].keys()))


def main() -> None:
    args = parse_args()
    analyze(args)
    print(f"output_dir: {args.output_dir}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Explainability analysis for the final hX + current-low + p2 configuration."""

from __future__ import annotations

import argparse
import csv
import os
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
    prior_tag_to_float,
)
from data_utils import get_concept_indicators, get_concepts, get_loaders


HIGH_CKPT = (
    Path("saved_models/cub/ViT-B_16/Raw/cub_max/mask_True_tied")
    / "adam_0005_multiplier_5_0/kl_scale_00001_prior_10"
    / "fg_a02/fg_low_only/checkpoint_best_high.pth.tar"
)
LOW_CKPT = (
    Path("saved_models/cub/ViT-B_16/Raw/cub_max/mask_True_tied")
    / "adam_0005_multiplier_5_0/kl_scale_00001_prior_01/epoch100"
    / "union_experiments/union_guidance/mode_union/topk_5/beta_01"
    / "lp_w005_s30_lw11_s0/checkpoint_best.pth.tar"
)
OUTPUT_DIR = Path("analysis_outputs/final_best_explainability")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze final-best explainability.")
    parser.add_argument("--dataset", default="cub")
    parser.add_argument("--clip_version", default="ViT-B/16")
    parser.add_argument("--concept_name", default="cub")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--high_checkpoint", type=Path, default=HIGH_CKPT)
    parser.add_argument("--low_checkpoint", type=Path, default=LOW_CKPT)
    parser.add_argument("--high_prior", default="10")
    parser.add_argument("--low_prior", default="01")
    parser.add_argument("--high_text_mode", default="raw")
    parser.add_argument("--union_topk", type=int, default=5)
    parser.add_argument("--union_beta", type=float, default=0.1)
    parser.add_argument("--union_guidance_mode", default="union")
    parser.add_argument("--union_prompt_template", default="a photo of a bird called {}")
    parser.add_argument("--fusion_alpha", type=float, default=0.7)
    parser.add_argument("--low_scale", type=float, default=1.2)
    parser.add_argument("--save_dir", default="saved_models")
    parser.add_argument("--patch_size", type=int, nargs=2, default=[4, 4])
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--top-k-concepts", type=int, default=8)
    parser.add_argument("--case-limit", type=int, default=20)
    parser.add_argument("--faithfulness-limit", type=int, default=20)
    return parser.parse_args()


def optional_visual_modules() -> tuple[Any, Any]:
    try:
        mpl_config = Path("batch_logs/final_best_explainability/mplconfig")
        mpl_config.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(mpl_config.resolve())
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from PIL import Image

        plt.rcParams["text.usetex"] = False

        return plt, Image
    except Exception:
        return None, None


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def mean(values: list[float]) -> float | str:
    return float(sum(values) / len(values)) if values else "missing"


def name_at(names: list[str], index: int) -> str:
    return names[index] if 0 <= index < len(names) else str(index)


def joined(values: list[Any]) -> str:
    return "|".join(str(value) for value in values)


def top_concepts(scores: torch.Tensor, names: list[str], k: int) -> tuple[str, str]:
    count = min(k, int(scores.numel()))
    values, indices = scores.topk(count)
    concept_names = [name_at(names, int(index)) for index in indices.detach().cpu().tolist()]
    concept_scores = [f"{float(value):.6f}" for value in values.detach().cpu().tolist()]
    return joined(concept_names), joined(concept_scores)


def get_val_paths() -> list[str]:
    try:
        from torchvision import datasets

        dataset = datasets.ImageFolder(str(Path("data/CUB/val")))
        return [path for path, _ in dataset.samples]
    except Exception:
        return []


def branch_tag(high_pred: int, low_pred: int, fusion_pred: int, gt: int) -> str:
    if high_pred != gt and fusion_pred == gt:
        return "low-rescue"
    if high_pred == gt and fusion_pred != gt:
        return "conflict"
    if fusion_pred == high_pred and high_pred != low_pred:
        return "high-dominant"
    if high_pred != low_pred:
        return "mixed"
    return "agreement"


def select_cases(rows: list[dict[str, Any]], limit: int) -> dict[str, list[dict[str, Any]]]:
    corrected = [row for row in rows if row["high_wrong_fusion_correct"]]
    harmed = [row for row in rows if row["high_correct_fusion_wrong"]]
    stable = [
        row
        for row in rows
        if row["high_correct"] and row["low_correct"] and row["fusion_correct"]
    ]
    corrected.sort(key=lambda row: float(row["fusion_conf"]), reverse=True)
    harmed.sort(key=lambda row: float(row["high_conf"]), reverse=True)
    stable.sort(key=lambda row: float(row["fusion_conf"]), reverse=True)
    return {
        "corrected_cases": corrected[:limit],
        "harmed_cases": harmed[:limit],
        "stable_cases": stable[:limit],
    }


def save_case_figure(
    row: dict[str, Any],
    evidence: dict[str, Any],
    masks: dict[str, np.ndarray],
    output_path: Path,
    plt: Any,
    image_module: Any,
) -> bool:
    if plt is None:
        return False
    fig = None
    try:
        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        image_path = str(row.get("image_id_or_path", ""))
        if image_module is not None and image_path and Path(image_path).exists():
            axes[0, 0].imshow(image_module.open(image_path).convert("RGB"))
        else:
            axes[0, 0].text(0.5, 0.5, "image missing", ha="center", va="center")
        axes[0, 0].axis("off")
        axes[0, 0].set_title(
            "GT: {}\nH: {} ({:.3f})\nL: {} ({:.3f})\nF: {} ({:.3f})".format(
                row["gt_name"],
                row["high_name"],
                float(row["high_conf"]),
                row["low_name"],
                float(row["low_conf"]),
                row["fusion_name"],
                float(row["fusion_conf"]),
            ),
            fontsize=9,
        )
        axes[0, 1].axis("off")
        axes[0, 1].text(
            0.0,
            1.0,
            "Top high concepts\n{}\n\nTop low concepts\n{}".format(
                str(evidence["top_high_concept_names"]).replace("|", "\n"),
                str(evidence["top_low_concept_names"]).replace("|", "\n"),
            ),
            va="top",
            fontsize=8,
        )
        axes[0, 2].imshow(masks["high_mask"].reshape(1, -1), aspect="auto", cmap="viridis")
        axes[0, 2].set_title("High concept mask")
        axes[0, 2].set_yticks([])
        axes[1, 0].imshow(masks["nested_mask"].reshape(1, -1), aspect="auto", cmap="viridis")
        axes[1, 0].set_title("Nested concept mask")
        axes[1, 0].set_yticks([])
        axes[1, 1].imshow(masks["low_spatial_mask"], cmap="magma")
        axes[1, 1].set_title("Low gated spatial evidence")
        axes[1, 1].axis("off")
        axes[1, 2].axis("off")
        axes[1, 2].text(
            0.0,
            1.0,
            "Tag: {}\n\nFusion-class logits\nhigh: {:.4f}\nlow: {:.4f}\nfusion: {:.4f}".format(
                evidence["branch_contribution_tag"],
                float(evidence["winning_class_high_logit"]),
                float(evidence["winning_class_low_logit"]),
                float(evidence["winning_class_fusion_logit"]),
            ),
            va="top",
            fontsize=9,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(output_path, dpi=180)
        return True
    except Exception as exc:
        print(f"visualization_failed sample={row.get('sample_index')}: {exc}")
        return False
    finally:
        if fig is not None:
            plt.close(fig)


def faithfulness_intervention(
    high_activated: torch.Tensor,
    low_activated: torch.Tensor,
    high_logits: torch.Tensor,
    low_logits: torch.Tensor,
    fusion_logits: torch.Tensor,
    high_classifier: Any,
    low_classifier: Any,
    alpha: float,
    low_scale: float,
) -> dict[str, Any]:
    fusion_pred = int(fusion_logits.argmax().item())

    high_contrib = high_activated * high_classifier.W[:, fusion_pred]
    high_index = int(high_contrib.argmax().item())
    high_removed = high_activated.clone()
    high_removed[high_index] = 0.0
    high_new_logits = high_classifier(high_removed.unsqueeze(0)).squeeze(0)

    patch_logits = low_classifier(low_activated)
    winning_patch = int(patch_logits[..., fusion_pred].reshape(-1).argmax().item())
    flat_low = low_activated.reshape(-1, low_activated.shape[-1])
    low_contrib = flat_low[winning_patch] * low_classifier.W[:, fusion_pred]
    low_index = int(low_contrib.argmax().item())
    low_removed = low_activated.clone()
    low_removed[..., low_index] = 0.0
    low_new_logits = low_classifier(low_removed).amax(dim=[0, 1])

    fusion_new_logits = alpha * high_new_logits + (1.0 - alpha) * low_scale * low_new_logits
    high_prob = torch.softmax(high_logits, dim=0)[fusion_pred]
    low_prob = torch.softmax(low_logits, dim=0)[fusion_pred]
    fusion_prob = torch.softmax(fusion_logits, dim=0)[fusion_pred]
    high_new_prob = torch.softmax(high_new_logits, dim=0)[fusion_pred]
    low_new_prob = torch.softmax(low_new_logits, dim=0)[fusion_pred]
    fusion_new_prob = torch.softmax(fusion_new_logits, dim=0)[fusion_pred]
    return {
        "removed_high_concept_index": high_index,
        "removed_low_concept_index": low_index,
        "high_conf_drop": float((high_prob - high_new_prob).item()),
        "low_conf_drop": float((low_prob - low_new_prob).item()),
        "fusion_conf_drop": float((fusion_prob - fusion_new_prob).item()),
        "high_prediction_changed": int(high_new_logits.argmax().item()) != int(high_logits.argmax().item()),
        "low_prediction_changed": int(low_new_logits.argmax().item()) != int(low_logits.argmax().item()),
        "fusion_prediction_changed": int(fusion_new_logits.argmax().item()) != fusion_pred,
    }


def analyze(args: argparse.Namespace) -> None:
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    if not args.high_checkpoint.exists() or not args.low_checkpoint.exists():
        raise FileNotFoundError("Final-best checkpoint missing.")

    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    args.compute_similarities = False
    args.patchify = True
    args.low_level_only = False
    args.discovery = True
    args.only_images = False
    args.tie_indicators = True
    args.use_test = False
    args.reduction = "max"

    _, loader, classes = get_loaders(args, batch_size=args.batch_size, dual_data=True, use_test=False)
    image_paths = get_val_paths()
    high_names = get_concepts(args.concept_name, False)
    low_names = get_concepts(args.concept_name, True)
    binary_inds = get_concept_indicators(args.concept_name).to(device)
    high_text, low_text = load_text_features(args, device)
    raw_union_text, prompt_union_text = load_union_text_features(args, device)
    models = build_models(
        len(high_names),
        len(low_names),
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
    high_classifier, high_discoverer, _, low_high_discoverer, low_classifier, low_discoverer = models
    for model in models:
        model.eval()
    high_text = high_text / (high_text.norm(dim=-1, keepdim=True) + 1e-8)
    low_text = low_text / (low_text.norm(dim=-1, keepdim=True) + 1e-8)

    predictions: list[dict[str, Any]] = []
    evidence_rows: list[dict[str, Any]] = []
    evidence_by_index: dict[int, dict[str, Any]] = {}
    masks_by_index: dict[int, dict[str, np.ndarray]] = {}
    faith_cache: dict[int, dict[str, Any]] = {}
    sample_index = 0

    with torch.no_grad():
        for batch_index, data in enumerate(loader):
            whole = data[0].to(device)
            labels = data[1].long().to(device)
            patches = data[2].to(device)
            high_similarity = (whole / (whole.norm(dim=-1, keepdim=True) + 1e-8)) @ high_text.T
            high_mask, _ = high_discoverer(whole, probs_only=True)
            high_activated = high_similarity * high_mask
            high_logits = high_classifier(high_activated)

            low_high_mask, _ = low_high_discoverer(whole, probs_only=True)
            original_nested = low_high_mask @ binary_inds / binary_inds.shape[0]
            nested_flat = compute_union_nested_mask(
                args, whole, labels, original_nested, binary_inds, raw_union_text, prompt_union_text
            )
            nested = nested_flat.view(nested_flat.shape[0], 1, 1, nested_flat.shape[-1])
            low_similarity = (patches / (patches.norm(dim=-1, keepdim=True) + 1e-8)) @ low_text.T
            low_mask_raw, _ = low_discoverer(patches, probs_only=True)
            low_mask = low_mask_raw * nested
            low_activated = low_similarity * low_mask
            low_logits = low_classifier(low_activated).amax(dim=[1, 2])
            fusion_logits = args.fusion_alpha * high_logits + (
                (1.0 - args.fusion_alpha) * args.low_scale * low_logits
            )

            high_probs = torch.softmax(high_logits, dim=1)
            low_probs = torch.softmax(low_logits, dim=1)
            fusion_probs = torch.softmax(fusion_logits, dim=1)
            high_conf, high_pred = high_probs.max(dim=1)
            low_conf, low_pred = low_probs.max(dim=1)
            fusion_conf, fusion_pred = fusion_probs.max(dim=1)
            high_margin = high_logits.topk(2, dim=1).values.diff(dim=1).abs().squeeze(1)
            low_margin = low_logits.topk(2, dim=1).values.diff(dim=1).abs().squeeze(1)

            for offset in range(labels.shape[0]):
                gt = int(labels[offset].item())
                hp = int(high_pred[offset].item())
                lp = int(low_pred[offset].item())
                fp = int(fusion_pred[offset].item())
                hc, lc, fc = hp == gt, lp == gt, fp == gt
                path = image_paths[sample_index] if sample_index < len(image_paths) else "missing"
                row = {
                    "sample_index": sample_index,
                    "image_id_or_path": path,
                    "gt_label": gt,
                    "gt_name": name_at(classes, gt),
                    "high_pred": hp,
                    "high_name": name_at(classes, hp),
                    "high_conf": float(high_conf[offset].item()),
                    "high_margin": float(high_margin[offset].item()),
                    "low_pred": lp,
                    "low_name": name_at(classes, lp),
                    "low_conf": float(low_conf[offset].item()),
                    "low_margin": float(low_margin[offset].item()),
                    "fusion_pred": fp,
                    "fusion_name": name_at(classes, fp),
                    "fusion_conf": float(fusion_conf[offset].item()),
                    "high_correct": hc,
                    "low_correct": lc,
                    "fusion_correct": fc,
                    "high_low_agree": hp == lp,
                    "high_wrong_low_correct": (not hc) and lc,
                    "high_wrong_fusion_correct": (not hc) and fc,
                    "high_correct_fusion_wrong": hc and (not fc),
                }
                predictions.append(row)
                high_top_names, high_top_scores = top_concepts(
                    high_activated[offset], high_names, args.top_k_concepts
                )
                low_scores = low_activated[offset].amax(dim=[0, 1])
                low_top_names, low_top_scores = top_concepts(
                    low_scores, low_names, args.top_k_concepts
                )
                evidence = {
                    "sample_index": sample_index,
                    "top_high_concept_names": high_top_names,
                    "top_high_concept_scores": high_top_scores,
                    "top_low_concept_names": low_top_names,
                    "top_low_concept_scores": low_top_scores,
                    "mean_high_mask": float(high_mask[offset].mean().item()),
                    "mean_nested_mask": float(nested_flat[offset].mean().item()),
                    "mean_low_mask": float(low_mask[offset].mean().item()),
                    "winning_class_high_logit": float(high_logits[offset, fp].item()),
                    "winning_class_low_logit": float(low_logits[offset, fp].item()),
                    "winning_class_fusion_logit": float(fusion_logits[offset, fp].item()),
                    "delta_from_high_to_fusion": float(
                        (fusion_logits[offset, fp] - high_logits[offset, fp]).item()
                    ),
                    "branch_contribution_tag": branch_tag(hp, lp, fp, gt),
                }
                evidence_rows.append(evidence)
                evidence_by_index[sample_index] = evidence
                masks_by_index[sample_index] = {
                    "high_mask": high_mask[offset].detach().cpu().numpy(),
                    "nested_mask": nested_flat[offset].detach().cpu().numpy(),
                    "low_spatial_mask": low_activated[offset].abs().amax(dim=-1).detach().cpu().numpy(),
                }
                faith_cache[sample_index] = {
                    "high_activated": high_activated[offset].detach(),
                    "low_activated": low_activated[offset].detach(),
                    "high_logits": high_logits[offset].detach(),
                    "low_logits": low_logits[offset].detach(),
                    "fusion_logits": fusion_logits[offset].detach(),
                }
                sample_index += 1
            print(f"Analyzed batch {batch_index + 1}/{len(loader)}")

    prediction_fields = [
        "sample_index", "image_id_or_path", "gt_label", "gt_name",
        "high_pred", "high_name", "high_conf", "high_margin",
        "low_pred", "low_name", "low_conf", "low_margin",
        "fusion_pred", "fusion_name", "fusion_conf",
        "high_correct", "low_correct", "fusion_correct", "high_low_agree",
        "high_wrong_low_correct", "high_wrong_fusion_correct", "high_correct_fusion_wrong",
    ]
    evidence_fields = [
        "sample_index", "top_high_concept_names", "top_high_concept_scores",
        "top_low_concept_names", "top_low_concept_scores", "mean_high_mask",
        "mean_nested_mask", "mean_low_mask", "winning_class_high_logit",
        "winning_class_low_logit", "winning_class_fusion_logit",
        "delta_from_high_to_fusion", "branch_contribution_tag",
    ]
    write_csv(output_dir / "per_sample_predictions.csv", predictions, prediction_fields)
    write_csv(output_dir / "per_sample_evidence.csv", evidence_rows, evidence_fields)

    total = len(predictions)
    disagree = [row for row in predictions if not row["high_low_agree"]]
    summary = {
        "total_samples": total,
        "high_acc": 100.0 * sum(row["high_correct"] for row in predictions) / max(1, total),
        "low_acc": 100.0 * sum(row["low_correct"] for row in predictions) / max(1, total),
        "fusion_acc": 100.0 * sum(row["fusion_correct"] for row in predictions) / max(1, total),
        "corrected_case_count": sum(row["high_wrong_fusion_correct"] for row in predictions),
        "harmed_case_count": sum(row["high_correct_fusion_wrong"] for row in predictions),
        "high_wrong_low_correct": sum(row["high_wrong_low_correct"] for row in predictions),
        "high_wrong_fusion_correct": sum(row["high_wrong_fusion_correct"] for row in predictions),
        "high_correct_fusion_wrong": sum(row["high_correct_fusion_wrong"] for row in predictions),
        "high_low_disagree_total": len(disagree),
        "high_low_disagree_and_fusion_correct": sum(row["fusion_correct"] for row in disagree),
        "avg_high_conf_when_correct": mean([row["high_conf"] for row in predictions if row["high_correct"]]),
        "avg_high_conf_when_wrong": mean([row["high_conf"] for row in predictions if not row["high_correct"]]),
        "avg_low_conf_when_correct": mean([row["low_conf"] for row in predictions if row["low_correct"]]),
        "avg_low_conf_when_wrong": mean([row["low_conf"] for row in predictions if not row["low_correct"]]),
    }
    write_csv(output_dir / "explanation_summary.csv", [summary], list(summary.keys()))

    per_class = []
    for class_index, class_name in enumerate(classes):
        class_rows = [row for row in predictions if row["gt_label"] == class_index]
        if not class_rows:
            continue
        count = len(class_rows)
        high_acc = 100.0 * sum(row["high_correct"] for row in class_rows) / count
        low_acc = 100.0 * sum(row["low_correct"] for row in class_rows) / count
        fusion_acc = 100.0 * sum(row["fusion_correct"] for row in class_rows) / count
        per_class.append({
            "class_index": class_index,
            "class_name": class_name,
            "high_acc": high_acc,
            "low_acc": low_acc,
            "fusion_acc": fusion_acc,
            "fusion_gain_vs_high": fusion_acc - high_acc,
        })
    per_class.sort(key=lambda row: float(row["fusion_gain_vs_high"]), reverse=True)
    write_csv(
        output_dir / "per_class_gain.csv",
        per_class,
        ["class_index", "class_name", "high_acc", "low_acc", "fusion_acc", "fusion_gain_vs_high"],
    )

    selected_groups = select_cases(predictions, args.case_limit)
    manifest_fields = [
        "sample_index", "image_id_or_path", "gt_name", "high_pred_name",
        "low_pred_name", "fusion_pred_name", "high_conf", "low_conf",
        "fusion_conf", "top_high_concepts", "top_low_concepts",
    ]
    plt, image_module = optional_visual_modules()
    visual_dir = output_dir / "visual_cases"
    for group_name, selected in selected_groups.items():
        manifest = []
        for row in selected:
            index = int(row["sample_index"])
            evidence = evidence_by_index[index]
            manifest.append({
                "sample_index": index,
                "image_id_or_path": row["image_id_or_path"],
                "gt_name": row["gt_name"],
                "high_pred_name": row["high_name"],
                "low_pred_name": row["low_name"],
                "fusion_pred_name": row["fusion_name"],
                "high_conf": row["high_conf"],
                "low_conf": row["low_conf"],
                "fusion_conf": row["fusion_conf"],
                "top_high_concepts": evidence["top_high_concept_names"],
                "top_low_concepts": evidence["top_low_concept_names"],
            })
            save_case_figure(
                row,
                evidence,
                masks_by_index[index],
                visual_dir / group_name / f"sample_{index:05d}.png",
                plt,
                image_module,
            )
        write_csv(output_dir / group_name / "manifest.csv", manifest, manifest_fields)

    faith_rows = []
    for group_name in ("corrected_cases", "harmed_cases"):
        for row in selected_groups[group_name][: args.faithfulness_limit]:
            index = int(row["sample_index"])
            cached = faith_cache[index]
            result = faithfulness_intervention(
                cached["high_activated"],
                cached["low_activated"],
                cached["high_logits"],
                cached["low_logits"],
                cached["fusion_logits"],
                high_classifier,
                low_classifier,
                args.fusion_alpha,
                args.low_scale,
            )
            result.update({
                "case_group": group_name,
                "sample_index": index,
                "intervention": "top_concept_removal",
                "removed_high_concept": name_at(high_names, result["removed_high_concept_index"]),
                "removed_low_concept": name_at(low_names, result["removed_low_concept_index"]),
            })
            faith_rows.append(result)
    faith_fields = [
        "case_group", "sample_index", "intervention", "removed_high_concept",
        "removed_low_concept", "high_conf_drop", "low_conf_drop", "fusion_conf_drop",
        "high_prediction_changed", "low_prediction_changed", "fusion_prediction_changed",
    ]
    write_csv(output_dir / "faithfulness_per_sample.csv", faith_rows, faith_fields)
    faith_summary = []
    for group_name in ("corrected_cases", "harmed_cases"):
        group = [row for row in faith_rows if row["case_group"] == group_name]
        faith_summary.append({
            "case_group": group_name,
            "intervention": "top_concept_removal",
            "sample_count": len(group),
            "avg_high_conf_drop": mean([row["high_conf_drop"] for row in group]),
            "avg_low_conf_drop": mean([row["low_conf_drop"] for row in group]),
            "avg_fusion_conf_drop": mean([row["fusion_conf_drop"] for row in group]),
            "high_prediction_changed_count": sum(row["high_prediction_changed"] for row in group),
            "low_prediction_changed_count": sum(row["low_prediction_changed"] for row in group),
            "fusion_prediction_changed_count": sum(row["fusion_prediction_changed"] for row in group),
        })
    write_csv(output_dir / "faithfulness_summary.csv", faith_summary, list(faith_summary[0].keys()))
    print(f"output_dir: {output_dir}")


def main() -> None:
    analyze(parse_args())


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Eval-only low-scale sweep and selective rescue gating for final-best pair."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from cross_checkpoint_fusion_eval import (
    build_models,
    compute_union_nested_mask,
    load_branch_weights,
    load_text_features,
    load_union_text_features,
    prior_tag_to_float,
    write_key_values,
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Final-best selective rescue eval.")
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
    parser.add_argument("--low_scale", type=float, default=1.0)
    parser.add_argument("--tau_h", type=float, default=0.2)
    parser.add_argument("--tau_l", type=float, default=0.35)
    parser.add_argument("--mode", choices=["plain", "selective"], default="plain")
    parser.add_argument("--run_tag", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--save_dir", default="saved_models")
    parser.add_argument("--patch_size", type=int, nargs=2, default=[4, 4])
    return parser.parse_args()


def count_correct(logits: torch.Tensor, labels: torch.Tensor) -> int:
    return int(logits.argmax(dim=1).eq(labels).sum().item())


def mean_or_missing(total: float, count: int) -> float | str:
    return total / count if count else "missing"


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    if len(args.run_tag) >= 20:
        raise ValueError("run_tag must be shorter than 20 characters.")
    if not args.high_checkpoint.exists():
        raise FileNotFoundError(f"Missing high checkpoint: {args.high_checkpoint}")
    if not args.low_checkpoint.exists():
        raise FileNotFoundError(f"Missing low checkpoint: {args.low_checkpoint}")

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
    high_concepts = get_concepts(args.concept_name, False)
    low_concepts = get_concepts(args.concept_name, True)
    binary_inds = get_concept_indicators(args.concept_name).to(device)
    high_text, low_text = load_text_features(args, device)
    raw_union_text, prompt_union_text = load_union_text_features(args, device)
    high_text = high_text / (high_text.norm(dim=-1, keepdim=True) + 1e-8)
    low_text = low_text / (low_text.norm(dim=-1, keepdim=True) + 1e-8)

    models = build_models(
        len(high_concepts),
        len(low_concepts),
        len(classes),
        prior_tag_to_float(args.high_prior),
        prior_tag_to_float(args.low_prior),
        device,
    )
    high_epoch, low_epoch = load_branch_weights(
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

    totals = {
        "total_samples": 0,
        "high_correct": 0,
        "low_correct": 0,
        "fusion_correct": 0,
        "corrected_case_count": 0,
        "harmed_case_count": 0,
        "high_wrong_low_correct": 0,
        "high_low_disagree_total": 0,
        "conflict_fusion_correct_count": 0,
        "high_only_count": 0,
        "gated_fusion_count": 0,
        "high_conf_correct_sum": 0.0,
        "high_conf_correct_n": 0,
        "high_conf_wrong_sum": 0.0,
        "high_conf_wrong_n": 0,
    }

    with torch.no_grad():
        for batch_index, data in enumerate(loader):
            whole = data[0].to(device)
            labels = data[1].long().to(device)
            patches = data[2].to(device)

            whole_features = whole / (whole.norm(dim=-1, keepdim=True) + 1e-8)
            high_similarity = whole_features @ high_text.T
            high_mask, _ = high_discoverer(whole, probs_only=True)
            high_logits = high_classifier(high_similarity, high_mask)

            low_high_mask, _ = low_high_discoverer(whole, probs_only=True)
            original_nested = low_high_mask @ binary_inds / binary_inds.shape[0]
            nested_flat = compute_union_nested_mask(
                args,
                whole,
                labels,
                original_nested,
                binary_inds,
                raw_union_text,
                prompt_union_text,
            )
            nested = nested_flat.view(nested_flat.shape[0], 1, 1, nested_flat.shape[-1])
            low_features = patches / (patches.norm(dim=-1, keepdim=True) + 1e-8)
            low_similarity = low_features @ low_text.T
            low_mask, _ = low_discoverer(patches, probs_only=True)
            low_mask = low_mask * nested
            low_logits = low_classifier(low_similarity, low_mask).amax(dim=[1, 2])

            plain_fusion = args.fusion_alpha * high_logits + (
                (1.0 - args.fusion_alpha) * args.low_scale * low_logits
            )
            high_top2 = high_logits.topk(2, dim=1).values
            high_margin = high_top2[:, 0] - high_top2[:, 1]
            low_conf = torch.softmax(low_logits, dim=1).max(dim=1).values

            if args.mode == "selective":
                use_fusion = (high_margin < args.tau_h) & (low_conf >= args.tau_l)
                final_logits = high_logits.clone()
                final_logits[use_fusion] = plain_fusion[use_fusion]
            else:
                use_fusion = torch.ones(labels.shape[0], dtype=torch.bool, device=device)
                final_logits = plain_fusion

            high_pred = high_logits.argmax(dim=1)
            low_pred = low_logits.argmax(dim=1)
            final_pred = final_logits.argmax(dim=1)
            high_correct = high_pred.eq(labels)
            low_correct = low_pred.eq(labels)
            final_correct = final_pred.eq(labels)
            conflict = high_pred.ne(low_pred)
            high_conf = torch.softmax(high_logits, dim=1).max(dim=1).values

            batch_size = int(labels.shape[0])
            totals["total_samples"] += batch_size
            totals["high_correct"] += int(high_correct.sum().item())
            totals["low_correct"] += int(low_correct.sum().item())
            totals["fusion_correct"] += int(final_correct.sum().item())
            totals["corrected_case_count"] += int((~high_correct & final_correct).sum().item())
            totals["harmed_case_count"] += int((high_correct & ~final_correct).sum().item())
            totals["high_wrong_low_correct"] += int((~high_correct & low_correct).sum().item())
            totals["high_low_disagree_total"] += int(conflict.sum().item())
            totals["conflict_fusion_correct_count"] += int((conflict & final_correct).sum().item())
            totals["gated_fusion_count"] += int(use_fusion.sum().item())
            totals["high_only_count"] += int((~use_fusion).sum().item())
            if high_correct.any():
                totals["high_conf_correct_sum"] += float(high_conf[high_correct].sum().item())
                totals["high_conf_correct_n"] += int(high_correct.sum().item())
            if (~high_correct).any():
                totals["high_conf_wrong_sum"] += float(high_conf[~high_correct].sum().item())
                totals["high_conf_wrong_n"] += int((~high_correct).sum().item())

            print(
                "Eval: [{}/{}] mode={} acc={:.4f}".format(
                    batch_index + 1,
                    len(loader),
                    args.mode,
                    100.0 * totals["fusion_correct"] / max(1, totals["total_samples"]),
                )
            )

    total = max(1, totals["total_samples"])
    conflict_total = max(1, totals["high_low_disagree_total"])
    metrics: dict[str, Any] = {
        "run_tag": args.run_tag,
        "mode": args.mode,
        "alpha": args.fusion_alpha,
        "low_scale": args.low_scale,
        "tau_h": args.tau_h if args.mode == "selective" else "plain",
        "tau_l": args.tau_l if args.mode == "selective" else "plain",
        "high_acc": 100.0 * totals["high_correct"] / total,
        "low_acc": 100.0 * totals["low_correct"] / total,
        "fusion_acc": 100.0 * totals["fusion_correct"] / total,
        "total_samples": totals["total_samples"],
        "corrected_case_count": totals["corrected_case_count"],
        "harmed_case_count": totals["harmed_case_count"],
        "high_wrong_low_correct": totals["high_wrong_low_correct"],
        "high_low_disagree_total": totals["high_low_disagree_total"],
        "conflict_fusion_correct_count": totals["conflict_fusion_correct_count"],
        "conflict_subset_acc": 100.0 * totals["conflict_fusion_correct_count"] / conflict_total,
        "high_only_usage_ratio": totals["high_only_count"] / total,
        "gated_fusion_usage_ratio": totals["gated_fusion_count"] / total,
        "avg_high_conf_when_correct": mean_or_missing(
            totals["high_conf_correct_sum"], totals["high_conf_correct_n"]
        ),
        "avg_high_conf_when_wrong": mean_or_missing(
            totals["high_conf_wrong_sum"], totals["high_conf_wrong_n"]
        ),
        "high_checkpoint": str(args.high_checkpoint),
        "low_checkpoint": str(args.low_checkpoint),
        "high_epoch": high_epoch,
        "low_epoch": low_epoch,
    }
    return metrics


def write_outputs(args: argparse.Namespace, metrics: dict[str, Any]) -> None:
    output_dir = args.output_root / args.run_tag
    output_dir.mkdir(parents=True, exist_ok=True)
    keys = [
        "run_tag",
        "mode",
        "alpha",
        "low_scale",
        "tau_h",
        "tau_l",
        "high_acc",
        "low_acc",
        "fusion_acc",
        "total_samples",
        "corrected_case_count",
        "harmed_case_count",
        "high_wrong_low_correct",
        "high_low_disagree_total",
        "conflict_fusion_correct_count",
        "conflict_subset_acc",
        "high_only_usage_ratio",
        "gated_fusion_usage_ratio",
        "avg_high_conf_when_correct",
        "avg_high_conf_when_wrong",
        "high_checkpoint",
        "low_checkpoint",
        "high_epoch",
        "low_epoch",
    ]
    write_key_values(output_dir / "fusion_results.txt", metrics, keys)


def main() -> None:
    args = parse_args()
    metrics = evaluate(args)
    write_outputs(args, metrics)
    print(f"output_dir: {args.output_root / args.run_tag}")
    print("Done. fusion={:.4f}".format(metrics["fusion_acc"]))


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Rule-based dynamic cross-checkpoint fusion eval."""

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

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


HIGH_BASE = (
    Path("saved_models") / "cub" / "ViT-B_16" / "Raw" / "cub_max" / "mask_True_tied"
    / "adam_0005_multiplier_5_0" / "kl_scale_00001_prior_10" / "epoch100"
    / "union_experiments" / "union_guidance" / "mode_union" / "topk_5" / "beta_01"
)
LOW_BASE = (
    Path("saved_models") / "cub" / "ViT-B_16" / "Raw" / "cub_max" / "mask_True_tied"
    / "adam_0005_multiplier_5_0" / "kl_scale_00001_prior_01" / "epoch100"
    / "union_experiments" / "union_guidance" / "mode_union" / "topk_5" / "beta_01"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dynamic cross-checkpoint fusion eval.")
    parser.add_argument("--dataset", type=str, default="cub")
    parser.add_argument("--clip_version", type=str, default="ViT-B/16")
    parser.add_argument("--concept_name", type=str, default="cub")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--high_checkpoint", type=str, default="")
    parser.add_argument("--low_checkpoint", type=str, default="")
    parser.add_argument("--high_prior", type=str, default="10")
    parser.add_argument("--low_prior", type=str, default="01")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--high_text_mode", type=str, default="raw", choices=["raw", "prompt", "dual"])
    parser.add_argument("--union_topk", type=int, default=5)
    parser.add_argument("--union_beta", type=float, default=0.1)
    parser.add_argument("--union_guidance_mode", type=str, default="union")
    parser.add_argument("--union_prompt_template", type=str, default="a photo of a bird called {}")
    parser.add_argument("--alpha_base", type=float, default=0.65)
    parser.add_argument("--low_scale", type=float, default=1.0)
    parser.add_argument("--run_tag", type=str, default="")
    parser.add_argument("--save_dir", type=str, default="saved_models")
    parser.add_argument("--patch_size", type=int, nargs=2, default=[4, 4])
    parser.add_argument("--pair-summary", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=3)
    return parser.parse_args()


def parse_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        if isinstance(value, float) and math.isnan(value):
            return None
        return float(value)
    text = str(value).strip()
    if not text or text.lower() == "none":
        return None
    match = re.search(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", text)
    return float(match.group(0)) if match else None


def read_top_pairs(summary_path: Path, top_k: int) -> list[dict[str, str]]:
    with summary_path.open("r", encoding="utf-8-sig", errors="ignore", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row]
    rows.sort(
        key=lambda row: (
            parse_float(row.get("fusion_top1_acc")) is not None,
            parse_float(row.get("fusion_top1_acc")) or -1.0,
        ),
        reverse=True,
    )
    return rows[:top_k]


def dynamic_alpha(
    high_logits: torch.Tensor,
    low_logits: torch.Tensor,
    alpha_base: float,
) -> torch.Tensor:
    high_probs = torch.softmax(high_logits, dim=1)
    low_probs = torch.softmax(low_logits, dim=1)
    high_conf, high_pred = high_probs.max(dim=1)
    low_conf, low_pred = low_probs.max(dim=1)

    alpha = torch.full_like(high_conf, float(alpha_base))
    high_strong = high_conf >= 0.80
    low_rescue = (high_conf <= 0.50) & (low_conf > high_conf + 0.05)
    agreement = high_pred.eq(low_pred)

    remaining = torch.ones_like(high_conf, dtype=torch.bool)
    alpha = torch.where(high_strong, torch.full_like(alpha, 0.80), alpha)
    remaining = remaining & (~high_strong)
    alpha = torch.where(remaining & low_rescue, torch.full_like(alpha, 0.45), alpha)
    remaining = remaining & (~low_rescue)
    alpha = torch.where(remaining & agreement, torch.full_like(alpha, 0.75), alpha)
    return alpha


def write_outputs(args: argparse.Namespace, output_dir: Path, metrics: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    result_keys = [
        "run_tag",
        "source_pair_run_tag",
        "high_run_tag",
        "low_run_tag",
        "alpha_base",
        "low_scale",
        "high_top1_acc",
        "low_top1_acc",
        "fusion_top1_acc",
        "fusion_top5_acc",
        "validation_samples",
        "high_checkpoint",
        "low_checkpoint",
    ]
    with (output_dir / "fusion_results.txt").open("w", encoding="utf-8") as handle:
        for key in result_keys:
            handle.write(f"{key}: {metrics.get(key)}\n")

    log_metrics = dict(metrics)
    log_metrics.update(vars(args))
    log_keys = result_keys + [
        "high_prior",
        "low_prior",
        "union_topk",
        "union_beta",
        "union_guidance_mode",
        "union_prompt_template",
        "rule_high_conf_alpha",
        "rule_low_rescue_alpha",
        "rule_agreement_alpha",
    ]
    log_metrics.update({
        "rule_high_conf_alpha": "if high_conf >= 0.80 then 0.80",
        "rule_low_rescue_alpha": "if high_conf <= 0.50 and low_conf > high_conf + 0.05 then 0.45",
        "rule_agreement_alpha": "if high_pred == low_pred then 0.75",
    })
    with (output_dir / "log_eval_dynamic.txt").open("w", encoding="utf-8") as handle:
        for key in log_keys:
            handle.write(f"{key}: {log_metrics.get(key)}\n")

    correction_keys = [
        "run_tag",
        "source_pair_run_tag",
        "high_wrong_total",
        "high_wrong_but_low_correct",
        "high_wrong_but_fusion_correct",
        "high_wrong_but_low_correct_pct",
        "high_wrong_but_fusion_correct_pct",
        "avg_high_confidence_when_correct",
        "avg_high_confidence_when_wrong",
        "avg_confidence_of_corrected_samples",
    ]
    with (output_dir / "high_correction_analysis.txt").open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=correction_keys)
        writer.writeheader()
        writer.writerow({key: metrics.get(key) for key in correction_keys})


def evaluate_dynamic(args: argparse.Namespace, output_dir: Path) -> dict[str, Any]:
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
        Path(args.high_checkpoint),
        Path(args.low_checkpoint),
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

    criterion = nn.CrossEntropyLoss().to(device)
    total = high_correct = low_correct = fusion_correct = fusion_top5_correct = 0
    loss_high_sum = loss_low_sum = 0.0
    high_wrong_total = high_wrong_low_correct = high_wrong_fusion_correct = 0
    high_conf_correct_sum = high_conf_wrong_sum = corrected_conf_sum = 0.0
    high_conf_correct_n = high_conf_wrong_n = corrected_conf_n = 0

    high_text = high_text / (high_text.norm(dim=-1, keepdim=True) + 1e-8)
    low_text = low_text / (low_text.norm(dim=-1, keepdim=True) + 1e-8)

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
            nested_mask = compute_union_nested_mask(
                args,
                whole_images,
                labels,
                original_nested_mask,
                binary_inds,
                raw_union_text,
                prompt_union_text,
            )
            nested_mask = nested_mask.view(nested_mask.shape[0], 1, 1, nested_mask.shape[-1])

            low_features = patches / (patches.norm(dim=-1, keepdim=True) + 1e-8)
            low_similarity = low_features @ low_text.T
            low_mask, _ = low_path_discoverer(patches, probs_only=True)
            low_mask = low_mask * nested_mask
            low_logits = low_path_classifier(low_similarity, low_mask)
            low_logits = torch.amax(low_logits, dim=[1, 2])

            alpha = dynamic_alpha(high_logits, low_logits, args.alpha_base)
            fusion_logits = (
                alpha.unsqueeze(1) * high_logits
                + (1.0 - alpha).unsqueeze(1) * args.low_scale * low_logits
            )

            batch_size = labels.shape[0]
            total += batch_size
            loss_high_sum += float(criterion(high_logits, labels).item()) * batch_size
            loss_low_sum += float(criterion(low_logits, labels).item()) * batch_size
            high_acc1 = accuracy(high_logits, labels, topk=(1,))[0]
            low_acc1 = accuracy(low_logits, labels, topk=(1,))[0]
            fusion_acc1, fusion_acc5 = accuracy(fusion_logits, labels, topk=(1, 5))
            high_correct += metric_to_float(high_acc1) * batch_size / 100.0
            low_correct += metric_to_float(low_acc1) * batch_size / 100.0
            fusion_correct += metric_to_float(fusion_acc1) * batch_size / 100.0
            fusion_top5_correct += metric_to_float(fusion_acc5) * batch_size / 100.0

            high_pred = high_logits.argmax(dim=1)
            low_pred = low_logits.argmax(dim=1)
            fusion_pred = fusion_logits.argmax(dim=1)
            high_probs = torch.softmax(high_logits, dim=1)
            high_conf = high_probs.max(dim=1)[0]
            high_is_correct = high_pred.eq(labels)
            high_wrong = high_pred.ne(labels)
            corrected_mask = high_wrong & fusion_pred.eq(labels)

            high_wrong_total += int(high_wrong.sum().item())
            high_wrong_low_correct += int((high_wrong & low_pred.eq(labels)).sum().item())
            high_wrong_fusion_correct += int(corrected_mask.sum().item())
            if high_is_correct.any():
                high_conf_correct_sum += float(high_conf[high_is_correct].sum().item())
                high_conf_correct_n += int(high_is_correct.sum().item())
            if high_wrong.any():
                high_conf_wrong_sum += float(high_conf[high_wrong].sum().item())
                high_conf_wrong_n += int(high_wrong.sum().item())
            if corrected_mask.any():
                corrected_conf_sum += float(high_conf[corrected_mask].sum().item())
                corrected_conf_n += int(corrected_mask.sum().item())

            print(
                "Eval: [{}/{}] high {:.3f} low {:.3f} dynamic {:.3f}".format(
                    batch_idx,
                    len(val_loader),
                    100.0 * high_correct / max(1, total),
                    100.0 * low_correct / max(1, total),
                    100.0 * fusion_correct / max(1, total),
                )
            )

    wrong_den = max(1, high_wrong_total)
    metrics = {
        "run_tag": args.run_tag,
        "source_pair_run_tag": getattr(args, "source_pair_run_tag", ""),
        "high_run_tag": getattr(args, "high_run_tag", ""),
        "low_run_tag": getattr(args, "low_run_tag", ""),
        "alpha_base": args.alpha_base,
        "low_scale": args.low_scale,
        "high_checkpoint": str(Path(args.high_checkpoint)),
        "low_checkpoint": str(Path(args.low_checkpoint)),
        "high_top1_acc": 100.0 * high_correct / max(1, total),
        "low_top1_acc": 100.0 * low_correct / max(1, total),
        "fusion_top1_acc": 100.0 * fusion_correct / max(1, total),
        "fusion_top5_acc": 100.0 * fusion_top5_correct / max(1, total),
        "high_loss": loss_high_sum / max(1, total),
        "low_loss": loss_low_sum / max(1, total),
        "validation_samples": total,
        "high_wrong_total": high_wrong_total,
        "high_wrong_but_low_correct": high_wrong_low_correct,
        "high_wrong_but_fusion_correct": high_wrong_fusion_correct,
        "high_wrong_but_low_correct_pct": 100.0 * high_wrong_low_correct / wrong_den,
        "high_wrong_but_fusion_correct_pct": 100.0 * high_wrong_fusion_correct / wrong_den,
        "avg_high_confidence_when_correct": high_conf_correct_sum / max(1, high_conf_correct_n),
        "avg_high_confidence_when_wrong": high_conf_wrong_sum / max(1, high_conf_wrong_n),
        "avg_confidence_of_corrected_samples": (
            corrected_conf_sum / corrected_conf_n if corrected_conf_n > 0 else None
        ),
    }
    write_outputs(args, output_dir, metrics)
    return metrics


def run_from_pair_summary(args: argparse.Namespace) -> None:
    if args.pair_summary is None:
        raise ValueError("--pair-summary is required for batch dynamic eval.")
    rows = read_top_pairs(args.pair_summary, args.top_k)
    for index, row in enumerate(rows, 1):
        high_tag = row["high_run_tag"]
        low_tag = row["low_run_tag"]
        args.run_tag = f"dy_p{index}"
        args.source_pair_run_tag = row.get("run_tag", "")
        args.high_run_tag = high_tag
        args.low_run_tag = low_tag
        args.high_checkpoint = str(HIGH_BASE / high_tag / "checkpoint_best.pth.tar")
        args.low_checkpoint = str(LOW_BASE / low_tag / "checkpoint_best.pth.tar")
        output_dir = Path("analysis_outputs") / "cross_ckpt_dynamic_eval" / args.run_tag
        print(f"output_dir: {output_dir}")
        evaluate_dynamic(args, output_dir)


def main() -> None:
    args = parse_args()
    if args.pair_summary is not None:
        run_from_pair_summary(args)
        return

    if not args.run_tag:
        raise ValueError("--run_tag is required for single dynamic eval.")
    output_dir = Path("analysis_outputs") / "cross_ckpt_dynamic_eval" / args.run_tag
    print(f"output_dir: {output_dir}")
    evaluate_dynamic(args, output_dir)


if __name__ == "__main__":
    main()

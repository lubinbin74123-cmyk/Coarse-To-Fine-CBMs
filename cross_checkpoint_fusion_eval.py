#!/usr/bin/env python
"""Cross-checkpoint high/low late fusion evaluation.

This script is eval-only. It loads the high branch from one checkpoint and the
low branch from another checkpoint, then evaluates late fusion on one
validation split.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
from typing import Any

import clip
import torch
import torch.nn as nn

from data_utils import (
    get_concept_indicators,
    get_concepts,
    get_feature_dir,
    get_loaders,
    label_paths,
)
from networks import DiscoveryMechanism, LinearClassifier
from utils import accuracy


PROMPT_TAGS = {
    "{}": "prompt_raw",
    "a photo of a {}": "prompt_photo",
    "a photo of a bird called {}": "prompt_bird_called",
    "a photo of the bird species {}": "prompt_bird_species",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cross-checkpoint fusion eval.")
    parser.add_argument("--dataset", type=str, default="cub")
    parser.add_argument("--clip_version", type=str, default="ViT-B/16")
    parser.add_argument("--concept_name", type=str, default="cub")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--high_checkpoint", type=str, required=True)
    parser.add_argument("--low_checkpoint", type=str, required=True)
    parser.add_argument("--high_prior", type=str, default="10")
    parser.add_argument("--low_prior", type=str, default="01")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--high_text_mode", type=str, default="raw", choices=["raw", "prompt", "dual"])
    parser.add_argument("--union_topk", type=int, default=5)
    parser.add_argument("--union_beta", type=float, default=0.1)
    parser.add_argument(
        "--union_guidance_mode",
        type=str,
        default="union",
        choices=["union", "raw_only", "prompt_only"],
    )
    parser.add_argument("--union_prompt_template", type=str, default="a photo of a bird called {}")
    parser.add_argument("--fusion_alpha", type=float, default=0.7)
    parser.add_argument("--low_scale", type=float, default=1.0)
    parser.add_argument("--run_tag", type=str, required=True)
    parser.add_argument("--save_dir", type=str, default="saved_models")
    parser.add_argument("--patch_size", type=int, nargs=2, default=[4, 4])
    return parser.parse_args()


def prior_tag_to_float(value: str) -> float:
    mapping = {
        "00001": 1e-4,
        "001": 1e-2,
        "01": 1e-1,
        "10": 1.0,
    }
    return mapping.get(str(value), float(value))


def metric_to_float(value: Any) -> float:
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu().reshape(-1)[0].item())
    return float(value)


def ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def safe_torch_load(path: Path, device: torch.device) -> dict[str, Any]:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def load_text_features(args: argparse.Namespace, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    text_dir = get_feature_dir(args)
    raw_high_path = Path(text_dir) / f"{args.concept_name}_high_level_text_features.pt"
    low_path = Path(text_dir) / f"{args.concept_name}_low_level_text_features.pt"

    if args.high_text_mode == "raw":
        high_path = raw_high_path
    else:
        prompt_tag = PROMPT_TAGS.get("{}", "prompt_raw")
        high_path = Path(text_dir) / f"{args.concept_name}_high_level_text_features_{prompt_tag}.pt"

    if not high_path.exists():
        raise FileNotFoundError(f"High text features not found: {high_path}")
    if not low_path.exists():
        raise FileNotFoundError(f"Low text features not found: {low_path}")

    high_text = torch.load(high_path, map_location=device).float().to(device)
    low_text = torch.load(low_path, map_location=device).float().to(device)
    return high_text, low_text


def load_union_text_features(
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    text_dir = get_feature_dir(args)
    raw_high_path = Path(text_dir) / f"{args.concept_name}_high_level_text_features.pt"
    union_tag = PROMPT_TAGS.get(args.union_prompt_template, "prompt_custom")
    prompt_path = Path(text_dir) / f"{args.concept_name}_high_level_text_features_union_{union_tag}.pt"

    if not raw_high_path.exists():
        return None, None

    if not prompt_path.exists():
        prompt_path.parent.mkdir(parents=True, exist_ok=True)
        clip_model, _ = clip.load(args.clip_version, device=device)
        class_names = [line.strip() for line in open(label_paths[args.concept_name], encoding="utf-8")]
        prompts = [args.union_prompt_template.format(name.replace("_", " ")) for name in class_names]
        with torch.no_grad():
            tokens = torch.cat([clip.tokenize(prompt) for prompt in prompts]).to(device)
            prompt_features = clip_model.encode_text(tokens).float()
        torch.save(prompt_features.cpu(), prompt_path)
        del clip_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    raw_high = torch.load(raw_high_path, map_location=device).float().to(device)
    prompt_high = torch.load(prompt_path, map_location=device).float().to(device)
    return raw_high, prompt_high


def build_models(
    num_high_concepts: int,
    num_low_concepts: int,
    num_classes: int,
    high_prior: float,
    low_prior: float,
    device: torch.device,
) -> tuple[
    LinearClassifier,
    DiscoveryMechanism,
    LinearClassifier,
    DiscoveryMechanism,
    LinearClassifier,
    DiscoveryMechanism,
]:
    feat_emb = 512
    high_path_classifier = LinearClassifier(num_high_concepts, num_classes).to(device)
    high_path_discoverer = DiscoveryMechanism(feat_emb, num_high_concepts, prior=high_prior).to(device)

    low_path_high_classifier = LinearClassifier(num_high_concepts, num_classes).to(device)
    low_path_high_discoverer = DiscoveryMechanism(feat_emb, num_high_concepts, prior=low_prior).to(device)
    low_path_classifier = LinearClassifier(num_low_concepts, num_classes).to(device)
    low_path_discoverer = DiscoveryMechanism(feat_emb, num_low_concepts, prior=low_prior).to(device)

    return (
        high_path_classifier,
        high_path_discoverer,
        low_path_high_classifier,
        low_path_high_discoverer,
        low_path_classifier,
        low_path_discoverer,
    )


def load_branch_weights(
    high_checkpoint: Path,
    low_checkpoint: Path,
    high_path_classifier: LinearClassifier,
    high_path_discoverer: DiscoveryMechanism,
    low_path_high_classifier: LinearClassifier,
    low_path_high_discoverer: DiscoveryMechanism,
    low_path_classifier: LinearClassifier,
    low_path_discoverer: DiscoveryMechanism,
    device: torch.device,
) -> tuple[int | None, int | None]:
    high_ckpt = safe_torch_load(high_checkpoint, device)
    low_ckpt = safe_torch_load(low_checkpoint, device)

    if high_ckpt.get("state_dict_high") is None:
        raise KeyError(f"Missing state_dict_high in {high_checkpoint}")
    if high_ckpt.get("disc_state_dict_high") is None:
        raise KeyError(f"Missing disc_state_dict_high in {high_checkpoint}")
    if low_ckpt.get("state_dict_high") is None:
        raise KeyError(f"Missing state_dict_high in {low_checkpoint}")
    if low_ckpt.get("state_dict_low") is None:
        raise KeyError(f"Missing state_dict_low in {low_checkpoint}")
    if low_ckpt.get("disc_state_dict_high") is None:
        raise KeyError(f"Missing disc_state_dict_high in {low_checkpoint}")

    high_path_classifier.load_state_dict(high_ckpt["state_dict_high"])
    low_path_high_classifier.load_state_dict(low_ckpt["state_dict_high"])
    low_path_classifier.load_state_dict(low_ckpt["state_dict_low"])

    high_path_discoverer.load_state_dict(high_ckpt["disc_state_dict_high"])
    if low_ckpt.get("disc_state_dict_low") is not None:
        low_path_discoverer.load_state_dict(low_ckpt["disc_state_dict_low"])
    low_path_high_discoverer.load_state_dict(low_ckpt["disc_state_dict_high"])

    return high_ckpt.get("epoch"), low_ckpt.get("epoch")


def compute_union_nested_mask(
    args: argparse.Namespace,
    images: torch.Tensor,
    labels: torch.Tensor,
    original_nested_mask: torch.Tensor,
    binary_inds: torch.Tensor,
    raw_high_text: torch.Tensor | None,
    prompt_high_text: torch.Tensor | None,
) -> torch.Tensor:
    if raw_high_text is None or prompt_high_text is None:
        return original_nested_mask

    image_n = images / (images.norm(dim=-1, keepdim=True) + 1e-8)
    raw_n = raw_high_text / (raw_high_text.norm(dim=-1, keepdim=True) + 1e-8)
    prompt_n = prompt_high_text / (prompt_high_text.norm(dim=-1, keepdim=True) + 1e-8)
    raw_idx = (image_n @ raw_n.T).topk(args.union_topk, dim=1).indices
    prompt_idx = (image_n @ prompt_n.T).topk(args.union_topk, dim=1).indices

    cand = torch.zeros(images.shape[0], binary_inds.shape[0], device=images.device)
    if args.union_guidance_mode in ("union", "raw_only"):
        cand.scatter_(1, raw_idx, 1.0)
    if args.union_guidance_mode in ("union", "prompt_only"):
        cand.scatter_(1, prompt_idx, 1.0)
    candidate_attr_guide = cand @ binary_inds
    candidate_attr_guide = candidate_attr_guide / (candidate_attr_guide.max(dim=1, keepdim=True)[0] + 1e-8)
    return (1.0 - args.union_beta) * original_nested_mask + args.union_beta * candidate_attr_guide


def evaluate(args: argparse.Namespace, output_dir: Path) -> dict[str, Any]:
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
    high_epoch, low_epoch = load_branch_weights(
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
        low_path_high_classifier,
        low_path_high_discoverer,
        low_path_classifier,
        low_path_discoverer,
    ) = models
    for model in models:
        model.eval()

    criterion = nn.CrossEntropyLoss().to(device)
    total = 0
    high_correct = 0
    low_correct = 0
    fusion_correct = 0
    fusion_top5_correct = 0
    loss_high_sum = 0.0
    loss_low_sum = 0.0
    high_wrong_total = 0
    high_wrong_low_correct = 0
    high_wrong_fusion_correct = 0
    high_conf_correct_sum = 0.0
    high_conf_wrong_sum = 0.0
    high_conf_correct_n = 0
    high_conf_wrong_n = 0
    corrected_conf_sum = 0.0
    corrected_conf_n = 0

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

            fusion_logits = (
                args.fusion_alpha * high_logits
                + (1.0 - args.fusion_alpha) * args.low_scale * low_logits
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
                "Eval: [{}/{}] high {:.3f} low {:.3f} fusion {:.3f}".format(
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
        "fusion_alpha": args.fusion_alpha,
        "low_scale": args.low_scale,
        "high_checkpoint": str(Path(args.high_checkpoint)),
        "low_checkpoint": str(Path(args.low_checkpoint)),
        "high_epoch": high_epoch,
        "low_epoch": low_epoch,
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


def write_key_values(path: Path, metrics: dict[str, Any], keys: list[str]) -> None:
    ensure_parent_dir(path)
    with path.open("w", encoding="utf-8") as handle:
        for key in keys:
            handle.write(f"{key}: {metrics.get(key)}\n")


def write_outputs(args: argparse.Namespace, output_dir: Path, metrics: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    result_keys = [
        "run_tag",
        "fusion_alpha",
        "low_scale",
        "high_top1_acc",
        "low_top1_acc",
        "fusion_top1_acc",
        "fusion_top5_acc",
        "validation_samples",
        "high_checkpoint",
        "low_checkpoint",
        "high_epoch",
        "low_epoch",
    ]
    write_key_values(output_dir / "fusion_results.txt", metrics, result_keys)

    log_keys = result_keys + [
        "high_prior",
        "low_prior",
        "epochs",
        "high_text_mode",
        "union_topk",
        "union_beta",
        "union_guidance_mode",
        "union_prompt_template",
        "high_loss",
        "low_loss",
    ]
    log_metrics = dict(metrics)
    log_metrics.update(vars(args))
    write_key_values(output_dir / "log_eval_cross_ckpt.txt", log_metrics, log_keys)

    correction_keys = [
        "run_tag",
        "fusion_alpha",
        "low_scale",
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


def main() -> None:
    args = parse_args()
    if len(args.run_tag) >= 20:
        raise ValueError("run_tag must be shorter than 20 characters.")

    output_dir = Path("analysis_outputs") / "cross_ckpt_eval" / args.run_tag
    print(f"output_dir: {output_dir}")
    metrics = evaluate(args, output_dir)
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

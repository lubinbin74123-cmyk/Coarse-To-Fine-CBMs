import warnings
warnings.filterwarnings('ignore', message='pkg_resources is deprecated')
import os
import sys
import time
import clip
import torch
import torch.nn as nn

import utils
from clip.clip import _transform
import warnings
import argparse
from networks import LinearClassifier, DiscoveryMechanism

import tensorboard_logger as tlogger
from utils import get_optimizer, compute_and_save_features, AverageMeter, accuracy
from data_utils import get_loaders, get_concepts, get_feature_dir, get_concept_indicators
import shutil
from torch.utils.tensorboard import SummaryWriter
import itertools


class DummyWriter:
    def add_scalar(self, *args, **kwargs):
        pass
    def close(self):
        pass


class DummyLogger:
    def __init__(self, *args, **kwargs):
        pass
    def log_value(self, *args, **kwargs):
        pass
    def close(self):
        pass

parser = argparse.ArgumentParser(description='Settings for the CF CBM')
parser.add_argument("--dataset", type=str, default="cifar10")
parser.add_argument("--clip_version", type=str, default="ViT-B/16")
parser.add_argument("--concept_name", type=str, default="cifar100")
parser.add_argument("--device", type=str, default="cuda",
                    help="Which device to use")
parser.add_argument("--save_dir", type=str, default='saved_models',
                    help="where to save the results")
parser.add_argument('--compute_similarities', action='store_true',
                    help='compute, save and use similarities for the given dataset')
parser.add_argument('--optimizer', default='adam', help='the considered optimizer')
parser.add_argument('--print_freq', type=int, default=10,
                    help='print frequency')
# training args
parser.add_argument('--epochs', type=int, default=100,
                    help='number of epochs')
parser.add_argument('--num_workers', type=int, default=8,
                    help='num of workers to use')
parser.add_argument('--learning_rate', type=float, default=0.001,
                    help='learning rate')
parser.add_argument('--weight_decay', type=float, default=0.0001,
                    help='weight decay value')
parser.add_argument("--batch_size", type=int, default=128,
                    help="The training batch size")
parser.add_argument('--save_freq', type=int, default=50,
                    help='save frequency')
parser.add_argument('--resume', type=str, default=None,
                    help='checkpoint to resume training')
parser.add_argument('--patch_size', type=list, default=[4, 4],
                    help='the split sizes for the image.')
parser.add_argument('--patchify', action='store_true', help='Whether or not to patchify the image.')
parser.add_argument('--reduction', default='max', help='The reduction operation for the low level')
parser.add_argument('--low_level_only', action='store_true', help='use only patches for classification')
parser.add_argument('--discovery', action='store_true', help='Use data driven masking')
parser.add_argument('--only_images', action='store_true', help='Use data driven masking')
parser.add_argument('--tie_indicators', action='store_true', help='Tie the the high and low levels')
parser.add_argument('--eval', action='store_true', help='Load and eval the models only')
parser.add_argument('--use_test', action='store_true', help='Use test set for validation during training')
# high text mode ablation
parser.add_argument('--high_text_mode', type=str, default='raw',
                    choices=['raw', 'prompt', 'dual'],
                    help='raw: original class names (baseline); '
                         'prompt: natural language template for high branch; '
                         'dual: prompt for training + raw vs prompt diagnostics in validation')
parser.add_argument('--class_prompt_template', type=str, default='{}',
                    help='Prompt template for high-level class text. '
                         'Use "{}" as placeholder. e.g. "a photo of a {}"')
# ── union candidate-guided low-level mask ─────────────────────────────────
parser.add_argument('--use_union_guidance', action='store_true',
                    help='Enable raw-prompt union candidate-guided low-level mask.')
parser.add_argument('--union_topk', type=int, default=5,
                    help='Top-k candidates from raw and prompt high text similarity.')
parser.add_argument('--union_beta', type=float, default=0.2,
                    help='Fusion ratio: (1-beta)*original_nested_mask + beta*candidate_attr_guide.')
parser.add_argument('--union_prompt_template', type=str, default='a photo of a bird called {}',
                    help='Prompt template used to build prompt high text features for union guidance.')
parser.add_argument('--union_guidance_mode', type=str, default='union',
                    choices=['union', 'raw_only', 'prompt_only'],
                    help='union/raw_only/prompt_only: which top-k candidate set to use.')
parser.add_argument('--run_tag', type=str, default='',
                    help='Optional tag appended to spec_dir to avoid overwriting/skipping existing runs.')
# ── uncertainty-aware weighted candidate routing ──────────────────────────
parser.add_argument('--use_uncertainty_routing', action='store_true',
                    help='Use softmax-weighted candidate routing instead of multi-hot.')
parser.add_argument('--uncertainty_topk', type=int, default=5,
                    help='Top-k candidates for uncertainty routing.')
parser.add_argument('--uncertainty_temperature', type=float, default=1.0,
                    help='Temperature for softmax over candidate scores.')
parser.add_argument('--uncertainty_beta', type=float, default=0.1,
                    help='Fusion ratio for uncertainty routing.')
parser.add_argument('--uncertainty_source', type=str, default='union',
                    choices=['raw', 'prompt', 'union'],
                    help='Which similarity source to build weighted candidates from.')


def set_clip_model(args, device='cuda'):
    clip_model, _ = clip.load(args.clip_version, device)
    patch_transform = _transform(clip_model.visual.input_resolution, pil_flag=False, norm_flag=True)
    return clip_model, patch_transform


def train(args, loader, concept_sets, classifiers, criterion, optimizer, epoch, discoverers, binary_inds,
          raw_high_text_for_union=None, prompt_high_text_for_union=None):
    btime, dtime, loss_low, loss_high, top1_low, top1_high = [AverageMeter() for _ in range(6)]
    start_time = time.time()
    nested_mask = 1.

    for batch, data in enumerate(loader):
        dtime.update(time.time() - start_time)
        total_loss = 0.
        if len(data) == 2:
            data = [data]
        else:
            data = [data[:2], data[2:]]

        for level in range(len(data)):
            images = data[level][0].cuda()
            labels = data[level][1].type(torch.LongTensor).cuda()

            with torch.no_grad():
                text = concept_sets[level]
                text = text / text.norm(dim=-1, keepdim=True)
                feats = images / images.norm(dim=-1, keepdim=True)
                similarity = (feats @ text.T) if not args.only_images else images

            kl = 0.
            if args.discovery:
                mask, kl = discoverers[level](images)

                if level == 1 and args.tie_indicators:
                    mask *= nested_mask
                elif (level == 0 and args.patchify) and not args.low_level_only:
                    original_nested_mask = mask @ binary_inds / binary_inds.shape[0]   # [B, num_low]
                    if args.use_union_guidance \
                            and raw_high_text_for_union is not None \
                            and prompt_high_text_for_union is not None:
                        with torch.no_grad():
                            img_n  = images / (images.norm(dim=-1, keepdim=True) + 1e-8)
                            r_n = raw_high_text_for_union    / (raw_high_text_for_union.norm(dim=-1, keepdim=True) + 1e-8)
                            p_n = prompt_high_text_for_union / (prompt_high_text_for_union.norm(dim=-1, keepdim=True) + 1e-8)
                            r_sim = img_n @ r_n.T
                            p_sim = img_n @ p_n.T
                            B = images.shape[0]
                            num_classes = binary_inds.shape[0]

                            if args.use_uncertainty_routing:
                                # ── uncertainty-aware weighted candidate routing ──
                                _utk = args.uncertainty_topk
                                _tau = args.uncertainty_temperature
                                _src = args.uncertainty_source
                                r_topk_val, r_topk_idx = r_sim.topk(_utk, dim=1)
                                p_topk_val, p_topk_idx = p_sim.topk(_utk, dim=1)
                                if _src == 'raw':
                                    cand_scores = torch.full((B, num_classes), -1e9, device=images.device)
                                    cand_mask = torch.zeros(B, num_classes, device=images.device)
                                    cand_scores.scatter_(1, r_topk_idx, r_topk_val)
                                    cand_mask.scatter_(1, r_topk_idx, 1.0)
                                elif _src == 'prompt':
                                    cand_scores = torch.full((B, num_classes), -1e9, device=images.device)
                                    cand_mask = torch.zeros(B, num_classes, device=images.device)
                                    cand_scores.scatter_(1, p_topk_idx, p_topk_val)
                                    cand_mask.scatter_(1, p_topk_idx, 1.0)
                                else:  # union: merge, take max score per class
                                    raw_scores_full = torch.full((B, num_classes), -1e9, device=images.device)
                                    raw_mask = torch.zeros(B, num_classes, device=images.device)
                                    raw_scores_full.scatter_(1, r_topk_idx, r_topk_val)
                                    raw_mask.scatter_(1, r_topk_idx, 1.0)
                                    prompt_scores_full = torch.full((B, num_classes), -1e9, device=images.device)
                                    prompt_mask = torch.zeros(B, num_classes, device=images.device)
                                    prompt_scores_full.scatter_(1, p_topk_idx, p_topk_val)
                                    prompt_mask.scatter_(1, p_topk_idx, 1.0)
                                    cand_scores = torch.maximum(raw_scores_full, prompt_scores_full)
                                    cand_mask = torch.maximum(raw_mask, prompt_mask)
                                candidate_class_weight = torch.softmax(cand_scores / _tau, dim=1)
                                candidate_class_weight = candidate_class_weight * cand_mask
                                candidate_class_weight = candidate_class_weight / (
                                    candidate_class_weight.sum(dim=1, keepdim=True) + 1e-8)
                                candidate_class_weight = candidate_class_weight.detach()
                                candidate_attr_guide = candidate_class_weight @ binary_inds
                                candidate_attr_guide = candidate_attr_guide / (
                                    candidate_attr_guide.max(dim=1, keepdim=True)[0] + 1e-8)
                                candidate_attr_guide = candidate_attr_guide.detach()
                                _beta = args.uncertainty_beta
                            else:
                                # ── original multi-hot union guidance ──
                                r_idx = r_sim.topk(args.union_topk, dim=1).indices
                                p_idx = p_sim.topk(args.union_topk, dim=1).indices
                                cand = torch.zeros(B, num_classes, device=images.device)
                                if args.union_guidance_mode in ('union', 'raw_only'):
                                    cand.scatter_(1, r_idx, 1.0)
                                if args.union_guidance_mode in ('union', 'prompt_only'):
                                    cand.scatter_(1, p_idx, 1.0)
                                cand = cand.detach()
                                candidate_attr_guide = cand @ binary_inds
                                candidate_attr_guide = candidate_attr_guide / (
                                    candidate_attr_guide.max(dim=1, keepdim=True)[0] + 1e-8)
                                candidate_attr_guide = candidate_attr_guide.detach()
                                _beta = args.union_beta
                        fused = (1 - _beta) * original_nested_mask + _beta * candidate_attr_guide
                        nested_mask = fused.view([fused.shape[0], 1, 1, fused.shape[-1]])
                    else:
                        nested_mask = original_nested_mask.view(
                            [original_nested_mask.shape[0], 1, 1, original_nested_mask.shape[-1]])

                output = classifiers[level](similarity, mask=mask)
            else:
                output = classifiers[level](similarity)

            if level == 1 or args.low_level_only:
                output = args.reduction_func(output, dim=[1, 2])

            loss = criterion(output, labels) + args.kl_scale * kl

            loss_high.update(loss.item(), output.shape[0]) if level == 0 and not args.low_level_only else \
                loss_low.update(loss.item(), output.shape[0])
            acc1, acc5 = accuracy(output, labels, topk=(1, 5))
            top1_high.update(acc1[0], output.shape[0]) if level == 0 and not args.low_level_only else \
                top1_low.update(acc1[0], output.shape[0])
            total_loss += loss

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        btime.update(time.time() - start_time)
        start_time = time.time()

        if (batch + 1) % args.print_freq == 0:
            print('Train: [{0}][{1}/{2}]\t'
                  'BT {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                  'DT {data_time.val:.3f} ({data_time.avg:.3f})\t'
                  'lossHigh {losshigh.val:.3f} ({losshigh.avg:.3f})\t'
                  'lossLow {losslow.val:.3f} ({losslow.avg:.3f})\t'
                  'Acc@1High {top1high.val:.3f} ({top1high.avg:.3f})\t'
                  'Acc@1Low {top1low.val:.3f} ({top1low.avg:.3f})'.format(
                epoch, batch + 1, len(loader), batch_time=btime,
                data_time=dtime, losshigh=loss_high, losslow=loss_low,
                top1high=top1_high, top1low=top1_low))
            sys.stdout.flush()

    print(' Training Acc@1 High {top1high.avg:.3f} \t'
          'Training Acc@1 Low {top1low.avg:.3f}\n'.format(top1high=top1_high, top1low=top1_low))

    return loss_low.avg + loss_high.avg, top1_low.avg, top1_high.avg


def validate(args, loader, concept_sets, classifiers, criterion, discoverers, num_samples, binary_inds,
             raw_high_text=None, prompt_high_text=None, dual_diag_path=None,
             raw_high_text_for_union=None, prompt_high_text_for_union=None,
             union_stats_path=None, epoch=None, coarse_error_path=None):
    btime, loss_low, loss_high, top1_low, top1_high = [AverageMeter() for _ in range(5)]
    avg_perc_active = [0. for _ in classifiers]
    nested_mask = 1.

    # union guidance running stats (means accumulated across batches)
    _ug_active = (args.use_union_guidance
                  and raw_high_text_for_union is not None
                  and prompt_high_text_for_union is not None
                  and union_stats_path is not None)
    _ug_total = 0
    _ug_raw_hit = _ug_prom_hit = _ug_actual_hit = 0
    _ug_cand_size_sum = 0.0
    _ug_entropy_sum = 0.0
    _ug_wmax_sum = 0.0
    _ug_orig_sum = _ug_guide_sum = _ug_fused_sum = 0.0
    _ug_orig_n = _ug_guide_n = _ug_fused_n = 0

    # coarse error analysis accumulators
    _ce_active = (coarse_error_path is not None
                  and raw_high_text_for_union is not None
                  and prompt_high_text_for_union is not None
                  and not args.low_level_only)
    _ce_total = _ce_high_correct = 0
    _ce_wrong_raw_has_gt = _ce_wrong_prom_has_gt = _ce_wrong_union_has_gt = 0

    with torch.no_grad():
        end = time.time()
        for batch, data in enumerate(loader):
            if len(data) == 2:
                data = [data]
            else:
                data = [data[:2], data[2:]]

            for level in range(len(data)):
                images = data[level][0].to('cuda', non_blocking=True)
                labels = data[level][1].type(torch.LongTensor).to('cuda', non_blocking=True)

                text = concept_sets[level]
                text = text / text.norm(dim=-1, keepdim=True)
                feats = images / images.norm(dim=-1, keepdim=True)
                similarity = (feats @ text.T) if not args.only_images else images

                if args.discovery:
                    output = 0.
                    for _ in range(num_samples):
                        mask, _ = discoverers[level](images, probs_only=True)

                        if level == 1 and args.tie_indicators:
                            mask *= nested_mask
                        elif (level == 0 and args.patchify) and not args.low_level_only:
                            original_nested_mask = mask @ binary_inds / binary_inds.shape[0]   # [B, num_low]
                            if args.use_union_guidance \
                                    and raw_high_text_for_union is not None \
                                    and prompt_high_text_for_union is not None:
                                img_n = images / (images.norm(dim=-1, keepdim=True) + 1e-8)
                                r_n = raw_high_text_for_union    / (raw_high_text_for_union.norm(dim=-1, keepdim=True) + 1e-8)
                                p_n = prompt_high_text_for_union / (prompt_high_text_for_union.norm(dim=-1, keepdim=True) + 1e-8)
                                r_sim = img_n @ r_n.T
                                p_sim = img_n @ p_n.T
                                B = images.shape[0]
                                num_classes = binary_inds.shape[0]

                                if args.use_uncertainty_routing:
                                    _utk = args.uncertainty_topk
                                    _tau = args.uncertainty_temperature
                                    _src = args.uncertainty_source
                                    r_topk_val, r_topk_idx = r_sim.topk(_utk, dim=1)
                                    p_topk_val, p_topk_idx = p_sim.topk(_utk, dim=1)
                                    if _src == 'raw':
                                        cand_scores = torch.full((B, num_classes), -1e9, device=images.device)
                                        cand_mask = torch.zeros(B, num_classes, device=images.device)
                                        cand_scores.scatter_(1, r_topk_idx, r_topk_val)
                                        cand_mask.scatter_(1, r_topk_idx, 1.0)
                                    elif _src == 'prompt':
                                        cand_scores = torch.full((B, num_classes), -1e9, device=images.device)
                                        cand_mask = torch.zeros(B, num_classes, device=images.device)
                                        cand_scores.scatter_(1, p_topk_idx, p_topk_val)
                                        cand_mask.scatter_(1, p_topk_idx, 1.0)
                                    else:  # union
                                        raw_scores_full = torch.full((B, num_classes), -1e9, device=images.device)
                                        raw_mask = torch.zeros(B, num_classes, device=images.device)
                                        raw_scores_full.scatter_(1, r_topk_idx, r_topk_val)
                                        raw_mask.scatter_(1, r_topk_idx, 1.0)
                                        prompt_scores_full = torch.full((B, num_classes), -1e9, device=images.device)
                                        prompt_mask = torch.zeros(B, num_classes, device=images.device)
                                        prompt_scores_full.scatter_(1, p_topk_idx, p_topk_val)
                                        prompt_mask.scatter_(1, p_topk_idx, 1.0)
                                        cand_scores = torch.maximum(raw_scores_full, prompt_scores_full)
                                        cand_mask = torch.maximum(raw_mask, prompt_mask)
                                    candidate_class_weight = torch.softmax(cand_scores / _tau, dim=1)
                                    candidate_class_weight = candidate_class_weight * cand_mask
                                    candidate_class_weight = candidate_class_weight / (
                                        candidate_class_weight.sum(dim=1, keepdim=True) + 1e-8)
                                    candidate_class_weight = candidate_class_weight.detach()
                                    candidate_attr_guide = candidate_class_weight @ binary_inds
                                    candidate_attr_guide = candidate_attr_guide / (
                                        candidate_attr_guide.max(dim=1, keepdim=True)[0] + 1e-8)
                                    candidate_attr_guide = candidate_attr_guide.detach()
                                    _beta = args.uncertainty_beta
                                    # stats
                                    if _ug_active:
                                        _ug_total += B
                                        _ug_raw_hit  += (r_topk_idx == labels.unsqueeze(1)).any(1).sum().item()
                                        _ug_prom_hit += (p_topk_idx == labels.unsqueeze(1)).any(1).sum().item()
                                        if _src == 'raw':
                                            _actual_idx = r_topk_idx
                                        elif _src == 'prompt':
                                            _actual_idx = p_topk_idx
                                        else:
                                            _actual_idx = torch.cat([r_topk_idx, p_topk_idx], dim=1)
                                        _ug_actual_hit += (_actual_idx == labels.unsqueeze(1)).any(1).sum().item()
                                        _ug_cand_size_sum += float(cand_mask.sum().item())
                                        # entropy & max of softmax weights (only over candidates)
                                        _w = candidate_class_weight
                                        _w_pos = _w[cand_mask.bool()]  # flatten all candidate weights
                                        # per-sample entropy
                                        _eps = 1e-8
                                        _ent_per_sample = -(candidate_class_weight * (candidate_class_weight + _eps).log()).sum(1)
                                        _ug_entropy_sum += float(_ent_per_sample.sum().item())
                                        _ug_wmax_sum += float(candidate_class_weight.max(dim=1)[0].sum().item())
                                        _ug_orig_sum  += float(original_nested_mask.mean().item()) * B; _ug_orig_n  += B
                                        _ug_guide_sum += float(candidate_attr_guide.mean().item()) * B; _ug_guide_n += B
                                else:
                                    # original multi-hot union guidance
                                    r_idx = r_sim.topk(args.union_topk, dim=1).indices
                                    p_idx = p_sim.topk(args.union_topk, dim=1).indices
                                    cand = torch.zeros(B, num_classes, device=images.device)
                                    if args.union_guidance_mode in ('union', 'raw_only'):
                                        cand.scatter_(1, r_idx, 1.0)
                                    if args.union_guidance_mode in ('union', 'prompt_only'):
                                        cand.scatter_(1, p_idx, 1.0)
                                    cand = cand.detach()
                                    candidate_attr_guide = cand @ binary_inds
                                    candidate_attr_guide = candidate_attr_guide / (
                                        candidate_attr_guide.max(dim=1, keepdim=True)[0] + 1e-8)
                                    candidate_attr_guide = candidate_attr_guide.detach()
                                    _beta = args.union_beta
                                    # stats
                                    if _ug_active:
                                        _ug_total += B
                                        _ug_raw_hit  += (r_idx == labels.unsqueeze(1)).any(1).sum().item()
                                        _ug_prom_hit += (p_idx == labels.unsqueeze(1)).any(1).sum().item()
                                        if args.union_guidance_mode == 'raw_only':
                                            _actual_idx = r_idx
                                        elif args.union_guidance_mode == 'prompt_only':
                                            _actual_idx = p_idx
                                        else:
                                            _actual_idx = torch.cat([r_idx, p_idx], dim=1)
                                        _ug_actual_hit += (_actual_idx == labels.unsqueeze(1)).any(1).sum().item()
                                        _ug_cand_size_sum += float(cand.sum().item())
                                        _ug_orig_sum  += float(original_nested_mask.mean().item()) * B; _ug_orig_n  += B
                                        _ug_guide_sum += float(candidate_attr_guide.mean().item()) * B; _ug_guide_n += B

                                fused = (1 - _beta) * original_nested_mask + _beta * candidate_attr_guide
                                nested_mask = fused.view([fused.shape[0], 1, 1, fused.shape[-1]])
                                if _ug_active and args.use_uncertainty_routing:
                                    _ug_fused_sum += float(fused.mean().item()) * B; _ug_fused_n += B
                                elif _ug_active:
                                    _ug_fused_sum += float(fused.mean().item()) * B; _ug_fused_n += B
                            else:
                                nested_mask = original_nested_mask.view(
                                    [original_nested_mask.shape[0], 1, 1, original_nested_mask.shape[-1]])

                        output += classifiers[level](similarity, mask) / num_samples
                        perc_active = (mask > 0.01).cpu().numpy().mean()
                        avg_perc_active[level] += perc_active
                else:
                    output = classifiers[level](similarity)

                if level == 1 or args.low_level_only:
                    output = args.reduction_func(output, dim=[1, 2])

                loss = criterion(output, labels)

                loss_high.update(loss.item(), output.shape[0]) if level == 0 and not args.low_level_only else \
                    loss_low.update(loss.item(), output.shape[0])
                acc1, acc5 = accuracy(output, labels, topk=(1, 5))
                top1_high.update(acc1[0], output.shape[0]) if level == 0 and not args.low_level_only else \
                    top1_low.update(acc1[0], output.shape[0])

                cur_perc_high = 1. if args.low_level_only or not args.discovery else avg_perc_active[0] / (batch + 1)
                cur_perc_low = 1. if not args.patchify or not args.discovery else avg_perc_active[-1] / (batch + 1)

                # coarse error analysis: at level==0, check if GT is in top-k candidates
                if _ce_active and level == 0:
                    _ce_total += labels.shape[0]
                    _high_pred = output.argmax(dim=1)
                    _high_correct_mask = (_high_pred == labels)
                    _ce_high_correct += _high_correct_mask.sum().item()
                    _high_wrong_mask = ~_high_correct_mask
                    if _high_wrong_mask.any():
                        _img_n = images / (images.norm(dim=-1, keepdim=True) + 1e-8)
                        _r_n = raw_high_text_for_union / (raw_high_text_for_union.norm(dim=-1, keepdim=True) + 1e-8)
                        _p_n = prompt_high_text_for_union / (prompt_high_text_for_union.norm(dim=-1, keepdim=True) + 1e-8)
                        _utk = args.uncertainty_topk if args.use_uncertainty_routing else args.union_topk
                        _r_sim = _img_n @ _r_n.T
                        _p_sim = _img_n @ _p_n.T
                        _r_topk = _r_sim.topk(_utk, dim=1).indices
                        _p_topk = _p_sim.topk(_utk, dim=1).indices
                        _u_topk = torch.cat([_r_topk, _p_topk], dim=1)
                        _labs_w = labels[_high_wrong_mask].unsqueeze(1)
                        _ce_wrong_raw_has_gt  += (_r_topk[_high_wrong_mask] == _labs_w).any(1).sum().item()
                        _ce_wrong_prom_has_gt += (_p_topk[_high_wrong_mask] == _labs_w).any(1).sum().item()
                        _ce_wrong_union_has_gt += (_u_topk[_high_wrong_mask] == _labs_w).any(1).sum().item()

            btime.update(time.time() - end)
            end = time.time()

            if batch % args.print_freq == 0:
                print('Test: [{0}/{1}]\t'
                      'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                      'lossHigh {losshigh.val:.3f} ({losshigh.avg:.3f})\t'
                      'lossLow {losslow.val:.3f} ({losslow.avg:.3f})\t'
                      'Acc@1High {top1high.val:.3f} ({top1high.avg:.3f})\t'
                      'Acc@1Low {top1low.val:.3f} ({top1low.avg:.3f})\t'
                      'Avg Perc Act High {perc_high:.4f}\t'
                      'Avg Perc Act Low {perc_low:.4f}'.format(
                    batch, len(loader), batch_time=btime,
                    losshigh=loss_high, losslow=loss_low,
                    top1high=top1_high, top1low=top1_low,
                    perc_high=cur_perc_high, perc_low=cur_perc_low))

        avg_perc_active_high = 1. if args.low_level_only or not args.discovery else avg_perc_active[0] / (batch + 1.)
        avg_perc_active_low = 1. if not args.patchify or not args.discovery else avg_perc_active[-1] / (batch + 1.)

        print(' Validation Acc@1 High {top1high.avg:.3f} \t'
              'Validation Acc@1 Low {top1low.avg:.3f}\n\n'.format(top1high=top1_high, top1low=top1_low))

        # dual diagnostics: compare raw vs prompt high text via cosine similarity only
        # does NOT affect loss, gradients, or any training metric above
        if dual_diag_path is not None and raw_high_text is not None and prompt_high_text is not None:
            raw_n  = raw_high_text  / (raw_high_text.norm(dim=-1,  keepdim=True) + 1e-8)
            prom_n = prompt_high_text / (prompt_high_text.norm(dim=-1, keepdim=True) + 1e-8)
            raw_t1 = raw_t5 = raw_t10 = 0
            prom_t1 = prom_t5 = prom_t10 = 0
            agree = prom_right_raw_wrong = raw_right_prom_wrong = total = 0
            for _, data in enumerate(loader):
                if len(data) == 2:
                    data = [data]
                else:
                    data = [data[:2], data[2:]]
                imgs = data[0][0].to('cuda', non_blocking=True)
                labs = data[0][1].type(torch.LongTensor).to('cuda', non_blocking=True)
                f = imgs / (imgs.norm(dim=-1, keepdim=True) + 1e-8)
                rs = f @ raw_n.T
                ps = f @ prom_n.T
                B = labs.shape[0]; total += B
                raw_t1  += (rs.topk(1,  dim=1).indices == labs.unsqueeze(1)).any(1).sum().item()
                raw_t5  += (rs.topk(5,  dim=1).indices == labs.unsqueeze(1)).any(1).sum().item()
                raw_t10 += (rs.topk(10, dim=1).indices == labs.unsqueeze(1)).any(1).sum().item()
                prom_t1  += (ps.topk(1,  dim=1).indices == labs.unsqueeze(1)).any(1).sum().item()
                prom_t5  += (ps.topk(5,  dim=1).indices == labs.unsqueeze(1)).any(1).sum().item()
                prom_t10 += (ps.topk(10, dim=1).indices == labs.unsqueeze(1)).any(1).sum().item()
                rp = rs.argmax(1); pp = ps.argmax(1)
                agree                += (rp == pp).sum().item()
                prom_right_raw_wrong += ((pp == labs) & (rp != labs)).sum().item()
                raw_right_prom_wrong += ((rp == labs) & (pp != labs)).sum().item()
            diag = (
                'Dual High Text Diagnostics\n'
                '  raw  top-1 acc:            {:.2f}%\n'
                '  prompt top-1 acc:          {:.2f}%\n'
                '  raw  top-5 contains GT:    {:.2f}%\n'
                '  prompt top-5 contains GT:  {:.2f}%\n'
                '  raw  top-10 contains GT:   {:.2f}%\n'
                '  prompt top-10 contains GT: {:.2f}%\n'
                '  top-1 agreement:           {:.2f}%\n'
                '  prompt right, raw wrong:   {:.2f}%\n'
                '  raw right, prompt wrong:   {:.2f}%\n'
            ).format(
                100*raw_t1/total,  100*prom_t1/total,
                100*raw_t5/total,  100*prom_t5/total,
                100*raw_t10/total, 100*prom_t10/total,
                100*agree/total,
                100*prom_right_raw_wrong/total,
                100*raw_right_prom_wrong/total,
            )
            print(diag)
            with open(dual_diag_path, 'a') as _f:
                _f.write(diag + '\n')

        # union guidance per-epoch stats
        if _ug_active and _ug_total > 0:
            _new = not os.path.exists(union_stats_path)
            with open(union_stats_path, 'a') as _f:
                if args.use_uncertainty_routing:
                    if _new:
                        _f.write('epoch,uncertainty_source,uncertainty_topk,uncertainty_temperature,'
                                 'uncertainty_beta,raw_topk_contains_gt,prompt_topk_contains_gt,'
                                 'actual_candidate_contains_gt,avg_candidate_size,'
                                 'candidate_weight_entropy,candidate_weight_max_mean,'
                                 'original_nested_mask_mean,candidate_attr_guide_mean,'
                                 'fused_nested_mask_mean\n')
                    _f.write('{},{},{},{},{},{:.4f},{:.4f},{:.4f},{:.4f},{:.6f},{:.6f},{:.6f},{:.6f},{:.6f}\n'.format(
                        epoch if epoch is not None else -1,
                        args.uncertainty_source, args.uncertainty_topk,
                        args.uncertainty_temperature, args.uncertainty_beta,
                        100.0 * _ug_raw_hit    / _ug_total,
                        100.0 * _ug_prom_hit   / _ug_total,
                        100.0 * _ug_actual_hit / _ug_total,
                        _ug_cand_size_sum / _ug_total,
                        _ug_entropy_sum / _ug_total,
                        _ug_wmax_sum / _ug_total,
                        _ug_orig_sum  / max(1, _ug_orig_n),
                        _ug_guide_sum / max(1, _ug_guide_n),
                        _ug_fused_sum / max(1, _ug_fused_n),
                    ))
                else:
                    if _new:
                        _f.write('epoch,union_guidance_mode,union_topk,union_beta,'
                                 'raw_topk_contains_gt,prompt_topk_contains_gt,actual_candidate_contains_gt,'
                                 'avg_candidate_size,original_nested_mask_mean,'
                                 'candidate_attr_guide_mean,fused_nested_mask_mean\n')
                    _f.write('{},{},{},{},{:.4f},{:.4f},{:.4f},{:.4f},{:.6f},{:.6f},{:.6f}\n'.format(
                        epoch if epoch is not None else -1,
                        args.union_guidance_mode, args.union_topk, args.union_beta,
                        100.0 * _ug_raw_hit    / _ug_total,
                        100.0 * _ug_prom_hit   / _ug_total,
                        100.0 * _ug_actual_hit / _ug_total,
                        _ug_cand_size_sum / _ug_total,
                        _ug_orig_sum  / max(1, _ug_orig_n),
                        _ug_guide_sum / max(1, _ug_guide_n),
                        _ug_fused_sum / max(1, _ug_fused_n),
                    ))

        # coarse error analysis: write per-epoch stats
        if _ce_active and _ce_total > 0:
            _ce_wrong = _ce_total - _ce_high_correct
            _new_ce = not os.path.exists(coarse_error_path)
            with open(coarse_error_path, 'a') as _f:
                if _new_ce:
                    _f.write('epoch,high_top1_acc,high_wrong_ratio,'
                             'high_wrong_but_raw_topk_has_gt,'
                             'high_wrong_but_prompt_topk_has_gt,'
                             'high_wrong_but_union_topk_has_gt\n')
                _high_acc = 100.0 * _ce_high_correct / _ce_total
                _wrong_ratio = 100.0 * _ce_wrong / _ce_total
                _wr_raw  = 100.0 * _ce_wrong_raw_has_gt  / max(1, _ce_wrong)
                _wr_prom = 100.0 * _ce_wrong_prom_has_gt / max(1, _ce_wrong)
                _wr_union= 100.0 * _ce_wrong_union_has_gt/ max(1, _ce_wrong)
                _f.write('{},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f}\n'.format(
                    epoch if epoch is not None else -1,
                    _high_acc, _wrong_ratio, _wr_raw, _wr_prom, _wr_union))

    return loss_low.avg + loss_high.avg, top1_low.avg, top1_high.avg, avg_perc_active_low, avg_perc_active_high


def save_checkpoint(state, is_best, filename='checkpoint.pth.tar'):
    torch.save(state, filename)
    if is_best:
        save_path_best = filename.split('.')[0] + '_best.pth.tar'
        shutil.copyfile(filename, save_path_best)


reduction_mapping = {
    'mean': torch.mean,
    'max': torch.amax,
    'sum': torch.sum
}

if __name__ == '__main__':
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() and args.device == 'cuda' else "cpu"

    if args.low_level_only and not args.patchify:
        raise ValueError('Cannot use only patches without turning on patchify..')

    concepts = [args.dataset]
    kl_scales = [1e-4]
    lrs = [0.005]
    priors = [1e-4, 1e-2, 0.1, 1.0]
    mults = [5.0]
    masks = [True]
    cversions = ['ViT-B/16']
    reduct_funcs = ['max']
    low_only = [False]
    patchify_flags = [True]
    tied_indicators = [True]
    print(clip.available_models())

    only_images = False

    params = [concepts, kl_scales, lrs, masks, priors, mults,
              cversions, reduct_funcs, low_only, patchify_flags, tied_indicators]
    for concept, kl_scale, lr, mask, prior, mult, \
            cversion, reduction, \
            low_level_only, patch_flag, tied_inds in itertools.product(*params):

        args.concept_name = concept
        args.discovery = mask
        args.learning_rate = lr
        args.prior = prior
        args.kl_scale = kl_scale
        args.multiplier_lr = mult
        args.only_images = only_images
        args.clip_version = cversion
        args.reduction_func = reduction_mapping[reduction]
        args.reduction = reduction
        args.patchify = patch_flag
        args.low_level_only = low_level_only
        args.tie_indicators = tied_inds
        if low_level_only or not patch_flag:
            args.tie_indicators = False
        if not patch_flag:
            if reduction == 'mean':
                continue
        if args.low_level_only and not args.patchify:
            continue
        if (args.low_level_only and tied_inds) or (not args.patchify and tied_inds):
            continue

        print(args)
        if only_images and mask:
            raise ValueError('Can\'t use only the image embeddings with discovery....')

        results_dir = utils.get_feature_dir(args)
        spec_dir = results_dir[:-6] + 'only_images/' * only_images + \
                   'low_level_only_' * args.low_level_only + \
                   'high_level_only_' * (not args.patchify) + \
                   '{}_{}/mask_{}_{}/{}_{}_multiplier_{}/'.format(
                       args.concept_name, args.reduction,
                       args.discovery, 'tied' if tied_inds else '', args.optimizer,
                       str(args.learning_rate).replace('.', ''),
                       str(args.multiplier_lr).replace('.', '_')
                   )
        if args.discovery:
            spec_dir += 'kl_scale_{}_prior_{}/'.format(str(args.kl_scale).replace('.', ''),
                                                       str(args.prior).replace('.', ''))

        # high_text_mode 标记，raw 模式不改路径，保持与原始 baseline 结果目录一致
        _htmode = args.high_text_mode
        _prompt_tag_map = {
            '{}':                            'prompt_raw',
            'a photo of a {}':               'prompt_photo',
            'a photo of a bird called {}':   'prompt_bird_called',
            'a photo of the bird species {}':'prompt_bird_species',
        }
        _prompt_tag = _prompt_tag_map.get(args.class_prompt_template, 'prompt_custom')
        if _htmode != 'raw':
            spec_dir += 'hightext_{}/'.format(_htmode)
            if _prompt_tag != 'prompt_raw':
                spec_dir += '{}/'.format(_prompt_tag)

        spec_dir += 'epoch{}/'.format(args.epochs)

        # union_experiments isolation: keep this script's outputs separate from main.py baseline
        spec_dir += 'union_experiments/'
        if args.use_uncertainty_routing:
            spec_dir += 'ur/s_{}/k{}/t{}/b{}/'.format(
                args.uncertainty_source, args.uncertainty_topk,
                str(args.uncertainty_temperature).replace('.', ''),
                str(args.uncertainty_beta).replace('.', ''))
        elif args.use_union_guidance:
            spec_dir += 'union_guidance/mode_{}/topk_{}/beta_{}/'.format(
                args.union_guidance_mode, args.union_topk,
                str(args.union_beta).replace('.', ''))
        else:
            spec_dir += 'baseline/'
        if args.run_tag:
            spec_dir += '{}/'.format(args.run_tag)

        if os.path.exists(spec_dir) and not args.eval:
            continue

        # compute image/patch similarities if requested
        clip_model, preprocess = None, None
        if args.compute_similarities:
            clip_model, preprocess = set_clip_model(args)
            with torch.no_grad():
                if not args.low_level_only:
                    compute_and_save_features(args, clip_model, preprocess, device=device, patchify=False)
                if args.patchify:
                    compute_and_save_features(args, clip_model, preprocess, device=device, patchify=True)
            args.compute_similarities = False

        concepts = []
        num_concepts = []

        dual_data = not args.low_level_only and args.patchify
        args.dual_data = dual_data
        if dual_data:
            train_loader, val_loader, classes = get_loaders(args, batch_size=args.batch_size,
                                                            dual_data=dual_data, use_test=args.use_test)
            concepts = [get_concepts(args.concept_name, False), get_concepts(args.concept_name, True)]
            binary_inds = get_concept_indicators(args.concept_name).to(device)
            num_concepts = [len(concepts[0]), len(concepts[1])]
            num_classes = len(classes)
        else:
            train_loader, val_loader, classes = get_loaders(args, patchify=args.patchify,
                                                            batch_size=args.batch_size, use_test=args.use_test)
            concepts = [get_concepts(args.concept_name, patchify=args.patchify)]
            num_concepts = [len(concepts[0])]
            num_classes = len(classes)
            binary_inds = get_concept_indicators(args.concept_name) if args.patchify \
                else torch.ones([num_classes, num_concepts[0]])
            binary_inds = binary_inds.to(device)

        os.makedirs(spec_dir, exist_ok=True)

        if not args.eval:
            with open(spec_dir + "args.txt", 'w') as f:
                f.write(str(args))
            writer = DummyWriter()

        # ── text feature loading ──────────────────────────────────────────────
        texts = []
        text_paths = []
        text_dir = get_feature_dir(args)

        _raw_high_path    = text_dir + '{}_{}_level_text_features.pt'.format(args.concept_name, 'high')
        _prompt_high_path = text_dir + '{}_high_level_text_features_{}.pt'.format(args.concept_name, _prompt_tag)
        _low_path         = text_dir + '{}_{}_level_text_features.pt'.format(args.concept_name, 'low')

        if not args.low_level_only:
            # raw mode uses original high text; prompt/dual use prompt high text
            text_paths.append(_raw_high_path if _htmode == 'raw' else _prompt_high_path)
        if args.patchify:
            text_paths.append(_low_path)  # low-level text never changes

        _clip_for_text = None
        for i, text_path in enumerate(text_paths):
            is_prompt_high = (not args.low_level_only and i == 0
                              and _htmode in ('prompt', 'dual')
                              and _prompt_tag != 'prompt_raw')
            if not os.path.exists(text_path):
                if is_prompt_high:
                    print('Computing prompt high text features: {}'.format(args.class_prompt_template))
                    if _clip_for_text is None:
                        _clip_for_text, _ = set_clip_model(args)
                        _clip_for_text = _clip_for_text.to(device)
                    from data_utils import label_paths as _label_paths
                    _cnames = [l.strip() for l in open(_label_paths[args.concept_name])]
                    _prompts = [args.class_prompt_template.format(n.replace('_', ' ')) for n in _cnames]
                    print('Example prompts:')
                    for _j, _p in enumerate(_prompts[:5], 1):
                        print('  {}. {}'.format(_j, _p))
                    with torch.no_grad():
                        _toks = torch.cat([clip.tokenize(_p) for _p in _prompts]).to(device)
                        _feats = _clip_for_text.encode_text(_toks).float()
                    os.makedirs(text_dir, exist_ok=True)
                    torch.save(_feats, text_path)
                    print('Saved to:', text_path)
                else:
                    warnings.warn('!!!! Warning !!!!\n The text features do not exist.\n'
                                  'Will create a new file\n'
                                  '!!!!!!!!!!!!!!!!!')
                    clip_model, _ = set_clip_model(args)
                    compute_and_save_features(args, clip_model.to(device), None, device=device,
                                              only_text=True,
                                              patchify=True if args.low_level_only or i == 1 else False)
            print('Loading text features from:', text_path)
            texts.append(torch.load(text_path).float())

        # dual mode: also load raw high text for diagnostics (not added to concept_sets)
        raw_high_text_for_diag = None
        prompt_high_text_for_diag = None
        if _htmode == 'dual' and not args.low_level_only:
            if os.path.exists(_raw_high_path):
                print('Loading raw high text for diagnostics from:', _raw_high_path)
                raw_high_text_for_diag = torch.load(_raw_high_path).float().to(device)
            else:
                warnings.warn('Raw high text not found for dual diagnostics: ' + _raw_high_path)
            # prompt text is texts[0] (already loaded above)
            prompt_high_text_for_diag = texts[0].to(device)

        # ── union guidance: load raw + prompt high text (independent of high_text_mode) ──
        raw_high_text_for_union = None
        prompt_high_text_for_union = None
        _union_prompt_tag_map = {
            '{}':                              'prompt_raw',
            'a photo of a {}':                 'prompt_photo',
            'a photo of a bird called {}':     'prompt_bird_called',
            'a photo of the bird species {}':  'prompt_bird_species',
        }
        _union_prompt_tag = _union_prompt_tag_map.get(args.union_prompt_template, 'prompt_custom')
        _union_prompt_path = text_dir + '{}_high_level_text_features_union_{}.pt'.format(
            args.concept_name, _union_prompt_tag)

        if args.use_union_guidance and not args.low_level_only:
            # raw high text: reuse default raw cache
            if not os.path.exists(_raw_high_path):
                warnings.warn('Raw high text not found, please run baseline once to generate: ' + _raw_high_path)
            else:
                raw_high_text_for_union = torch.load(_raw_high_path).float().to(device)

            # prompt high text: build via CLIP if missing, save under union-specific filename
            if not os.path.exists(_union_prompt_path):
                print('[union] Computing prompt high text features with template: {}'.format(
                    args.union_prompt_template))
                _clip_u, _ = set_clip_model(args)
                _clip_u = _clip_u.to(device)
                from data_utils import label_paths as _label_paths_u
                _cnames_u = [l.strip() for l in open(_label_paths_u[args.concept_name])]
                _prompts_u = [args.union_prompt_template.format(n.replace('_', ' ')) for n in _cnames_u]
                print('[union] Example prompts:')
                for _j, _p in enumerate(_prompts_u[:5], 1):
                    print('  {}. {}'.format(_j, _p))
                with torch.no_grad():
                    _toks_u = torch.cat([clip.tokenize(_p) for _p in _prompts_u]).to(device)
                    _feats_u = _clip_u.encode_text(_toks_u).float()
                os.makedirs(text_dir, exist_ok=True)
                torch.save(_feats_u, _union_prompt_path)
                del _clip_u
                torch.cuda.empty_cache()
            print('[union] Loading prompt high text from:', _union_prompt_path)
            prompt_high_text_for_union = torch.load(_union_prompt_path).float().to(device)

        # ── model setup ──────────────────────────────────────────────────────
        criterion = nn.CrossEntropyLoss().to(device)

        feat_emb = 512 if 'ViT' in args.clip_version else 1024

        classifiers = []
        discoverers = []
        if not args.low_level_only:
            classifiers.append(
                LinearClassifier(num_concepts[0] if not args.only_images else feat_emb, num_classes).to(device))
            if args.discovery and not args.only_images:
                discoverers.append(DiscoveryMechanism(feat_emb, num_concepts[0], prior=prior).to(device))
        if args.patchify:
            classifiers.append(
                LinearClassifier(num_concepts[-1] if not args.only_images else feat_emb, num_classes).to(device))
            if args.discovery and not args.only_images:
                discoverers.append(DiscoveryMechanism(feat_emb, num_concepts[-1], prior=prior).to(device))

        cparameters = [c.parameters() for c in classifiers]
        dparameters = [d.parameters() for d in discoverers]
        optimizer = get_optimizer(args, cparameters, dparameters)

        if args.eval:
            spec_dir = '{}/{}/{}'.format(spec_dir[:12], 'selected_results', spec_dir[13:])
            print(spec_dir)
            sys.exit()
            if not os.path.exists(spec_dir + 'checkpoint_best.pth.tar'):
                continue
            ckpt = torch.load(spec_dir + 'checkpoint_best.pth.tar')
            if not args.low_level_only:
                classifiers[0].load_state_dict(ckpt['state_dict_high'])
                if args.discovery:
                    discoverers[0].load_state_dict(ckpt['disc_state_dict_high'])
            if args.patchify:
                classifiers[-1].load_state_dict(ckpt['state_dict_low'])
                if args.discovery:
                    discoverers[-1].load_state_dict(ckpt['disc_state_dict_low'])

        os.makedirs(spec_dir + 'logs', exist_ok=True)
        logger = DummyLogger()
        start_time = time.time()
        num_samples = 1 if not args.discovery else 1

        # print text mode info at start of experiment
        print('========== Uncertainty Routing Experiment ==========')
        print('IMPORTANT: high branch uses raw high text; prompt high text is only used for candidate guidance.')
        print('use_union_guidance:        {}'.format(args.use_union_guidance))
        print('use_uncertainty_routing:   {}'.format(args.use_uncertainty_routing))
        print('uncertainty_source:        {}'.format(args.uncertainty_source))
        print('uncertainty_topk:          {}'.format(args.uncertainty_topk))
        print('uncertainty_temperature:   {}'.format(args.uncertainty_temperature))
        print('uncertainty_beta:          {}'.format(args.uncertainty_beta))
        print('union_guidance_mode:       {}'.format(args.union_guidance_mode))
        print('union_topk:               {}'.format(args.union_topk))
        print('union_beta:               {}'.format(args.union_beta))
        print('union_prompt_template: {}'.format(args.union_prompt_template))
        print('high_text_mode:        {}'.format(_htmode))
        print('class_prompt_template: {}'.format(args.class_prompt_template))
        print('raw  high text path:   {}'.format(_raw_high_path))
        print('prompt high text path: {}'.format(_union_prompt_path if args.use_union_guidance else 'n/a'))
        if not args.low_level_only:
            print('high text path:        {}'.format(text_paths[0]))
        if args.patchify:
            print('low  text path:        {}'.format(text_paths[-1]))
        print('spec_dir:              {}'.format(spec_dir))
        print('========================================================')

        # mirror banner into args.txt for record
        with open(spec_dir + "args.txt", 'a') as f:
            f.write('\n[union banner]\n')
            f.write('IMPORTANT: high branch uses raw high text; prompt high text is only used for candidate guidance.\n')
            f.write('use_union_guidance={}\n'.format(args.use_union_guidance))
            f.write('union_guidance_mode={}\n'.format(args.union_guidance_mode))
            f.write('union_topk={}\n'.format(args.union_topk))
            f.write('union_beta={}\n'.format(args.union_beta))
            f.write('union_prompt_template={}\n'.format(args.union_prompt_template))
            f.write('raw_high_text_path={}\n'.format(_raw_high_path))
            f.write('prompt_high_text_path={}\n'.format(
                _union_prompt_path if args.use_union_guidance else 'n/a'))

        ######################################################
        #################### MAIN LOOP #######################
        ######################################################
        best_acc_low, best_acc_high = 0., 0.
        best_acc_high_only = 0.
        best_acc_low_only  = 0.

        _dual_diag_path = spec_dir + 'dual_diagnostics.txt' if _htmode == 'dual' else None

        for epoch in range(args.epochs):

            for c in classifiers:
                c.train()
            if args.discovery:
                for d in discoverers:
                    d.train()
            loss, acc_low, acc_high = train(args, train_loader, texts,
                                            classifiers, criterion, optimizer,
                                            epoch, discoverers, binary_inds,
                                            raw_high_text_for_union=raw_high_text_for_union,
                                            prompt_high_text_for_union=prompt_high_text_for_union)

            for c in classifiers:
                c.eval()
            if args.discovery:
                for d in discoverers:
                    d.eval()
            val_loss, val_acc_low, val_acc_high, act_perc_low, act_perc_high = validate(
                args, val_loader, texts, classifiers, criterion, discoverers, num_samples, binary_inds,
                raw_high_text=raw_high_text_for_diag,
                prompt_high_text=prompt_high_text_for_diag,
                dual_diag_path=_dual_diag_path,
                raw_high_text_for_union=raw_high_text_for_union,
                prompt_high_text_for_union=prompt_high_text_for_union,
                union_stats_path=(spec_dir + ('uncertainty_routing_stats.csv' if args.use_uncertainty_routing
                                              else 'union_guidance_stats.txt'))
                                 if args.use_union_guidance else None,
                epoch=epoch,
                coarse_error_path=spec_dir + 'coarse_error_analysis.csv' if args.use_union_guidance else None)

            log_stats = 'Epoch: {}, Train Loss: {:.4f}, Train Acc Low: {:.4f}, Train Acc High: {:.4f},' \
                        'Val Loss: {:.4f}, Val Acc Low: {:.4f}, Val Acc High: {:.4f}, ' \
                        'Avg Perc Act Low: {:.4f}, Avg Perc Act High: {:.4f}\n\n'. \
                format(epoch, loss, acc_low, acc_high,
                       val_loss, val_acc_low, val_acc_high, act_perc_low, act_perc_high)

            with open(spec_dir + "log.txt", 'a') as f:
                f.write(log_stats)

            if val_acc_low >= best_acc_low and val_acc_high >= best_acc_high:
                best_acc_low = val_acc_low
                best_acc_high = val_acc_high
                save_checkpoint({
                    'epoch': epoch + 1,
                    'state_dict_high': classifiers[0].state_dict() if not args.low_level_only else None,
                    'state_dict_low': classifiers[-1].state_dict() if args.patchify else None,
                    'disc_state_dict_high': discoverers[0].state_dict() if not args.low_level_only and args.discovery else None,
                    'disc_state_dict_low': discoverers[-1].state_dict() if args.patchify and args.discovery else None,
                    'best_acc1_low': best_acc_low,
                    'best_acc1_high': best_acc_high,
                    'optimizer': optimizer.state_dict(),
                }, is_best=True, filename=spec_dir + 'checkpoint.pth.tar')
                with open(spec_dir + 'best_acc.txt', 'w') as f:
                    f.write('Best acc low: {}, Best acc high: {}'.format(best_acc_low, best_acc_high))

            if val_acc_high >= best_acc_high_only:
                best_acc_high_only = val_acc_high
                with open(spec_dir + 'best_acc_high.txt', 'w') as f:
                    f.write('Best acc high: {}, corresponding low: {}'.format(best_acc_high_only, val_acc_low))

            if val_acc_low >= best_acc_low_only:
                best_acc_low_only = val_acc_low
                with open(spec_dir + 'best_acc_low.txt', 'w') as f:
                    f.write('Best acc low: {}, corresponding high: {}'.format(best_acc_low_only, val_acc_high))

            if epoch % 5 == 0:
                save_checkpoint({
                    'epoch': epoch + 1,
                    'state_dict_high': classifiers[0].state_dict() if not args.low_level_only else None,
                    'state_dict_low': classifiers[-1].state_dict() if args.patchify else None,
                    'disc_state_dict_high': discoverers[0].state_dict() if not args.low_level_only and args.discovery else None,
                    'disc_state_dict_low': discoverers[-1].state_dict() if args.patchify and args.discovery else None,
                    'best_acc1_low': best_acc_low,
                    'best_acc1_high': best_acc_high,
                    'optimizer': optimizer.state_dict(),
                }, is_best=False, filename=spec_dir + 'checkpoint.pth.tar')

            writer.add_scalar('Loss/train', loss, epoch)
            writer.add_scalar('Loss/test', val_loss, epoch)
            writer.add_scalar('Accuracy/train_low', acc_low, epoch)
            writer.add_scalar('Accuracy/train_high', acc_high, epoch)
            writer.add_scalar('Accuracy/test_low', val_acc_low, epoch)
            writer.add_scalar('Accuracy/test_high', val_acc_high, epoch)
            writer.add_scalar('Sparsity/Low', act_perc_low, epoch)
            writer.add_scalar('Sparsity/High', act_perc_high, epoch)
            print('Epoch: {}, Top Validation Acc@1 High {:.3f}, '
                  'Top Validation Acc@1 Low {:.3f}'.format(epoch, best_acc_high, best_acc_low))

        del optimizer, classifiers, discoverers, logger, criterion, cparameters, dparameters, val_loader, train_loader

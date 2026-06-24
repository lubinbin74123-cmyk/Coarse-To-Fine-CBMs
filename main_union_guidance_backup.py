import warnings
warnings.filterwarnings('ignore', message='pkg_resources is deprecated')
import os
import random
import sys
import time
from pathlib import Path
import clip
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import utils
from clip.clip import _transform
import warnings
import argparse
from networks import LinearClassifier, DiscoveryMechanism

import tensorboard_logger as tlogger
from utils import get_optimizer, compute_and_save_features, AverageMeter, accuracy
from data_utils import get_loaders, get_concepts, get_feature_dir, get_concept_indicators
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
parser.add_argument('--seed', type=int, default=0,
                    help='Random seed for Python, NumPy, PyTorch, and CUDA.')
parser.add_argument('--use_late_fusion', action='store_true',
                    help='Enable validation-only high/low late fusion.')
parser.add_argument('--fusion_alpha', type=float, default=0.7,
                    help='Late fusion weight: alpha*high_logits + (1-alpha)*low_logits.')
parser.add_argument('--low_scale', type=float, default=1.0,
                    help='Validation-only scale applied to low logits before late fusion.')
parser.add_argument('--use_confidence_routing', action='store_true',
                    help='Use validation-only confidence routing from high logits to fused logits.')
parser.add_argument('--confidence_threshold', type=float, default=0.6,
                    help='Route to fused logits when max high probability is below this threshold.')
parser.add_argument('--use_soft_routing', action='store_true',
                    help='Use soft confidence routing between high and fused logits during validation.')
parser.add_argument('--routing_tau', type=float, default=0.1,
                    help='Temperature for soft routing sigmoid((threshold - confidence) / tau).')
parser.add_argument('--use_agreement_routing', action='store_true',
                    help='Use validation-only routing based on high confidence and high/low disagreement.')
parser.add_argument('--agreement_weight', type=float, default=1.0,
                    help='Weight for high/low disagreement in soft agreement routing.')
parser.add_argument('--confidence_weight', type=float, default=1.0,
                    help='Weight for high uncertainty in soft agreement routing.')
parser.add_argument('--use_confidence_diff_routing', action='store_true',
                    help='Use validation-only routing weighted by low-vs-high confidence difference.')
parser.add_argument('--diff_tau', type=float, default=0.1,
                    help='Temperature for confidence difference routing sigmoid((low_conf-high_conf)/tau).')
parser.add_argument('--use_low_to_high_distill', action='store_true',
                    help='Enable optional training-time low-to-high consistency/distillation.')
parser.add_argument('--low_loss_weight', type=float, default=1.0,
                    help='Weight for low-branch cross-entropy loss during training.')
parser.add_argument('--high_loss_weight', type=float, default=1.0,
                    help='Weight for high-branch cross-entropy loss during training.')
parser.add_argument('--distill_weight', type=float, default=0.0,
                    help='Weight for optional low-to-high distillation loss.')
parser.add_argument('--distill_temperature', type=float, default=2.0,
                    help='Temperature for KL-based low-to-high distillation.')
parser.add_argument('--distill_start_epoch', type=int, default=100,
                    help='First epoch where low-to-high distillation can be applied.')
parser.add_argument('--distill_mode', type=str, default='kl_low_to_high',
                    choices=['kl_low_to_high', 'symmetric_kl', 'ce_pseudo_low'],
                    help='Distillation objective: low teacher KL, symmetric KL, or low pseudo-label CE.')
parser.add_argument('--pseudo_margin', type=float, default=0.1,
                    help='Require low_conf > high_conf + pseudo_margin for ce_pseudo_low distillation.')
parser.add_argument('--pseudo_min_low_conf', type=float, default=0.0,
                    help='Require low_conf above this threshold for ce_pseudo_low distillation.')
parser.add_argument('--pseudo_max_high_conf', type=float, default=1.0,
                    help='Require high_conf below this threshold for ce_pseudo_low distillation.')


def set_random_seed(seed):
    """Set common RNG seeds for more reproducible experiment repeats."""
    if seed is None:
        return
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def metric_to_float(value):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        if value.numel() == 0:
            return None
        return float(value.detach().cpu().reshape(-1)[0].item())
    return float(value)


def format_metric(value, digits=4):
    value = metric_to_float(value)
    if value is None:
        return ''
    return ('{:.' + str(digits) + 'f}').format(value)


def compact_eval_value(value):
    text = '{:.6f}'.format(float(value)).rstrip('0')
    if text.endswith('.'):
        text += '0'
    return text.replace('-', 'm').replace('.', '')


def ensure_parent_dir(file_path):
    parent = os.path.dirname(os.path.abspath(str(file_path)))
    if parent:
        os.makedirs(parent, exist_ok=True)


def build_eval_output_dir(spec_dir, args):
    eval_tag = 'a{}_s{}_thr{}_tau{}_agree{}_conf{}'.format(
        compact_eval_value(args.fusion_alpha),
        compact_eval_value(args.low_scale),
        compact_eval_value(args.confidence_threshold),
        compact_eval_value(args.routing_tau),
        compact_eval_value(args.agreement_weight),
        compact_eval_value(args.confidence_weight),
    )
    if getattr(args, 'use_confidence_diff_routing', False):
        eval_tag += '_dt{}'.format(compact_eval_value(args.diff_tau))
    project_root = Path(__file__).resolve().parent
    return project_root / 'analysis_outputs' / 'eval_outputs' / args.run_tag / eval_tag


def build_union_stats_path(args):
    project_root = Path(__file__).resolve().parent
    prior_tag = str(args.prior).replace('.', '')
    return (project_root / 'analysis_outputs' / 'union_guidance_stats' /
            args.run_tag / ('prior_' + prior_tag) / 'union_guidance_stats.txt')


def build_short_checkpoint_dir(args):
    project_root = Path(__file__).resolve().parent
    prior_tag = str(args.prior).replace('.', '')
    return project_root / 'analysis_outputs' / 'checkpoints' / args.run_tag / ('prior_' + prior_tag)


def write_high_correction_analysis(args, metrics, epoch, output_path=None):
    if not metrics or metrics.get('validation_samples', 0) <= 0:
        return

    if output_path is None:
        output_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            'analysis_outputs',
            'high_correction_analysis.txt')
    columns = [
        'run_tag',
        'epoch',
        'fusion_alpha',
        'low_scale',
        'confidence_threshold',
        'routing_tau',
        'agreement_weight',
        'confidence_weight',
        'diff_tau',
        'validation_samples',
        'high_wrong_total',
        'high_wrong_but_low_correct',
        'high_wrong_but_fusion_correct',
        'high_wrong_but_routing_correct',
        'high_wrong_but_soft_routing_correct',
        'high_wrong_but_agreement_routing_correct',
        'high_wrong_but_soft_agreement_routing_correct',
        'high_wrong_but_confidence_diff_routing_correct',
        'high_wrong_but_confidence_diff_fusion_routing_correct',
        'high_wrong_but_low_correct_pct',
        'high_wrong_but_fusion_correct_pct',
        'high_wrong_but_routing_correct_pct',
        'high_wrong_but_soft_routing_correct_pct',
        'high_wrong_but_agreement_routing_correct_pct',
        'high_wrong_but_soft_agreement_routing_correct_pct',
        'high_wrong_but_confidence_diff_routing_correct_pct',
        'high_wrong_but_confidence_diff_fusion_routing_correct_pct',
        'avg_high_confidence_when_correct',
        'avg_high_confidence_when_wrong',
        'avg_confidence_of_corrected_samples',
        'fusion_top1_acc',
        'fusion_top5_acc',
        'routing_top1_acc',
        'soft_routing_top1_acc',
        'agreement_routing_top1_acc',
        'soft_agreement_routing_top1_acc',
        'confidence_diff_routing_top1_acc',
        'confidence_diff_fusion_routing_top1_acc',
        'routing_gain_over_high',
        'agreement_corrected_count',
        'soft_agreement_corrected_count',
        'confidence_diff_corrected_count',
        'confidence_diff_fusion_corrected_count',
    ]
    header = ','.join(columns)
    write_mode = 'a'
    is_new = not os.path.exists(output_path)
    if not is_new:
        try:
            with open(output_path, 'r') as existing:
                old_header = existing.readline().strip()
            if old_header != header:
                write_mode = 'w'
                is_new = True
        except OSError:
            write_mode = 'w'
            is_new = True
    ensure_parent_dir(output_path)
    with open(output_path, write_mode) as handle:
        if is_new:
            handle.write(header + '\n')
        values = [
            args.run_tag,
            epoch if epoch is not None else -1,
            args.fusion_alpha,
            args.low_scale,
            args.confidence_threshold,
            args.routing_tau,
            args.agreement_weight,
            args.confidence_weight,
            args.diff_tau,
            metrics.get('validation_samples', 0),
            metrics.get('high_wrong_total', 0),
            metrics.get('high_wrong_but_low_correct', 0),
            metrics.get('high_wrong_but_fusion_correct', 0),
            metrics.get('high_wrong_but_routing_correct', 0),
            metrics.get('high_wrong_but_soft_routing_correct', 0),
            metrics.get('high_wrong_but_agreement_routing_correct', 0),
            metrics.get('high_wrong_but_soft_agreement_routing_correct', 0),
            metrics.get('high_wrong_but_confidence_diff_routing_correct', 0),
            metrics.get('high_wrong_but_confidence_diff_fusion_routing_correct', 0),
            format_metric(metrics.get('high_wrong_but_low_correct_pct'), 4),
            format_metric(metrics.get('high_wrong_but_fusion_correct_pct'), 4),
            format_metric(metrics.get('high_wrong_but_routing_correct_pct'), 4),
            format_metric(metrics.get('high_wrong_but_soft_routing_correct_pct'), 4),
            format_metric(metrics.get('high_wrong_but_agreement_routing_correct_pct'), 4),
            format_metric(metrics.get('high_wrong_but_soft_agreement_routing_correct_pct'), 4),
            format_metric(metrics.get('high_wrong_but_confidence_diff_routing_correct_pct'), 4),
            format_metric(metrics.get('high_wrong_but_confidence_diff_fusion_routing_correct_pct'), 4),
            format_metric(metrics.get('avg_high_confidence_when_correct'), 6),
            format_metric(metrics.get('avg_high_confidence_when_wrong'), 6),
            format_metric(metrics.get('avg_confidence_of_corrected_samples'), 6),
            format_metric(metrics.get('fusion_top1_acc'), 4),
            format_metric(metrics.get('fusion_top5_acc'), 4),
            format_metric(metrics.get('routing_top1_acc'), 4),
            format_metric(metrics.get('soft_routing_top1_acc'), 4),
            format_metric(metrics.get('agreement_routing_top1_acc'), 4),
            format_metric(metrics.get('soft_agreement_routing_top1_acc'), 4),
            format_metric(metrics.get('confidence_diff_routing_top1_acc'), 4),
            format_metric(metrics.get('confidence_diff_fusion_routing_top1_acc'), 4),
            format_metric(metrics.get('routing_gain_over_high'), 4),
            metrics.get('agreement_corrected_count', 0),
            metrics.get('soft_agreement_corrected_count', 0),
            metrics.get('confidence_diff_corrected_count', 0),
            metrics.get('confidence_diff_fusion_corrected_count', 0),
        ]
        handle.write(','.join(str(value) for value in values) + '\n')


def set_clip_model(args, device='cuda'):
    clip_model, _ = clip.load(args.clip_version, device)
    patch_transform = _transform(clip_model.visual.input_resolution, pil_flag=False, norm_flag=True)
    return clip_model, patch_transform


def compute_low_to_high_distill_loss(args, high_logits, low_logits):
    pseudo_stats = {
        'pseudo_selected_count': 0,
        'pseudo_total_count': 0,
        'pseudo_low_conf_sum': 0.0,
        'pseudo_high_conf_sum': 0.0,
    }
    if high_logits is None or low_logits is None:
        return None, pseudo_stats
    if high_logits.shape != low_logits.shape:
        return None, pseudo_stats

    pseudo_stats['pseudo_total_count'] = int(high_logits.shape[0])

    if args.distill_mode == 'ce_pseudo_low':
        with torch.no_grad():
            high_probs = F.softmax(high_logits, dim=1)
            low_probs = F.softmax(low_logits, dim=1)
            high_conf, high_pred = high_probs.max(dim=1)
            low_conf, low_pred = low_probs.max(dim=1)
            low_pred = low_pred.detach()
            pseudo_mask = (
                low_conf.gt(high_conf + args.pseudo_margin)
                & low_conf.gt(args.pseudo_min_low_conf)
                & high_conf.lt(args.pseudo_max_high_conf)
                & high_pred.ne(low_pred)
            )
            selected_count = int(pseudo_mask.sum().item())
            pseudo_stats['pseudo_selected_count'] = selected_count
            if selected_count > 0:
                pseudo_stats['pseudo_low_conf_sum'] = float(low_conf[pseudo_mask].sum().item())
                pseudo_stats['pseudo_high_conf_sum'] = float(high_conf[pseudo_mask].sum().item())
        if not pseudo_mask.any():
            return high_logits.new_zeros(()), pseudo_stats
        return F.cross_entropy(high_logits[pseudo_mask], low_pred[pseudo_mask]), pseudo_stats

    temperature = max(args.distill_temperature, 1e-8)
    low_teacher = F.softmax(low_logits / temperature, dim=1).detach()
    high_student = F.log_softmax(high_logits / temperature, dim=1)
    low_to_high = F.kl_div(high_student, low_teacher, reduction='batchmean') * temperature * temperature

    if args.distill_mode == 'kl_low_to_high':
        return low_to_high, pseudo_stats

    high_teacher = F.softmax(high_logits / temperature, dim=1).detach()
    low_student = F.log_softmax(low_logits / temperature, dim=1)
    high_to_low = F.kl_div(low_student, high_teacher, reduction='batchmean') * temperature * temperature
    return 0.5 * (low_to_high + high_to_low), pseudo_stats


def train(args, loader, concept_sets, classifiers, criterion, optimizer, epoch, discoverers, binary_inds,
          raw_high_text_for_union=None, prompt_high_text_for_union=None):
    btime, dtime, loss_low, loss_high, top1_low, top1_high, distill_meter, pseudo_ratio_meter = [
        AverageMeter() for _ in range(8)
    ]
    start_time = time.time()
    nested_mask = 1.
    pseudo_selected_count = 0
    pseudo_total_count = 0
    pseudo_low_conf_sum = 0.0
    pseudo_high_conf_sum = 0.0

    for batch, data in enumerate(loader):
        dtime.update(time.time() - start_time)
        total_loss = 0.
        batch_high_logits = None
        batch_low_logits = None
        batch_distill_n = 1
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
                            r_idx = r_sim.topk(args.union_topk, dim=1).indices
                            p_idx = p_sim.topk(args.union_topk, dim=1).indices
                            B = images.shape[0]
                            num_classes = binary_inds.shape[0]
                            cand = torch.zeros(B, num_classes, device=images.device)
                            if args.union_guidance_mode in ('union', 'raw_only'):
                                cand.scatter_(1, r_idx, 1.0)
                            if args.union_guidance_mode in ('union', 'prompt_only'):
                                cand.scatter_(1, p_idx, 1.0)
                            cand = cand.detach()
                            candidate_attr_guide = cand @ binary_inds                       # [B, num_low]
                            candidate_attr_guide = candidate_attr_guide / (
                                candidate_attr_guide.max(dim=1, keepdim=True)[0] + 1e-8)
                            candidate_attr_guide = candidate_attr_guide.detach()
                        fused = (1 - args.union_beta) * original_nested_mask \
                                + args.union_beta * candidate_attr_guide
                        nested_mask = fused.view([fused.shape[0], 1, 1, fused.shape[-1]])
                    else:
                        nested_mask = original_nested_mask.view(
                            [original_nested_mask.shape[0], 1, 1, original_nested_mask.shape[-1]])

                output = classifiers[level](similarity, mask=mask)
            else:
                output = classifiers[level](similarity)

            if level == 1 or args.low_level_only:
                output = args.reduction_func(output, dim=[1, 2])

            if not args.low_level_only:
                if level == 0:
                    batch_high_logits = output
                    batch_distill_n = output.shape[0]
                elif level == 1:
                    batch_low_logits = output
                    batch_distill_n = output.shape[0]

            ce_loss = criterion(output, labels)
            if level == 0 and not args.low_level_only:
                loss = args.high_loss_weight * ce_loss + args.kl_scale * kl
            else:
                loss = args.low_loss_weight * ce_loss + args.kl_scale * kl

            loss_high.update(loss.item(), output.shape[0]) if level == 0 and not args.low_level_only else \
                loss_low.update(loss.item(), output.shape[0])
            acc1, acc5 = accuracy(output, labels, topk=(1, 5))
            top1_high.update(acc1[0], output.shape[0]) if level == 0 and not args.low_level_only else \
                top1_low.update(acc1[0], output.shape[0])
            total_loss += loss

        distill_loss = None
        distill_active = (
            args.use_low_to_high_distill
            and args.distill_weight > 0
            and epoch >= args.distill_start_epoch
            and batch_high_logits is not None
            and batch_low_logits is not None
        )
        if distill_active:
            distill_loss, pseudo_stats = compute_low_to_high_distill_loss(
                args, batch_high_logits, batch_low_logits)
        else:
            pseudo_stats = {
                'pseudo_selected_count': 0,
                'pseudo_total_count': batch_distill_n,
                'pseudo_low_conf_sum': 0.0,
                'pseudo_high_conf_sum': 0.0,
            }
        if distill_loss is not None:
            total_loss = total_loss + args.distill_weight * distill_loss
            distill_meter.update(float(distill_loss.detach().item()), batch_distill_n)
        else:
            distill_meter.update(0.0, batch_distill_n)

        batch_pseudo_selected = int(pseudo_stats.get('pseudo_selected_count', 0))
        batch_pseudo_total = int(pseudo_stats.get('pseudo_total_count', batch_distill_n))
        pseudo_selected_count += batch_pseudo_selected
        pseudo_total_count += batch_pseudo_total
        pseudo_low_conf_sum += float(pseudo_stats.get('pseudo_low_conf_sum', 0.0))
        pseudo_high_conf_sum += float(pseudo_stats.get('pseudo_high_conf_sum', 0.0))
        pseudo_ratio_meter.update(
            batch_pseudo_selected / max(1, batch_pseudo_total),
            max(1, batch_pseudo_total))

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
                  'distillLoss {distill.val:.4f} ({distill.avg:.4f})\t'
                  'pseudoRatio {pseudo_ratio.val:.4f} ({pseudo_ratio.avg:.4f})\t'
                  'Acc@1High {top1high.val:.3f} ({top1high.avg:.3f})\t'
                  'Acc@1Low {top1low.val:.3f} ({top1low.avg:.3f})'.format(
                epoch, batch + 1, len(loader), batch_time=btime,
                data_time=dtime, losshigh=loss_high, losslow=loss_low,
                distill=distill_meter, pseudo_ratio=pseudo_ratio_meter,
                top1high=top1_high, top1low=top1_low))
            sys.stdout.flush()

    avg_low_conf_selected = pseudo_low_conf_sum / max(1, pseudo_selected_count)
    avg_high_conf_selected = pseudo_high_conf_sum / max(1, pseudo_selected_count)
    distill_stats = {
        'pseudo_selected_count': pseudo_selected_count,
        'pseudo_selected_ratio': pseudo_selected_count / max(1, pseudo_total_count),
        'avg_low_conf_selected': avg_low_conf_selected if pseudo_selected_count > 0 else 0.0,
        'avg_high_conf_selected': avg_high_conf_selected if pseudo_selected_count > 0 else 0.0,
    }

    print(' Training Acc@1 High {top1high.avg:.3f} \t'
          'Training Acc@1 Low {top1low.avg:.3f}\t'
          'Distill Loss {distill.avg:.4f}\t'
          'Pseudo Selected Ratio {pseudo_ratio:.4f}\n'.format(
              top1high=top1_high, top1low=top1_low,
              distill=distill_meter,
              pseudo_ratio=distill_stats['pseudo_selected_ratio']))

    return loss_low.avg + loss_high.avg, top1_low.avg, top1_high.avg, distill_meter.avg, distill_stats


def validate(args, loader, concept_sets, classifiers, criterion, discoverers, num_samples, binary_inds,
             raw_high_text=None, prompt_high_text=None, dual_diag_path=None,
             raw_high_text_for_union=None, prompt_high_text_for_union=None,
             union_stats_path=None, epoch=None, high_correction_path=None):
    btime, loss_low, loss_high, top1_low, top1_high = [AverageMeter() for _ in range(5)]
    avg_perc_active = [0. for _ in classifiers]
    nested_mask = 1.
    args._last_fusion_metrics = {}

    # union guidance running stats (means accumulated across batches)
    _ug_active = (args.use_union_guidance
                  and raw_high_text_for_union is not None
                  and prompt_high_text_for_union is not None
                  and union_stats_path is not None)
    _ug_total = 0
    _ug_raw_hit = _ug_prom_hit = _ug_actual_hit = 0
    _ug_cand_size_sum = 0.0
    _ug_orig_sum = _ug_guide_sum = _ug_fused_sum = 0.0
    _ug_orig_n = _ug_guide_n = _ug_fused_n = 0
    _enhanced_eval = (
        args.use_late_fusion or args.use_confidence_routing
        or args.use_soft_routing or args.use_agreement_routing
        or args.use_confidence_diff_routing
    ) and not args.low_level_only
    fusion_top1, fusion_top5, routing_top1, soft_routing_top1, \
        agreement_routing_top1, soft_agreement_routing_top1, \
        confidence_diff_routing_top1, confidence_diff_fusion_routing_top1 = [
            AverageMeter() for _ in range(8)
    ]
    _fusion_samples = 0
    _high_wrong_total = 0
    _high_wrong_low_correct = 0
    _high_wrong_fusion_correct = 0
    _high_wrong_routing_correct = 0
    _high_wrong_soft_routing_correct = 0
    _high_wrong_agreement_routing_correct = 0
    _high_wrong_soft_agreement_routing_correct = 0
    _high_wrong_confidence_diff_routing_correct = 0
    _high_wrong_confidence_diff_fusion_routing_correct = 0
    _high_conf_correct_sum = 0.0
    _high_conf_wrong_sum = 0.0
    _high_conf_correct_n = 0
    _high_conf_wrong_n = 0
    _corrected_conf_sum = 0.0
    _corrected_conf_n = 0

    with torch.no_grad():
        end = time.time()
        for batch, data in enumerate(loader):
            if len(data) == 2:
                data = [data]
            else:
                data = [data[:2], data[2:]]

            batch_high_logits = None
            batch_low_logits = None
            batch_labels = None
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
                                r_idx = r_sim.topk(args.union_topk, dim=1).indices
                                p_idx = p_sim.topk(args.union_topk, dim=1).indices
                                B = images.shape[0]
                                num_classes = binary_inds.shape[0]
                                cand = torch.zeros(B, num_classes, device=images.device)
                                if args.union_guidance_mode in ('union', 'raw_only'):
                                    cand.scatter_(1, r_idx, 1.0)
                                if args.union_guidance_mode in ('union', 'prompt_only'):
                                    cand.scatter_(1, p_idx, 1.0)
                                cand = cand.detach()
                                candidate_attr_guide = cand @ binary_inds                       # [B, num_low]
                                candidate_attr_guide = candidate_attr_guide / (
                                    candidate_attr_guide.max(dim=1, keepdim=True)[0] + 1e-8)
                                candidate_attr_guide = candidate_attr_guide.detach()
                                fused = (1 - args.union_beta) * original_nested_mask \
                                        + args.union_beta * candidate_attr_guide
                                nested_mask = fused.view([fused.shape[0], 1, 1, fused.shape[-1]])

                                # ── stats accumulation (no_grad already) ──
                                if _ug_active:
                                    _ug_total += B
                                    _ug_raw_hit  += (r_idx == labels.unsqueeze(1)).any(1).sum().item()
                                    _ug_prom_hit += (p_idx == labels.unsqueeze(1)).any(1).sum().item()
                                    if args.union_guidance_mode == 'raw_only':
                                        _actual_idx = r_idx
                                    elif args.union_guidance_mode == 'prompt_only':
                                        _actual_idx = p_idx
                                    else:  # 'union'
                                        _actual_idx = torch.cat([r_idx, p_idx], dim=1)
                                    _ug_actual_hit += (_actual_idx == labels.unsqueeze(1)).any(1).sum().item()
                                    _ug_cand_size_sum += float(cand.sum().item())
                                    _ug_orig_sum  += float(original_nested_mask.mean().item()) * B; _ug_orig_n  += B
                                    _ug_guide_sum += float(candidate_attr_guide.mean().item()) * B; _ug_guide_n += B
                                    _ug_fused_sum += float(fused.mean().item()) * B;                _ug_fused_n += B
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

                if _enhanced_eval:
                    if level == 0 and not args.low_level_only:
                        batch_high_logits = output.detach()
                        batch_labels = labels.detach()
                    elif level == 1:
                        batch_low_logits = output.detach()
                        if batch_labels is None:
                            batch_labels = labels.detach()

            if _enhanced_eval and batch_high_logits is not None and batch_low_logits is not None \
                    and batch_high_logits.shape == batch_low_logits.shape and batch_labels is not None:
                labels_for_fusion = batch_labels
                alpha = args.fusion_alpha
                fusion_logits = alpha * batch_high_logits + (1.0 - alpha) * args.low_scale * batch_low_logits
                fusion_acc1, fusion_acc5 = accuracy(fusion_logits, labels_for_fusion, topk=(1, 5))
                fusion_top1.update(fusion_acc1[0], labels_for_fusion.shape[0])
                fusion_top5.update(fusion_acc5[0], labels_for_fusion.shape[0])

                high_probs = torch.softmax(batch_high_logits, dim=1)
                low_probs = torch.softmax(batch_low_logits, dim=1)
                high_conf = high_probs.max(dim=1)[0]
                low_conf = low_probs.max(dim=1)[0]
                routing_pred = None
                if args.use_confidence_routing:
                    route_to_fusion = high_conf < args.confidence_threshold
                    routing_logits = torch.where(route_to_fusion.unsqueeze(1), fusion_logits, batch_high_logits)
                    routing_acc1 = accuracy(routing_logits, labels_for_fusion, topk=(1,))[0]
                    routing_top1.update(routing_acc1[0], labels_for_fusion.shape[0])
                    routing_pred = routing_logits.argmax(dim=1)

                soft_routing_pred = None
                if args.use_soft_routing:
                    tau = max(args.routing_tau, 1e-8)
                    soft_weight = torch.sigmoid((args.confidence_threshold - high_conf) / tau)
                    soft_routing_logits = soft_weight.unsqueeze(1) * fusion_logits \
                        + (1.0 - soft_weight).unsqueeze(1) * batch_high_logits
                    soft_routing_acc1 = accuracy(soft_routing_logits, labels_for_fusion, topk=(1,))[0]
                    soft_routing_top1.update(soft_routing_acc1[0], labels_for_fusion.shape[0])
                    soft_routing_pred = soft_routing_logits.argmax(dim=1)

                high_pred = batch_high_logits.argmax(dim=1)
                low_pred = batch_low_logits.argmax(dim=1)
                fusion_pred = fusion_logits.argmax(dim=1)
                agreement = high_pred.eq(low_pred)
                disagreement = high_pred.ne(low_pred).float()

                agreement_routing_pred = None
                soft_agreement_routing_pred = None
                if args.use_agreement_routing:
                    route_by_agreement = high_conf.lt(args.confidence_threshold) & (~agreement)
                    agreement_routing_logits = torch.where(
                        route_by_agreement.unsqueeze(1), fusion_logits, batch_high_logits)
                    agreement_routing_acc1 = accuracy(
                        agreement_routing_logits, labels_for_fusion, topk=(1,))[0]
                    agreement_routing_top1.update(agreement_routing_acc1[0], labels_for_fusion.shape[0])
                    agreement_routing_pred = agreement_routing_logits.argmax(dim=1)

                    tau = max(args.routing_tau, 1e-8)
                    agreement_score = args.confidence_weight * (1.0 - high_conf) \
                        + args.agreement_weight * disagreement
                    agreement_weight = torch.sigmoid(agreement_score / tau)
                    soft_agreement_routing_logits = agreement_weight.unsqueeze(1) * fusion_logits \
                        + (1.0 - agreement_weight).unsqueeze(1) * batch_high_logits
                    soft_agreement_acc1 = accuracy(
                        soft_agreement_routing_logits, labels_for_fusion, topk=(1,))[0]
                    soft_agreement_routing_top1.update(
                        soft_agreement_acc1[0], labels_for_fusion.shape[0])
                    soft_agreement_routing_pred = soft_agreement_routing_logits.argmax(dim=1)

                confidence_diff_routing_pred = None
                confidence_diff_fusion_routing_pred = None
                if args.use_confidence_diff_routing:
                    tau = max(args.diff_tau, 1e-8)
                    confidence_delta = low_conf - high_conf
                    confidence_diff_weight = torch.sigmoid(confidence_delta / tau)
                    confidence_diff_routing_logits = confidence_diff_weight.unsqueeze(1) * batch_low_logits \
                        + (1.0 - confidence_diff_weight).unsqueeze(1) * batch_high_logits
                    confidence_diff_acc1 = accuracy(
                        confidence_diff_routing_logits, labels_for_fusion, topk=(1,))[0]
                    confidence_diff_routing_top1.update(
                        confidence_diff_acc1[0], labels_for_fusion.shape[0])
                    confidence_diff_routing_pred = confidence_diff_routing_logits.argmax(dim=1)

                    confidence_diff_fusion_logits = confidence_diff_weight.unsqueeze(1) * fusion_logits \
                        + (1.0 - confidence_diff_weight).unsqueeze(1) * batch_high_logits
                    confidence_diff_fusion_acc1 = accuracy(
                        confidence_diff_fusion_logits, labels_for_fusion, topk=(1,))[0]
                    confidence_diff_fusion_routing_top1.update(
                        confidence_diff_fusion_acc1[0], labels_for_fusion.shape[0])
                    confidence_diff_fusion_routing_pred = confidence_diff_fusion_logits.argmax(dim=1)

                high_correct = high_pred.eq(labels_for_fusion)
                high_wrong = high_pred.ne(labels_for_fusion)
                _fusion_samples += labels_for_fusion.shape[0]
                _high_wrong_total += high_wrong.sum().item()
                _high_wrong_low_correct += ((low_pred == labels_for_fusion) & high_wrong).sum().item()
                _high_wrong_fusion_correct += ((fusion_pred == labels_for_fusion) & high_wrong).sum().item()
                if routing_pred is not None:
                    _high_wrong_routing_correct += ((routing_pred == labels_for_fusion) & high_wrong).sum().item()
                if soft_routing_pred is not None:
                    _high_wrong_soft_routing_correct += (
                        (soft_routing_pred == labels_for_fusion) & high_wrong
                    ).sum().item()
                if agreement_routing_pred is not None:
                    _high_wrong_agreement_routing_correct += (
                        (agreement_routing_pred == labels_for_fusion) & high_wrong
                    ).sum().item()
                if soft_agreement_routing_pred is not None:
                    _high_wrong_soft_agreement_routing_correct += (
                        (soft_agreement_routing_pred == labels_for_fusion) & high_wrong
                    ).sum().item()
                if confidence_diff_routing_pred is not None:
                    _high_wrong_confidence_diff_routing_correct += (
                        (confidence_diff_routing_pred == labels_for_fusion) & high_wrong
                    ).sum().item()
                if confidence_diff_fusion_routing_pred is not None:
                    _high_wrong_confidence_diff_fusion_routing_correct += (
                        (confidence_diff_fusion_routing_pred == labels_for_fusion) & high_wrong
                    ).sum().item()

                if high_correct.any():
                    _high_conf_correct_sum += float(high_conf[high_correct].sum().item())
                    _high_conf_correct_n += int(high_correct.sum().item())
                if high_wrong.any():
                    _high_conf_wrong_sum += float(high_conf[high_wrong].sum().item())
                    _high_conf_wrong_n += int(high_wrong.sum().item())

                corrected_mask = (fusion_pred == labels_for_fusion) & high_wrong
                if routing_pred is not None:
                    corrected_mask = corrected_mask | ((routing_pred == labels_for_fusion) & high_wrong)
                if soft_routing_pred is not None:
                    corrected_mask = corrected_mask | ((soft_routing_pred == labels_for_fusion) & high_wrong)
                if agreement_routing_pred is not None:
                    corrected_mask = corrected_mask | (
                        (agreement_routing_pred == labels_for_fusion) & high_wrong)
                if soft_agreement_routing_pred is not None:
                    corrected_mask = corrected_mask | (
                        (soft_agreement_routing_pred == labels_for_fusion) & high_wrong)
                if confidence_diff_routing_pred is not None:
                    corrected_mask = corrected_mask | (
                        (confidence_diff_routing_pred == labels_for_fusion) & high_wrong)
                if confidence_diff_fusion_routing_pred is not None:
                    corrected_mask = corrected_mask | (
                        (confidence_diff_fusion_routing_pred == labels_for_fusion) & high_wrong)
                if corrected_mask.any():
                    _corrected_conf_sum += float(high_conf[corrected_mask].sum().item())
                    _corrected_conf_n += int(corrected_mask.sum().item())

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

        if _enhanced_eval and _fusion_samples > 0:
            wrong_den = max(1, _high_wrong_total)
            fusion_top1_value = metric_to_float(fusion_top1.avg)
            fusion_top5_value = metric_to_float(fusion_top5.avg)
            routing_top1_value = metric_to_float(routing_top1.avg) if args.use_confidence_routing else None
            soft_routing_top1_value = (
                metric_to_float(soft_routing_top1.avg) if args.use_soft_routing else None
            )
            agreement_routing_top1_value = (
                metric_to_float(agreement_routing_top1.avg) if args.use_agreement_routing else None
            )
            soft_agreement_routing_top1_value = (
                metric_to_float(soft_agreement_routing_top1.avg)
                if args.use_agreement_routing else None
            )
            confidence_diff_routing_top1_value = (
                metric_to_float(confidence_diff_routing_top1.avg)
                if args.use_confidence_diff_routing else None
            )
            confidence_diff_fusion_routing_top1_value = (
                metric_to_float(confidence_diff_fusion_routing_top1.avg)
                if args.use_confidence_diff_routing else None
            )
            high_top1_value = metric_to_float(top1_high.avg)
            routing_gain = None
            if routing_top1_value is not None and high_top1_value is not None:
                routing_gain = routing_top1_value - high_top1_value
            args._last_fusion_metrics = {
                'validation_samples': _fusion_samples,
                'fusion_top1_acc': fusion_top1_value,
                'fusion_top5_acc': fusion_top5_value,
                'routing_top1_acc': routing_top1_value,
                'routing_gain_over_high': routing_gain,
                'high_wrong_total': _high_wrong_total,
                'high_wrong_but_low_correct': _high_wrong_low_correct,
                'high_wrong_but_fusion_correct': _high_wrong_fusion_correct,
                'high_wrong_but_routing_correct': _high_wrong_routing_correct,
                'high_wrong_but_soft_routing_correct': _high_wrong_soft_routing_correct,
                'high_wrong_but_agreement_routing_correct':
                    _high_wrong_agreement_routing_correct,
                'high_wrong_but_soft_agreement_routing_correct':
                    _high_wrong_soft_agreement_routing_correct,
                'high_wrong_but_confidence_diff_routing_correct':
                    _high_wrong_confidence_diff_routing_correct,
                'high_wrong_but_confidence_diff_fusion_routing_correct':
                    _high_wrong_confidence_diff_fusion_routing_correct,
                'high_wrong_but_low_correct_pct': 100.0 * _high_wrong_low_correct / wrong_den,
                'high_wrong_but_fusion_correct_pct': 100.0 * _high_wrong_fusion_correct / wrong_den,
                'high_wrong_but_routing_correct_pct':
                    100.0 * _high_wrong_routing_correct / wrong_den if args.use_confidence_routing else None,
                'high_wrong_but_soft_routing_correct_pct':
                    100.0 * _high_wrong_soft_routing_correct / wrong_den if args.use_soft_routing else None,
                'high_wrong_but_agreement_routing_correct_pct':
                    100.0 * _high_wrong_agreement_routing_correct / wrong_den
                    if args.use_agreement_routing else None,
                'high_wrong_but_soft_agreement_routing_correct_pct':
                    100.0 * _high_wrong_soft_agreement_routing_correct / wrong_den
                    if args.use_agreement_routing else None,
                'high_wrong_but_confidence_diff_routing_correct_pct':
                    100.0 * _high_wrong_confidence_diff_routing_correct / wrong_den
                    if args.use_confidence_diff_routing else None,
                'high_wrong_but_confidence_diff_fusion_routing_correct_pct':
                    100.0 * _high_wrong_confidence_diff_fusion_routing_correct / wrong_den
                    if args.use_confidence_diff_routing else None,
                'avg_high_confidence_when_correct':
                    _high_conf_correct_sum / max(1, _high_conf_correct_n),
                'avg_high_confidence_when_wrong':
                    _high_conf_wrong_sum / max(1, _high_conf_wrong_n),
                'avg_confidence_of_corrected_samples':
                    _corrected_conf_sum / max(1, _corrected_conf_n) if _corrected_conf_n > 0 else None,
            }
            args._last_fusion_metrics['soft_routing_top1_acc'] = soft_routing_top1_value
            args._last_fusion_metrics['agreement_routing_top1_acc'] = agreement_routing_top1_value
            args._last_fusion_metrics['soft_agreement_routing_top1_acc'] = (
                soft_agreement_routing_top1_value)
            args._last_fusion_metrics['agreement_corrected_count'] = (
                _high_wrong_agreement_routing_correct)
            args._last_fusion_metrics['soft_agreement_corrected_count'] = (
                _high_wrong_soft_agreement_routing_correct)
            args._last_fusion_metrics['confidence_diff_routing_top1_acc'] = (
                confidence_diff_routing_top1_value)
            args._last_fusion_metrics['confidence_diff_fusion_routing_top1_acc'] = (
                confidence_diff_fusion_routing_top1_value)
            args._last_fusion_metrics['confidence_diff_corrected_count'] = (
                _high_wrong_confidence_diff_routing_correct)
            args._last_fusion_metrics['confidence_diff_fusion_corrected_count'] = (
                _high_wrong_confidence_diff_fusion_routing_correct)
            print(' Fusion Acc@1 {:.3f} \tFusion Acc@5 {:.3f}'.format(
                fusion_top1_value, fusion_top5_value))
            if args.use_confidence_routing:
                print(' Routing Acc@1 {:.3f} \tRouting Gain over High {:.3f}'.format(
                    routing_top1_value, routing_gain))
            if args.use_soft_routing:
                print(' Soft Routing Acc@1 {:.3f}'.format(soft_routing_top1_value))
            if args.use_agreement_routing:
                print(' Agreement Routing Acc@1 {:.3f} \tSoft Agreement Routing Acc@1 {:.3f}'.format(
                    agreement_routing_top1_value, soft_agreement_routing_top1_value))
            if args.use_confidence_diff_routing:
                print(' Confidence Diff Routing Acc@1 {:.3f} \t'
                      'Confidence Diff Fusion Routing Acc@1 {:.3f}'.format(
                    confidence_diff_routing_top1_value,
                    confidence_diff_fusion_routing_top1_value))
            print(' High wrong corrected by Low/Fusion/Routing/SoftRouting/Agreement/SoftAgreement/'
                  'ConfDiff/ConfDiffFusion: {}/{}/{}/{}/{}/{}/{}/{} of {}'.format(
                _high_wrong_low_correct, _high_wrong_fusion_correct,
                _high_wrong_routing_correct, _high_wrong_soft_routing_correct,
                _high_wrong_agreement_routing_correct,
                _high_wrong_soft_agreement_routing_correct,
                _high_wrong_confidence_diff_routing_correct,
                _high_wrong_confidence_diff_fusion_routing_correct, _high_wrong_total))
            write_high_correction_analysis(args, args._last_fusion_metrics, epoch, high_correction_path)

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
            ensure_parent_dir(dual_diag_path)
            with open(dual_diag_path, 'a') as _f:
                _f.write(diag + '\n')

        # union guidance per-epoch stats
        if _ug_active and _ug_total > 0 and union_stats_path is not None:
            union_stats_path_abs = os.path.abspath(str(union_stats_path))
            ensure_parent_dir(union_stats_path_abs)
            _new = not os.path.exists(union_stats_path_abs)
            with open(union_stats_path_abs, 'a') as _f:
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

    return loss_low.avg + loss_high.avg, top1_low.avg, top1_high.avg, avg_perc_active_low, avg_perc_active_high


def save_checkpoint(state, is_best, filename='checkpoint.pth.tar', args=None):
    filename_abs = os.path.abspath(str(filename))
    try:
        ensure_parent_dir(filename_abs)
        torch.save(state, filename_abs)
        if is_best:
            save_path_best = filename_abs.replace('checkpoint.pth.tar', 'checkpoint_best.pth.tar')
            ensure_parent_dir(save_path_best)
            torch.save(state, save_path_best)
    except (OSError, RuntimeError):
        if args is None:
            raise
        fallback_path = build_short_checkpoint_dir(args) / 'checkpoint.pth.tar'
        fallback_path_abs = os.path.abspath(str(fallback_path))
        print('[warning] fallback checkpoint path: {}'.format(fallback_path_abs))
        ensure_parent_dir(fallback_path_abs)
        torch.save(state, fallback_path_abs)
        if is_best:
            fallback_best_path = fallback_path_abs.replace(
                'checkpoint.pth.tar', 'checkpoint_best.pth.tar')
            ensure_parent_dir(fallback_best_path)
            torch.save(state, fallback_best_path)


def write_fusion_results_file(
    spec_dir,
    args,
    metrics,
    epoch,
    high_acc,
    low_acc,
    routing_enabled=None,
):
    if not metrics or metrics.get('fusion_top1_acc') is None:
        return

    routing_enabled = args.use_confidence_routing if routing_enabled is None else routing_enabled
    results_path = os.path.join(spec_dir, 'fusion_results.txt')
    ensure_parent_dir(results_path)
    with open(results_path, 'w') as handle:
        handle.write('Best fusion acc: {}\n'.format(metrics.get('fusion_top1_acc')))
        handle.write('Best fusion top5 acc: {}\n'.format(metrics.get('fusion_top5_acc')))
        handle.write('Fusion alpha: {}\n'.format(args.fusion_alpha))
        handle.write('Low scale: {}\n'.format(args.low_scale))
        handle.write('Best fusion epoch: {}\n'.format(epoch))
        handle.write('Corresponding high acc: {}\n'.format(metric_to_float(high_acc)))
        handle.write('Corresponding low acc: {}\n'.format(metric_to_float(low_acc)))
        if args.use_soft_routing:
            handle.write('Soft routing top1 acc: {}\n'.format(metrics.get('soft_routing_top1_acc')))
            handle.write('Routing tau: {}\n'.format(args.routing_tau))
        if args.use_agreement_routing:
            handle.write('Agreement routing top1 acc: {}\n'.format(
                metrics.get('agreement_routing_top1_acc')))
            handle.write('Soft agreement routing top1 acc: {}\n'.format(
                metrics.get('soft_agreement_routing_top1_acc')))
            handle.write('Agreement corrected count: {}\n'.format(
                metrics.get('agreement_corrected_count')))
            handle.write('Soft agreement corrected count: {}\n'.format(
                metrics.get('soft_agreement_corrected_count')))
            handle.write('Agreement weight: {}\n'.format(args.agreement_weight))
            handle.write('Confidence weight: {}\n'.format(args.confidence_weight))
        if args.use_confidence_diff_routing:
            handle.write('Confidence diff routing top1 acc: {}\n'.format(
                metrics.get('confidence_diff_routing_top1_acc')))
            handle.write('Confidence diff fusion routing top1 acc: {}\n'.format(
                metrics.get('confidence_diff_fusion_routing_top1_acc')))
            handle.write('Confidence diff corrected count: {}\n'.format(
                metrics.get('confidence_diff_corrected_count')))
            handle.write('Confidence diff fusion corrected count: {}\n'.format(
                metrics.get('confidence_diff_fusion_corrected_count')))
            handle.write('Diff tau: {}\n'.format(args.diff_tau))
        if routing_enabled:
            handle.write('Best routing acc: {}\n'.format(metrics.get('routing_top1_acc')))
            handle.write('Best routing gain over high: {}\n'.format(
                metrics.get('routing_gain_over_high')))
            handle.write('Confidence threshold: {}\n'.format(args.confidence_threshold))
            handle.write('Best routing epoch: {}\n'.format(epoch))
            handle.write('Routing corresponding high acc: {}\n'.format(metric_to_float(high_acc)))
            handle.write('Routing corresponding low acc: {}\n'.format(metric_to_float(low_acc)))


def write_eval_fusion_log(spec_dir, args, metrics, eval_epoch, val_loss, val_acc_low,
                          val_acc_high, act_perc_low, act_perc_high, checkpoint_path):
    log_path = os.path.join(spec_dir, 'log_eval_fusion.txt')
    lines = [
        'eval_checkpoint={}'.format(checkpoint_path),
        'eval_epoch={}'.format(eval_epoch),
        'run_tag={}'.format(args.run_tag),
        'fusion_alpha={}'.format(args.fusion_alpha),
        'low_scale={}'.format(args.low_scale),
        'confidence_threshold={}'.format(args.confidence_threshold),
        'use_soft_routing={}'.format(args.use_soft_routing),
        'routing_tau={}'.format(args.routing_tau),
        'use_agreement_routing={}'.format(args.use_agreement_routing),
        'agreement_weight={}'.format(args.agreement_weight),
        'confidence_weight={}'.format(args.confidence_weight),
        'use_confidence_diff_routing={}'.format(args.use_confidence_diff_routing),
        'diff_tau={}'.format(args.diff_tau),
        'val_loss={}'.format(metric_to_float(val_loss)),
        'val_acc_low={}'.format(metric_to_float(val_acc_low)),
        'val_acc_high={}'.format(metric_to_float(val_acc_high)),
        'act_perc_low={}'.format(metric_to_float(act_perc_low)),
        'act_perc_high={}'.format(metric_to_float(act_perc_high)),
        'fusion_top1_acc={}'.format(metrics.get('fusion_top1_acc')),
        'fusion_top5_acc={}'.format(metrics.get('fusion_top5_acc')),
        'routing_top1_acc={}'.format(metrics.get('routing_top1_acc')),
        'soft_routing_top1_acc={}'.format(metrics.get('soft_routing_top1_acc')),
        'agreement_routing_top1_acc={}'.format(metrics.get('agreement_routing_top1_acc')),
        'soft_agreement_routing_top1_acc={}'.format(
            metrics.get('soft_agreement_routing_top1_acc')),
        'confidence_diff_routing_top1_acc={}'.format(
            metrics.get('confidence_diff_routing_top1_acc')),
        'confidence_diff_fusion_routing_top1_acc={}'.format(
            metrics.get('confidence_diff_fusion_routing_top1_acc')),
        'routing_gain_over_high={}'.format(metrics.get('routing_gain_over_high')),
        'high_wrong_total={}'.format(metrics.get('high_wrong_total')),
        'high_wrong_but_low_correct={}'.format(metrics.get('high_wrong_but_low_correct')),
        'high_wrong_but_fusion_correct={}'.format(metrics.get('high_wrong_but_fusion_correct')),
        'high_wrong_but_routing_correct={}'.format(metrics.get('high_wrong_but_routing_correct')),
        'high_wrong_but_soft_routing_correct={}'.format(
            metrics.get('high_wrong_but_soft_routing_correct')),
        'high_wrong_but_agreement_routing_correct={}'.format(
            metrics.get('high_wrong_but_agreement_routing_correct')),
        'high_wrong_but_soft_agreement_routing_correct={}'.format(
            metrics.get('high_wrong_but_soft_agreement_routing_correct')),
        'high_wrong_but_confidence_diff_routing_correct={}'.format(
            metrics.get('high_wrong_but_confidence_diff_routing_correct')),
        'high_wrong_but_confidence_diff_fusion_routing_correct={}'.format(
            metrics.get('high_wrong_but_confidence_diff_fusion_routing_correct')),
        'agreement_corrected_count={}'.format(metrics.get('agreement_corrected_count')),
        'soft_agreement_corrected_count={}'.format(
            metrics.get('soft_agreement_corrected_count')),
        'confidence_diff_corrected_count={}'.format(
            metrics.get('confidence_diff_corrected_count')),
        'confidence_diff_fusion_corrected_count={}'.format(
            metrics.get('confidence_diff_fusion_corrected_count')),
        'avg_high_confidence_when_correct={}'.format(
            metrics.get('avg_high_confidence_when_correct')),
        'avg_high_confidence_when_wrong={}'.format(
            metrics.get('avg_high_confidence_when_wrong')),
        'avg_confidence_of_corrected_samples={}'.format(
            metrics.get('avg_confidence_of_corrected_samples')),
    ]
    ensure_parent_dir(log_path)
    with open(log_path, 'w') as handle:
        handle.write('\n'.join(lines) + '\n')


reduction_mapping = {
    'mean': torch.mean,
    'max': torch.amax,
    'sum': torch.sum
}

if __name__ == '__main__':
    args = parser.parse_args()
    set_random_seed(args.seed)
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
        if args.use_union_guidance:
            spec_dir += 'union_guidance/mode_{}/topk_{}/beta_{}/'.format(
                args.union_guidance_mode, args.union_topk,
                str(args.union_beta).replace('.', ''))
        else:
            spec_dir += 'baseline/'
        if args.run_tag:
            spec_dir += '{}/'.format(args.run_tag)

        if os.path.exists(spec_dir) and not args.eval:
            training_done_path = os.path.join(spec_dir, 'training_done.txt')
            if os.path.exists(training_done_path):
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

        if args.eval and not os.path.exists(spec_dir):
            print('[eval] Experiment directory not found, skipping:', spec_dir)
            continue

        os.makedirs(spec_dir, exist_ok=True)

        if not args.eval:
            args_path = spec_dir + "args.txt"
            ensure_parent_dir(args_path)
            with open(args_path, 'w') as f:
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
                    ensure_parent_dir(text_path)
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
                ensure_parent_dir(_union_prompt_path)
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

        checkpoint_path = os.path.join(spec_dir, 'checkpoint_best.pth.tar')
        checkpoint_epoch = args.epochs
        if args.eval:
            if not os.path.exists(checkpoint_path):
                print('[eval] checkpoint_best.pth.tar not found, skipping:', checkpoint_path)
                continue
            print('[eval] Loading checkpoint:', checkpoint_path)
            try:
                ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
            except TypeError:
                ckpt = torch.load(checkpoint_path, map_location=device)
            checkpoint_epoch = ckpt.get('epoch', args.epochs)
            if not args.low_level_only:
                if ckpt.get('state_dict_high') is not None:
                    classifiers[0].load_state_dict(ckpt['state_dict_high'])
                if args.discovery:
                    if ckpt.get('disc_state_dict_high') is not None:
                        discoverers[0].load_state_dict(ckpt['disc_state_dict_high'])
            if args.patchify:
                if ckpt.get('state_dict_low') is not None:
                    classifiers[-1].load_state_dict(ckpt['state_dict_low'])
                if args.discovery:
                    if ckpt.get('disc_state_dict_low') is not None:
                        discoverers[-1].load_state_dict(ckpt['disc_state_dict_low'])

        os.makedirs(spec_dir + 'logs', exist_ok=True)
        logger = DummyLogger()
        start_time = time.time()
        num_samples = 1 if not args.discovery else 1

        # print text mode info at start of experiment
        print('========== Union Candidate Guidance Experiment ==========')
        print('IMPORTANT: high branch uses raw high text; prompt high text is only used for candidate guidance.')
        print('use_union_guidance:    {}'.format(args.use_union_guidance))
        print('union_guidance_mode:   {}'.format(args.union_guidance_mode))
        print('union_topk:            {}'.format(args.union_topk))
        print('union_beta:            {}'.format(args.union_beta))
        print('seed:                  {}'.format(args.seed))
        print('use_late_fusion:       {}'.format(args.use_late_fusion))
        print('fusion_alpha:          {}'.format(args.fusion_alpha))
        print('low_scale:             {}'.format(args.low_scale))
        print('use_confidence_routing: {}'.format(args.use_confidence_routing))
        print('confidence_threshold:  {}'.format(args.confidence_threshold))
        print('use_soft_routing:      {}'.format(args.use_soft_routing))
        print('routing_tau:           {}'.format(args.routing_tau))
        print('use_agreement_routing: {}'.format(args.use_agreement_routing))
        print('agreement_weight:      {}'.format(args.agreement_weight))
        print('confidence_weight:     {}'.format(args.confidence_weight))
        print('use_confidence_diff_routing: {}'.format(args.use_confidence_diff_routing))
        print('diff_tau:              {}'.format(args.diff_tau))
        print('use_low_to_high_distill: {}'.format(args.use_low_to_high_distill))
        print('high_loss_weight:     {}'.format(args.high_loss_weight))
        print('low_loss_weight:      {}'.format(args.low_loss_weight))
        print('distill_weight:       {}'.format(args.distill_weight))
        print('distill_temperature:  {}'.format(args.distill_temperature))
        print('distill_start_epoch:  {}'.format(args.distill_start_epoch))
        print('distill_mode:         {}'.format(args.distill_mode))
        print('pseudo_margin:        {}'.format(args.pseudo_margin))
        print('pseudo_min_low_conf:  {}'.format(args.pseudo_min_low_conf))
        print('pseudo_max_high_conf: {}'.format(args.pseudo_max_high_conf))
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

        # mirror banner into args.txt for training records; eval keeps existing run files intact.
        if not args.eval:
            args_path = spec_dir + "args.txt"
            ensure_parent_dir(args_path)
            with open(args_path, 'a') as f:
                f.write('\n[union banner]\n')
                f.write('IMPORTANT: high branch uses raw high text; prompt high text is only used for candidate guidance.\n')
                f.write('use_union_guidance={}\n'.format(args.use_union_guidance))
                f.write('union_guidance_mode={}\n'.format(args.union_guidance_mode))
                f.write('union_topk={}\n'.format(args.union_topk))
                f.write('union_beta={}\n'.format(args.union_beta))
                f.write('seed={}\n'.format(args.seed))
                f.write('use_late_fusion={}\n'.format(args.use_late_fusion))
                f.write('fusion_alpha={}\n'.format(args.fusion_alpha))
                f.write('low_scale={}\n'.format(args.low_scale))
                f.write('use_confidence_routing={}\n'.format(args.use_confidence_routing))
                f.write('confidence_threshold={}\n'.format(args.confidence_threshold))
                f.write('use_soft_routing={}\n'.format(args.use_soft_routing))
                f.write('routing_tau={}\n'.format(args.routing_tau))
                f.write('use_agreement_routing={}\n'.format(args.use_agreement_routing))
                f.write('agreement_weight={}\n'.format(args.agreement_weight))
                f.write('confidence_weight={}\n'.format(args.confidence_weight))
                f.write('use_confidence_diff_routing={}\n'.format(args.use_confidence_diff_routing))
                f.write('diff_tau={}\n'.format(args.diff_tau))
                f.write('use_low_to_high_distill={}\n'.format(args.use_low_to_high_distill))
                f.write('high_loss_weight={}\n'.format(args.high_loss_weight))
                f.write('low_loss_weight={}\n'.format(args.low_loss_weight))
                f.write('distill_weight={}\n'.format(args.distill_weight))
                f.write('distill_temperature={}\n'.format(args.distill_temperature))
                f.write('distill_start_epoch={}\n'.format(args.distill_start_epoch))
                f.write('distill_mode={}\n'.format(args.distill_mode))
                f.write('pseudo_margin={}\n'.format(args.pseudo_margin))
                f.write('pseudo_min_low_conf={}\n'.format(args.pseudo_min_low_conf))
                f.write('pseudo_max_high_conf={}\n'.format(args.pseudo_max_high_conf))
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
        best_fusion_acc = -1.
        best_fusion_top5 = -1.
        best_fusion_high = 0.
        best_fusion_low = 0.
        best_fusion_epoch = -1
        best_routing_acc = -1.
        best_routing_gain = 0.
        best_routing_high = 0.
        best_routing_low = 0.
        best_routing_epoch = -1

        _dual_diag_path = spec_dir + 'dual_diagnostics.txt' if _htmode == 'dual' else None
        _high_correction_path = os.path.join(spec_dir, 'high_correction_analysis.txt')

        if args.eval:
            for c in classifiers:
                c.eval()
            if args.discovery:
                for d in discoverers:
                    d.eval()

            eval_output_dir = build_eval_output_dir(spec_dir, args)
            eval_output_dir.mkdir(parents=True, exist_ok=True)
            eval_high_correction_path = eval_output_dir / 'high_correction_analysis.txt'
            print('[eval] eval_output_dir:', eval_output_dir)

            eval_epoch = checkpoint_epoch if checkpoint_epoch is not None else args.epochs
            val_loss, val_acc_low, val_acc_high, act_perc_low, act_perc_high = validate(
                args, val_loader, texts, classifiers, criterion, discoverers, num_samples, binary_inds,
                raw_high_text=raw_high_text_for_diag,
                prompt_high_text=prompt_high_text_for_diag,
                dual_diag_path=_dual_diag_path,
                raw_high_text_for_union=raw_high_text_for_union,
                prompt_high_text_for_union=prompt_high_text_for_union,
                union_stats_path=None,
                epoch=eval_epoch,
                high_correction_path=eval_high_correction_path)

            fusion_metrics = getattr(args, '_last_fusion_metrics', {})
            write_fusion_results_file(
                spec_dir=eval_output_dir,
                args=args,
                metrics=fusion_metrics,
                epoch=eval_epoch,
                high_acc=val_acc_high,
                low_acc=val_acc_low,
            )
            write_eval_fusion_log(
                spec_dir=eval_output_dir,
                args=args,
                metrics=fusion_metrics,
                eval_epoch=eval_epoch,
                val_loss=val_loss,
                val_acc_low=val_acc_low,
                val_acc_high=val_acc_high,
                act_perc_low=act_perc_low,
                act_perc_high=act_perc_high,
                checkpoint_path=checkpoint_path,
            )
            print('[eval] Wrote:', eval_output_dir / 'fusion_results.txt')
            print('[eval] Wrote:', eval_high_correction_path)
            print('[eval] Wrote:', eval_output_dir / 'log_eval_fusion.txt')
            del optimizer, classifiers, discoverers, logger, criterion, cparameters, dparameters, val_loader, train_loader
            continue

        for epoch in range(args.epochs):

            for c in classifiers:
                c.train()
            if args.discovery:
                for d in discoverers:
                    d.train()
            loss, acc_low, acc_high, distill_loss, distill_stats = train(
                args, train_loader, texts, classifiers, criterion, optimizer,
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
                union_stats_path=build_union_stats_path(args) if args.use_union_guidance else None,
                epoch=epoch,
                high_correction_path=_high_correction_path)

            fusion_metrics = getattr(args, '_last_fusion_metrics', {})
            log_parts = [
                'Epoch: {}, Train Loss: {:.4f}, Train Acc Low: {:.4f}, Train Acc High: {:.4f},'
                'High Loss Weight: {:.4f}, Low Loss Weight: {:.4f}, '
                'Distill Loss: {:.4f}, Distill Weight: {:.4f}, Distill Temp: {:.4f}, '
                'Distill Start Epoch: {}, Distill Mode: {}, '
                'Pseudo Selected Count: {}, Pseudo Selected Ratio: {:.6f}, '
                'avg_low_conf_selected: {:.6f}, avg_high_conf_selected: {:.6f}, '
                'Val Loss: {:.4f}, Val Acc Low: {:.4f}, Val Acc High: {:.4f}, '
                'Avg Perc Act Low: {:.4f}, Avg Perc Act High: {:.4f}'.format(
                    epoch, loss, acc_low, acc_high,
                    args.high_loss_weight, args.low_loss_weight,
                    distill_loss, args.distill_weight, args.distill_temperature,
                    args.distill_start_epoch, args.distill_mode,
                    distill_stats.get('pseudo_selected_count', 0),
                    distill_stats.get('pseudo_selected_ratio', 0.0),
                    distill_stats.get('avg_low_conf_selected', 0.0),
                    distill_stats.get('avg_high_conf_selected', 0.0),
                    val_loss, val_acc_low, val_acc_high, act_perc_low, act_perc_high)
            ]
            if fusion_metrics.get('fusion_top1_acc') is not None:
                log_parts.append('fusion_top1_acc: {:.4f}'.format(fusion_metrics['fusion_top1_acc']))
                log_parts.append('fusion_top5_acc: {:.4f}'.format(fusion_metrics['fusion_top5_acc']))
            if fusion_metrics.get('routing_top1_acc') is not None and args.use_confidence_routing:
                log_parts.append('routing_top1_acc: {:.4f}'.format(fusion_metrics['routing_top1_acc']))
                log_parts.append('routing_gain_over_high: {:.4f}'.format(
                    fusion_metrics.get('routing_gain_over_high', 0.0)))
            if fusion_metrics.get('soft_routing_top1_acc') is not None and args.use_soft_routing:
                log_parts.append('soft_routing_top1_acc: {:.4f}'.format(
                    fusion_metrics['soft_routing_top1_acc']))
            if fusion_metrics.get('agreement_routing_top1_acc') is not None and args.use_agreement_routing:
                log_parts.append('agreement_routing_top1_acc: {:.4f}'.format(
                    fusion_metrics['agreement_routing_top1_acc']))
                log_parts.append('soft_agreement_routing_top1_acc: {:.4f}'.format(
                    fusion_metrics.get('soft_agreement_routing_top1_acc', 0.0)))
            log_stats = ', '.join(log_parts) + '\n\n'

            log_path = spec_dir + "log.txt"
            ensure_parent_dir(log_path)
            with open(log_path, 'a') as f:
                f.write(log_stats)

            fusion_result_updated = False
            if fusion_metrics.get('fusion_top1_acc') is not None:
                fusion_acc = fusion_metrics['fusion_top1_acc']
                if fusion_acc >= best_fusion_acc:
                    best_fusion_acc = fusion_acc
                    best_fusion_top5 = fusion_metrics.get('fusion_top5_acc', -1.)
                    best_fusion_high = metric_to_float(val_acc_high)
                    best_fusion_low = metric_to_float(val_acc_low)
                    best_fusion_epoch = epoch
                    fusion_result_updated = True
            if fusion_metrics.get('routing_top1_acc') is not None and args.use_confidence_routing:
                routing_acc = fusion_metrics['routing_top1_acc']
                if routing_acc >= best_routing_acc:
                    best_routing_acc = routing_acc
                    best_routing_gain = fusion_metrics.get('routing_gain_over_high', 0.0)
                    best_routing_high = metric_to_float(val_acc_high)
                    best_routing_low = metric_to_float(val_acc_low)
                    best_routing_epoch = epoch
                    fusion_result_updated = True
            if fusion_result_updated:
                fusion_results_path = spec_dir + 'fusion_results.txt'
                ensure_parent_dir(fusion_results_path)
                with open(fusion_results_path, 'w') as f:
                    f.write('Best fusion acc: {}\n'.format(best_fusion_acc))
                    f.write('Best fusion top5 acc: {}\n'.format(best_fusion_top5))
                    f.write('Fusion alpha: {}\n'.format(args.fusion_alpha))
                    f.write('Low scale: {}\n'.format(args.low_scale))
                    f.write('Best fusion epoch: {}\n'.format(best_fusion_epoch))
                    f.write('Corresponding high acc: {}\n'.format(best_fusion_high))
                    f.write('Corresponding low acc: {}\n'.format(best_fusion_low))
                    if args.use_soft_routing:
                        f.write('Soft routing top1 acc: {}\n'.format(
                            fusion_metrics.get('soft_routing_top1_acc')))
                        f.write('Routing tau: {}\n'.format(args.routing_tau))
                    if args.use_agreement_routing:
                        f.write('Agreement routing top1 acc: {}\n'.format(
                            fusion_metrics.get('agreement_routing_top1_acc')))
                        f.write('Soft agreement routing top1 acc: {}\n'.format(
                            fusion_metrics.get('soft_agreement_routing_top1_acc')))
                        f.write('Agreement corrected count: {}\n'.format(
                            fusion_metrics.get('agreement_corrected_count')))
                        f.write('Soft agreement corrected count: {}\n'.format(
                            fusion_metrics.get('soft_agreement_corrected_count')))
                        f.write('Agreement weight: {}\n'.format(args.agreement_weight))
                        f.write('Confidence weight: {}\n'.format(args.confidence_weight))
                    if args.use_confidence_routing:
                        f.write('Best routing acc: {}\n'.format(best_routing_acc))
                        f.write('Best routing gain over high: {}\n'.format(best_routing_gain))
                        f.write('Confidence threshold: {}\n'.format(args.confidence_threshold))
                        f.write('Best routing epoch: {}\n'.format(best_routing_epoch))
                        f.write('Routing corresponding high acc: {}\n'.format(best_routing_high))
                        f.write('Routing corresponding low acc: {}\n'.format(best_routing_low))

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
                }, is_best=True, filename=spec_dir + 'checkpoint.pth.tar', args=args)
                best_acc_path = spec_dir + 'best_acc.txt'
                ensure_parent_dir(best_acc_path)
                with open(best_acc_path, 'w') as f:
                    f.write('Best acc low: {}, Best acc high: {}'.format(best_acc_low, best_acc_high))

            if val_acc_high >= best_acc_high_only:
                best_acc_high_only = val_acc_high
                best_acc_high_path = spec_dir + 'best_acc_high.txt'
                ensure_parent_dir(best_acc_high_path)
                with open(best_acc_high_path, 'w') as f:
                    f.write('Best acc high: {}, corresponding low: {}'.format(best_acc_high_only, val_acc_low))

            if val_acc_low >= best_acc_low_only:
                best_acc_low_only = val_acc_low
                best_acc_low_path = spec_dir + 'best_acc_low.txt'
                ensure_parent_dir(best_acc_low_path)
                with open(best_acc_low_path, 'w') as f:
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
                }, is_best=False, filename=spec_dir + 'checkpoint.pth.tar', args=args)

            writer.add_scalar('Loss/train', loss, epoch)
            writer.add_scalar('Loss/test', val_loss, epoch)
            writer.add_scalar('Accuracy/train_low', acc_low, epoch)
            writer.add_scalar('Accuracy/train_high', acc_high, epoch)
            writer.add_scalar('Accuracy/test_low', val_acc_low, epoch)
            writer.add_scalar('Accuracy/test_high', val_acc_high, epoch)
            writer.add_scalar('Loss/distill', distill_loss, epoch)
            writer.add_scalar('Distill/pseudo_selected_ratio',
                              distill_stats.get('pseudo_selected_ratio', 0.0), epoch)
            writer.add_scalar('Distill/pseudo_selected_count',
                              distill_stats.get('pseudo_selected_count', 0), epoch)
            writer.add_scalar('Distill/avg_low_conf_selected',
                              distill_stats.get('avg_low_conf_selected', 0.0), epoch)
            writer.add_scalar('Distill/avg_high_conf_selected',
                              distill_stats.get('avg_high_conf_selected', 0.0), epoch)
            if fusion_metrics.get('fusion_top1_acc') is not None:
                writer.add_scalar('Accuracy/fusion_top1', fusion_metrics['fusion_top1_acc'], epoch)
                writer.add_scalar('Accuracy/fusion_top5', fusion_metrics['fusion_top5_acc'], epoch)
            if fusion_metrics.get('routing_top1_acc') is not None and args.use_confidence_routing:
                writer.add_scalar('Accuracy/routing_top1', fusion_metrics['routing_top1_acc'], epoch)
                writer.add_scalar('Accuracy/routing_gain_over_high',
                                  fusion_metrics.get('routing_gain_over_high', 0.0), epoch)
            if fusion_metrics.get('soft_routing_top1_acc') is not None and args.use_soft_routing:
                writer.add_scalar('Accuracy/soft_routing_top1',
                                  fusion_metrics['soft_routing_top1_acc'], epoch)
            if fusion_metrics.get('agreement_routing_top1_acc') is not None and args.use_agreement_routing:
                writer.add_scalar('Accuracy/agreement_routing_top1',
                                  fusion_metrics['agreement_routing_top1_acc'], epoch)
                writer.add_scalar('Accuracy/soft_agreement_routing_top1',
                                  fusion_metrics.get('soft_agreement_routing_top1_acc', 0.0), epoch)
            writer.add_scalar('Sparsity/Low', act_perc_low, epoch)
            writer.add_scalar('Sparsity/High', act_perc_high, epoch)
            print('Epoch: {}, Top Validation Acc@1 High {:.3f}, '
                  'Top Validation Acc@1 Low {:.3f}'.format(epoch, best_acc_high, best_acc_low))

        training_done_path = os.path.join(spec_dir, 'training_done.txt')
        ensure_parent_dir(training_done_path)
        with open(training_done_path, 'w') as f:
            f.write('run_tag={}\n'.format(args.run_tag))
            f.write('epochs={}\n'.format(args.epochs))
            f.write('best_acc_high={}\n'.format(best_acc_high))
            f.write('best_acc_low={}\n'.format(best_acc_low))

        del optimizer, classifiers, discoverers, logger, criterion, cparameters, dparameters, val_loader, train_loader

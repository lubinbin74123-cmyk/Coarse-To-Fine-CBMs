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
parser.add_argument('--diagnose_every', type=int, default=0,
                    help='0: write dual diagnostics only at the last epoch; '
                         '>0: write every N epochs.')
parser.add_argument('--run_tag', type=str, default='',
                    help='Optional tag appended to spec_dir to avoid overwriting/skipping existing runs.')


def set_clip_model(args, device='cuda'):
    clip_model, _ = clip.load(args.clip_version, device)
    patch_transform = _transform(clip_model.visual.input_resolution, pil_flag=False, norm_flag=True)
    return clip_model, patch_transform


def train(args, loader, concept_sets, classifiers, criterion, optimizer, epoch, discoverers, binary_inds):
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
                    nested_mask = mask @ binary_inds / binary_inds.shape[0]
                    nested_mask = nested_mask.view([nested_mask.shape[0], 1, 1, nested_mask.shape[-1]])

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
             dual_csv_path=None, epoch=None):
    btime, loss_low, loss_high, top1_low, top1_high = [AverageMeter() for _ in range(5)]
    avg_perc_active = [0. for _ in classifiers]
    nested_mask = 1.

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
                            nested_mask = mask @ binary_inds / binary_inds.shape[0]
                            nested_mask = nested_mask.view([nested_mask.shape[0], 1, 1, nested_mask.shape[-1]])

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
            union_t5_hit = union_t10_hit = 0
            union_t5_size_sum = union_t10_size_sum = 0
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
                rs_top5  = rs.topk(5,  dim=1).indices
                rs_top10 = rs.topk(10, dim=1).indices
                ps_top5  = ps.topk(5,  dim=1).indices
                ps_top10 = ps.topk(10, dim=1).indices
                raw_t1  += (rs.topk(1,  dim=1).indices == labs.unsqueeze(1)).any(1).sum().item()
                raw_t5  += (rs_top5  == labs.unsqueeze(1)).any(1).sum().item()
                raw_t10 += (rs_top10 == labs.unsqueeze(1)).any(1).sum().item()
                prom_t1  += (ps.topk(1,  dim=1).indices == labs.unsqueeze(1)).any(1).sum().item()
                prom_t5  += (ps_top5  == labs.unsqueeze(1)).any(1).sum().item()
                prom_t10 += (ps_top10 == labs.unsqueeze(1)).any(1).sum().item()
                rp = rs.argmax(1); pp = ps.argmax(1)
                agree                += (rp == pp).sum().item()
                prom_right_raw_wrong += ((pp == labs) & (rp != labs)).sum().item()
                raw_right_prom_wrong += ((rp == labs) & (pp != labs)).sum().item()

                # union top-k: concat raw + prompt indices; GT hit does not need dedup,
                # but size does — count unique classes per sample.
                u5  = torch.cat([rs_top5,  ps_top5],  dim=1)   # [B, 10]
                u10 = torch.cat([rs_top10, ps_top10], dim=1)   # [B, 20]
                union_t5_hit  += (u5  == labs.unsqueeze(1)).any(1).sum().item()
                union_t10_hit += (u10 == labs.unsqueeze(1)).any(1).sum().item()
                for _b in range(B):
                    union_t5_size_sum  += int(u5[_b].unique().numel())
                    union_t10_size_sum += int(u10[_b].unique().numel())
            raw_t5_pct   = 100*raw_t5/total
            prom_t5_pct  = 100*prom_t5/total
            raw_t10_pct  = 100*raw_t10/total
            prom_t10_pct = 100*prom_t10/total
            union_t5_pct  = 100*union_t5_hit/total
            union_t10_pct = 100*union_t10_hit/total
            avg_u5_size  = union_t5_size_sum  / total
            avg_u10_size = union_t10_size_sum / total
            u5_gain_raw  = union_t5_pct  - raw_t5_pct
            u5_gain_prom = union_t5_pct  - prom_t5_pct
            u10_gain_raw = union_t10_pct - raw_t10_pct
            u10_gain_prom= union_t10_pct - prom_t10_pct
            diag = (
                '========== Prompt Evidence Diagnostics (epoch {}) ==========\n'
                'Raw class name vs Natural language prompt\n'
                '\n'
                'Metrics:\n'
                '  - top-1 acc: whether the top-1 predicted class is correct\n'
                '  - top-5/top-10 contains GT: whether GT appears in the top-k candidates\n'
                '  - prompt right, raw wrong: samples corrected by prompt\n'
                '  - raw right, prompt wrong: samples harmed by prompt\n'
                '\n'
                '  raw  top-1 acc:            {:.2f}%\n'
                '  prompt top-1 acc:          {:.2f}%\n'
                '  raw  top-5 contains GT:    {:.2f}%\n'
                '  prompt top-5 contains GT:  {:.2f}%\n'
                '  raw  top-10 contains GT:   {:.2f}%\n'
                '  prompt top-10 contains GT: {:.2f}%\n'
                '  top-1 agreement:           {:.2f}%\n'
                '  prompt right, raw wrong:   {:.2f}%\n'
                '  raw right, prompt wrong:   {:.2f}%\n'
                '\n'
                'Union Candidate Diagnostics\n'
                '  union top-5 contains GT:            {:.2f}%\n'
                '  union top-10 contains GT:           {:.2f}%\n'
                '  average union top-5 candidate size: {:.2f}\n'
                '  average union top-10 candidate size:{:.2f}\n'
                '  union top-5 gain over raw:          {:+.2f}%\n'
                '  union top-5 gain over prompt:       {:+.2f}%\n'
                '  union top-10 gain over raw:         {:+.2f}%\n'
                '  union top-10 gain over prompt:      {:+.2f}%\n'
                '============================================================\n'
            ).format(
                epoch if epoch is not None else -1,
                100*raw_t1/total,  100*prom_t1/total,
                raw_t5_pct,  prom_t5_pct,
                raw_t10_pct, prom_t10_pct,
                100*agree/total,
                100*prom_right_raw_wrong/total,
                100*raw_right_prom_wrong/total,
                union_t5_pct, union_t10_pct,
                avg_u5_size, avg_u10_size,
                u5_gain_raw, u5_gain_prom,
                u10_gain_raw, u10_gain_prom,
            )
            print(diag)
            with open(dual_diag_path, 'a') as _f:
                _f.write(diag + '\n')

            if dual_csv_path is not None:
                _new = not os.path.exists(dual_csv_path)
                with open(dual_csv_path, 'a') as _f:
                    if _new:
                        _f.write('epoch,raw_top1,prompt_top1,raw_top5,prompt_top5,'
                                 'raw_top10,prompt_top10,top1_agreement,'
                                 'prompt_right_raw_wrong,raw_right_prompt_wrong,'
                                 'union_top5,union_top10,'
                                 'avg_union_top5_size,avg_union_top10_size,'
                                 'union_top5_gain_over_raw,union_top5_gain_over_prompt,'
                                 'union_top10_gain_over_raw,union_top10_gain_over_prompt\n')
                    _f.write(('{},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},'
                              '{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f}\n').format(
                        epoch if epoch is not None else -1,
                        100*raw_t1/total,  100*prom_t1/total,
                        raw_t5_pct,  prom_t5_pct,
                        raw_t10_pct, prom_t10_pct,
                        100*agree/total,
                        100*prom_right_raw_wrong/total,
                        100*raw_right_prom_wrong/total,
                        union_t5_pct, union_t10_pct,
                        avg_u5_size, avg_u10_size,
                        u5_gain_raw, u5_gain_prom,
                        u10_gain_raw, u10_gain_prom,
                    ))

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
        spec_dir += 'prompt_evidence/'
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

        # Final spec_dir is fully assembled here (incl. run_tag); create it before any writer.
        print('Final spec_dir:', spec_dir)
        os.makedirs(spec_dir, exist_ok=True)
        assert os.path.isdir(spec_dir), 'spec_dir not created: ' + spec_dir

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
        logger = tlogger.Logger(spec_dir + 'logs', flush_secs=10)
        start_time = time.time()
        num_samples = 1 if not args.discovery else 1

        # print text mode info at start of experiment
        print('========== Prompt Evidence Experiment ==========')
        print('high_text_mode: {}'.format(_htmode))
        print('class_prompt_template: {}'.format(args.class_prompt_template))
        print('diagnose_every: {}'.format(args.diagnose_every))
        print('This script records whether natural language prompts')
        print('improve high-level candidate retrieval.')
        print('===============================================')
        if not args.low_level_only:
            print('high text path: {}'.format(text_paths[0]))
        if args.patchify:
            print('low  text path: {}'.format(text_paths[-1]))

        ######################################################
        #################### MAIN LOOP #######################
        ######################################################
        best_acc_low, best_acc_high = 0., 0.
        best_acc_high_only = 0.
        best_acc_low_only  = 0.

        _dual_diag_path = spec_dir + 'dual_diagnostics.txt' if _htmode == 'dual' else None
        _dual_csv_path  = spec_dir + 'prompt_evidence_summary.csv' if _htmode == 'dual' else None

        for epoch in range(args.epochs):

            for c in classifiers:
                c.train()
            if args.discovery:
                for d in discoverers:
                    d.train()
            loss, acc_low, acc_high = train(args, train_loader, texts,
                                            classifiers, criterion, optimizer,
                                            epoch, discoverers, binary_inds)

            for c in classifiers:
                c.eval()
            if args.discovery:
                for d in discoverers:
                    d.eval()

            # decide whether to write dual diagnostics this epoch
            _is_last = (epoch == args.epochs - 1)
            _every = args.diagnose_every
            _do_diag = (_htmode == 'dual') and (
                _is_last if _every <= 0 else ((epoch + 1) % _every == 0 or _is_last)
            )
            _diag_path_this = _dual_diag_path if _do_diag else None
            _csv_path_this  = _dual_csv_path  if _do_diag else None

            val_loss, val_acc_low, val_acc_high, act_perc_low, act_perc_high = validate(
                args, val_loader, texts, classifiers, criterion, discoverers, num_samples, binary_inds,
                raw_high_text=raw_high_text_for_diag,
                prompt_high_text=prompt_high_text_for_diag,
                dual_diag_path=_diag_path_this,
                dual_csv_path=_csv_path_this,
                epoch=epoch)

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

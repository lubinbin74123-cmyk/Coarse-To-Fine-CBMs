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
from networks import LinearClassifier, DiscoveryMechanism, PatchConceptEvidenceCalibration, PatchECA

import tensorboard_logger as tlogger
from utils import get_optimizer, compute_and_save_features, AverageMeter, accuracy
from data_utils import get_loaders, get_concepts, get_feature_dir, get_concept_indicators
import shutil
from torch.utils.tensorboard import SummaryWriter
import itertools

parser = argparse.ArgumentParser(description='Settings for the CF CBM')
#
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
parser.add_argument('--epochs', type=int, default=1000,
                    help='number of epochs')
parser.add_argument('--num_workers', type=int, default=0,
                    help='num of workers to use')
parser.add_argument('--learning_rate', type=float, default=0.001,
                    help='learning rate')
parser.add_argument('--weight_decay', type=float, default=0.0001,
                    help='weight decay value')
parser.add_argument("--batch_size", type=int, default=64,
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
parser.add_argument('--use_pcec', action='store_true', help='Enable Patch Concept Evidence Calibration')
parser.add_argument('--pcec_mode', type=str, default='stable', choices=['stable', 'enhanced'],
                    help='stable: variance-based only; enhanced: context encoder + variance')
parser.add_argument('--use_pce', action='store_true', help='Enable PatchECA on patch CLIP features')
parser.add_argument('--use_fg', action='store_true', help='Enable foreground-guided similarity reweighting')
parser.add_argument('--fg_alpha', type=float, default=0.2, help='Foreground reweighting strength')
parser.add_argument('--fg_only_for_low', action='store_true',
                    help='Restrict FG reweighting to low branch only; detach nested_mask to '
                         'prevent fg gradients from flowing back into the high-branch discoverer')
parser.add_argument('--fg_topk', type=int, default=0,
                    help='If >0, use top-k class-aware foreground (class text from high branch) '
                         'instead of generic bird text. Recommended: 3')

def set_clip_model(args, device='cuda'):
    # Load the model
    clip_model, _ = clip.load(args.clip_version, device)
    patch_transform = _transform(clip_model.visual.input_resolution, pil_flag=False, norm_flag=True)

    return clip_model, patch_transform


def train(args, loader, concept_sets, classifiers, criterion, optimizer, epoch, discoverers, binary_inds,
          pcec=None, context_enc=None, bird_feat=None, high_text_feat=None):
    #记录每批次的处理时间， 记录数据加载时间， 记录细粒度、粗粒度损失，和高低层级的Top1准确率
    btime, dtime, loss_low, loss_high, top1_low, top1_high = [AverageMeter() for _ in range(6)]
    #记录当前时间戳
    start_time = time.time()
    #负责把粗粒度的决策结果传递给细粒度
    nested_mask = 1.

    for batch, data in enumerate(loader):
        dtime.update(time.time() - start_time)
        total_loss = 0.  # torch.tensor([0.0], requires_grad=True).to(args.device)
        output_high = None  # 用于在 level=1 时传递 top-k class 信息
        if len(data) == 2:
            data = [data]
        else:
            #这里分成whole 和 patches
            data = [data[:2], data[2:]]

        for level in range(len(data)):
            # if it's only one level we only need the following
            images = data[level][0].cuda()
            labels = data[level][1].type(torch.LongTensor)  # casting to long
            labels = labels.cuda()


            # 文本特征归一化（no_grad，文本特征为静态）
            with torch.no_grad():
                text = concept_sets[level]
                text = text / text.norm(dim=-1, keepdim=True)

            # PatchContextEncoder: 在特征空间做空间上下文增强（只用于sim，不影响disc）
            if level == 1 and context_enc is not None:
                raw_images = images                                        # disc用原始特征
                enc_images = context_enc(images)                           # sim用增强特征
                feats = enc_images / (enc_images.norm(dim=-1, keepdim=True) + 1e-8)
                similarity = feats @ text.T
            else:
                raw_images = images
                with torch.no_grad():
                    feats = images / images.norm(dim=-1, keepdim=True)
                    similarity = (feats @ text.T) if not args.only_images else images

            # 前景引导相似度重加权：只作用于low-level branch
            if level == 1:
                fg_score = None
                topk = getattr(args, 'fg_topk', 0)

                # --- Class-aware foreground (fg_topk > 0) ---
                # 用 high branch 的 top-k 类别文本与 patch 特征计算 fg_score
                if topk > 0 and high_text_feat is not None and output_high is not None:
                    with torch.no_grad():
                        # high_text_feat: [num_classes, D]，已归一化
                        # output_high 在 reduction 之前是 [B, num_classes]（high branch 不做 spatial reduce）
                        # 取 top-k 类别索引
                        topk_idx = output_high.detach().topk(topk, dim=1).indices  # [B, k]

                        # 取对应类别的文本特征：[B, k, D]
                        cls_text = high_text_feat[topk_idx]  # [B, k, D]

                        # patch_norm: [B, H, W, D]
                        patch_norm = raw_images / (raw_images.norm(dim=-1, keepdim=True) + 1e-8)

                        # fg_score per class: [B, H, W, k]
                        # einsum: b h w d, b k d -> b h w k
                        fg_per_class = torch.einsum('bhwd,bkd->bhwk', patch_norm, cls_text)

                        # 取 top-k 中的 max，得到 [B, H, W]
                        fg_score = fg_per_class.amax(dim=-1)  # [B, H, W]

                        # min-max 归一化到 [0,1]（per-sample）
                        fg_min = fg_score.amin(dim=[1, 2], keepdim=True)
                        fg_max = fg_score.amax(dim=[1, 2], keepdim=True)
                        fg_score = ((fg_score - fg_min) / (fg_max - fg_min + 1e-8)).unsqueeze(-1)  # [B,H,W,1]

                # --- Generic bird foreground (fg_topk == 0, 原有逻辑) ---
                elif bird_feat is not None:
                    with torch.no_grad():
                        patch_norm = raw_images / (raw_images.norm(dim=-1, keepdim=True) + 1e-8)
                        fg_score = patch_norm @ bird_feat                              # [B, H, W]
                        fg_min = fg_score.amin(dim=[1, 2], keepdim=True)
                        fg_max = fg_score.amax(dim=[1, 2], keepdim=True)
                        fg_score = ((fg_score - fg_min) / (fg_max - fg_min + 1e-8)).unsqueeze(-1)  # [B,H,W,1]

                if fg_score is not None:
                    similarity = similarity * (1 + args.fg_alpha * fg_score)

            # this is the main logic, classifier is num_concepts x classes
            kl = 0.
            if args.discovery:
                mask, kl = discoverers[level](raw_images)  # 始终用原始特征生成mask

                # this ties the levels together
                if level == 1 and args.tie_indicators:
                    # fg_only_for_low=True: detach nested_mask，切断 fg 梯度经由
                    # nested_mask 反向传播进 high-branch discoverer 的路径。
                    # 数值上 nested_mask 与原版完全相同，仅阻断梯度流。
                    _nm = nested_mask.detach() if getattr(args, 'fg_only_for_low', False) \
                          and bird_feat is not None else nested_mask
                    mask *= _nm

                # binary inds is concepts_high x concepts_low
                # mask low level is batch_size x concepts_high
                elif (level == 0 and args.patchify) and not args.low_level_only:
                    #也就是说他这里通过高级概念掩码8，200，与binary_inds（200，312）相乘就会得到（8，312）得到被激活的低层次概念，就是为什么要除以两百
                    nested_mask = mask @ binary_inds / binary_inds.shape[0]

                    # reduce over the high level dimension, this should now be batch_size x num low level concs
                    nested_mask = nested_mask.view([nested_mask.shape[0],
                                                    1,
                                                    1,
                                                    nested_mask.shape[-1]])
                #这里把相似度矩阵传了进去
                # PCEC：对low-level相似度做概念证据校准（独立于context_enc）
                if level == 1 and args.use_pcec and pcec is not None:
                    similarity, _ = pcec(similarity)

                output = classifiers[level](similarity, mask=mask)

            else:
                output = classifiers[level](similarity)

            # that means that patchify is on
            if level == 1 or args.low_level_only:
                # we need a reduction; mean or max
                output = args.reduction_func(output, dim=[1, 2])

            # 保存 high branch 的 logits，供 level=1 的 class-aware fg 使用
            if level == 0 and not args.low_level_only:
                output_high = output  # [B, num_classes]，不做 detach：允许 high 自身梯度正常流

            # minimize the cross entropy loss
            loss = criterion(output, labels) + args.kl_scale * kl

            loss_high.update(loss.item(), output.shape[0]) if level == 0 and not args.low_level_only else \
                loss_low.update(loss.item(), output.shape[0])
            acc1, acc5 = accuracy(output, labels, topk=(1, 5))
            top1_high.update(acc1[0], output.shape[0]) if level == 0 and not args.low_level_only else \
                top1_low.update(acc1[0], output.shape[0])
            total_loss += loss

        # optimization
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        btime.update(time.time() - start_time)
        start_time = time.time()

        # print info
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
             pcec=None, context_enc=None, bird_feat=None, high_text_feat=None):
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

            output_high = None  # 用于 class-aware fg

            for level in range(len(data)):

                images = data[level][0].to('cuda', non_blocking=True)
                labels = data[level][1].type(torch.LongTensor).to('cuda', non_blocking=True)

                text = concept_sets[level]
                # images = multiplier2(images)
                text = text / text.norm(dim=-1, keepdim=True)

                # PatchContextEncoder: 只用于sim，disc用原始特征
                if level == 1 and context_enc is not None:
                    raw_images = images
                    enc_images = context_enc(images)
                    feats = enc_images / (enc_images.norm(dim=-1, keepdim=True) + 1e-8)
                    similarity = feats @ text.T
                else:
                    raw_images = images
                    feats = images / images.norm(dim=-1, keepdim=True)
                    similarity = (feats @ text.T) if not args.only_images else images

                # 前景引导相似度重加权（validate已在no_grad内，无需额外包裹）
                if level == 1:
                    fg_score = None
                    topk = getattr(args, 'fg_topk', 0)

                    # Class-aware foreground
                    if topk > 0 and high_text_feat is not None and output_high is not None:
                        cls_text = high_text_feat[output_high.topk(topk, dim=1).indices]  # [B, k, D]
                        patch_norm = raw_images / (raw_images.norm(dim=-1, keepdim=True) + 1e-8)
                        fg_per_class = torch.einsum('bhwd,bkd->bhwk', patch_norm, cls_text)
                        fg_score = fg_per_class.amax(dim=-1)
                        fg_min = fg_score.amin(dim=[1, 2], keepdim=True)
                        fg_max = fg_score.amax(dim=[1, 2], keepdim=True)
                        fg_score = ((fg_score - fg_min) / (fg_max - fg_min + 1e-8)).unsqueeze(-1)

                    # Generic bird foreground（原有逻辑）
                    elif bird_feat is not None:
                        patch_norm = raw_images / (raw_images.norm(dim=-1, keepdim=True) + 1e-8)
                        fg_score = patch_norm @ bird_feat
                        fg_min = fg_score.amin(dim=[1, 2], keepdim=True)
                        fg_max = fg_score.amax(dim=[1, 2], keepdim=True)
                        fg_score = ((fg_score - fg_min) / (fg_max - fg_min + 1e-8)).unsqueeze(-1)

                    if fg_score is not None:
                        similarity = similarity * (1 + args.fg_alpha * fg_score)


                if args.discovery:
                    output = 0.
                    for _ in range(num_samples):
                        mask, _ = discoverers[level](raw_images, probs_only=True)

                        # this ties the levels together
                        if level == 1 and args.tie_indicators:

                            mask *= nested_mask
                        elif (level == 0 and args.patchify) and not args.low_level_only:

                            nested_mask = mask @ binary_inds / binary_inds.shape[0]
                            # reduce over the high level dimension, this should now be batch_size x num low level concs
                            nested_mask = nested_mask.view([nested_mask.shape[0],
                                                            1,
                                                            1,
                                                            nested_mask.shape[-1]])
                        # PCEC：validate时对low-level similarity做校准（独立于context_enc）
                        if level == 1 and args.use_pcec and pcec is not None:
                            sim_val = pcec(similarity)[0]
                        else:
                            sim_val = similarity
                        output += classifiers[level](sim_val, mask) / num_samples
                        perc_active = (mask > 0.01).cpu().numpy().mean()
                        avg_perc_active[level] += perc_active

                else:
                    output = classifiers[level](similarity)

                if level == 1 or args.low_level_only:
                    # we need a reduction; mean or max
                    output = args.reduction_func(output, dim=[1, 2])

                # 保存 high branch logits 供 class-aware fg 使用
                if level == 0 and not args.low_level_only:
                    output_high = output  # [B, num_classes]

                loss = criterion(output, labels)

                # update metrics
                loss_high.update(loss.item(), output.shape[0]) if level == 0 and not args.low_level_only else \
                    loss_low.update(loss.item(), output.shape[0])
                acc1, acc5 = accuracy(output, labels, topk=(1, 5))
                top1_high.update(acc1[0], output.shape[0]) if level == 0 and not args.low_level_only else \
                    top1_low.update(acc1[0], output.shape[0])

                cur_perc_high = 1. if args.low_level_only or not args.discovery else avg_perc_active[0] / (batch + 1)
                cur_perc_low = 1. if not args.patchify or not args.discovery else avg_perc_active[-1] / (batch + 1)

            # measure elapsed time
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

    # 固定随机种子，保证实验可复现
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    if args.low_level_only and not args.patchify:
        raise ValueError('Cannot use only patches without turning on patchify..')

    # 预计算bird前景文本特征（只做一次，整个实验共享）
    bird_feat_global = None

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


    # if true classify using only the clip image embeddings
    only_images = False

    params = [concepts, kl_scales, lrs, masks, priors, mults,
              cversions, reduct_funcs,
              low_only, patchify_flags, tied_indicators]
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
        args.use_pce = False        # ECA关闭
        args.use_pcec = False       # PCEC关闭
        args.use_fg = True          # 启用前景引导
        args.fg_alpha = 0.2         # 前景重加权强度
        args.fg_only_for_low = True # fg 只作用于 low branch
        args.fg_topk = 3            # class-aware fg：用 high branch top-3 类别文本
        args.use_test = True        # 验证集使用测试集（Raw/test/），不加载 val/
        if low_level_only or not patch_flag:
            args.tie_indicators = False
        if not patch_flag:
            #这里感觉不严谨，说实话只要 not patchify 就无需考虑reduction
            if reduction == 'mean':
                continue

        if args.low_level_only and not args.patchify:
            continue

        if (args.low_level_only and tied_inds) or (not args.patchify and tied_inds):
            continue

        print(args)
        #使用原始图像特征做分类，不需要与概念做相关性计算，不用掩码
        if only_images and mask:
            raise ValueError('Can\'t use only the image embeddings with discovery....')
        #clip之后的特征保存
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
        if args.use_pce:
            spec_dir += 'eca/'
        if args.use_fg:
            spec_dir += 'fg_a{}/'.format(str(args.fg_alpha).replace('.', ''))
        if args.use_fg and getattr(args, 'fg_only_for_low', False):
            spec_dir += 'fg_low_only/'
        if getattr(args, 'fg_topk', 0) > 0:
            # class-aware fg 版本，目录独立，不与 bird 版本混淆
            spec_dir += 'fg_topk{}_a{}/'.format(args.fg_topk, str(args.fg_alpha).replace('.', ''))

        if os.path.exists(spec_dir) and not args.eval:
            continue

        # 按需计算bird前景文本特征（整个进程只算一次）
        if args.use_fg and args.patchify and bird_feat_global is None:
            print("Computing bird foreground feature...")
            _clip, _ = clip.load(args.clip_version, device=device)
            _clip.eval()
            with torch.no_grad():
                _tok = clip.tokenize(["a photo of a bird"]).to(device)
                bird_feat_global = _clip.encode_text(_tok).float()
                bird_feat_global = (bird_feat_global / bird_feat_global.norm(dim=-1, keepdim=True)).squeeze(0)
            del _clip
            torch.cuda.empty_cache()
            print(f"Bird feat ready: {bird_feat_global.shape}")
        bird_feat = bird_feat_global if args.use_fg and getattr(args, 'fg_topk', 0) == 0 else None

        # class-aware fg：从 high-level 文本特征中按类别索引取向量
        # texts[0] 是 high-level text features，shape [num_classes_high, D]，已在后面 load
        # 这里先设为 None，在 texts load 完成后再赋值
        high_text_feat = None

        # moved this here. we can compute the similarities and continue training
        clip_model, preprocess = None, None
        if args.compute_similarities:
            clip_model, preprocess = set_clip_model(args)
            with torch.no_grad():

                # first compute the non-patchified embeddings
                if not args.low_level_only:
                    compute_and_save_features(args, clip_model, preprocess, device=device, patchify=False)

                if args.patchify:
                    compute_and_save_features(args, clip_model, preprocess, device=device, patchify=True)
            args.compute_similarities = False
        concepts = []
        num_concepts = []

        # need to load both the "regular" and the patch dataset
        # I changed this to reduce the complexity
        # check if something is wrong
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
            writer = SummaryWriter(spec_dir)

        # this needs to be done for both branches
        # if for some reason the texts are not there, compute their embeddings and load
        # else load
        # I can probably integrate that in the loader function
        texts = []
        text_paths = []

        text_dir = get_feature_dir(args)
        if not args.low_level_only:
            text_path = text_dir + '{}_{}_level_text_features.pt'.format(args.concept_name, 'high')
            text_paths.append(text_path)
        if args.patchify:
            text_path = text_dir + '{}_{}_level_text_features.pt'.format(args.concept_name, 'low')
            text_paths.append(text_path)

        # the specific concept set does not exist create it
        for i, text_path in enumerate(text_paths):
            if not os.path.exists(text_path):
                warnings.warn('!!!! Warning !!!!\n The text features do not exist.\n'
                              'Will create a new file\n'
                              '!!!!!!!!!!!!!!!!!')
                # print(concepts[i])
                clip_model, _ = set_clip_model(args)
                compute_and_save_features(args, clip_model.to(device), None, device=device,
                                          only_text=True, patchify=True if args.low_level_only or i == 1
                    else False)
            texts.append(torch.load(text_path).float())

        # class-aware fg：texts[0] 是 high-level class text features [num_high_concepts, D]
        # fg_topk > 0 时，用它按类别索引取对应类文本
        if getattr(args, 'fg_topk', 0) > 0 and len(texts) >= 1:
            # 归一化，保持和 forward 里 text 处理一致
            high_text_feat = texts[0] / (texts[0].norm(dim=-1, keepdim=True) + 1e-8)
            high_text_feat = high_text_feat.to(device)  # [num_classes, D]

        # get the dimensionality of CLIP through the features in the dataset
            criterion = nn.CrossEntropyLoss().to(device)

        if args.clip_version in ['ViT', 'RN101']:
            feat_emb = 512
        elif 'RN50' == args.clip_version:
            feat_emb = 1024
        elif 'RN101' == args.clip_version:
            feat_emb = 2048
        feat_emb = 512 if 'ViT' in args.clip_version else 1024

        # build the classifiers first
        classifiers = []
        discoverers = []

        # if low_level_only is active, we consider only the low level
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

        # 初始化PCEC模块（作用在相似度空间）
        pcec = None
        context_enc = None
        if args.use_pcec and args.patchify:
            pcec = PatchConceptEvidenceCalibration(num_concepts[-1]).to(device)

        # 初始化PatchECA（ECA通道校准，作用在low-level patch feature上）
        context_enc = None
        if args.use_pce and args.patchify:
            context_enc = PatchECA().to(device)

        # 把PCEC和ECA参数加入优化器
        extra_params = []
        if pcec is not None:
            extra_params.append({'params': pcec.parameters(), 'lr': args.learning_rate})
        if context_enc is not None:
            extra_params.append({'params': context_enc.parameters(), 'lr': args.learning_rate})

        optimizer = get_optimizer(args, cparameters, dparameters, extra_params=extra_params)

        # load the checkpoints and eval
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


        logger = tlogger.Logger(spec_dir + 'logs', flush_secs=10)

        start_time = time.time()
        num_samples = 1 if not args.discovery else 1

        ######################################################
        #################### MAIN LOOP #######################
        ######################################################
        best_acc_low, best_acc_high = 0., 0.
        best_acc_high_only = 0.
        best_acc_low_only  = 0.
        for epoch in range(args.epochs):

            # training
            for c in classifiers:
                c.train()
            if args.discovery:
                for d in discoverers:
                    d.train()
            if context_enc is not None:
                context_enc.train()
            loss, acc_low, acc_high = train(args, train_loader, texts,
                                            classifiers, criterion, optimizer,
                                            epoch, discoverers, binary_inds,
                                            pcec=pcec, context_enc=context_enc,
                                            bird_feat=bird_feat,
                                            high_text_feat=high_text_feat)

            # validation
            for c in classifiers:
                c.eval()
            if args.discovery:
                for d in discoverers:
                    d.eval()
            if context_enc is not None:
                context_enc.eval()
            val_loss, val_acc_low, val_acc_high, act_perc_low, act_perc_high = validate(args, val_loader, texts,
                                                                                        classifiers, criterion,
                                                                                        discoverers, num_samples,
                                                                                        binary_inds,
                                                                                        pcec=pcec, context_enc=context_enc,
                                                                                        bird_feat=bird_feat,
                                                                                        high_text_feat=high_text_feat)

            log_stats = 'Epoch: {}, Train Loss: {:.4f}, Train Acc Low: {:.4f}, Train Acc High: {:.4f},' \
                        'Val Loss: {:.4f}, Val Acc Low: {:.4f}, Val Acc High: {:.4f}, ' \
                        'Avg Perc Act Low: {:.4f}, Avg Perc Act High: {:.4f}\n\n'. \
                format(epoch, loss, acc_low, acc_high,
                       val_loss, val_acc_low, val_acc_high, act_perc_low, act_perc_high)

            with open(spec_dir + "log.txt", 'a') as f:
                f.write(log_stats)

            def _ckpt(extra={}):
                d = {
                    'epoch': epoch + 1,
                    'state_dict_high': classifiers[0].state_dict() if not args.low_level_only else None,
                    'state_dict_low': classifiers[-1].state_dict() if args.patchify else None,
                    'disc_state_dict_high': discoverers[0].state_dict() if not args.low_level_only and args.discovery else None,
                    'disc_state_dict_low': discoverers[-1].state_dict() if args.patchify and args.discovery else None,
                    'pcec_state_dict': pcec.state_dict() if pcec is not None else None,
                    'context_enc_state_dict': context_enc.state_dict() if context_enc is not None else None,
                    'optimizer': optimizer.state_dict(),
                }
                d.update(extra)
                return d

            # 1. 双指标同时最优（原逻辑不变）
            if val_acc_low >= best_acc_low and val_acc_high >= best_acc_high:
                best_acc_low = val_acc_low
                best_acc_high = val_acc_high
                save_checkpoint(_ckpt({'best_acc1_low': best_acc_low, 'best_acc1_high': best_acc_high}),
                                is_best=True, filename=spec_dir + 'checkpoint.pth.tar')
                with open(spec_dir + 'best_acc.txt', 'w') as f:
                    f.write('Best acc low: {}, Best acc high: {}'.format(best_acc_low, best_acc_high))

            # 2. High-only 最优
            if val_acc_high >= best_acc_high_only:
                best_acc_high_only = val_acc_high
                save_checkpoint(_ckpt({'best_acc1_high_only': best_acc_high_only}),
                                is_best=True, filename=spec_dir + 'checkpoint_best_high.pth.tar')
                with open(spec_dir + 'best_acc_high.txt', 'w') as f:
                    f.write('Best acc high only: {}, corresponding low: {}'.format(
                        best_acc_high_only, val_acc_low))

            # 3. Low-only 最优
            if val_acc_low >= best_acc_low_only:
                best_acc_low_only = val_acc_low
                save_checkpoint(_ckpt({'best_acc1_low_only': best_acc_low_only}),
                                is_best=True, filename=spec_dir + 'checkpoint_best_low.pth.tar')
                with open(spec_dir + 'best_acc_low.txt', 'w') as f:
                    f.write('Best acc low only: {}, corresponding high: {}'.format(
                        best_acc_low_only, val_acc_high))

            if epoch % 5 == 0:
                save_checkpoint({
                    'epoch': epoch + 1,
                    'state_dict_high': classifiers[0].state_dict() if not args.low_level_only else None,
                    'state_dict_low': classifiers[-1].state_dict() if args.patchify else None,
                    'disc_state_dict_high': discoverers[
                        0].state_dict() if not args.low_level_only and args.discovery else None,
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
        # for every exp-freq epochs, update the values of the similarities, save and reload
        # if (epoch +1) % args.exp_freq == 0:
        #    train_loader = update_dataset(args, train_loader, classifier)

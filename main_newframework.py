import os
import sys
import time
import clip
import torch
import torch.nn as nn
import random
import numpy as np

import utils
from clip.clip import _transform
import warnings
import argparse
from networks1 import UncertaintyGatedFusion, SimAM_ParamFree
from networks import LinearClassifier, DiscoveryMechanism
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
parser.add_argument('--epochs', type=int, default=400,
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
parser.add_argument('--patch_size', type=list, default=[3, 3],
                    help='the split sizes for the image.')

parser.add_argument('--patchify', action='store_true', help='Whether or not to patchify the image.')
parser.add_argument('--reduction', default='max', help='The reduction operation for the low level')
parser.add_argument('--low_level_only', action='store_true', help='use only patches for classification')
parser.add_argument('--discovery', action='store_true', help='Use data driven masking')
parser.add_argument('--only_images', action='store_true', help='Use data driven masking')
parser.add_argument('--tie_indicators', action='store_true', help='Tie the the high and low levels')
parser.add_argument('--eval', action='store_true', help='Load and eval the models only')
# 新增：控制实验模式
parser.add_argument("--ablation_mode", type=str, default="coarse_fine", choices=["coarse_only", "fine_only", "coarse_fine", "residual_gate"], help="Choose the baseline mode for Phase 0 diagnosis")
# 新增：固定随机种子
parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")

def set_clip_model(args, device='cuda'):
    # Load the model
    clip_model, _ = clip.load(args.clip_version, device)
    patch_transform = _transform(clip_model.visual.input_resolution, pil_flag=False, norm_flag=True)

    return clip_model, patch_transform



# ---- 辅助打印函数 (仅用于 Debug) ----
def print_tensor_stats(name, tensor):
    if tensor is not None:
        print(
            f"  [Debug] {name:<10} | Mean: {tensor.mean().item():.4f} | Std: {tensor.std().item():.4f} | Min: {tensor.min().item():.4f} | Max: {tensor.max().item():.4f}")



def train(args, loader, concept_sets, classifiers, criterion, optimizer, epoch, discoverers, binary_inds,
          gate_model=None, simam_module=None):
    btime, dtime = AverageMeter(), AverageMeter()
    loss_meter = AverageMeter()
    top1_c_meter, top1_f_meter = AverageMeter(), AverageMeter()
    start_time = time.time()

    for batch, data in enumerate(loader):
        dtime.update(time.time() - start_time)

        # ---------------------------------------------------------
        # 模式 1：residual_gate (纯 Fixed Gate 稳定版)
        # ---------------------------------------------------------
        if args.ablation_mode == "residual_gate":
            data = [data[:2], data[2:]]
            batch_size = data[0][1].shape[0]

            # Coarse
            images_c, labels = data[0][0].cuda(), data[0][1].type(torch.LongTensor).cuda()
            text_c = concept_sets[0] / concept_sets[0].norm(dim=-1, keepdim=True)
            feats_c = images_c / images_c.norm(dim=-1, keepdim=True)
            mask_c, kl_c = discoverers[0](images_c)
            out_c = classifiers[0](feats_c @ text_c.T, mask=mask_c)

            # Fine
            nested_mask = (mask_c @ binary_inds / binary_inds.shape[0]).view(mask_c.shape[0], 1, 1, -1)
            images_f = data[1][0].cuda()
            text_f = concept_sets[1] / concept_sets[1].norm(dim=-1, keepdim=True)
            feats_f = images_f / images_f.norm(dim=-1, keepdim=True)

            # --- 【新增】：用 SIMAM 清洗 Fine 分支特征 ---
            if simam_module is not None:
                feats_f = simam_module(feats_f)

            mask_f, kl_f = discoverers[1](images_f)
            # --- 【修复】：只在 tie_indicators 为 True 时才强行绑定 ---
            if args.tie_indicators:
                mask_f *= nested_mask
            # --------------------------------------------------------
            out_f_raw = classifiers[1](feats_f @ text_f.T, mask=mask_f)
            out_f = args.reduction_func(out_f_raw, dim=[1, 2])

            # 融合计算 (纯数学计算）
            out_final, gate = gate_model(out_c, out_f)

            # ==========================================================
            # --- 【核心修改】：三重独立监督，彻底终结 Fine 分支的梯度饥饿 ---
            # ==========================================================
            cls_loss_final = criterion(out_final, labels)
            cls_loss_coarse = criterion(out_c, labels)  # 逼迫 Coarse 独立学好
            cls_loss_fine = criterion(out_f, labels)  # <--- 新增！逼迫 Fine 独立学好

            kl_term = args.kl_scale * (kl_c + kl_f)

            # --- 【防爆改动 1】：给辅助 Loss 降权到 0.5 ---
            total_loss = cls_loss_final + 0.5 * cls_loss_coarse + 0.5 * cls_loss_fine + kl_term
            # ==========================================================

            if (batch + 1) % 20 == 0:
                print(f"\n--- Debug residual_gate (SIMAM + Fixed Gate) Batch {batch + 1} ---")
                for name, tensor in [("out_c", out_c), ("out_f", out_f),
                                     ("out_final", out_final), ("gate", gate)]:
                    print(
                        f"  [{name:<10}] Mean: {tensor.mean():.4f} | Std: {tensor.std():.4f} | Min: {tensor.min():.4f} | Max: {tensor.max():.4f}")
                # 顺手把 Fine 的 Loss 也打印出来看看
                print(
                    f"  [Loss] Final: {cls_loss_final.item():.4f} | Coarse: {cls_loss_coarse.item():.4f} | Fine: {cls_loss_fine.item():.4f} | KL: {kl_term.item():.4f}\n")
            loss_meter.update(total_loss.item(), batch_size)
            # --- 【修复】：三个分支的准确率独立计算 ---
            acc_c, _ = accuracy(out_c, labels, topk=(1, 5))
            acc_f, _ = accuracy(out_f, labels, topk=(1, 5))
            acc_final, _ = accuracy(out_final, labels, topk=(1, 5))

            # 分别存入仪表盘
            top1_c_meter.update(acc_c[0], labels.shape[0])
            top1_f_meter.update(acc_f[0], labels.shape[0])
            # 注意：如果要在 print 里打出 final，你最好在开头多建一个 top1_final_meter = AverageMeter() 并在这里 update

            optimizer.zero_grad()
            total_loss.backward()
            # --- 【防爆改动 2】：加入终极防爆盾 (梯度裁剪) ---
            torch.nn.utils.clip_grad_norm_([p for group in optimizer.param_groups for p in group['params']],
                                           max_norm=1.0)
            optimizer.step()

        # ---------------------------------------------------------
        # 模式 2：coarse_fine (保持原样，没有任何修改)
        # ---------------------------------------------------------
        elif args.ablation_mode == "coarse_fine":
            if len(data) == 2:
                data = [data]
            else:
                data = [data[:2], data[2:]]

            nested_mask = 1.
            total_loss = 0.
            cls_loss_high, cls_loss_low, kl_high, kl_low = 0., 0., 0., 0.
            batch_size = data[0][1].shape[0]

            for level in range(len(data)):
                images = data[level][0].cuda()
                labels = data[level][1].type(torch.LongTensor).cuda()
                text = concept_sets[level] / concept_sets[level].norm(dim=-1, keepdim=True)
                feats = images / images.norm(dim=-1, keepdim=True)
                similarity = (feats @ text.T) if not args.only_images else images

                kl = 0.
                mask = None

                if args.discovery:
                    mask, kl = discoverers[level](images)
                    if level == 1 and args.tie_indicators:
                        mask *= nested_mask
                    elif level == 0 and args.patchify and not args.low_level_only:
                        nested_mask = (mask @ binary_inds / binary_inds.shape[0]).view(mask.shape[0], 1, 1, -1)
                    output = classifiers[level](similarity, mask=mask)
                else:
                    output = classifiers[level](similarity)

                if level == 1 or args.low_level_only:
                    output = args.reduction_func(output, dim=[1, 2])

                cls_loss = criterion(output, labels)

                if level == 0:
                    cls_loss_high, kl_high = cls_loss, kl
                    acc1, _ = accuracy(output, labels, topk=(1, 5))
                    top1_c_meter.update(acc1[0], batch_size)

                    if (batch + 1) % 20 == 0:
                        print(f"\n--- Coarse Forward Debug Batch {batch + 1} ---")
                        print(f"  [sim_high] Mean: {similarity.mean():.4f} | Std: {similarity.std():.4f} | Min: {similarity.min():.4f} | Max: {similarity.max():.4f}")
                        if args.discovery and mask is not None:
                            print(f"  [mask_high] Mean: {mask.mean():.4f} | Std: {mask.std():.4f} | Min: {mask.min():.4f} | Max: {mask.max():.4f}")

                        print(f"  [out_high] Mean: {output.mean():.4f} | Std: {output.std():.4f} | Min: {output.min():.4f} | Max: {output.max():.4f}")

                        preds = output.argmax(dim=-1)
                        pred_logits = output.gather(1, preds.unsqueeze(1)).squeeze(1)
                        label_logits = output.gather(1, labels.unsqueeze(1)).squeeze(1)
                        diff = pred_logits - label_logits

                        print(f"  [Logit_Pred] Min: {pred_logits.min():.4f} | Max: {pred_logits.max():.4f}")
                        print(f"  [Logit_Label] Min: {label_logits.min():.4f} | Max: {label_logits.max():.4f} | Mean: {label_logits.mean():.4f} | Median: {torch.median(label_logits).item():.4f}")
                        print(f"  [差值 Pred-Label] Max: {diff.max():.4f} | Mean: {diff.mean():.4f} | Median: {torch.median(diff).item():.4f}")
                        print("-" * 40)
                else:
                    cls_loss_low, kl_low = cls_loss, kl
                    acc1, _ = accuracy(output, labels, topk=(1, 5))
                    top1_f_meter.update(acc1[0], batch_size)

                total_loss += (cls_loss + args.kl_scale * kl)

            if (batch + 1) % 20 == 0:
                kl_term_val = args.kl_scale * (kl_high + kl_low)
                print(f"\n--- Debug coarse_fine Batch {batch + 1} ---")
                print(f"  Cls High: {cls_loss_high.item():.4f} | Cls Low: {cls_loss_low.item():.4f}")
                print(f"  KL High: {kl_high.item() if hasattr(kl_high, 'item') else kl_high:.4f} | KL Low: {kl_low.item() if hasattr(kl_low, 'item') else kl_low:.4f}")
                print(f"  KL Term (scaled): {kl_term_val.item() if hasattr(kl_term_val, 'item') else kl_term_val:.4f} | Total Loss: {total_loss.item():.4f}\n")

            loss_meter.update(total_loss.item(), batch_size)
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

        btime.update(time.time() - start_time)
        start_time = time.time()

        if (batch + 1) % args.print_freq == 0:
            if args.ablation_mode == "residual_gate":
                print(f'Train: [{epoch}][{batch + 1}/{len(loader)}]\tTime {btime.val:.3f}\tLoss {loss_meter.val:.3f}\tAcc_Final {top1_c_meter.val:.3f}')
            else:
                print(f'Train: [{epoch}][{batch + 1}/{len(loader)}]\tTime {btime.val:.3f}\tLoss {loss_meter.val:.3f}\tAcc_H {top1_c_meter.val:.3f}\tAcc_L {top1_f_meter.val:.3f}')
            sys.stdout.flush()

    return loss_meter.avg, top1_f_meter.avg, top1_c_meter.avg


def validate(args, loader, concept_sets, classifiers, criterion, discoverers, num_samples, binary_inds,
             gate_model=None, simam_module=None):
    btime = AverageMeter()
    loss_meter = AverageMeter()
    top1_c_meter = AverageMeter()  # 分离统计
    top1_f_meter = AverageMeter()  # 分离统计
    avg_perc_active = [0. for _ in classifiers]

    with torch.no_grad():
        end = time.time()
        for batch, data in enumerate(loader):

            if args.ablation_mode == "residual_gate":
                data = [data[:2], data[2:]]
                images_c, labels = data[0][0].cuda(), data[0][1].type(torch.LongTensor).cuda()
                text_c = concept_sets[0] / (concept_sets[0].norm(dim=-1, keepdim=True) + 1e-8)
                feats_c = images_c / (images_c.norm(dim=-1, keepdim=True) + 1e-8)
                sim_c = feats_c @ text_c.T
                mask_c, _ = discoverers[0](images_c, probs_only=True)
                out_c = classifiers[0](sim_c, mask_c)
                avg_perc_active[0] += (mask_c > 0.01).cpu().numpy().mean()

                nested_mask = mask_c @ binary_inds / binary_inds.shape[0]
                nested_mask = nested_mask.view([nested_mask.shape[0], 1, 1, nested_mask.shape[-1]])

                images_f = data[1][0].cuda()
                text_f = concept_sets[1] / (concept_sets[1].norm(dim=-1, keepdim=True) + 1e-8)
                feats_f = images_f / (images_f.norm(dim=-1, keepdim=True) + 1e-8)

                # 验证集同样需要清洗特征
                if simam_module is not None:
                    feats_f = simam_module(feats_f)

                sim_f = feats_f @ text_f.T
                mask_f, _ = discoverers[1](images_f, probs_only=True)
                # --- 【修复】：只在 tie_indicators 为 True 时才强行绑定 ---
                if args.tie_indicators:
                    mask_f *= nested_mask
                # --------------------------------------------------------
                out_f = classifiers[1](sim_f, mask_f)
                out_f = args.reduction_func(out_f, dim=[1, 2])
                avg_perc_active[1] += (mask_f > 0.01).cpu().numpy().mean()

                out_final, gate = gate_model(out_c, out_f)
                loss = criterion(out_final, labels)

                loss_meter.update(loss.item(), out_final.shape[0])
                # --- 【修复】：三个分支的准确率独立计算 ---
                acc_c, _ = accuracy(out_c, labels, topk=(1, 5))
                acc_f, _ = accuracy(out_f, labels, topk=(1, 5))
                acc_final, _ = accuracy(out_final, labels, topk=(1, 5))

                # 分别存入仪表盘
                top1_c_meter.update(acc_c[0], labels.shape[0])
                top1_f_meter.update(acc_f[0], labels.shape[0])
                # 注意：如果要在 print 里打出 final，你最好在开头多建一个 top1_final_meter = AverageMeter() 并在这里 update

            else:
                if len(data) == 2:
                    data = [data]
                else:
                    data = [data[:2], data[2:]]

                nested_mask = 1.
                total_loss = 0.
                for level in range(len(data)):
                    images = data[level][0].cuda()
                    labels = data[level][1].type(torch.LongTensor).cuda()
                    text = concept_sets[level]
                    text = text / text.norm(dim=-1, keepdim=True)
                    feats = images / images.norm(dim=-1, keepdim=True)
                    similarity = (feats @ text.T) if not args.only_images else images

                    if args.discovery:
                        mask, _ = discoverers[level](images, probs_only=True)
                        if level == 1 and args.tie_indicators:
                            mask *= nested_mask
                        elif (level == 0 and args.patchify) and not args.low_level_only:
                            nested_mask = mask @ binary_inds / binary_inds.shape[0]
                            nested_mask = nested_mask.view([nested_mask.shape[0], 1, 1, nested_mask.shape[-1]])
                        output = classifiers[level](similarity, mask)
                        avg_perc_active[level] += (mask > 0.01).cpu().numpy().mean()
                    else:
                        output = classifiers[level](similarity)

                    if level == 1 or args.low_level_only:
                        output = args.reduction_func(output, dim=[1, 2])

                    loss = criterion(output, labels)
                    total_loss += loss

                    # 严格分开统计
                    acc1, _ = accuracy(output, labels, topk=(1, 5))
                    if level == 0 and not args.low_level_only:
                        top1_c_meter.update(acc1[0], output.shape[0])
                    else:
                        top1_f_meter.update(acc1[0], output.shape[0])

                loss_meter.update(total_loss.item(), labels.shape[0])

            btime.update(time.time() - end)
            end = time.time()

        avg_act_high = 1. if args.low_level_only or not args.discovery else avg_perc_active[0] / len(loader)
        avg_act_low = 1. if not args.patchify or not args.discovery else avg_perc_active[-1] / len(loader)

    return loss_meter.avg, top1_f_meter.avg, top1_c_meter.avg, avg_act_low, avg_act_high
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

    # ---------- 新增：锁定全局 Seed ----------
    import random
    import numpy as np

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    # ---------------------------------------

    if args.low_level_only and not args.patchify:
        raise ValueError('Cannot use only patches without turning on patchify..')

    # ---------- 新增：通过命令行直接路由模式 ----------
    if args.ablation_mode == "coarse_only":
        args.patchify = False
        args.low_level_only = False
        args.tie_indicators = False
    elif args.ablation_mode == "fine_only":
        args.patchify = True
        args.low_level_only = True
        args.tie_indicators = False
    elif args.ablation_mode == "coarse_fine":
        args.patchify = True
        args.low_level_only = False
        args.tie_indicators = True
    elif args.ablation_mode == "residual_gate":  # <--- 新增这个分支
        args.patchify = True
        args.low_level_only = False
        args.tie_indicators = False
    else:
        raise ValueError("Invalid ablation_mode. Choose from: coarse_only, fine_only, coarse_fine, residual_gate")

    # 继承原来的默认超参数（取代了原本的 params 列表）
    args.concept_name = args.dataset
    args.kl_scale = 1e-5
    args.learning_rate = 0.005
    args.prior = 1e-4
    args.multiplier_lr = 5.0
    args.discovery = True
    args.only_images = False
    args.clip_version = 'ViT-B/16'
    args.reduction = 'max'
    args.reduction_func = reduction_mapping[args.reduction]

    # 硬编码控制
    args.use_patch_reweight = True
    args.save_patch_weight = False
    args.use_hierarchical_guidance = True

    # ---------- 替换掉原本的 continue 逻辑 ----------
    if args.low_level_only or not args.patchify:
        args.tie_indicators = False

    if not args.patchify and args.reduction == 'mean':
        raise ValueError("Conflict: Cannot use reduction 'mean' without patchify.")

    if args.low_level_only and not args.patchify:
        raise ValueError("Conflict: Cannot use low_level_only without patchify.")

    if (args.low_level_only and args.tie_indicators) or (not args.patchify and args.tie_indicators):
        raise ValueError("Conflict: Invalid tie_indicators setup with current mode.")

    if args.only_images and args.discovery:
        raise ValueError('Can\'t use only the image embeddings with discovery....')

    print("=== Current Experiment Config ===")
    print(args)
    print("=================================")

    # === 原循环体内部代码，已经取消缩进一层 ===
    results_dir = utils.get_feature_dir(args)
    patch_tag = f"patch_{args.patch_size[0]}x{args.patch_size[1]}"

    # 修改了 spec_dir 以包含实验模式和 seed，防止互相覆盖
    patch_tag = f'patch_{args.patch_size[0]}x{args.patch_size[1]}/' if args.patchify else 'no_patch/'

    spec_dir = results_dir[:-6] + \
               'only_images/' * args.only_images + \
               'low_level_only_' * args.low_level_only + \
               'high_level_only_' * (not args.patchify) + \
               f'mode_{args.ablation_mode}_seed_{args.seed}/' + \
               patch_tag + \
               '{}_{}/mask_{}_{}/{}_{}_multiplier_{}/'.format(
                   args.concept_name, args.reduction,
                   args.discovery, 'tied' if args.tie_indicators else '',
                   args.optimizer,
                   str(args.learning_rate).replace('.', ''),
                   str(args.multiplier_lr).replace('.', '_')
               )

    if args.discovery:
        spec_dir += 'kl_scale_{}_prior_{}/'.format(str(args.kl_scale).replace('.', ''),
                                                   str(args.prior).replace('.', ''))

    if os.path.exists(spec_dir) and not args.eval:
        print(f"Directory {spec_dir} already exists.")
        print("Experiment seems to have run already. If you want to rerun, delete the folder first.")
        sys.exit(0)  # 替代原本的 continue，直接退出脚本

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
    dual_data = not args.low_level_only and args.patchify
    args.dual_data = dual_data
    if dual_data:
        train_loader, val_loader, classes = get_loaders(args, batch_size=args.batch_size, dual_data=dual_data)
        concepts = [get_concepts(args.concept_name, False), get_concepts(args.concept_name, True)]
        binary_inds = get_concept_indicators(args.concept_name).to(device)
        num_concepts = [len(concepts[0]), len(concepts[1])]
        num_classes = len(classes)
    else:
        train_loader, val_loader, classes = get_loaders(args, patchify=args.patchify,
                                                        batch_size=args.batch_size)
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

    texts = []
    text_paths = []

    text_dir = get_feature_dir(args)
    if not args.low_level_only:
        text_path = text_dir + '{}_{}_level_text_features.pt'.format(args.concept_name, 'high')
        text_paths.append(text_path)
    if args.patchify:
        text_path = text_dir + '{}_{}_level_text_features.pt'.format(args.concept_name, 'low')
        text_paths.append(text_path)

    for i, text_path in enumerate(text_paths):
        if not os.path.exists(text_path):
            warnings.warn('!!!! Warning !!!!\n The text features do not exist.\n'
                          'Will create a new file\n'
                          '!!!!!!!!!!!!!!!!!')
            clip_model, _ = set_clip_model(args)
            compute_and_save_features(args, clip_model.to(device), None, device=device,
                                      only_text=True, patchify=True if args.low_level_only or i == 1
                else False)
        texts.append(torch.load(text_path).float())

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

    if not args.low_level_only:
        classifiers.append(
            LinearClassifier(num_concepts[0] if not args.only_images else feat_emb, num_classes).to(device))
        if args.discovery and not args.only_images:
            discoverers.append(DiscoveryMechanism(feat_emb, num_concepts[0], prior=args.prior).to(device))

    if args.patchify:
        classifiers.append(
            LinearClassifier(num_concepts[-1] if not args.only_images else feat_emb, num_classes).to(device))
        if args.discovery and not args.only_images:
            discoverers.append(DiscoveryMechanism(feat_emb, num_concepts[-1], prior=args.prior).to(device))

    cparameters = [c.parameters() for c in classifiers]
    dparameters = [d.parameters() for d in discoverers]

    # 初始化纯 Fixed Gate 和 SIMAM 特征清洗模块
    if args.ablation_mode == "residual_gate":
        gate_model = UncertaintyGatedFusion().to(device)
        simam_module = SimAM_ParamFree().to(device)
    else:
        gate_model = None
        simam_module = None

    optimizer = get_optimizer(args, cparameters, dparameters)

    # load the checkpoints and eval
    if args.eval:
        spec_dir = '{}/{}/{}'.format(spec_dir[:12], 'selected_results', spec_dir[13:])
        print(spec_dir)
        sys.exit()
        if not os.path.exists(spec_dir + 'checkpoint_best.pth.tar'):
            sys.exit("Eval mode: No best checkpoint found.")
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
    num_samples = 1

    ######################################################
    #################### MAIN LOOP #######################
    ######################################################
    best_acc_low, best_acc_high = 0., 0.
    for epoch in range(args.epochs):

        # training
        for c in classifiers:
            c.train()
        if args.discovery:
            for d in discoverers:
                d.train()
        loss, acc_low, acc_high = train(args, train_loader, texts,
                                        classifiers, criterion, optimizer,
                                        epoch, discoverers, binary_inds, gate_model, simam_module)

        # validation
        for c in classifiers:
            c.eval()
        if args.discovery:
            for d in discoverers:
                d.eval()
        val_loss, val_acc_low, val_acc_high, act_perc_low, act_perc_high = validate(args, val_loader, texts,
                                                                                    classifiers, criterion,
                                                                                    discoverers, num_samples,
                                                                                    binary_inds, gate_model, simam_module)

        log_stats = 'Epoch: {}, Train Loss: {:.4f}, Train Acc Low: {:.4f}, Train Acc High: {:.4f},' \
                    'Val Loss: {:.4f}, Val Acc Low: {:.4f}, Val Acc High: {:.4f}, ' \
                    'Avg Perc Act Low: {:.4f}, Avg Perc Act High: {:.4f}\n\n'. \
            format(epoch, loss, acc_low, acc_high,
                   val_loss, val_acc_low, val_acc_high, act_perc_low, act_perc_high)

        with open(spec_dir + "log.txt", 'a') as f:
            f.write(log_stats)

        # ---------------------------------------------------------
        # 【修改开始】：先把所有要保存的状态打包成一个统一的字典
        # ---------------------------------------------------------
        state = {
            'epoch': epoch + 1,
            'state_dict_high': classifiers[0].state_dict() if not args.low_level_only else None,
            'state_dict_low': classifiers[-1].state_dict() if args.patchify else None,
            'disc_state_dict_high': discoverers[0].state_dict() if not args.low_level_only and args.discovery else None,
            'disc_state_dict_low': discoverers[-1].state_dict() if args.patchify and args.discovery else None,
            'optimizer': optimizer.state_dict(),
        }


        # ---------------------------------------------------------
        # 以下逻辑与你的原版完全一致，只是把原来长长的一串字典替换成了变量 `state`
        # ---------------------------------------------------------
        if val_acc_low >= best_acc_low and val_acc_high >= best_acc_high:
            best_acc_low = val_acc_low
            best_acc_high = val_acc_high

            # 存入最新的 best_acc
            state['best_acc1_low'] = best_acc_low
            state['best_acc1_high'] = best_acc_high

            save_checkpoint(state, is_best=True, filename=spec_dir + 'checkpoint.pth.tar')

            with open(spec_dir + 'best_acc.txt', 'w') as f:
                # 为了防误导，如果是在 residual_gate 模式下，这里只写 Final Acc
                if args.ablation_mode == "residual_gate":
                    f.write('Best acc final: {}'.format(best_acc_high))
                else:
                    f.write('Best acc low: {}, Best acc high: {}'.format(best_acc_low, best_acc_high))

        if epoch % 5 == 0:
            # 同样存入当前的 best_acc 以保持同步
            state['best_acc1_low'] = best_acc_low
            state['best_acc1_high'] = best_acc_high
            save_checkpoint(state, is_best=False, filename=spec_dir + 'checkpoint.pth.tar')

        # ---------------------------------------------------------
        # 记录面板和打印（保持原样）
        # ---------------------------------------------------------
        if not args.eval:
            writer.add_scalar('Loss/train', loss, epoch)
            writer.add_scalar('Loss/test', val_loss, epoch)
            writer.add_scalar('Accuracy/train_low', acc_low, epoch)
            writer.add_scalar('Accuracy/train_high', acc_high, epoch)
            writer.add_scalar('Accuracy/test_low', val_acc_low, epoch)
            writer.add_scalar('Accuracy/test_high', val_acc_high, epoch)
            writer.add_scalar('Sparsity/Low', act_perc_low, epoch)
            writer.add_scalar('Sparsity/High', act_perc_high, epoch)

        if args.ablation_mode == "residual_gate":
            print('Epoch: {}, Top Validation Acc@1 Final {:.3f}'.format(epoch, best_acc_high))
        else:
            print('Epoch: {}, Top Validation Acc@1 High {:.3f}, Top Validation Acc@1 Low {:.3f}'.format(epoch,
                                                                                                        best_acc_high,
                                                                                                        best_acc_low))
    del optimizer, classifiers, discoverers, logger, criterion, cparameters, dparameters, val_loader, train_loader
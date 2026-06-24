"""
用测试集评测原论文保存的8个模型。
自动从 data/CUB/test 提取CLIP特征，无需预计算。

用法（单个模型）：
    python eval_baseline.py --exp_dir saved_models/cub/ViT-B_16/Raw/cub_max/mask_True_tied/adam_0005_multiplier_5_0/kl_scale_00001_prior_10

用法（批量跑全部8个）：
    python eval_baseline.py --batch
"""
import os
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import clip as clip_module
from clip.clip import _transform

from networks import LinearClassifier, DiscoveryMechanism
from data_utils import get_concept_indicators
from utils import patchify_custom


# -------------------------------------------------------
# 所有8个实验目录
# -------------------------------------------------------
ALL_EXP_DIRS = [
    'saved_models/cub/ViT-B_16/Raw/cub_max/mask_True_tied/adam_0005_multiplier_5_0/kl_scale_00001_prior_00001',
    'saved_models/cub/ViT-B_16/Raw/cub_max/mask_True_tied/adam_0005_multiplier_5_0/kl_scale_00001_prior_001',
    'saved_models/cub/ViT-B_16/Raw/cub_max/mask_True_tied/adam_0005_multiplier_5_0/kl_scale_00001_prior_01',
    'saved_models/cub/ViT-B_16/Raw/cub_max/mask_True_tied/adam_0005_multiplier_5_0/kl_scale_00001_prior_10',
    'saved_models/cub/ViT-B_16/Raw/cub_max/mask_True_tied/adam_0005_multiplier_10_0/kl_scale_00001_prior_00001',
    'saved_models/cub/ViT-B_16/Raw/cub_max/mask_True_tied/adam_0005_multiplier_10_0/kl_scale_00001_prior_001',
    'saved_models/cub/ViT-B_16/Raw/cub_max/mask_True_tied/adam_0005_multiplier_10_0/kl_scale_00001_prior_01',
    'saved_models/cub/ViT-B_16/Raw/cub_max/mask_True_tied/adam_0005_multiplier_10_0/kl_scale_00001_prior_10',
]


def parse_prior(exp_dir):
    mapping = {'00001': 1e-4, '001': 1e-2, '01': 1e-1, '10': 1.0}
    for seg in exp_dir.replace('\\', '/').split('/'):
        if 'prior_' in seg:
            raw = seg.split('prior_')[-1]
            return mapping.get(raw, float(raw))
    raise ValueError(f"Cannot parse prior from: {exp_dir}")


def parse_patch_size(exp_dir):
    """默认4x4，若路径含3x3则用3x3"""
    if '3_3' in exp_dir or '3x3' in exp_dir:
        return [3, 3]
    return [4, 4]


# -------------------------------------------------------
# 提取CLIP特征（whole + patch）
# -------------------------------------------------------
@torch.no_grad()
def extract_features(clip_model, test_dir, patch_size, device, batch_size=32):
    print(f"  正在从 {test_dir} 提取CLIP特征 (patch_size={patch_size})...")

    # 获取CLIP期望的输入分辨率，用tensor-safe的transform
    input_resolution = clip_model.visual.input_resolution
    tensor_transform = _transform(input_resolution, pil_flag=False, norm_flag=True)

    # DataLoader用PIL preprocess（CLIP官方preprocess处理PIL -> Tensor）
    _, pil_preprocess = clip_module.load('ViT-B/16', device='cpu')  # 只取preprocess
    dataset = datasets.ImageFolder(test_dir, transform=pil_preprocess)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=4, pin_memory=True)

    all_whole, all_patch, all_labels = [], [], []
    ph, pw = patch_size

    for images, labels in loader:
        images = images.to(device)  # [B, 3, 224, 224] 已经是CLIP归一化的tensor

        # --- whole image 直接用，已经是CLIP预处理好的 ---
        whole_feats = clip_model.encode_image(images).float()
        all_whole.append(whole_feats.cpu())

        # --- patches：需要从原始图像重新裁，因为224已经是resize后的 ---
        bs, c, h, w = images.shape
        patch_h, patch_w = h // ph, w // pw
        patches = patchify_custom(images, (patch_h, patch_w), (patch_h, patch_w))
        # patches: [B, ph, pw, patch_h, patch_w, c]
        or_shape = patches.shape
        flat = patches.reshape(-1, or_shape[3], or_shape[4], or_shape[5])  # [B*ph*pw, pH, pW, c]
        flat = flat.permute(0, 3, 1, 2)                                    # [B*ph*pw, c, pH, pW]
        # 对patch做normalize（整图已经normalize过，但patch需要单独norm）
        flat = tensor_transform(flat)
        patch_feats = clip_model.encode_image(flat).float()                # [B*ph*pw, 512]
        patch_feats = patch_feats.view(bs, ph, pw, -1)                     # [B, ph, pw, 512]
        all_patch.append(patch_feats.cpu())

        all_labels.append(labels)

    feats_whole = torch.cat(all_whole, dim=0)
    feats_patch = torch.cat(all_patch, dim=0)
    labels_all  = torch.cat(all_labels, dim=0)
    print(f"  提取完成: {feats_whole.shape[0]} 张图, whole={feats_whole.shape}, patch={feats_patch.shape}")
    return feats_whole, feats_patch, labels_all, dataset.classes


# -------------------------------------------------------
# 主评测函数
# -------------------------------------------------------
@torch.no_grad()
def evaluate(exp_dir, feats_whole, feats_patch, labels, text_high, text_low,
             binary_inds, device, batch_size=256):

    ckpt_path = os.path.join(exp_dir, 'checkpoint_best.pth.tar')
    if not os.path.exists(ckpt_path):
        print(f"  [跳过] 找不到checkpoint: {ckpt_path}")
        return None, None

    prior      = parse_prior(exp_dir)
    tie_inds   = 'tied' in exp_dir
    num_classes = int(labels.max().item()) + 1

    # 概念数从文本特征推断
    num_concepts_high = text_high.shape[0]
    num_concepts_low  = text_low.shape[0]
    feat_emb = 512

    # 构建模型
    clf_high  = LinearClassifier(num_concepts_high, num_classes).to(device)
    clf_low   = LinearClassifier(num_concepts_low,  num_classes).to(device)
    disc_high = DiscoveryMechanism(feat_emb, num_concepts_high, prior=prior).to(device)
    disc_low  = DiscoveryMechanism(feat_emb, num_concepts_low,  prior=prior).to(device)

    ckpt = torch.load(ckpt_path, map_location=device)
    clf_high.load_state_dict(ckpt['state_dict_high'])
    clf_low.load_state_dict(ckpt['state_dict_low'])
    disc_high.load_state_dict(ckpt['disc_state_dict_high'])
    disc_low.load_state_dict(ckpt['disc_state_dict_low'])
    for m in [clf_high, clf_low, disc_high, disc_low]:
        m.eval()

    n = feats_whole.shape[0]
    preds_high_all, preds_low_all = [], []

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)

        x_h = feats_whole[start:end].to(device)
        x_l = feats_patch[start:end].to(device)

        # Coarse
        x_h_norm = x_h / x_h.norm(dim=-1, keepdim=True)
        sim_h = x_h_norm @ text_high.T
        mask_h, _ = disc_high(x_h, probs_only=True)
        out_h = clf_high(sim_h, mask=mask_h)
        preds_high_all.append(out_h.argmax(dim=-1).cpu())

        # Fine
        x_l_norm = x_l / x_l.norm(dim=-1, keepdim=True)
        sim_l = x_l_norm @ text_low.T

        B, ph, pw, _ = x_l.shape
        mask_l, _ = disc_low(x_l.view(-1, feat_emb), probs_only=True)
        mask_l = mask_l.view(B, ph, pw, -1)

        if tie_inds:
            nested = (mask_h @ binary_inds / binary_inds.shape[0]).view(B, 1, 1, -1)
            mask_l = mask_l * nested

        out_l = clf_low(sim_l, mask=mask_l)
        out_l = torch.amax(out_l, dim=[1, 2])
        preds_low_all.append(out_l.argmax(dim=-1).cpu())

    preds_high = torch.cat(preds_high_all)
    preds_low  = torch.cat(preds_low_all)
    labels_cpu = labels.cpu()

    acc_high = (preds_high == labels_cpu).float().mean().item() * 100
    acc_low  = (preds_low  == labels_cpu).float().mean().item() * 100
    return acc_high, acc_low


# -------------------------------------------------------
# 入口
# -------------------------------------------------------
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp_dir', type=str, default=None,
                        help='单个模型目录，不填则批量跑所有8个')
    parser.add_argument('--batch', action='store_true',
                        help='批量跑所有8个模型')
    parser.add_argument('--test_dir', type=str, default='data/CUB/test')
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    device = args.device
    exp_dirs = ALL_EXP_DIRS if (args.batch or args.exp_dir is None) else [args.exp_dir]

    # patch_size 从第一个目录推断（批量时统一用4x4）
    patch_size = parse_patch_size(exp_dirs[0]) if len(exp_dirs) == 1 else [4, 4]

    # ---------- 加载CLIP ----------
    print("加载CLIP模型...")
    clip_model, _ = clip_module.load('ViT-B/16', device=device)
    clip_model.eval()

    # ---------- 提取测试集特征（只做一次）----------
    feats_whole, feats_patch, labels, classes = extract_features(
        clip_model, args.test_dir, patch_size, device)

    # ---------- 加载文本特征 ----------
    text_dir = 'saved_models/cub/ViT-B_16/Raw/train/'
    text_high = torch.load(text_dir + 'cub_high_level_text_features.pt').float().to(device)
    text_low  = torch.load(text_dir + 'cub_low_level_text_features.pt').float().to(device)
    text_high = text_high / text_high.norm(dim=-1, keepdim=True)
    text_low  = text_low  / text_low.norm(dim=-1, keepdim=True)

    binary_inds = get_concept_indicators('cub').to(device)

    # ---------- 批量评测 ----------
    print(f"\n{'=' * 65}")
    print(f"{'模型配置':<45} {'High Acc':>10} {'Low Acc':>10}")
    print(f"{'=' * 65}")

    results = []
    for exp_dir in exp_dirs:
        tag = '/'.join(exp_dir.replace('\\', '/').split('/')[-2:])
        acc_high, acc_low = evaluate(
            exp_dir, feats_whole, feats_patch, labels,
            text_high, text_low, binary_inds, device)
        if acc_high is not None:
            print(f"{tag:<45} {acc_high:>9.2f}% {acc_low:>9.2f}%")
            results.append((tag, acc_high, acc_low))

    if results:
        best = max(results, key=lambda x: x[1])
        print(f"\n最优模型: {best[0]}")
        print(f"  High Acc: {best[1]:.2f}%  |  Low Acc: {best[2]:.2f}%")

import os
import argparse
from typing import List, Tuple

import clip
import torch
import torch.nn as nn
from PIL import Image
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset

from networks import LinearClassifier, DiscoveryMechanism
from data_utils import get_concepts, get_feature_dir, get_concept_indicators


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = 0.0
        self.count = 0
        self.avg = 0.0
        self.val = 0.0

    def update(self, val, n=1):
        self.val = float(val)
        self.sum += float(val) * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0.0


def accuracy_top1(output, target):
    with torch.no_grad():
        pred = output.argmax(dim=1)
        correct = pred.eq(target).float().sum()
        acc = correct * 100.0 / target.size(0)
        return acc.item()


class PathImageFolder(Dataset):
    """
    返回 (img_path, label)，方便我们自己控制 whole-image 和 patch 的特征提取。
    """
    def __init__(self, root):
        self.dataset = datasets.ImageFolder(root=root)
        self.samples = self.dataset.samples
        self.classes = self.dataset.classes
        self.class_to_idx = self.dataset.class_to_idx

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, target = self.samples[index]
        return path, target


def collate_path_batch(batch):
    paths = [x[0] for x in batch]
    labels = torch.tensor([x[1] for x in batch], dtype=torch.long)
    return paths, labels


reduction_mapping = {
    'mean': torch.mean,
    'max': torch.amax,
    'sum': torch.sum
}


def build_models(args, num_concepts, num_classes, feat_emb, device):
    classifiers = []
    discoverers = []

    if not args.low_level_only:
        classifiers.append(
            LinearClassifier(
                num_concepts[0] if not args.only_images else feat_emb,
                num_classes
            ).to(device)
        )
        if args.discovery and not args.only_images:
            discoverers.append(
                DiscoveryMechanism(feat_emb, num_concepts[0], prior=args.prior).to(device)
            )

    if args.patchify:
        classifiers.append(
            LinearClassifier(
                num_concepts[-1] if not args.only_images else feat_emb,
                num_classes
            ).to(device)
        )
        if args.discovery and not args.only_images:
            discoverers.append(
                DiscoveryMechanism(feat_emb, num_concepts[-1], prior=args.prior).to(device)
            )

    return classifiers, discoverers


def load_text_features(args, device):
    texts = []
    text_paths = []
    text_dir = get_feature_dir(args)

    if not args.low_level_only:
        text_paths.append(text_dir + f'{args.concept_name}_high_level_text_features.pt')
    if args.patchify:
        text_paths.append(text_dir + f'{args.concept_name}_low_level_text_features.pt')

    for text_path in text_paths:
        if not os.path.exists(text_path):
            raise FileNotFoundError(f'Text feature file not found: {text_path}')
        texts.append(torch.load(text_path, map_location=device).float().to(device))

    return texts


def get_patch_pil_images(img: Image.Image, patch_size=(3, 3)) -> List[Image.Image]:
    """
    先把图 resize+centercrop 到 224，再按网格切 patch。
    每个 patch 再交给 CLIP preprocess 做 resize/normalize。
    """
    resize_crop = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
    ])

    img = resize_crop(img)
    w, h = img.size
    pw, ph = patch_size[1], patch_size[0]

    xs = [round(i * w / pw) for i in range(pw + 1)]
    ys = [round(i * h / ph) for i in range(ph + 1)]

    patches = []
    for i in range(ph):
        for j in range(pw):
            patch = img.crop((xs[j], ys[i], xs[j + 1], ys[i + 1]))
            patches.append(patch)

    return patches


@torch.no_grad()
def extract_clip_features(
    clip_model,
    preprocess,
    image_paths: List[str],
    device,
    patchify=False,
    patch_size=(3, 3)
):
    """
    返回:
    - whole_feats: [B, D]
    - patch_feats: [B, H, W, D] or None
    """
    pil_images = [Image.open(p).convert("RGB") for p in image_paths]

    whole_inputs = torch.stack([preprocess(img) for img in pil_images], dim=0).to(device)
    whole_feats = clip_model.encode_image(whole_inputs).float()

    patch_feats = None
    if patchify:
        H, W = patch_size
        all_patch_inputs = []
        for img in pil_images:
            patches = get_patch_pil_images(img, patch_size=patch_size)
            patch_tensors = [preprocess(p) for p in patches]
            all_patch_inputs.extend(patch_tensors)

        all_patch_inputs = torch.stack(all_patch_inputs, dim=0).to(device)
        all_patch_feats = clip_model.encode_image(all_patch_inputs).float()   # [B*H*W, D]
        D = all_patch_feats.shape[-1]
        B = len(image_paths)
        patch_feats = all_patch_feats.view(B, H, W, D)

    return whole_feats, patch_feats


@torch.no_grad()
def evaluate_cub(
    args,
    loader,
    clip_model,
    preprocess,
    texts,
    classifiers,
    discoverers,
    criterion,
    binary_inds,
    device
):
    loss_low = AverageMeter()
    loss_high = AverageMeter()
    top1_low = AverageMeter()
    top1_high = AverageMeter()

    avg_perc_active = [0.0 for _ in classifiers]
    num_batches = 0

    for batch_idx, (paths, labels) in enumerate(loader):
        labels = labels.to(device, non_blocking=True)
        num_batches += 1

        whole_feats, patch_feats = extract_clip_features(
            clip_model=clip_model,
            preprocess=preprocess,
            image_paths=paths,
            device=device,
            patchify=args.patchify,
            patch_size=tuple(args.patch_size)
        )

        nested_mask = 1.0

        # --------------------------
        # high level branch
        # --------------------------
        if not args.low_level_only:
            text_high = texts[0]
            text_high = text_high / text_high.norm(dim=-1, keepdim=True)

            feats_high = whole_feats / whole_feats.norm(dim=-1, keepdim=True)
            similarity_high = (feats_high @ text_high.T) if not args.only_images else whole_feats

            if args.discovery:
                mask_high, _ = discoverers[0](whole_feats, probs_only=True)
                output_high = classifiers[0](similarity_high, mask=mask_high)

                perc_active_high = (mask_high > 0.01).float().mean().item()
                avg_perc_active[0] += perc_active_high

                if args.patchify and not args.low_level_only:
                    nested_mask = mask_high @ binary_inds / binary_inds.shape[0]
                    nested_mask = nested_mask.view(nested_mask.shape[0], 1, 1, nested_mask.shape[-1])
            else:
                output_high = classifiers[0](similarity_high)

            loss_h = criterion(output_high, labels)
            acc_h = accuracy_top1(output_high, labels)

            loss_high.update(loss_h.item(), labels.size(0))
            top1_high.update(acc_h, labels.size(0))

        # --------------------------
        # low level / patch branch
        # --------------------------
        if args.patchify:
            text_low = texts[-1]
            text_low = text_low / text_low.norm(dim=-1, keepdim=True)

            feats_low = patch_feats / patch_feats.norm(dim=-1, keepdim=True)
            similarity_low = (feats_low @ text_low.T) if not args.only_images else patch_feats

            if args.discovery:
                idx = -1 if args.low_level_only else 1
                mask_low, _ = discoverers[idx](patch_feats, probs_only=True)

                if args.tie_indicators:
                    mask_low = mask_low * nested_mask

                output_low = classifiers[-1](similarity_low, mask=mask_low)

                perc_active_low = (mask_low > 0.01).float().mean().item()
                avg_perc_active[-1] += perc_active_low
            else:
                output_low = classifiers[-1](similarity_low)

            output_low = args.reduction_func(output_low, dim=[1, 2])

            loss_l = criterion(output_low, labels)
            acc_l = accuracy_top1(output_low, labels)

            loss_low.update(loss_l.item(), labels.size(0))
            top1_low.update(acc_l, labels.size(0))

        if batch_idx % args.print_freq == 0:
            cur_perc_high = 1.0 if args.low_level_only or not args.discovery else avg_perc_active[0] / num_batches
            cur_perc_low = 1.0 if not args.patchify or not args.discovery else avg_perc_active[-1] / num_batches

            print(
                f'Test: [{batch_idx}/{len(loader)}]\t'
                f'LossHigh {loss_high.val:.4f} ({loss_high.avg:.4f})\t'
                f'LossLow {loss_low.val:.4f} ({loss_low.avg:.4f})\t'
                f'AccHigh {top1_high.val:.2f} ({top1_high.avg:.2f})\t'
                f'AccLow {top1_low.val:.2f} ({top1_low.avg:.2f})\t'
                f'PercHigh {cur_perc_high:.4f}\t'
                f'PercLow {cur_perc_low:.4f}'
            )

    avg_perc_active_high = 1.0 if args.low_level_only or not args.discovery else avg_perc_active[0] / max(num_batches, 1)
    avg_perc_active_low = 1.0 if not args.patchify or not args.discovery else avg_perc_active[-1] / max(num_batches, 1)

    return (
        loss_low.avg + loss_high.avg,
        top1_low.avg,
        top1_high.avg,
        avg_perc_active_low,
        avg_perc_active_high
    )


def load_checkpoint(args, classifiers, discoverers, device):
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f'Checkpoint not found: {args.checkpoint}')

    ckpt = torch.load(args.checkpoint, map_location=device)

    if not args.low_level_only:
        if ckpt.get('state_dict_high') is not None:
            classifiers[0].load_state_dict(ckpt['state_dict_high'])

    if args.patchify:
        if ckpt.get('state_dict_low') is not None:
            classifiers[-1].load_state_dict(ckpt['state_dict_low'])

    if args.discovery:
        if not args.low_level_only and ckpt.get('disc_state_dict_high') is not None:
            discoverers[0].load_state_dict(ckpt['disc_state_dict_high'])

        if args.patchify and ckpt.get('disc_state_dict_low') is not None:
            discoverers[-1].load_state_dict(ckpt['disc_state_dict_low'])

    print(f'=> loaded checkpoint: {args.checkpoint}')


def parse_args():
    parser = argparse.ArgumentParser(description='CUB test script for CF-CBM')

    parser.add_argument('--dataset', type=str, default='cub')
    parser.add_argument('--concept_name', type=str, default='cub')
    parser.add_argument('--clip_version', type=str, default='ViT-B/16')
    parser.add_argument('--device', type=str, default='cuda')

    parser.add_argument('--test_dir', type=str, default='data/CUB/test')
    parser.add_argument('--checkpoint', type=str, required=True)

    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--print_freq', type=int, default=10)

    parser.add_argument('--patch_size', type=int, nargs=2, default=[3, 3])
    parser.add_argument('--patchify', action='store_true')
    parser.add_argument('--reduction', type=str, default='max', choices=['mean', 'max', 'sum'])
    parser.add_argument('--low_level_only', action='store_true')
    parser.add_argument('--discovery', action='store_true')
    parser.add_argument('--only_images', action='store_true')
    parser.add_argument('--tie_indicators', action='store_true')
    parser.add_argument('--prior', type=float, default=1e-4)

    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() and args.device == 'cuda' else "cpu"
    args.reduction_func = reduction_mapping[args.reduction]

    if args.dataset != 'cub':
        raise ValueError('This script is only for CUB.')

    if args.low_level_only and not args.patchify:
        raise ValueError('Cannot use low_level_only without patchify.')

    # 1) test dataset
    if not os.path.exists(args.test_dir):
        raise FileNotFoundError(f'Test directory not found: {args.test_dir}')

    test_dataset = PathImageFolder(args.test_dir)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_path_batch
    )

    num_classes = len(test_dataset.classes)

    # 2) concepts / text features
    if not args.low_level_only and args.patchify:
        concepts = [get_concepts(args.concept_name, False), get_concepts(args.concept_name, True)]
        num_concepts = [len(concepts[0]), len(concepts[1])]
        binary_inds = get_concept_indicators(args.concept_name).to(device)
    else:
        concepts = [get_concepts(args.concept_name, patchify=args.patchify)]
        num_concepts = [len(concepts[0])]
        if args.patchify:
            binary_inds = get_concept_indicators(args.concept_name).to(device)
        else:
            binary_inds = torch.ones([num_classes, num_concepts[0]], device=device)

    texts = load_text_features(args, device)

    # 3) clip model
    clip_model, preprocess = clip.load(args.clip_version, device=device)
    clip_model.eval()

    feat_emb = 512 if 'ViT' in args.clip_version else 1024

    # 4) models
    classifiers, discoverers = build_models(
        args=args,
        num_concepts=num_concepts,
        num_classes=num_classes,
        feat_emb=feat_emb,
        device=device
    )

    load_checkpoint(args, classifiers, discoverers, device)

    for c in classifiers:
        c.eval()
    for d in discoverers:
        d.eval()

    # 5) evaluate
    criterion = nn.CrossEntropyLoss().to(device)

    test_loss, test_acc_low, test_acc_high, test_act_perc_low, test_act_perc_high = evaluate_cub(
        args=args,
        loader=test_loader,
        clip_model=clip_model,
        preprocess=preprocess,
        texts=texts,
        classifiers=classifiers,
        discoverers=discoverers,
        criterion=criterion,
        binary_inds=binary_inds,
        device=device
    )

    print("\n" + "=" * 60)
    print("FINAL TEST RESULTS (CUB)")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Acc Low:  {test_acc_low:.2f}%")
    print(f"Test Acc High: {test_acc_high:.2f}%")
    print(f"Test Active Perc Low:  {test_act_perc_low:.4f}")
    print(f"Test Active Perc High: {test_act_perc_high:.4f}")
    print("=" * 60)
import os
import re
import csv
import ast
import argparse
from typing import List, Dict, Tuple

import clip
import torch
import torch.nn as nn
from PIL import Image
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset

from networks import LinearClassifier, DiscoveryMechanism
from data_utils import get_concepts, get_feature_dir, get_concept_indicators


# =========================
# Basic utils
# =========================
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
        return (correct * 100.0 / target.size(0)).item()


reduction_mapping = {
    'mean': torch.mean,
    'max': torch.amax,
    'sum': torch.sum
}


# =========================
# Dataset for CUB test
# =========================
class PathImageFolder(Dataset):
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


# =========================
# Arg parser from args.txt
# =========================
def smart_cast(value: str):
    value = value.strip()

    if value == 'True':
        return True
    if value == 'False':
        return False
    if value == 'None':
        return None

    # list / tuple
    if (value.startswith('[') and value.endswith(']')) or \
       (value.startswith('(') and value.endswith(')')):
        try:
            return ast.literal_eval(value)
        except Exception:
            return value

    # float / int
    try:
        if '.' in value or 'e' in value or 'E' in value:
            return float(value)
        return int(value)
    except Exception:
        return value


def parse_args_txt(args_txt_path: str) -> Dict:
    with open(args_txt_path, 'r', encoding='utf-8') as f:
        content = f.read().strip()

    # 提取 Namespace(...)
    if content.startswith("Namespace(") and content.endswith(")"):
        content = content[len("Namespace("):-1]

    # 按顶层逗号切分
    items = []
    depth = 0
    current = []
    for ch in content:
        if ch in ['[', '(', '{']:
            depth += 1
        elif ch in [']', ')', '}']:
            depth -= 1

        if ch == ',' and depth == 0:
            items.append(''.join(current).strip())
            current = []
        else:
            current.append(ch)
    if current:
        items.append(''.join(current).strip())

    args_dict = {}
    for item in items:
        if '=' not in item:
            continue
        k, v = item.split('=', 1)
        k = k.strip()
        v = v.strip()

        # 跳过无法 literal parse 的 reduction_func
        if k == 'reduction_func':
            continue

        # 去掉字符串引号
        if len(v) >= 2 and ((v[0] == "'" and v[-1] == "'") or (v[0] == '"' and v[-1] == '"')):
            v = v[1:-1]

        args_dict[k] = smart_cast(v)

    return args_dict


# =========================
# Image / patch feature extraction
# =========================
def get_patch_pil_images(img: Image.Image, patch_size=(3, 3)) -> List[Image.Image]:
    resize_crop = transforms.Compose([
        transforms.Resize(256, interpolation=Image.BICUBIC),
        transforms.CenterCrop(224),
    ])

    img = resize_crop(img)
    w, h = img.size
    ph, pw = patch_size

    xs = [round(i * w / pw) for i in range(pw + 1)]
    ys = [round(i * h / ph) for i in range(ph + 1)]

    patches = []
    for i in range(ph):
        for j in range(pw):
            patch = img.crop((xs[j], ys[i], xs[j + 1], ys[i + 1]))
            patches.append(patch)
    return patches


@torch.no_grad()
def extract_clip_features(clip_model, preprocess, image_paths, device, patchify=False, patch_size=(3, 3)):
    pil_images = [Image.open(p).convert("RGB") for p in image_paths]

    whole_inputs = torch.stack([preprocess(img) for img in pil_images], dim=0).to(device)
    whole_feats = clip_model.encode_image(whole_inputs).float()

    patch_feats = None
    if patchify:
        H, W = patch_size
        patch_inputs = []
        for img in pil_images:
            patches = get_patch_pil_images(img, patch_size=patch_size)
            patch_inputs.extend([preprocess(p) for p in patches])

        patch_inputs = torch.stack(patch_inputs, dim=0).to(device)
        patch_all_feats = clip_model.encode_image(patch_inputs).float()
        D = patch_all_feats.shape[-1]
        B = len(image_paths)
        patch_feats = patch_all_feats.view(B, H, W, D)

    return whole_feats, patch_feats


# =========================
# Model building / loading
# =========================
def build_models(cfg, num_concepts, num_classes, feat_emb, device):
    classifiers = []
    discoverers = []

    if not cfg['low_level_only']:
        classifiers.append(
            LinearClassifier(
                num_concepts[0] if not cfg['only_images'] else feat_emb,
                num_classes
            ).to(device)
        )
        if cfg['discovery'] and not cfg['only_images']:
            discoverers.append(
                DiscoveryMechanism(feat_emb, num_concepts[0], prior=cfg['prior']).to(device)
            )

    if cfg['patchify']:
        classifiers.append(
            LinearClassifier(
                num_concepts[-1] if not cfg['only_images'] else feat_emb,
                num_classes
            ).to(device)
        )
        if cfg['discovery'] and not cfg['only_images']:
            discoverers.append(
                DiscoveryMechanism(feat_emb, num_concepts[-1], prior=cfg['prior']).to(device)
            )

    return classifiers, discoverers


def load_text_features(cfg, device):
    class Obj:
        pass

    args_obj = Obj()
    for k, v in cfg.items():
        setattr(args_obj, k, v)

    texts = []
    text_paths = []
    text_dir = get_feature_dir(args_obj)

    if not cfg['low_level_only']:
        text_paths.append(text_dir + f"{cfg['concept_name']}_high_level_text_features.pt")
    if cfg['patchify']:
        text_paths.append(text_dir + f"{cfg['concept_name']}_low_level_text_features.pt")

    for text_path in text_paths:
        if not os.path.exists(text_path):
            raise FileNotFoundError(f"Text feature file not found: {text_path}")
        texts.append(torch.load(text_path, map_location=device).float().to(device))

    return texts


def load_checkpoint(checkpoint_path, cfg, classifiers, discoverers, device, gate_model=None):
    ckpt = torch.load(checkpoint_path, map_location=device)

    if not cfg['low_level_only'] and ckpt.get('state_dict_high') is not None:
        classifiers[0].load_state_dict(ckpt['state_dict_high'])

    if cfg['patchify'] and ckpt.get('state_dict_low') is not None:
        classifiers[-1].load_state_dict(ckpt['state_dict_low'])

    if cfg['discovery']:
        if not cfg['low_level_only'] and ckpt.get('disc_state_dict_high') is not None:
            discoverers[0].load_state_dict(ckpt['disc_state_dict_high'])

        if cfg['patchify'] and ckpt.get('disc_state_dict_low') is not None:
            discoverers[-1].load_state_dict(ckpt['disc_state_dict_low'])
# =========================
# Evaluation
# =========================
@torch.no_grad()
def evaluate_one_model(
    cfg,
    checkpoint_path,
    test_loader,
    num_classes,
    device
):
    cfg['reduction_func'] = reduction_mapping[cfg['reduction']]

    # concepts
    if not cfg['low_level_only'] and cfg['patchify']:
        concepts = [
            get_concepts(cfg['concept_name'], False),
            get_concepts(cfg['concept_name'], True)
        ]
        num_concepts = [len(concepts[0]), len(concepts[1])]
        binary_inds = get_concept_indicators(cfg['concept_name']).to(device)
    else:
        concepts = [get_concepts(cfg['concept_name'], patchify=cfg['patchify'])]
        num_concepts = [len(concepts[0])]
        if cfg['patchify']:
            binary_inds = get_concept_indicators(cfg['concept_name']).to(device)
        else:
            binary_inds = torch.ones([num_classes, num_concepts[0]], device=device)

    texts = load_text_features(cfg, device)

    # CLIP
    clip_model, preprocess = clip.load(cfg['clip_version'], device=device)
    clip_model.eval()
    feat_emb = 512 if 'ViT' in cfg['clip_version'] else 1024

    # model
    classifiers, discoverers = build_models(cfg, num_concepts, num_classes, feat_emb, device)
    load_checkpoint(checkpoint_path, cfg, classifiers, discoverers, device)

    for c in classifiers:
        c.eval()
    for d in discoverers:
        d.eval()

    criterion = nn.CrossEntropyLoss().to(device)

    loss_low = AverageMeter()
    loss_high = AverageMeter()
    top1_low = AverageMeter()
    top1_high = AverageMeter()
    avg_perc_active = [0.0 for _ in classifiers]
    num_batches = 0

    for batch_idx, (paths, labels) in enumerate(test_loader):
        labels = labels.to(device, non_blocking=True)
        num_batches += 1

        whole_feats, patch_feats = extract_clip_features(
            clip_model=clip_model,
            preprocess=preprocess,
            image_paths=paths,
            device=device,
            patchify=cfg['patchify'],
            patch_size=tuple(cfg['patch_size'])
        )

        nested_mask = 1.0

        # high
        if not cfg['low_level_only']:
            text_high = texts[0]
            text_high = text_high / text_high.norm(dim=-1, keepdim=True)

            feats_high = whole_feats / whole_feats.norm(dim=-1, keepdim=True)
            similarity_high = (feats_high @ text_high.T) if not cfg['only_images'] else whole_feats

            if cfg['discovery']:
                mask_high, _ = discoverers[0](whole_feats, probs_only=True)
                output_high = classifiers[0](similarity_high, mask=mask_high)

                perc_active_high = (mask_high > 0.01).float().mean().item()
                avg_perc_active[0] += perc_active_high

                if cfg['patchify']:
                    nested_mask = mask_high @ binary_inds / binary_inds.shape[0]
                    nested_mask = nested_mask.view(nested_mask.shape[0], 1, 1, nested_mask.shape[-1])
            else:
                output_high = classifiers[0](similarity_high)

            lh = criterion(output_high, labels)
            ah = accuracy_top1(output_high, labels)
            loss_high.update(lh.item(), labels.size(0))
            top1_high.update(ah, labels.size(0))

        # low
        if cfg['patchify']:
            text_low = texts[-1]
            text_low = text_low / text_low.norm(dim=-1, keepdim=True)

            feats_low = patch_feats / patch_feats.norm(dim=-1, keepdim=True)
            similarity_low = (feats_low @ text_low.T) if not cfg['only_images'] else patch_feats

            if cfg['discovery']:
                idx = -1 if cfg['low_level_only'] else 1
                mask_low, _ = discoverers[idx](patch_feats, probs_only=True)

                if cfg['tie_indicators']:
                    mask_low = mask_low * nested_mask

                output_low = classifiers[-1](similarity_low, mask=mask_low)

                perc_active_low = (mask_low > 0.01).float().mean().item()
                avg_perc_active[-1] += perc_active_low
            else:
                output_low = classifiers[-1](similarity_low)

            output_low = cfg['reduction_func'](output_low, dim=[1, 2])

            ll = criterion(output_low, labels)
            al = accuracy_top1(output_low, labels)
            loss_low.update(ll.item(), labels.size(0))
            top1_low.update(al, labels.size(0))

    result = {
        'test_loss': loss_low.avg + loss_high.avg,
        'test_acc_low': top1_low.avg,
        'test_acc_high': top1_high.avg,
        'test_act_perc_low': 1.0 if (not cfg['patchify'] or not cfg['discovery']) else avg_perc_active[-1] / max(num_batches, 1),
        'test_act_perc_high': 1.0 if (cfg['low_level_only'] or not cfg['discovery']) else avg_perc_active[0] / max(num_batches, 1),
    }
    return result


# =========================
# Find experiment folders
# =========================
def find_all_checkpoints(root_dir):
    results = []
    for cur_root, _, files in os.walk(root_dir):
        if 'checkpoint_best.pth.tar' in files and 'args.txt' in files:
            results.append({
                'exp_dir': cur_root,
                'checkpoint': os.path.join(cur_root, 'checkpoint_best.pth.tar'),
                'args_txt': os.path.join(cur_root, 'args.txt')
            })
    results.sort(key=lambda x: x['exp_dir'])
    return results


def save_results_csv(csv_path, rows):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_results_txt(txt_path, rows):
    with open(txt_path, 'w', encoding='utf-8') as f:
        for i, row in enumerate(rows, 1):
            f.write(f'[{i}]\n')
            for k, v in row.items():
                f.write(f'{k}: {v}\n')
            f.write('\n')


def main():
    parser = argparse.ArgumentParser(description='Batch test all CUB checkpoints')
    parser.add_argument('--root_dir', type=str, required=True,
                        help='root directory containing multiple experiment folders')
    parser.add_argument('--test_dir', type=str, default='data/CUB/test')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--output_csv', type=str, default='working_batch_test_results.csv')
    parser.add_argument('--output_txt', type=str, default='working_batch_test_results.txt')
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() and args.device == 'cuda' else "cpu"

    if not os.path.exists(args.test_dir):
        raise FileNotFoundError(f"Test directory not found: {args.test_dir}")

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

    exp_list = find_all_checkpoints(args.root_dir)
    if len(exp_list) == 0:
        raise RuntimeError("No checkpoint_best.pth.tar + args.txt pairs found.")

    print(f'Found {len(exp_list)} experiment folders.')

    all_rows = []
    for idx, exp in enumerate(exp_list, 1):
        print('=' * 80)
        print(f'[{idx}/{len(exp_list)}] Testing: {exp["exp_dir"]}')

        try:
            cfg = parse_args_txt(exp['args_txt'])

            # 强制固定为 cub 测试
            cfg['dataset'] = 'cub'
            cfg['concept_name'] = 'cub'

            result = evaluate_one_model(
                cfg=cfg,
                checkpoint_path=exp['checkpoint'],
                test_loader=test_loader,
                num_classes=num_classes,
                device=device
            )

            row = {
                'exp_dir': exp['exp_dir'],
                'checkpoint': exp['checkpoint'],
                'clip_version': cfg.get('clip_version'),
                'learning_rate': cfg.get('learning_rate'),
                'prior': cfg.get('prior'),
                'kl_scale': cfg.get('kl_scale'),
                'multiplier_lr': cfg.get('multiplier_lr'),
                'patchify': cfg.get('patchify'),
                'discovery': cfg.get('discovery'),
                'tie_indicators': cfg.get('tie_indicators'),
                'reduction': cfg.get('reduction'),
                'test_loss': round(result['test_loss'], 6),
                'test_acc_low': round(result['test_acc_low'], 4),
                'test_acc_high': round(result['test_acc_high'], 4),
                'test_act_perc_low': round(result['test_act_perc_low'], 6),
                'test_act_perc_high': round(result['test_act_perc_high'], 6),
            }
            all_rows.append(row)

            print('Done.')
            print(row)

        except Exception as e:
            row = {
                'exp_dir': exp['exp_dir'],
                'checkpoint': exp['checkpoint'],
                'error': str(e)
            }
            all_rows.append(row)
            print(f'Failed: {e}')

        save_results_csv(args.output_csv, all_rows)
        save_results_txt(args.output_txt, all_rows)

    print('=' * 80)
    print('All done.')
    print(f'CSV saved to: {args.output_csv}')
    print(f'TXT saved to: {args.output_txt}')


if __name__ == '__main__':
    main()
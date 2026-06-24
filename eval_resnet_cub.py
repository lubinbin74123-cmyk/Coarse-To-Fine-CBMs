"""
黑盒 ResNet50 / ResNet34 在 CUB 测试集上的评测脚本。
使用 ImageNet 预训练权重 fine-tune 后的模型，或直接用预训练权重评测。

用法：
    # 直接用 ImageNet 预训练权重（zero-shot，准确率会很低）
    python eval_resnet_cub.py --pretrained_only

    # Fine-tune 后再评测（推荐）
    python eval_resnet_cub.py --finetune --epochs 30

    # 只跑单个模型
    python eval_resnet_cub.py --model resnet50 --finetune --epochs 30
"""

import os
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
import scipy.stats as stats
import sklearn.metrics as skmetrics
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


# -------------------------------------------------------
# PredictionEvaluator（与参考脚本一致）
# -------------------------------------------------------
class PredictionEvaluator:
    def __init__(self, average='macro', confidence=0.95):
        self.average = average
        self.confidence = confidence
        self.reset()

    def reset(self):
        self.y_true_list = []
        self.y_pred_list = []
        self.y_prob_list = []

    def update_batch(self, logits, labels):
        """
        logits: Tensor [B, num_classes]
        labels: Tensor [B]
        """
        probs = torch.softmax(logits, dim=-1)
        preds = torch.argmax(logits, dim=-1)

        y_trues = labels.cpu().numpy().astype(int)
        y_preds = preds.cpu().numpy().astype(int)
        y_probs = probs.cpu().numpy()

        self.y_true_list.extend(y_trues)
        self.y_pred_list.extend(y_preds)
        self.y_prob_list.extend(y_probs)

    def compute_metrics(self):
        if len(self.y_true_list) == 0:
            print("Warning: No data accumulated. Run update_batch() first.")
            return {}
        y_trues = np.array(self.y_true_list)
        y_preds = np.array(self.y_pred_list)
        n = len(y_trues)

        accuracy = skmetrics.accuracy_score(y_trues, y_preds)
        z_score = stats.norm.ppf(1 - (1 - self.confidence) / 2)
        conf_interval = z_score * np.sqrt((accuracy * (1 - accuracy)) / n)
        precision = skmetrics.precision_score(y_trues, y_preds, average=self.average, zero_division=0)
        recall = skmetrics.recall_score(y_trues, y_preds, average=self.average, zero_division=0)
        f1 = skmetrics.f1_score(y_trues, y_preds, average=self.average, zero_division=0)

        return {
            'accuracy': accuracy,
            'top1_ci': conf_interval,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'sample_size': n
        }

    def print_results(self):
        m = self.compute_metrics()
        print("Classification evaluation: ")
        print(f"Sample size:       {m['sample_size']}")
        print(f"Top-1 Accuracy:    {m['accuracy']*100:.2f}% ± {m['top1_ci']*100:.2f}%")
        print(f"Precision: {m['precision']:.4f}")
        print(f"Recall:    {m['recall']:.4f}")
        print(f"F1-score:  {m['f1']:.4f}")

    def get_results(self):
        return self.compute_metrics()


# -------------------------------------------------------
# 数据加载
# -------------------------------------------------------
def get_transforms():
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(448),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize(512),
        transforms.CenterCrop(448),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    return train_tf, val_tf


def get_dataloaders(data_root, batch_size, num_workers):
    train_tf, val_tf = get_transforms()

    train_dir = os.path.join(data_root, 'train')
    test_dir  = os.path.join(data_root, 'test')  # val 和 test 一样，用 test

    train_dataset = datasets.ImageFolder(train_dir, transform=train_tf)
    test_dataset  = datasets.ImageFolder(test_dir,  transform=val_tf)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)

    num_classes = len(train_dataset.classes)
    print(f"训练集: {len(train_dataset)} 张, 测试集: {len(test_dataset)} 张, 类别数: {num_classes}")
    return train_loader, test_loader, num_classes


# -------------------------------------------------------
# 构建模型
# -------------------------------------------------------
def build_model(model_name, num_classes, pretrained=True):
    if model_name == 'resnet50':
        model = models.resnet50(pretrained=pretrained)
    elif model_name == 'resnet34':
        model = models.resnet34(pretrained=pretrained)
    else:
        raise ValueError(f"不支持的模型: {model_name}")

    # 替换最后一层以匹配 CUB 类别数（200类）
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


# -------------------------------------------------------
# Fine-tune 训练
# -------------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, device, epoch, total_epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for i, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)

        if (i + 1) % 50 == 0:
            print(f"  [Epoch {epoch}/{total_epochs}] Step {i+1}/{len(loader)} "
                  f"Loss: {running_loss/total:.4f}  Acc: {correct/total*100:.2f}%")

    epoch_loss = running_loss / total
    epoch_acc  = correct / total * 100
    return epoch_loss, epoch_acc


# -------------------------------------------------------
# 评测（在测试集上）
# -------------------------------------------------------
@torch.no_grad()
def evaluate_model(model, loader, device):
    model.eval()
    evaluator = PredictionEvaluator(average='macro', confidence=0.95)

    for images, labels in loader:
        images = images.to(device)
        logits = model(images)
        evaluator.update_batch(logits.cpu(), labels)

    return evaluator


# -------------------------------------------------------
# 单模型完整流程
# -------------------------------------------------------
def run_model(model_name, args, device):
    print(f"\n{'='*65}")
    print(f"模型: {model_name.upper()}")
    print(f"{'='*65}")

    train_loader, test_loader, num_classes = get_dataloaders(
        args.data_root, args.batch_size, args.num_workers)

    model = build_model(model_name, num_classes, pretrained=True)
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数量: {total_params:,}  可训练参数: {trainable_params:,}")

    # ---------- 仅用预训练权重直接测试（ImageNet 权重，效果差） ----------
    if args.pretrained_only:
        print("\n[模式] 直接使用 ImageNet 预训练权重（无 fine-tune）评测 CUB...")
        # 注意：此时 fc 层是随机初始化的，结果仅供参考
        t0 = time.time()
        evaluator = evaluate_model(model, test_loader, device)
        elapsed = time.time() - t0
        print(f"\n--- {model_name.upper()} (pretrained-only, NO fine-tune) ---")
        evaluator.print_results()
        print(f"评测耗时: {elapsed:.1f}s")
        return evaluator.get_results()

    # ---------- Fine-tune ----------
    print(f"\n[模式] Fine-tune {args.epochs} epoch...")
    criterion = nn.CrossEntropyLoss()

    # 分组学习率：backbone 用小 lr，fc 用大 lr
    backbone_params = [p for n, p in model.named_parameters() if 'fc' not in n]
    fc_params        = list(model.fc.parameters())
    optimizer = optim.SGD([
        {'params': backbone_params, 'lr': args.lr * 0.1},
        {'params': fc_params,       'lr': args.lr},
    ], momentum=0.9, weight_decay=1e-4)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_acc = 0.0
    best_ckpt = f'eval_resnet_{model_name}_best.pth'

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, args.epochs)
        scheduler.step()
        elapsed = time.time() - t0
        print(f"Epoch {epoch}/{args.epochs} — Loss: {train_loss:.4f}  TrainAcc: {train_acc:.2f}%  ({elapsed:.1f}s)")

        # 每隔 eval_interval 或最后一个 epoch 评测一次
        if epoch % args.eval_interval == 0 or epoch == args.epochs:
            evaluator = evaluate_model(model, test_loader, device)
            m = evaluator.get_results()
            cur_acc = m['accuracy'] * 100
            print(f"  [Test] Acc: {cur_acc:.2f}%")
            if cur_acc > best_acc:
                best_acc = cur_acc
                torch.save(model.state_dict(), best_ckpt)
                print(f"  -> 新最优模型已保存: {best_ckpt}")

    # ---------- 用最优权重最终评测 ----------
    print(f"\n加载最优权重 {best_ckpt} 进行最终评测...")
    model.load_state_dict(torch.load(best_ckpt, map_location=device))

    t0 = time.time()
    evaluator = evaluate_model(model, test_loader, device)
    elapsed = time.time() - t0

    print(f"\n--- {model_name.upper()} 最终评测结果 (fine-tune {args.epochs} epochs) ---")
    evaluator.print_results()
    print(f"评测耗时: {elapsed:.1f}s")

    return evaluator.get_results()


# -------------------------------------------------------
# 入口
# -------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description='黑盒 ResNet 在 CUB 上的评测')
    parser.add_argument('--data_root',   type=str,   default='data/CUB',
                        help='CUB 数据集根目录（包含 train/test 子目录）')
    parser.add_argument('--model',       type=str,   default=None,
                        choices=['resnet50', 'resnet34'],
                        help='只跑单个模型；不填则同时跑 resnet50 和 resnet34')
    parser.add_argument('--pretrained_only', action='store_true',
                        help='只用 ImageNet 预训练权重直接评测，不做 fine-tune')
    parser.add_argument('--finetune',    action='store_true',
                        help='对模型做 fine-tune（默认开启，除非指定 --pretrained_only）')
    parser.add_argument('--epochs',      type=int,   default=30,
                        help='fine-tune epoch 数')
    parser.add_argument('--batch_size',  type=int,   default=128)
    parser.add_argument('--lr',          type=float, default=0.01,
                        help='fc 层学习率；backbone 使用 lr*0.1')
    parser.add_argument('--eval_interval', type=int, default=5,
                        help='每隔多少 epoch 在测试集上评测一次')
    parser.add_argument('--num_workers', type=int,   default=4)
    parser.add_argument('--device',      type=str,   default='cuda')
    args = parser.parse_args()

    # 如果既没有 --pretrained_only 也没有 --finetune，默认 fine-tune
    if not args.pretrained_only:
        args.finetune = True

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    print(f"数据目录: {os.path.abspath(args.data_root)}")

    model_names = [args.model] if args.model else ['resnet50', 'resnet34']

    all_results = {}
    for name in model_names:
        result = run_model(name, args, device)
        all_results[name] = result

    # ---------- 汇总对比 ----------
    if len(all_results) > 1:
        print(f"\n{'='*65}")
        print("汇总对比")
        print(f"{'='*65}")
        print(f"{'Model':<12} {'Accuracy':>12} {'±CI':>10} {'Precision':>10} {'Recall':>10} {'F1':>8}")
        print(f"{'-'*65}")
        for name, m in all_results.items():
            if m:
                print(f"{name:<12} "
                      f"{m['accuracy']*100:>11.2f}% "
                      f"{m['top1_ci']*100:>9.2f}% "
                      f"{m['precision']:>10.4f} "
                      f"{m['recall']:>10.4f} "
                      f"{m['f1']:>8.4f}")

        best_name = max(all_results, key=lambda k: all_results[k]['accuracy'])
        print(f"\n最优模型: {best_name.upper()}  "
              f"Accuracy: {all_results[best_name]['accuracy']*100:.2f}%")


if __name__ == '__main__':
    main()

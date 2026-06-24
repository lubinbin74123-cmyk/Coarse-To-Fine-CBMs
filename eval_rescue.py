import os
import torch
import torch.nn.functional as F
import numpy as np
import clip
from torch.utils.data import DataLoader

# 导入你现有的模块
from networks1 import UncertaintyGatedFusion, SimAM_ParamFree
from data_utils import get_concepts, get_concept_indicators
# 借用你测试脚本里的基础类和函数
from batch_test import PathImageFolder, collate_path_batch, parse_args_txt, extract_clip_features, build_models, \
    load_text_features, load_checkpoint


@torch.no_grad()
def analyze_rescue_and_confidence(exp_dir, test_dir='data/CUB/test', device='cuda'):
    print(f"\n{'=' * 60}")
    print(f"🚀 正在分析模型: {exp_dir}")

    checkpoint_path = os.path.join(exp_dir, 'checkpoint_best.pth.tar')
    args_txt_path = os.path.join(exp_dir, 'args.txt')
    cfg = parse_args_txt(args_txt_path)

    # 强制固定数据集参数
    cfg['dataset'] = 'cub'
    cfg['concept_name'] = 'cub'
    mode = cfg.get('ablation_mode', 'coarse_fine')
    print(f"📌 检测到运行模式: {mode}")

    # 1. 准备数据和模型
    test_dataset = PathImageFolder(test_dir)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=4, collate_fn=collate_path_batch)
    num_classes = len(test_dataset.classes)

    clip_model, preprocess = clip.load(cfg.get('clip_version', 'ViT-B/16'), device=device)
    clip_model.eval()
    feat_emb = 512 if 'ViT' in cfg.get('clip_version', 'ViT-B/16') else 1024

    # 处理概念和指标掩码
    if mode in ['coarse_fine', 'residual_gate']:
        concepts = [get_concepts('cub', False), get_concepts('cub', True)]
        num_concepts = [len(concepts[0]), len(concepts[1])]
        binary_inds = get_concept_indicators('cub').to(device)
    elif mode == 'coarse_only':
        concepts = [get_concepts('cub', False)]
        num_concepts = [len(concepts[0])]
        binary_inds = None
    elif mode == 'fine_only':
        concepts = [get_concepts('cub', True)]
        num_concepts = [len(concepts[0])]
        binary_inds = None

    # 仅在 residual_gate 模式下实例化并加载 gate_model 和 simam
    gate_model = None
    simam_module = None  # <--- 新增这行占位
    if mode == 'residual_gate':
        gate_model = UncertaintyGatedFusion().to(device)
        gate_model.eval()
        simam_module = SimAM_ParamFree().to(device)  # <--- 新增这行实例化
        simam_module.eval()
    # 注意：如果你后续改成了 Learnable Gate，这里需要加上 load_state_dict 的逻辑
    texts = load_text_features(cfg, device)
    classifiers, discoverers = build_models(cfg, num_concepts, num_classes, feat_emb, device)
    load_checkpoint(checkpoint_path, cfg, classifiers, discoverers, device, gate_model=gate_model)

    for c in classifiers: c.eval()
    for d in discoverers: d.eval()



    # 2. 统计容器
    all_labels = []
    all_coarse_preds = []
    all_fine_preds = []
    all_final_preds = []
    all_coarse_confs = []
    all_gates = []

    # 3. 跑测试集 (严格遵循真实推理逻辑)
    for paths, labels in test_loader:
        labels = labels.to(device)
        all_labels.extend(labels.cpu().numpy())

        whole_feats, patch_feats = extract_clip_features(
            clip_model, preprocess, paths, device,
            patchify=cfg.get('patchify', False),
            patch_size=tuple(cfg.get('patch_size', [3, 3]))
        )

        out_high, out_low, out_final = None, None, None
        mask_high = None

        # --- 模块化执行 Coarse 分支 ---
        if mode in ['coarse_only', 'coarse_fine', 'residual_gate']:
            text_high = texts[0] / texts[0].norm(dim=-1, keepdim=True)
            feats_high = whole_feats / whole_feats.norm(dim=-1, keepdim=True)
            if cfg.get('discovery'):
                mask_high, _ = discoverers[0](whole_feats, probs_only=True)
                out_high = classifiers[0](feats_high @ text_high.T, mask=mask_high)
            else:
                out_high = classifiers[0](feats_high @ text_high.T)

            all_coarse_preds.extend(out_high.argmax(dim=-1).cpu().numpy())
            all_coarse_confs.extend(F.softmax(out_high, dim=-1).max(dim=-1)[0].cpu().numpy())

        # --- 模块化执行 Fine 分支 ---
        if mode in ['fine_only', 'coarse_fine', 'residual_gate']:
            idx = -1 if mode == 'fine_only' else 1
            text_low = texts[-1] / texts[-1].norm(dim=-1, keepdim=True)
            feats_low = patch_feats / patch_feats.norm(dim=-1, keepdim=True)
            # ==============================================================
            # 【新增：测试集特征也必须过一遍 SIMAM】
            if simam_module is not None:
                feats_low = simam_module(feats_low)
            # ==============================================================
            if cfg.get('discovery'):
                mask_low, _ = discoverers[idx](patch_feats, probs_only=True)
                # 只有在联合模式下，才接收高层指导
                if mode in ['coarse_fine', 'residual_gate'] and cfg.get('tie_indicators'):
                    nested_mask = (mask_high @ binary_inds / binary_inds.shape[0]).view(-1, 1, 1, binary_inds.shape[-1])
                    mask_low = mask_low * nested_mask
                out_low = classifiers[idx](feats_low @ text_low.T, mask=mask_low)
            else:
                out_low = classifiers[idx](feats_low @ text_low.T)

            out_low = torch.amax(out_low, dim=[1, 2])
            all_fine_preds.extend(out_low.argmax(dim=-1).cpu().numpy())

        # --- 模块化执行 Final 融合 (仅限 residual_gate) ---
        if mode == 'residual_gate':
            out_final, gate = gate_model(out_high, out_low)
            all_final_preds.extend(out_final.argmax(dim=-1).cpu().numpy())
            all_gates.extend(gate.squeeze().cpu().numpy())

    # 4. 指标计算与输出打印
    all_labels = np.array(all_labels)

    print(f"\n【整体结果】")
    if mode in ['coarse_only', 'coarse_fine', 'residual_gate']:
        coarse_correct = (np.array(all_coarse_preds) == all_labels)
        print(f"🟢 Coarse Acc: {coarse_correct.mean() * 100:.2f}%")

    if mode in ['fine_only', 'coarse_fine', 'residual_gate']:
        fine_correct = (np.array(all_fine_preds) == all_labels)
        print(f"🔵 Fine Acc:   {fine_correct.mean() * 100:.2f}%")

    if mode == 'residual_gate':
        final_correct = (np.array(all_final_preds) == all_labels)
        print(f"🔴 Final Acc:  {final_correct.mean() * 100:.2f}%")

        # Rescue Rate 计算 (仅限存在 Final 的模式)
        coarse_wrong_mask = ~coarse_correct
        num_coarse_wrong = coarse_wrong_mask.sum()
        rescued_mask = coarse_wrong_mask & final_correct
        num_rescued = rescued_mask.sum()
        rescue_rate = (num_rescued / num_coarse_wrong) * 100 if num_coarse_wrong > 0 else 0
        print(f"🔥 Rescue Rate: {rescue_rate:.2f}% ({num_rescued}/{num_coarse_wrong})")

    # 5. 置信度分桶分析 (仅限拥有 Coarse 预测的模式)
    if mode in ['coarse_only', 'coarse_fine', 'residual_gate']:
        print(f"\n【分桶分析 (按 Coarse 置信度)】")
        all_coarse_confs = np.array(all_coarse_confs)
        p33, p66 = np.percentile(all_coarse_confs, [33, 66])

        for name, condition in [
            ("Low Conf ", all_coarse_confs <= p33),
            ("Mid Conf ", (all_coarse_confs > p33) & (all_coarse_confs <= p66)),
            ("High Conf", all_coarse_confs > p66)
        ]:
            num_samples = condition.sum()
            c_acc = coarse_correct[condition].mean() * 100

            output_str = f"[{name}] 样本数: {num_samples} | Coarse Acc: {c_acc:.1f}%"

            if mode == 'coarse_fine':
                f_acc = fine_correct[condition].mean() * 100
                output_str += f" | Fine Acc: {f_acc:.1f}%"
            elif mode == 'residual_gate':
                f_acc = fine_correct[condition].mean() * 100  # <--- 新增：算一下独立 Fine 的准确率
                fin_acc = final_correct[condition].mean() * 100
                gate_avg = np.array(all_gates)[condition].mean()
                # 把 Fine Acc 塞进打印字符串里
                output_str += f" | Fine Acc: {f_acc:.1f}% | Final Acc: {fin_acc:.1f}% | 增幅: +{fin_acc - c_acc:.1f}% | 平均 Gate: {gate_avg:.3f}"

            print(output_str)

    print(f"{'=' * 60}\n")


if __name__ == '__main__':
    # 你可以在这里依次传入不同模式的模型目录进行测试
    target_exp_dir = "saved_models/cub/ViT-B_16/Raw/mode_residual_gate_seed_42/patch_3x3/cub_max/mask_True_/adam_0005_multiplier_5_0/kl_scale_1e-05_prior_00001"
    analyze_rescue_and_confidence(target_exp_dir)
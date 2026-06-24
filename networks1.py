import torch
import torch.nn as nn
import math
from torch.distributions.bernoulli import Bernoulli
from utils import bin_concrete_sample, concrete_sample

#线性分类器还是挺好理解的
class LinearClassifier(nn.Module):
    """Linear classifier"""

    def __init__(self, feat_dim, num_classes=10):
        super(LinearClassifier, self).__init__()
        self.W = nn.Parameter(torch.Tensor(feat_dim, num_classes))
        self.bias = nn.Parameter(torch.Tensor(num_classes))
        #初始化操作
        torch.nn.init.xavier_normal_(self.W)
        self.bias.data.fill_(0.1)

    def forward(self, features, mask=None):
        #这里的feature实际上已经是相似度了，也就是说一张图片的每个概念得分（8，200），如果存在掩码就先筛选出重要的概念特征然后再往里面传，然后进行分类
        if mask is not None:
            features = features * mask#mask就是掩码，（8，200）（针对高级概念来讲，相乘之后就会将保留有用的概念，然后用来分类
        out = nn.functional.linear(features, self.W.T, self.bias)

        return out


def bernoulli_kl(p, q, eps=1e-7):
    return (p * ((p + eps).log() - (q + eps).log())) + (1. - p) * ((1. - p + eps).log() - (1. - q + eps).log())

def categorical_kl(p, q, eps = 1e-7):
    p = nn.functional.softmax(p, -1)
    log_q = torch.log(q + eps)
    log_p = torch.log(p + eps)

    kl = torch.sum(p * (log_p - log_q), -1).mean()

    return kl

class DiscoveryMechanism(nn.Module):

    def __init__(self,  feat_dim, cdim, prior, mode = 'bernoulli'):#传进来的就是特征维度，最终分类数，先验概率，达到稀疏性，伯努利只是一个公式
        super(DiscoveryMechanism, self).__init__()
        self.W = nn.Parameter(torch.Tensor(feat_dim, cdim))
        self.bias = nn.Parameter(torch.Tensor(cdim))

        self.mode = mode

        self.register_buffer('temp', torch.tensor(0.1))#温度较高，数据会软一点，比较平滑
        self.register_buffer('temptest', torch.tensor(.01))#温度低，数据对就是对，不对就是不对 比较硬

        self.register_buffer('prior', torch.tensor(prior))

        # init parameters
        torch.nn.init.xavier_normal_(self.W)
        self.bias.data.fill_(0.0)


    def forward(self, features, probs_only=False):

        logits = nn.functional.linear(features, self.W.T, self.bias)

        kl = 0.

        if self.training:
            if self.mode == 'bernoulli':
                out = bin_concrete_sample(logits, self.temp).clamp(1e-6, 1.-1e-6)
                kl += bernoulli_kl(torch.sigmoid(logits), self.prior).sum(1).mean()
            else:
                out = concrete_sample(logits, self.temp)
                kl += categorical_kl(logits, self.prior)
        else:

            if self.mode == 'bernoulli':
                if probs_only:
                    out = torch.sigmoid(logits)
                else:
                    out = Bernoulli( logits=logits).sample()
            else:
                if probs_only:
                    out = nn.functional.softmax(logits)
                else:
                    out = concrete_sample(logits, self.temptest)

        return out, kl#本质上返回的就是掩码，以及约束项

class ConceptRefineGate(nn.Module):
    def __init__(self, num_concepts, hidden_dim=128):
        super(ConceptRefineGate, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(num_concepts, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_concepts)
        )

    def forward(self, concept_score):
        """
        concept_score: [B, C]
        return:
            concept_gate: [B, C]
        """
        gate = torch.sigmoid(self.mlp(concept_score))
        return gate


class UncertaintyGatedFusion(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logits_coarse, logits_fine):
        probs_c = torch.softmax(logits_coarse, dim=-1)
        # 保留极小值保护，防 NaN
        safe_probs_c = torch.clamp(probs_c, 1e-8, 1.0)
        entropy_c = -torch.sum(safe_probs_c * torch.log(safe_probs_c), dim=-1, keepdim=True)

        max_entropy = math.log(logits_coarse.size(-1))
        # 恢复 detach，不让 fine 分支的梯度干扰 coarse
        gate = (entropy_c / max_entropy).detach()

        # ==========================================================
        # --- 【终极防爆修复】：改“暴力相加”为“动态加权平滑” ---
        # 如果 Coarse 确定 (gate接近0)，完全信 Coarse；
        # 如果 Coarse 懵逼 (gate接近1)，完全信 Fine。
        # 互相制约，输出值永远不可能膨胀！
        # ==========================================================
        logits_final = (1.0 - gate) * logits_coarse + gate * logits_fine

        return logits_final, gate


class SimAM_ParamFree(nn.Module):
    def __init__(self, e_lambda=1e-4):
        super().__init__()
        self.e_lambda = e_lambda

    def forward(self, x):
        # x: [B, H, W, D] 或 [B, N, D]
        b = x.shape[0]
        d = x.shape[-1]

        # 展平空间维度，方便计算全局统计量
        x_flat = x.view(b, -1, d)

        # 计算均值和方差
        mu = x_flat.mean(dim=1, keepdim=True)
        diff = x_flat - mu
        var = diff.pow(2).mean(dim=1, keepdim=True)

        # 能量函数计算
        y = diff.pow(2) / (4 * (var + self.e_lambda)) + 0.5
        y = y.view(x.shape)

        # 软加权：突出主体，抑制平庸背景
        return x * torch.sigmoid(y)
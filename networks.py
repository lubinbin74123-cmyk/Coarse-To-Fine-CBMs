import torch
import torch.nn as nn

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
        gate = torch.sigmoid(self.mlp(concept_score))
        return gate


class PatchConceptEvidenceCalibration(nn.Module):
    """
    PCEC - Stable Version
    对 low-level patch similarity [B, H, W, C] 做空间方差驱动的可靠性校准。
    动机：背景patch对某概念的响应在空间上分布均匀（低方差），
          真实判别区域的响应在空间上集中（高方差）。
    """
    def __init__(self, num_concepts, gamma_init=1.0):
        super().__init__()
        # 每个概念独立的可学习缩放因子
        self.gamma = nn.Parameter(torch.ones(num_concepts) * gamma_init)

    def forward(self, sim_l):
        # sim_l: [B, H, W, C]
        var_c = sim_l.var(dim=[1, 2])               # [B, C] 空间维度方差
        mean_var = var_c.mean(dim=1, keepdim=True)  # [B, 1] 批内均值
        # 方差高于均值 → 可靠，weight→1；低于均值 → 背景噪声，weight→0
        reliability = torch.sigmoid(
            self.gamma.unsqueeze(0) * (var_c - mean_var)
        )                                           # [B, C]
        weight = reliability.unsqueeze(1).unsqueeze(1)  # [B, 1, 1, C]
        return sim_l * weight, reliability


class PatchECA(nn.Module):
    """
    ECA on low-level patch feature [B, H, W, D].
    沿空间维global avg pooling -> 1D conv(kernel=3) -> sigmoid -> 通道重标定。
    只有3个参数，不破坏CLIP特征方向结构。
    """
    def __init__(self, kernel_size=3):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=kernel_size,
                              padding=kernel_size // 2, bias=False)

    def forward(self, x):
        # x: [B, H, W, D]
        b, h, w, d = x.shape
        x_t = x.permute(0, 3, 1, 2).contiguous()        # [B, D, H, W]
        gap = self.avg_pool(x_t).squeeze(-1).squeeze(-1) # [B, D]
        gap = gap.unsqueeze(1)                           # [B, 1, D]
        weight = torch.sigmoid(self.conv(gap))           # [B, 1, D]
        weight = weight.squeeze(1).unsqueeze(1).unsqueeze(1)  # [B, 1, 1, D]
        return x * weight                                # [B, H, W, D]


class PatchChannelGateV2(nn.Module):
    """
    备选版本：固定alpha全局均值混合。
    把每个patch特征向全图patch均值靠拢一点，减少离群patch的噪声。
    alpha=0.3 表示保留70%原始，混入30%全局均值。
    无任何可学习参数。
    """
    def __init__(self, alpha=0.3):
        super().__init__()
        self.alpha = alpha

    def forward(self, x):
        # x: [B, H, W, D]
        global_mean = x.mean(dim=[1, 2], keepdim=True)  # [B, 1, 1, D]
        return x + self.alpha * (global_mean - x)
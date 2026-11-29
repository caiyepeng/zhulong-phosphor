# 体素更新与收敛（§3.4，烛龙的心跳）：写入 t=0 后执行 K 步松弛。
# 单步：cell' = cell + Δ(cell, 邻域摘要, 记忆注入, 轴上下文)
#  邻域摘要：3×3×3 深度可分离 3D 卷积（共享权重 + 通道嵌入调制）
#  轴上下文：每轴池化出 64 维全局向量，FiLM 式门控回注（长程协调，无全局注意力 ⛔）
#  Δ 由共享双层 MLP(64→128→64, GELU) 产生，残差更新。
# 收敛动力学 = 唯一置信度来源 ⛔；禁止外挂额外打分模型 ⛔。
from __future__ import annotations
import torch
import torch.nn as nn
from .. import config as C


class Convergence(nn.Module):
    def __init__(self):
        super().__init__()
        d = C.CELL_DIM
        # 深度可分离 3D 卷积（在 16×4×8 体素上，64 为特征通道）
        self.depthwise = nn.Conv3d(d, d, C.CONV3D_KERNEL, padding=1, groups=d)
        self.pointwise = nn.Conv3d(d, d, 1)
        self.channel_mod = nn.Embedding(C.N_CHANNELS, d)
        # 轴上下文 FiLM
        self.axis = nn.Sequential(nn.Linear(3 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, 2 * d))
        # 共享双层 MLP 64→128→64；末层谱归一化约束 Lipschitz 常数（P0-2 收缩性）
        self.mlp = nn.Sequential(nn.Linear(d, C.MLP_HIDDEN), nn.GELU(),
                                 nn.utils.spectral_norm(nn.Linear(C.MLP_HIDDEN, d)))
        self.norm = nn.LayerNorm(d)
        # P0-2：收缩门控 γ=sigmoid(logit)∈(0,1)，限制单步残差幅度，使松弛成为压缩映射，
        # 修复「越松越漂」（K↑ 指标单调下降）。γ 可学习但恒 <1。
        self.gate_logit = nn.Parameter(torch.tensor(float(C.CONTRACT_GATE_INIT)))

    def _neighborhood(self, S):
        # S [B,16,4,8,64] → [B,64,16,4,8]
        x = S.permute(0, 4, 1, 2, 3).contiguous()
        x = self.pointwise(self.depthwise(x))
        x = x.permute(0, 2, 3, 4, 1).contiguous()      # [B,16,4,8,64]
        x = x + self.channel_mod.weight[None, :, None, None, :]
        return x

    def _axis_film(self, S):
        ctx_c = S.mean(dim=(2, 3)).mean(dim=1)   # 通道轴 [B,64]
        ctx_l = S.mean(dim=(1, 3)).mean(dim=1)   # 抽象层轴 [B,64]
        ctx_t = S.mean(dim=(1, 2)).mean(dim=1)   # 时间轴 [B,64]
        gb = self.axis(torch.cat([ctx_c, ctx_l, ctx_t], dim=-1))
        gamma, beta = gb.chunk(2, dim=-1)
        return gamma[:, None, None, None, :], beta[:, None, None, None, :]

    def step(self, S, inject=None):
        nb = self._neighborhood(S)
        gamma, beta = self._axis_film(S)
        inp = S * (1 + gamma) + beta + nb
        if inject is not None:
            # inject [B,16,64] 写入 t=0（相关记忆/待澄清注入位），跨抽象层广播
            inp[:, :, :, 0, :] = inp[:, :, :, 0, :] + inject.unsqueeze(2)
        delta = self.mlp(self.norm(inp))
        # 收缩门控：γ<1 缩放残差，配合谱归一化使 ‖更新‖ 收缩（P0-2）
        gate = torch.sigmoid(self.gate_logit)
        update = gate * delta
        S_new = S + update
        delta_norm = update.pow(2).mean(dim=(1, 2, 3, 4)).sqrt().mean()
        return S_new, delta_norm
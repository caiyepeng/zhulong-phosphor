# 状态格 L1 工作记忆（§3.3）：S ∈ R^{16通道×4抽象层×8时间切片×64维}。
# 抽象层自下而上（字面→词组→意图→目标）由分层门控池化生成；
# 时间轴：新轮写入 t=0，其余右移，t=7 丢弃（有用者先压入 L2/L3，由控制器负责）。
from __future__ import annotations
import torch
import torch.nn as nn
from .. import config as C


class GatedPoolUp(nn.Module):
    """分层门控池化：由下层局部格 + 时间上下文生成上层格。"""
    def __init__(self, dim: int):
        super().__init__()
        self.gate = nn.Linear(dim, dim)
        self.up = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, lower):  # lower [B,16,8,64]
        ctx = lower.mean(dim=2, keepdim=True)
        inp = lower + ctx
        return self.norm(torch.sigmoid(self.gate(inp)) * self.up(inp))


class StateGrid(nn.Module):
    def __init__(self):
        super().__init__()
        self.channel_embed = nn.Embedding(C.N_CHANNELS, C.CELL_DIM)
        self.layer_embed = nn.Embedding(C.N_LAYERS, C.CELL_DIM)
        self.time_embed = nn.Embedding(C.N_SLICES, C.CELL_DIM)
        self.up = nn.ModuleList([GatedPoolUp(C.CELL_DIM) for _ in range(C.N_LAYERS - 1)])
        self.write_proj = nn.Linear(C.CHANNEL_DIM, C.CELL_DIM)

    def empty(self, batch: int, device):
        return torch.zeros(batch, C.N_CHANNELS, C.N_LAYERS, C.N_SLICES, C.CELL_DIM, device=device)

    def forward(self, perception, prev_S=None):
        # perception C [B,16,64]；prev_S [B,16,4,8,64] 或 None
        B = perception.shape[0]
        S = self.empty(B, perception.device) if prev_S is None else prev_S.clone()
        # 时间右移：t→t+1，t=7 丢弃，t=0 清空
        shifted = torch.zeros_like(S)
        shifted[:, :, :, 1:, :] = S[:, :, :, :-1, :]
        S = shifted
        # 新轮写入 t=0 的字面层
        S[:, :, 0, 0, :] = self.write_proj(perception)
        # 自下而上生成抽象层
        for l in range(1, C.N_LAYERS):
            S[:, :, l, :, :] = self.up[l - 1](S[:, :, l - 1, :, :])
        # 轴嵌入（通道/抽象层/时间）
        ch = self.channel_embed.weight[None, :, None, None, :]
        ly = self.layer_embed.weight[None, None, :, None, :]
        tm = self.time_embed.weight[None, None, None, :, :]
        S = S + ch + ly + tm
        return S

    @staticmethod
    def fingerprint(S):
        # 状态格均值池化 → 256 维，L2 归一化（§4）。16×4×8×64 均值池化到 256。
        B = S.shape[0]
        pooled = S.mean(dim=(1, 2, 3))                 # [B,64]
        # 扩展到 256：拼接多视图均值（通道均值/层均值/时间均值/全局）
        ch = S.mean(dim=(2, 3))                        # [B,16,64]→ flatten 部分
        v = torch.cat([pooled,
                       S.mean(dim=(1, 3)).reshape(B, -1)[:, :64],
                       S.mean(dim=(1, 2)).reshape(B, -1)[:, :64],
                       ch.reshape(B, -1)[:, :64]], dim=-1)   # [B,256]
        return torch.nn.functional.normalize(v, p=2, dim=-1)
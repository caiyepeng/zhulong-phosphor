# 读出（§3.5）：收敛后一次并行完成，无解码循环 ⛔。
# 意图摘要向量64 / 动作6类 / 8槽(有无二分类+值指针或记忆复制) / 停止二分类 / 审核头。
# 槽位值只允许指针/复制，禁止逐字生成 ⛔。置信度由收敛动力学直接映射（非学习头）。
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from .. import config as C


def entropy(logits):
    p = logits.softmax(dim=-1)
    return -(p * (p.clamp_min(1e-9)).log()).sum(dim=-1)


class Readout(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = nn.Sequential(nn.Linear(C.CELL_DIM, C.CELL_DIM), nn.GELU(),
                                  nn.Linear(C.CELL_DIM, C.CELL_DIM))
        self.intent = nn.Linear(C.CELL_DIM, C.INTENT_DIM)
        self.action = nn.Linear(C.CELL_DIM, C.N_ACTIONS)
        self.tool = nn.Linear(C.CELL_DIM, len(C.TOOL_NAMES))   # 工具 7 分类
        self.stop = nn.Linear(C.CELL_DIM, 2)
        self.audit = nn.Linear(C.CELL_DIM, 2)          # 整理环审核头（§4，阈值0.6）
        self.presence = nn.Linear(C.CELL_DIM, C.N_SLOTS * 2)
        self.source = nn.Linear(C.CELL_DIM, C.N_SLOTS * 2)   # 0=指针 1=记忆复制
        self.q_start = nn.Linear(C.CELL_DIM, C.N_SLOTS * C.CELL_DIM)
        self.q_end = nn.Linear(C.CELL_DIM, C.N_SLOTS * C.CELL_DIM)
        self.copy = nn.Linear(C.CELL_DIM, C.N_SLOTS * C.MEMORY_TOPK)

    def forward(self, S, char_feat):
        # S [B,16,4,8,64], char_feat [B,64,64]
        B = S.shape[0]
        summary = self.pool(S.mean(dim=(1, 2, 3)))      # [B,64]
        qs = self.q_start(summary).view(B, C.N_SLOTS, C.CELL_DIM)
        qe = self.q_end(summary).view(B, C.N_SLOTS, C.CELL_DIM)
        start = torch.einsum("bsd,bld->bsl", qs, char_feat)   # [B,8,64]
        end = torch.einsum("bsd,bld->bsl", qe, char_feat)
        return dict(
            summary=summary,
            intent=self.intent(summary),
            action=self.action(summary),
            tool=self.tool(summary),
            stop=self.stop(summary),
            audit=self.audit(summary),
            presence=self.presence(summary).view(B, C.N_SLOTS, 2),
            source=self.source(summary).view(B, C.N_SLOTS, 2),
            start=start, end=end,
            copy=self.copy(summary).view(B, C.N_SLOTS, C.MEMORY_TOPK),
        )

    @staticmethod
    def energy(out):
        # E = 各读出头熵加权和（§3.4）；‖Δ‖ 项由收敛引擎追加。
        e_action = entropy(out["action"]).mean()
        e_stop = entropy(out["stop"]).mean()
        e_pres = entropy(out["presence"]).mean()
        e_src = entropy(out["source"]).mean()
        return e_action + 0.5 * e_stop + 0.5 * e_pres + 0.25 * e_src
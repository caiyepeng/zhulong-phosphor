# 感知器（§3.2）：字嵌入 → 门控卷积栈(k=3/5, GLU, 4层) → 下采样至长度64
# → 16 条语义通道查询(64维) 经 2 层交叉注意力读取字符特征 → C ∈ R^{16×64}。
# 全系统唯一的交叉注意力，规模必须小。全部从零初始化 ⛔。
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from .. import config as C


class GatedConv1d(nn.Module):
    """GLU 门控卷积：conv 产出 2×width，前半为值、后半为门。"""
    def __init__(self, cin: int, cout: int, k: int):
        super().__init__()
        self.conv = nn.Conv1d(cin, 2 * cout, k, padding=k // 2)
        self.norm = nn.GroupNorm(8, cout)

    def forward(self, x):  # x: [B, cin, L]
        h = self.conv(x)
        v, g = h.chunk(2, dim=1)
        v = self.norm(v)
        return v * torch.sigmoid(g)


class CrossAttention(nn.Module):
    """小规模交叉注意力：查询=通道，键值=字符特征。"""
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.h = heads
        self.dk = dim // heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, query, kv):  # query [B,Nq,d], kv [B,Nk,d]
        B, Nq, d = query.shape
        Nk = kv.shape[1]
        q = self.q(query).view(B, Nq, self.h, self.dk).transpose(1, 2)
        k = self.k(kv).view(B, Nk, self.h, self.dk).transpose(1, 2)
        v = self.v(kv).view(B, Nk, self.h, self.dk).transpose(1, 2)
        att = (q @ k.transpose(-1, -2)) / (self.dk ** 0.5)
        att = att.softmax(dim=-1)
        out = (att @ v).transpose(1, 2).reshape(B, Nq, d)
        return self.norm(query + self.o(out))


class Perceiver(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, C.CHAR_EMB, padding_idx=0)
        layers = []
        cin = C.CHAR_EMB
        for i, k in enumerate(C.CONV_KERNELS):
            layers.append(GatedConv1d(cin, C.CONV_WIDTH, k))
            cin = C.CONV_WIDTH
        self.conv = nn.ModuleList(layers)
        self.downsample = nn.AdaptiveAvgPool1d(C.PERCEIVE_LEN)
        self.feat_proj = nn.Linear(C.CONV_WIDTH, C.CHANNEL_DIM)
        # 16 条可学习语义通道查询（每条 64 维）
        self.channel_queries = nn.Parameter(torch.randn(C.N_CHANNELS, C.CHANNEL_DIM) * 0.02)
        self.cross = nn.ModuleList([CrossAttention(C.CHANNEL_DIM, C.CROSS_ATTN_HEADS)
                                    for _ in range(C.CROSS_ATTN_LAYERS)])
        self.char_norm = nn.LayerNorm(C.CHANNEL_DIM)

    def forward(self, char_ids, char_mask=None):
        # char_ids [B,L] → 字符特征 [B,64,64]，感知 C [B,16,64]
        x = self.embed(char_ids)                 # [B,L,128]
        x = x.transpose(1, 2)                    # [B,128,L]
        for layer in self.conv:
            x = x + layer(x) if x.shape[1] == C.CONV_WIDTH else layer(x)
        x = self.downsample(x)                   # [B,W,64]
        x = x.transpose(1, 2)                    # [B,64,W]
        char_feat = self.char_norm(self.feat_proj(x))   # [B,64,64]
        B = char_feat.shape[0]
        q = self.channel_queries.unsqueeze(0).expand(B, -1, -1)
        for layer in self.cross:
            q = layer(q, char_feat)
        return q, char_feat                      # C [B,16,64], char_feat [B,64,64]
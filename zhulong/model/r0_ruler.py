# R0 内部尺子（§7）：同参数量字符级 transformer，自回归解码，同数据 SFT。
# ⛔ 只做测量尺，不得发布、不得用于宣传。与烛龙共享字符表与数据，但范式相反（逐 token）。
from __future__ import annotations
import torch
import torch.nn as nn
from .. import config as C
from ..charset import BOS, EOS, PAD
from .. import action_schema as A


class R0Ruler(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 512, n_layers: int = 8,
                 n_heads: int = 8, ff: int = 2048, max_len: int = 512):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, ff, dropout=0.1,
                                           batch_first=True, norm_first=True,
                                           activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, n_layers)
        self.head = nn.Linear(d_model, vocab_size)
        self.max_len = max_len
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.kaiming_uniform_(m.weight, a=5 ** 0.5)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def _causal_mask(self, L, device):
        return torch.triu(torch.ones(L, L, device=device, dtype=torch.bool), diagonal=1)

    def forward(self, full, in_lens, target_ids):
        # full: 逐样本 prompt+target 拼接，仅尾部 padding（⛔ 无中间 padding）。
        # in_lens: 各样本真实 prompt 长度（含 SEP）；target_ids: 各样本 target（含 EOS，尾部 PAD）。
        # 修复 P0-1：旧实现把 prompt 右填充后再拼 target，短样本 prompt 与 target 间被 PAD 隔断，
        # 训练从 PAD 位预测 target[0]，而 generate 从真实 SEP 位预测——教师强制 loss 极低但自回归生成崩坏。
        full = full[:, :self.max_len]
        B, L = full.shape
        pos = torch.arange(L, device=full.device).clamp(max=self.max_len - 1)
        x = self.embed(full) + self.pos(pos)[None]
        x = self.encoder(x, mask=self._causal_mask(L, full.device),
                         is_causal=True)
        logits = self.head(x)
        # 逐样本从真实 prompt 末位（SEP）起预测 target，与 generate 完全对齐。
        losses = []
        for i in range(B):
            il = int(in_lens[i])
            tg = target_ids[i]
            tl = int((tg != PAD).sum())
            pred_i = logits[i, il - 1: il - 1 + tl, :]
            losses.append(nn.functional.cross_entropy(
                pred_i, tg[:tl], ignore_index=PAD))
        return torch.stack(losses).mean()

    @torch.no_grad()
    def generate(self, input_ids, max_new: int = 160):
        self.eval()
        ids = input_ids.clone()
        for _ in range(max_new):
            cur = ids[:, -self.max_len:]
            L = cur.shape[1]
            pos = torch.arange(L, device=cur.device).clamp(max=self.max_len - 1)
            x = self.embed(cur) + self.pos(pos)[None]
            x = self.encoder(x, mask=self._causal_mask(L, cur.device), is_causal=True)
            nxt = self.head(x[:, -1]).argmax(dim=-1, keepdim=True)
            ids = torch.cat([ids, nxt], dim=1)
            if (nxt == EOS).all():
                break
        return ids[:, input_ids.shape[1]:]

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters())
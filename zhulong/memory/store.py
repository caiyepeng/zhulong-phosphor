# 记忆整合检索与在线注入（§4）：每轮 top-3（L2+L3 合并）写入通道 10/11/14 于 t=0。
# ⛔ 记忆在外存，不在上下文；禁止把历史对话原文拼进上下文。
# P1-1：混合检索 = 自训指纹余弦 + 自研关键词倒排（char-bigram IDF）+ 会话隔离。
#       仍无任何外部模型（红线1/5）；倒排索引随 L2 追加增量构建，永不删除（红线3）。
from __future__ import annotations
import os, math
import torch
import numpy as np
from .. import config as C
from .l2_episodic import L2Episodic
from .l3_semantic import L3Semantic


def _bigrams(text: str) -> set:
    t = "".join(ch for ch in (text or "") if not ch.isspace())
    if len(t) >= 2:
        return {t[i:i + 2] for i in range(len(t) - 1)}
    return {t} if t else set()


class MemoryStore:
    def __init__(self, l2: L2Episodic | None = None, l3: L3Semantic | None = None,
                 tag: str | None = None):
        # tag：会话隔离命名空间（跨会话/长程评测各自独立外存，避免无关轮次污染检索）。
        # 注意：L2/L3 定义了 __len__，空 store 为 falsy，必须用 is None 判断而非 or。
        if tag is not None:
            mem_dir = os.path.join(C.RUNS_DIR, "memory")
            os.makedirs(mem_dir, exist_ok=True)
            if l2 is None:
                l2 = L2Episodic(path=os.path.join(mem_dir, f"l2_{tag}.jsonl"))
            if l3 is None:
                l3 = L3Semantic(path=os.path.join(mem_dir, f"l3_{tag}.jsonl"))
        self.l2 = l2 if l2 is not None else L2Episodic()
        self.l3 = l3 if l3 is not None else L3Semantic()
        self._kw_n = 0          # 已索引 L2 记录数
        self._kw_sets = []      # 每条 L2 记录的 bigram 集合
        self._kw_df = {}        # bigram 文档频率

    def _sync_index(self):
        # 增量索引新增 L2 记录（追加，永不删除）。
        recs = self.l2.records
        while self._kw_n < len(recs):
            bg = _bigrams(recs[self._kw_n].get("raw_text", ""))
            self._kw_sets.append(bg)
            for b in bg:
                self._kw_df[b] = self._kw_df.get(b, 0) + 1
            self._kw_n += 1

    def _keyword_scores(self, query_text, n):
        # IDF 加权 bigram 重叠，按「语料中实际存在的查询 bigram」归一化到 [0,1]。
        # 只计入 df>0 的查询 bigram，避免疑问词（是什么/时候）稀释匹配。
        qb = _bigrams(query_text)
        idxable = {b for b in qb if self._kw_df.get(b, 0) > 0}
        if not idxable:
            return [0.0] * n
        N = max(1, self._kw_n)
        idf = {b: math.log((N + 1) / (self._kw_df[b] + 1)) + 1.0 for b in idxable}
        denom = sum(idf.values()) + 1e-9
        out = []
        for i in range(n):
            bg = self._kw_sets[i]
            out.append(sum(idf[b] for b in idxable if b in bg) / denom)
        return out

    def retrieve(self, fingerprint, top_k=C.MEMORY_TOPK, query_text=None):
        # 混合得分 = 指纹余弦 + MEMORY_KEYWORD_WEIGHT × 关键词倒排得分。
        self._sync_index()
        q = np.asarray(fingerprint, dtype=np.float32)
        q = q / (np.linalg.norm(q) + 1e-9)
        cand = []
        n2 = len(self.l2.records)
        if n2:
            sims2 = self.l2.fps @ q
            kw2 = self._keyword_scores(query_text, n2) if query_text else [0.0] * n2
            for i in range(n2):
                rec = self.l2.records[i]
                score = float(sims2[i]) + C.MEMORY_KEYWORD_WEIGHT * kw2[i]
                cand.append((score, dict(content=rec.get("raw_text", ""),
                                         fingerprint=rec["fingerprint"], type="情景", source="L2")))
        cards = self.l3.valid_cards()
        if cards:
            fps = np.asarray([c["fingerprint"] for c in cards], dtype=np.float32)
            sims3 = fps @ q
            qb = _bigrams(query_text) if query_text else set()
            for j, c in enumerate(cards):
                kw = 0.0
                if qb:
                    inter = qb & _bigrams(c["content"])
                    kw = len(inter) / max(1, len(qb))
                score = float(sims3[j]) + C.MEMORY_KEYWORD_WEIGHT * kw
                cand.append((score, dict(content=c["content"], fingerprint=c["fingerprint"],
                                         type=c["type"], source="L3", card_id=c["card_id"])))
        cand.sort(key=lambda x: -x[0])
        return [c for _, c in cand[:top_k]]

    def build_inject(self, model, retrieved, device, clarify=False):
        # 生成 inject [16,64]：通道10/11=相关记忆，通道14=待澄清。
        inject = torch.zeros(C.N_CHANNELS, C.CELL_DIM, device=device)
        for j, ch in enumerate(C.L2_INJECT_CHANNELS):
            if j < len(retrieved):
                fp = torch.tensor(retrieved[j]["fingerprint"], dtype=torch.float32, device=device)
                inject[ch] = model.memory_proj(fp)
        if clarify:
            inject[C.CLARIFY_INJECT_CHANNEL] = model.clarify_vec
        return inject

    def archive_turn(self, model_out, turn_id, raw_text, action, slots, result):
        fp = model_out["fingerprint"].detach().cpu().numpy()[0]
        self.l2.add(turn_id, raw_text, action, slots, result, fp)

    def cross_session_open(self, fingerprint, top_k=C.MEMORY_TOPK, query_text=None):
        # 新会话：按开场输入指纹+关键词检索历史卡片注入（不拼原文）。
        return self.retrieve(fingerprint, top_k, query_text=query_text)
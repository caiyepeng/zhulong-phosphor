# L3 语义记忆卡片（§4）：{card_id,type,content,fingerprint,created_ts,superseded_by,valid}。
# "忘掉这事" = valid=false + superseded_by；⛔ 禁止 delete 操作（追加新版本，永不物理删除）。
from __future__ import annotations
import os, json, time
import numpy as np
from .. import config as C

CARD_TYPES = ["事实", "偏好", "结论", "教训"]


class L3Semantic:
    def __init__(self, path: str | None = None):
        self.path = path or os.path.join(C.RUNS_DIR, "memory", "l3_semantic.jsonl")
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self.cards = {}     # card_id -> 最新版本
        self._next = 1
        if os.path.exists(self.path):
            with open(self.path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        rec = json.loads(line)
                        self.cards[rec["card_id"]] = rec
                        self._next = max(self._next, rec["card_id"] + 1)

    def _write(self, rec):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.cards[rec["card_id"]] = rec

    def add_card(self, type_, content, fingerprint, created_ts=None):
        cid = self._next; self._next += 1
        rec = dict(card_id=cid, type=type_, content=content,
                   fingerprint=np.asarray(fingerprint, dtype=np.float32).tolist(),
                   created_ts=created_ts or time.time(), superseded_by=None, valid=True)
        self._write(rec)
        return rec

    def invalidate(self, card_id, superseded_by=None):
        # ⛔ 不删除：追加 valid=false 的新版本
        old = self.cards.get(card_id)
        if old is None:
            return None
        rec = dict(old)
        rec["valid"] = False
        rec["superseded_by"] = superseded_by
        self._write(rec)
        return rec

    def valid_cards(self):
        return [c for c in self.cards.values() if c["valid"]]

    def search(self, query_fp, top_k=C.MEMORY_TOPK):
        cards = self.valid_cards()
        if not cards:
            return []
        fps = np.asarray([c["fingerprint"] for c in cards], dtype=np.float32)
        q = np.asarray(query_fp, dtype=np.float32)
        q = q / (np.linalg.norm(q) + 1e-9)
        sims = fps @ q
        idx = np.argsort(-sims)[:top_k]
        return [(float(sims[i]), cards[int(i)]) for i in idx]

    def __len__(self):
        return len(self.valid_cards())
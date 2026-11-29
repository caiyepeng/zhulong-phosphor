# L2 情景记忆（§4）：JSONL 追加写，⛔ 永不物理删除。
# 字段 {turn_id, ts, raw_text, action, slots, result, fingerprint}；
# fingerprint = 状态格均值池化 256 维、L2 归一化；检索用 NumPy 余弦 top-k。
from __future__ import annotations
import os, json, time
import numpy as np
from .. import config as C


class L2Episodic:
    def __init__(self, path: str | None = None):
        self.path = path or os.path.join(C.RUNS_DIR, "memory", "l2_episodic.jsonl")
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self.records = []
        self.fps = np.zeros((0, C.FINGERPRINT_DIM), dtype=np.float32)
        if os.path.exists(self.path):
            with open(self.path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        self._append_mem(json.loads(line))

    def _append_mem(self, rec):
        self.records.append(rec)
        fp = np.asarray(rec["fingerprint"], dtype=np.float32)[None]
        self.fps = np.concatenate([self.fps, fp], axis=0)

    def add(self, turn_id, raw_text, action, slots, result, fingerprint):
        rec = dict(turn_id=turn_id, ts=time.time(), raw_text=raw_text,
                   action=action, slots=slots, result=result,
                   fingerprint=np.asarray(fingerprint, dtype=np.float32).tolist())
        # ⛔ 追加写，永不删除
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._append_mem(rec)
        return rec

    def search(self, query_fp, top_k=C.MEMORY_TOPK):
        if len(self.records) == 0:
            return []
        q = np.asarray(query_fp, dtype=np.float32)
        q = q / (np.linalg.norm(q) + 1e-9)
        sims = self.fps @ q
        idx = np.argsort(-sims)[:top_k]
        return [(float(sims[i]), self.records[int(i)]) for i in idx]

    def __len__(self):
        return len(self.records)
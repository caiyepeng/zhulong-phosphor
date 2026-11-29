# 训练数据张量化（阶段 A/B 共用）。字符级，无 tokenizer ⛔。
from __future__ import annotations
import random
import torch
from .. import config as C
from ..charset import Charset, PAD
from .. import spans


def pad_batch(seqs, device):
    L = max(1, max(len(s) for s in seqs))
    out = torch.full((len(seqs), L), PAD, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = torch.tensor(s, dtype=torch.long)
    return out.to(device)


def encode_texts(cs, texts, device):
    return pad_batch([cs.encode(t) for t in texts], device)


def behavior_batch(cs, items, device):
    # 阶段 B：动作分类 + 槽位有无/来源 + 指针 span + 停止。
    texts = [it["text"] for it in items]
    ids = encode_texts(cs, texts, device)
    B = len(items)
    action = torch.zeros(B, dtype=torch.long)
    tool = torch.full((B,), -1, dtype=torch.long)
    presence = torch.zeros(B, C.N_SLOTS, dtype=torch.long)
    source = torch.zeros(B, C.N_SLOTS, dtype=torch.long)
    start = torch.zeros(B, C.N_SLOTS, dtype=torch.long)
    end = torch.zeros(B, C.N_SLOTS, dtype=torch.long)
    copy = torch.zeros(B, C.N_SLOTS, dtype=torch.long)
    stop = torch.zeros(B, dtype=torch.long)
    for i, it in enumerate(items):
        a = it["action"]
        action[i] = a["action"]
        tool[i] = a["tool"]
        stop[i] = a["stop"]
        L = len(it["text"])
        for j, s in enumerate(a["slots"]):
            presence[i, j] = s["present"]
            source[i, j] = s["source"]
            copy[i, j] = s["copy"]
            start[i, j] = s["start"]   # 已是 64 网格坐标
            end[i, j] = s["end"]
    return dict(ids=ids, action=action.to(device), tool=tool.to(device),
                presence=presence.to(device), source=source.to(device),
                start=start.to(device), end=end.to(device),
                copy=copy.to(device), stop=stop.to(device), texts=texts)


def triplet_batch(cs, groups, device, rng):
    # 阶段 A：跨措辞指纹不变（anchor/positive/negative）。
    anchors, positives, negatives = [], [], []
    for g in groups:
        anchors.append(g["anchor"])
        positives.append(rng.choice(g["positive"]))
        negatives.append(g["negative"])
    return (encode_texts(cs, anchors, device),
            encode_texts(cs, positives, device),
            encode_texts(cs, negatives, device))
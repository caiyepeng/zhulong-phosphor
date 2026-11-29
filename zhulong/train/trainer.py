# 训练器（§6）：AdamW lr3e-4 余弦退火，bf16 混合精度；行动/奖励日志从 1.0 起记录 ⛔。
from __future__ import annotations
import os, json, math, time
import torch
from .. import config as C


def make_optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY)


def cosine_lr(step, total, base=C.LR, warmup=100):
    if step < warmup:
        return base * step / max(1, warmup)
    p = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


def set_lr(opt, lr):
    for g in opt.param_groups:
        g["lr"] = lr


def autocast_ctx(device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    import contextlib
    return contextlib.nullcontext()


def save_checkpoint(model, path, extra=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = dict(state_dict=model.state_dict(), config=C.snapshot(),
                   model_name=C.MODEL_NAME, version=C.VERSION)
    if extra:
        payload.update(extra)
    torch.save(payload, path)
    return path


def load_checkpoint(model, path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ck["state_dict"])
    return ck


class JsonlLogger:
    # ⛔ 不许删日志：追加写。
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path = path
        self.f = open(path, "a", encoding="utf-8")

    def log(self, **kw):
        kw["ts"] = time.time()
        self.f.write(json.dumps(kw, ensure_ascii=False, default=str) + "\n")
        self.f.flush()

    def close(self):
        self.f.close()
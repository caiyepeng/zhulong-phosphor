# 阶段 A · 理解预训练（§6）：三目标联合 =
# 跨通道掩码重建（随机遮3通道）+ 跨时间预测（t0..t6→t7粗特征）+ 跨措辞指纹不变（triplet margin0.2）。
from __future__ import annotations
import random
import torch
from .. import config as C
from ..train import data as D
from ..train import losses as L
from ..train import trainer as T


def _temporal_pairs(long_ds):
    pairs = []
    for dlg in long_ds:
        turns = dlg["turns"]
        for i in range(len(turns) - 1):
            pairs.append((turns[i]["text"], turns[i + 1]["text"]))
    return pairs


def run_stage_a(model, ds, cs, device, steps, batch_size, logger):
    model.train()
    opt = T.make_optimizer(model)
    rng = random.Random(C.SEED)
    groups = ds["rewrites"]
    singles = ds["single"]
    pairs = _temporal_pairs(ds["long"]) or [(s["text"], s["text"]) for s in singles[:8]]
    bs = max(8, batch_size // 2)
    hist = []
    for step in range(steps):
        T.set_lr(opt, T.cosine_lr(step, steps))
        gbatch = [rng.choice(groups) for _ in range(bs)]
        a_ids, p_ids, n_ids = D.triplet_batch(cs, gbatch, device, rng)
        r_texts = [rng.choice(singles)["text"] for _ in range(bs)]
        r_ids = D.encode_texts(cs, r_texts, device)
        ctx, nxt = zip(*[rng.choice(pairs) for _ in range(bs)])
        ctx_ids = D.encode_texts(cs, list(ctx), device)
        nxt_ids = D.encode_texts(cs, list(nxt), device)
        with T.autocast_ctx(device):
            fp_a = model(a_ids)["fingerprint"]
            fp_p = model(p_ids)["fingerprint"]
            fp_n = model(n_ids)["fingerprint"]
            l_trip = L.triplet_loss(fp_a, fp_p, fp_n)
            l_recon = L.masked_recon_loss(model, r_ids, rng)
            l_temp = L.temporal_loss(model, ctx_ids, nxt_ids)
            loss = l_trip + l_recon + l_temp
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 50 == 0 or step == steps - 1:
            rec = dict(stage="A", step=step, loss=float(loss.item()),
                       triplet=float(l_trip.item()), recon=float(l_recon.item()),
                       temporal=float(l_temp.item()), lr=opt.param_groups[0]["lr"])
            logger.log(**rec)
            hist.append(rec)
            print(f"[A {step}/{steps}] loss={rec['loss']:.4f} "
                  f"trip={rec['triplet']:.4f} recon={rec['recon']:.4f} temp={rec['temporal']:.4f}")
    return model, hist
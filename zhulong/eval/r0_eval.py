# R0 尺子的训练与评测（§7）：同数据 SFT，同 ZhulongBench-v1 判分。
# ⛔ 只做测量尺，不得发布、不得用于宣传。
from __future__ import annotations
import random, time
import torch
from .. import config as C
from ..charset import Charset, SEP, EOS, PAD
from .. import action_schema as A
from .. import spans
from ..model.r0_ruler import R0Ruler
from ..env.sim_env import SimEnv, score_item
from ..train import trainer as T


def _pairs(cs, items, device):
    # P0-1 修复：逐样本 prompt+target 直接拼接，仅尾部 padding，杜绝中间 PAD 隔断。
    seqs, in_lens, tgts = [], [], []
    for it in items:
        inp = cs.encode(it["text"]) + [SEP]
        tgt = cs.encode(A.serialize(it["action"])) + [EOS]
        seqs.append(inp + tgt)
        in_lens.append(len(inp))
        tgts.append(tgt)
    L = max(len(s) for s in seqs)
    L_tg = max(len(t) for t in tgts)
    full = torch.full((len(seqs), L), PAD, dtype=torch.long)
    tt = torch.full((len(seqs), L_tg), PAD, dtype=torch.long)
    for i, s in enumerate(seqs):
        full[i, :len(s)] = torch.tensor(s)
        tt[i, :len(tgts[i])] = torch.tensor(tgts[i])
    il = torch.tensor(in_lens, dtype=torch.long, device=device)
    return full.to(device), il, tt.to(device)


def train_r0(r0, ds, cs, device, steps, batch_size, logger):
    r0.train()
    opt = T.make_optimizer(r0)
    rng = random.Random(C.SEED + 2)
    pool = ds["single"] + ds["clarify"] + ds["adversarial"]
    hist = []
    for step in range(steps):
        T.set_lr(opt, T.cosine_lr(step, steps))
        items = [rng.choice(pool) for _ in range(batch_size)]
        ii, il, tt = _pairs(cs, items, device)
        loss = r0(ii, il, tt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(r0.parameters(), 1.0)
        opt.step()
        if step % 50 == 0 or step == steps - 1:
            logger.log(stage="R0", step=step, loss=float(loss.item()))
            hist.append(dict(step=step, loss=float(loss.item())))
            print(f"[R0 {step}/{steps}] loss={loss.item():.4f}")
    return r0, hist


@torch.no_grad()
def _r0_action(r0, cs, text, device):
    inp = torch.tensor([cs.encode(text) + [SEP]], dtype=torch.long, device=device)
    gen = r0.generate(inp, max_new=160)[0].tolist()
    gen = [g for g in gen if g not in (EOS, PAD)]
    return A.parse(cs.decode(gen))


def evaluate_r0(r0, cs, device, bench):
    r0.eval()
    intent, f1, task, lat = [], [], [], []
    tp = fn = fp = tn = 0
    env = SimEnv()
    for it in bench["single"] + bench["adversarial"]:
        t0 = time.time()
        pa = _r0_action(r0, cs, it["text"], device)
        lat.append(time.time() - t0)
        sc = score_item(pa, it["action"], it["text"], env,
                        truth_vals={int(k): v for k, v in it["truth_vals"].items()})
        intent.append(sc["intent_ok"]); f1.append(sc["slot_f1"]); task.append(sc["task_success"])
    for it in bench["clarify"]:
        pa = _r0_action(r0, cs, it["text"], device)
        if pa["action"] == C.ACT_CLARIFY:
            tp += 1
        else:
            fn += 1
    for it in bench["single"][:100]:
        pa = _r0_action(r0, cs, it["text"], device)
        if pa["action"] == C.ACT_CLARIFY:
            fp += 1
        else:
            tn += 1
    # 多轮：R0 无状态格，逐轮独立预测（基线劣势，如实记录）。
    multi_ok = 0
    for it in bench["multi"]:
        e = SimEnv()
        for turn in it["turns"]:
            pa = _r0_action(r0, cs, turn["text"], device)
            if pa["action"] == C.ACT_TOOL and 0 <= pa["tool"] < 7:
                from ..env.sim_env import resolve_slots
                e.execute(C.TOOL_NAMES[pa["tool"]], resolve_slots(pa, turn["text"]))
        multi_ok += int(e.snapshot() == it["final_snapshot"])
    n = max(1, len(intent))
    return dict(
        intent_accuracy=sum(intent)/n, slot_f1=sum(f1)/n, task_success=sum(task)/n,
        clarify_recall=tp/max(1, tp+fn), clarify_fpr=fp/max(1, fp+tn),
        multi_turn_success=multi_ok/max(1, len(bench["multi"])),
        cross_session_recall=0.0,        # R0 无外存记忆
        long_memory_retention=0,         # R0 无永不遗忘记忆
        latency_ms=(sum(lat)/max(1, len(lat)))*1000,
        oracle_calls_online=0,
    )
# 阶段 B · 行为克隆（§6）：教师"理想控制器"行动轨迹监督 =
# 动作分类 CE + 槽位 CE + 指针 span loss（约10万步）。同时训练整理环审核头。
# 行动 schema 与奖励日志从 1.0 起记录 ⛔。
from __future__ import annotations
import random
import torch
import torch.nn.functional as F
from .. import config as C
from ..train import data as D
from ..train import losses as L
from ..train import trainer as T
from ..env.sim_env import SimEnv, score_item


def _audit_batch(cs, pool, device, rng, bs=16):
    pos = [rng.choice(pool)["text"] for _ in range(bs)]
    neg = ["".join(rng.choice(cs.vocab[6:200]) for _ in range(rng.randint(4, 12))) for _ in range(bs)]
    texts = pos + neg
    labels = torch.tensor([1] * bs + [0] * bs, dtype=torch.long, device=device)
    return D.encode_texts(cs, texts, device), labels


def run_stage_b(model, ds, cs, device, steps, batch_size, logger):
    model.train()
    opt = T.make_optimizer(model)
    rng = random.Random(C.SEED + 1)
    pool = ds["single"] + ds["clarify"] + ds["adversarial"]
    env = SimEnv()
    hist = []
    for step in range(steps):
        T.set_lr(opt, T.cosine_lr(step, steps))
        items = [rng.choice(pool) for _ in range(batch_size)]
        batch = D.behavior_batch(cs, items, device)
        with T.autocast_ctx(device):
            res = model(batch["ids"], return_energy=True)
            out = res["out"]
            loss, parts = L.behavior_loss(out, batch)
            # P0-2：能量单调不增正则——惩罚松弛中能量上升，训练「越松越稳」的收敛动力学。
            Es = res["energy_tensors"]
            if len(Es) > 1:
                mono = torch.stack([F.relu(Es[k + 1] - Es[k]) for k in range(len(Es) - 1)]).mean()
            else:
                mono = Es[0] * 0
            loss = loss + C.ENERGY_MONO_WEIGHT * mono
            a_ids, a_lab = _audit_batch(cs, pool, device, rng)
            a_out = model(a_ids)["out"]
            l_audit = F.cross_entropy(a_out["audit"], a_lab)
            loss = loss + 0.2 * l_audit
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 50 == 0 or step == steps - 1:
            # 奖励日志：以本批任务成功率均值作为奖励信号（记录行动 schema）。
            rewards = []
            with torch.no_grad():
                pred = model(batch["ids"][:8])["out"]
                for i in range(min(8, len(items))):
                    pa = _out_to_action(pred, i)
                    sc = score_item(pa, items[i]["action"], items[i]["text"], env)
                    rewards.append(float(sc["task_success"]))
            rec = dict(stage="B", step=step, loss=float(loss.item()),
                       audit=float(l_audit.item()), reward=sum(rewards) / max(1, len(rewards)),
                       action=float(parts["action"].item()), span=float(parts["span"].item()),
                       energy_mono=float(mono.item()), lr=opt.param_groups[0]["lr"])
            logger.log(**rec)
            hist.append(rec)
            print(f"[B {step}/{steps}] loss={rec['loss']:.4f} audit={rec['audit']:.4f} "
                  f"reward={rec['reward']:.3f}")
    return model, hist


def _out_to_action(out, i):
    from .. import action_schema as A
    action = int(out["action"][i].argmax().item())
    tool = int(out["tool"][i].argmax().item()) if action == C.ACT_TOOL else -1
    slots = A.empty_slots()
    pres = out["presence"][i].argmax(dim=-1)
    src = out["source"][i].argmax(dim=-1)
    st = out["start"][i].argmax(dim=-1)
    en = out["end"][i].argmax(dim=-1)
    cp = out["copy"][i].argmax(dim=-1)
    for j in range(C.N_SLOTS):
        slots[j] = dict(present=int(pres[j]), source=int(src[j]),
                        start=int(st[j]), end=int(en[j]), copy=int(cp[j]))
    stop = int(out["stop"][i].argmax().item())
    return A.make_action(action, tool, slots, stop)
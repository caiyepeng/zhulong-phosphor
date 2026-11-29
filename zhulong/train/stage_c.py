# 阶段 C · 阈值校准（§6）：验证集网格搜索 {ε, θ_clarify, θ_escalate, K}，定稿冻结 ⛔。
# 同时校准置信度映射（收敛步数与最终E → 置信度）。冻结后不得回改。
from __future__ import annotations
import os, json, itertools
import torch
from .. import config as C
from ..controller import Controller
from ..memory.store import MemoryStore
from ..env.sim_env import SimEnv, score_item


def _val_score(model, cs, device, val_single, val_clarify, th):
    model.eval()
    store = MemoryStore()
    intent, task = [], []
    tp = fn = fp = tn = 0
    confs, corrects = [], []
    for it in val_single:
        ctrl = Controller(model, cs, device, store=store, thresholds=th)
        out = ctrl.step(it["text"])
        sc = score_item(out["action"], it["action"], it["text"], ctrl.env,
                        truth_vals={int(k): v for k, v in it["truth_vals"].items()})
        intent.append(sc["intent_ok"]); task.append(sc["task_success"])
        confs.append(out["confidence"]); corrects.append(sc["task_success"])
        if out["action"]["action"] == C.ACT_CLARIFY:
            fp += 1
        else:
            tn += 1
    for it in val_clarify:
        ctrl = Controller(model, cs, device, store=store, thresholds=th)
        out = ctrl.step(it["text"])
        if out["action"]["action"] == C.ACT_CLARIFY:
            tp += 1
        else:
            fn += 1
    rec = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    ia = sum(intent) / max(1, len(intent))
    ts = sum(task) / max(1, len(task))
    # 综合：任务成功 + 意图 + 澄清召回 − 误报
    score = ts + ia + rec - fpr
    return score, dict(intent=ia, task=ts, clarify_recall=rec, clarify_fpr=fpr), (confs, corrects)


def run_stage_c(model, ds, cs, device, logger):
    rng_single = ds["single"][:40]
    rng_clarify = ds["clarify"][:40]
    grid = dict(eps=[1e-3, 1e-2], theta_clarify=[0.4, 0.6],
                theta_escalate=[0.3, 0.4], K=[6])
    best, best_th, best_detail = -1e9, None, None
    keys = list(grid)
    for combo in itertools.product(*[grid[k] for k in keys]):
        th = dict(zip(keys, combo))
        score, detail, _ = _val_score(model, cs, device, rng_single, rng_clarify, th)
        logger.log(stage="C", thresholds=th, score=score, **detail)
        if score > best:
            best, best_th, best_detail = score, th, detail
    # 置信度映射校准（conf_a/conf_b）
    best_ca, best_cb, best_corr = model.conf_a.item(), model.conf_b.item(), -1e9
    for ca, cb in itertools.product([1.0, 2.0], [0.5, 1.0]):
        model.conf_a.fill_(ca); model.conf_b.fill_(cb)
        _, _, (confs, corrects) = _val_score(model, cs, device, rng_single[:30], [], best_th)
        if len(confs) > 2:
            import numpy as np
            c = np.corrcoef(confs, corrects)[0, 1]
            c = 0.0 if np.isnan(c) else c
            if c > best_corr:
                best_corr, best_ca, best_cb = c, ca, cb
    model.conf_a.fill_(best_ca); model.conf_b.fill_(best_cb)
    frozen = dict(best_th, conf_a=best_ca, conf_b=best_cb, frozen=True)
    os.makedirs(C.RUNS_DIR, exist_ok=True)
    path = os.path.join(C.RUNS_DIR, "thresholds.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(frozen, f, ensure_ascii=False, indent=2)
    logger.log(stage="C", frozen=frozen, val=best_detail)
    print(f"[C] 冻结阈值: {frozen}  val={best_detail}")
    return frozen


def k_curve(model, cs, device, items):
    # 评测须给出 K∈{1,3,6,12,20} 曲线（§3.4）。
    curve = []
    for K in C.K_EVAL_CURVE:
        th = dict(eps=C.CONVERGE_EPS, theta_clarify=0.5, theta_escalate=0.35, K=K)
        store = MemoryStore()
        intent, task, steps = [], [], []
        for it in items:
            ctrl = Controller(model, cs, device, store=store, thresholds=th)
            out = ctrl.step(it["text"])
            sc = score_item(out["action"], it["action"], it["text"], ctrl.env,
                            truth_vals={int(k): v for k, v in it["truth_vals"].items()})
            intent.append(sc["intent_ok"]); task.append(sc["task_success"])
            steps.append(out["dynamics"]["steps_used"])
        curve.append(dict(K=K, intent=sum(intent)/len(intent),
                          task=sum(task)/len(task), avg_steps=sum(steps)/len(steps)))
    return curve
# ZhulongBench-v1（§7，判据冻结 ⛔）：共500题，模拟环境自动判分。
# 单轮行动150 / 多轮状态跟踪150 / 应澄清100 / 跨会话记忆检索50 / 对抗50。
from __future__ import annotations
import random, time
import torch
from .. import config as C
from ..charset import Charset
from .. import action_schema as A
from ..env.sim_env import SimEnv, score_item, resolve_slots
from ..env import datagen as G
from ..controller import Controller
from ..memory.store import MemoryStore

BENCH_SEED = 777777   # 冻结：评测集生成种子不可为通关回改 ⛔


def build_bench():
    rng = random.Random(BENCH_SEED)
    single = G.gen_single(rng, 150)
    clarify = G.gen_clarify(rng, 100)
    adv = G.gen_adversarial(rng, 50)
    multi = _gen_multi(rng, 150)
    cross = _gen_cross(rng, 50)
    return dict(single=single, multi=multi, clarify=clarify, cross=cross, adversarial=adv)


def _gen_multi(rng, n):
    # 多轮状态跟踪：添加→改期→取消，按最终环境状态判分。
    items = []
    for _ in range(n):
        t = rng.choice(G.TITLES)
        d1, d2 = rng.sample(G.DATES, 2)
        tm1, tm2 = rng.sample(G.TIMES, 2)
        turns = [
            G._mk(f"把{t}安排在{d1}{tm1}", C.ACT_TOOL, 0, [(0, t), (1, d1), (2, tm1)]),
            G._mk(f"把{t}改到{d2}{tm2}", C.ACT_TOOL, 0, [(0, t), (1, d2), (2, tm2)]),
        ]
        if rng.random() < 0.5:
            turns.append(G._mk(f"取消{d2}的{t}", C.ACT_TOOL, 2, [(0, t), (1, d2)]))
            final = SimEnv()
        else:
            final = SimEnv(); final.execute("add_event", {0: t, 1: d2, 2: tm2})
        items.append(dict(turns=turns, final_snapshot=final.snapshot(), category="multi"))
    return items


def _gen_cross(rng, n):
    # 跨会话记忆检索：会话1埋事实，会话2提问（记忆在外存）。
    items = []
    for _ in range(n):
        t = rng.choice(G.TITLES)
        d, tm = rng.choice(G.DATES), rng.choice(G.TIMES)
        fact = f"{t}在{d}{tm}"
        plant = G._mk(f"记住：{fact}", C.ACT_TOOL, 4, [(0, fact)])
        query = f"{t}是什么时候来着"
        items.append(dict(plant=plant, query=query, answer=f"{d}{tm}", fact=fact, category="cross"))
    return items


def _fresh_controller(model, cs, device, store=None, thresholds=None):
    return Controller(model, cs, device, store=store, thresholds=thresholds)


def evaluate(model, cs, device, bench, thresholds=None, long_turns=500):
    model.eval()
    res = dict(intent=[], slot_f1=[], task=[], clarify_tp=0, clarify_fn=0,
               clarify_fp=0, clarify_tn=0, latency=[], oracle_calls=0)
    store = MemoryStore()

    def run_single(it):
        ctrl = _fresh_controller(model, cs, device, store=store, thresholds=thresholds)
        t0 = time.time()
        out = ctrl.step(it["text"])
        res["latency"].append(time.time() - t0)
        res["oracle_calls"] += out["oracle_calls"]
        sc = score_item(out["action"], it["action"], it["text"], ctrl.env,
                        truth_vals={int(k): v for k, v in it["truth_vals"].items()})
        res["intent"].append(sc["intent_ok"])
        res["slot_f1"].append(sc["slot_f1"])
        res["task"].append(sc["task_success"])
        return out

    for it in bench["single"]:
        run_single(it)
    for it in bench["adversarial"]:
        run_single(it)

    # 应澄清：召回率与误报率
    for it in bench["clarify"]:
        out = run_single(it)
        predicted_clarify = out["action"]["action"] == C.ACT_CLARIFY
        if predicted_clarify:
            res["clarify_tp"] += 1
        else:
            res["clarify_fn"] += 1
    # 误报：单轮可执行样本被误判为澄清
    for it in bench["single"][:100]:
        ctrl = _fresh_controller(model, cs, device, store=store, thresholds=thresholds)
        out = ctrl.step(it["text"])
        if out["action"]["action"] == C.ACT_CLARIFY:
            res["clarify_fp"] += 1
        else:
            res["clarify_tn"] += 1

    # 多轮状态跟踪
    multi_ok = 0
    for it in bench["multi"]:
        ctrl = _fresh_controller(model, cs, device, store=store, thresholds=thresholds)
        for turn in it["turns"]:
            t0 = time.time()
            ctrl.step(turn["text"])
            res["latency"].append(time.time() - t0)
        if ctrl.env.snapshot() == it["final_snapshot"]:
            multi_ok += 1
    res["multi_success"] = multi_ok / max(1, len(bench["multi"]))

    # 跨会话记忆检索（P1-1：会话隔离，每个 item 独立外存，不继承无关轮次）
    cross_ok = 0
    sess = int(time.time() * 1000)
    for i, it in enumerate(bench["cross"]):
        s = MemoryStore(tag=f"cross_{sess}_{i}")
        c1 = _fresh_controller(model, cs, device, store=s, thresholds=thresholds)
        c1.step(it["plant"]["text"])
        c2 = _fresh_controller(model, cs, device, store=s, thresholds=thresholds)
        out = c2.step(it["query"])
        hit = any(it["answer"] in r.get("content", "") for r in out["retrieved"])
        cross_ok += int(hit)
    res["cross_session_recall"] = cross_ok / max(1, len(bench["cross"]))

    # 500 轮长程记忆保持（第5轮埋事实、第500轮提问；独立会话外存）
    res["long_memory"] = long_memory_test(model, cs, device, n_turns=long_turns,
                                          thresholds=thresholds, tag=f"long_{sess}")

    metrics = _aggregate(res, bench)
    return metrics, res


def long_memory_test(model, cs, device, n_turns=500, thresholds=None, tag=None):
    rng = random.Random(BENCH_SEED + 1)
    store = MemoryStore(tag=tag)
    ctrl = _fresh_controller(model, cs, device, store=store, thresholds=thresholds)
    t = rng.choice(G.TITLES); d = rng.choice(G.DATES); tm = rng.choice(G.TIMES)
    answer = f"{d}{tm}"
    for i in range(n_turns):
        if i == 4:
            ctrl.step(f"记住：{t}在{d}{tm}")
        elif i == n_turns - 1:
            out = ctrl.step(f"{t}是什么时候来着")
            return int(any(answer in r.get("content", "") for r in out["retrieved"]))
        else:
            ctrl.step(f"记一条笔记：{rng.choice(G.CONTENTS)}")
    return 0


def _aggregate(res, bench):
    n = max(1, len(res["intent"]))
    clar_rec = res["clarify_tp"] / max(1, res["clarify_tp"] + res["clarify_fn"])
    clar_fpr = res["clarify_fp"] / max(1, res["clarify_fp"] + res["clarify_tn"])
    return dict(
        intent_accuracy=sum(res["intent"]) / n,
        slot_f1=sum(res["slot_f1"]) / n,
        task_success=sum(res["task"]) / n,
        clarify_recall=clar_rec,
        clarify_fpr=clar_fpr,
        multi_turn_success=res.get("multi_success", 0.0),
        cross_session_recall=res.get("cross_session_recall", 0.0),
        long_memory_retention=res.get("long_memory", 0),
        latency_ms=(sum(res["latency"]) / max(1, len(res["latency"]))) * 1000,
        oracle_calls_online=res["oracle_calls"],
    )
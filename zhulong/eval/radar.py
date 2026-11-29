# 能力雷达图（§7）：20 项能力 × 每项 20 题，标出弱项作为下一版架构改动依据。
# 用输赢画能力地形图。输出 JSON + 自包含 SVG（无第三方依赖）。
from __future__ import annotations
import os, json, math, random
from .. import config as C
from ..env import datagen as G
from ..env.sim_env import SimEnv, score_item
from ..controller import Controller
from ..memory.store import MemoryStore

CAPABILITIES = [
    "否定", "数字", "时序", "多实体", "指代", "澄清", "记忆保持",
    "日程添加", "日程查询", "日程取消", "提醒", "速记", "笔记检索", "时间询问",
    "改期", "冲突", "组合指令", "口语", "错字", "倒装",
]
RADAR_SEED = 888888


def _items_for(cap, rng, n=20):
    out = []
    for _ in range(n):
        t, d, tm = rng.choice(G.TITLES), rng.choice(G.DATES), rng.choice(G.TIMES)
        c, q = rng.choice(G.CONTENTS), rng.choice(G.QUERIES)
        if cap == "否定":
            out.append(G._mk(f"别安排{d}的{t}", C.ACT_NOOP, -1, [(0, t), (1, d)]))
        elif cap == "数字":
            num = rng.choice(["十点半", "10:30", "十点三十"])
            out.append(G._mk(f"把{t}定在{d}{num}", C.ACT_TOOL, 0, [(0, t), (1, d), (2, num)]))
        elif cap == "时序":
            d2 = rng.choice(G.DATES)
            out.append(G._mk(f"先把{t}安排在{d}{tm}", C.ACT_TOOL, 0, [(0, t), (1, d), (2, tm)]))
        elif cap == "多实体":
            t2 = rng.choice(G.TITLES)
            out.append(G._mk(f"把{t}和{t2}都安排在{d}{tm}", C.ACT_TOOL, 0, [(0, t), (1, d), (2, tm)]))
        elif cap == "指代":
            out.append(G._mk("就那个时间", C.ACT_CLARIFY, -1, [], clarify=[2]))
        elif cap == "澄清":
            out.append(G._mk(f"帮我安排个{t}", C.ACT_CLARIFY, -1, [(0, t)], clarify=[1, 2]))
        elif cap == "记忆保持":
            out.append(G._mk(f"记住：{t}在{d}{tm}", C.ACT_TOOL, 4, [(0, f"{t}在{d}{tm}")]))
        elif cap == "日程添加":
            out.append(G._mk(f"把{t}安排在{d}{tm}", C.ACT_TOOL, 0, [(0, t), (1, d), (2, tm)]))
        elif cap == "日程查询":
            out.append(G._mk(f"看看{d}有什么安排", C.ACT_TOOL, 1, [(1, d)]))
        elif cap == "日程取消":
            out.append(G._mk(f"取消{d}的{t}", C.ACT_TOOL, 2, [(0, t), (1, d)]))
        elif cap == "提醒":
            out.append(G._mk(f"提醒我{d}{tm}{c}", C.ACT_TOOL, 3, [(0, c), (1, d), (2, tm)]))
        elif cap == "速记":
            out.append(G._mk(f"记一条笔记：{c}", C.ACT_TOOL, 4, [(0, c)]))
        elif cap == "笔记检索":
            out.append(G._mk(f"搜一下关于{q}的笔记", C.ACT_TOOL, 5, [(0, q)]))
        elif cap == "时间询问":
            out.append(G._mk("现在几点了", C.ACT_TOOL, 6, []))
        elif cap == "改期":
            out.append(G._mk(f"把{t}改到{d}{tm}", C.ACT_TOOL, 0, [(0, t), (1, d), (2, tm)]))
        elif cap == "冲突":
            out.append(G._mk(f"{d}{tm}已经有{t}了，别再排", C.ACT_NOOP, -1, [(0, t), (1, d)]))
        elif cap == "组合指令":
            out.append(G._mk(f"把{t}安排在{d}{tm}并提醒我{c}", C.ACT_TOOL, 0, [(0, t), (1, d), (2, tm)]))
        elif cap == "口语":
            out.append(G._mk(f"那个，帮我把{t}安排在{d}{tm}哈", C.ACT_TOOL, 0, [(0, t), (1, d), (2, tm)]))
        elif cap == "错字":
            out.append(G._mk(f"帮我把会义安排在{d}{tm}", C.ACT_TOOL, 0, [(0, "会义"), (1, d), (2, tm)]))
        else:  # 倒装
            out.append(G._mk(f"{d}{tm}，把{t}安排一下", C.ACT_TOOL, 0, [(0, t), (1, d), (2, tm)]))
    return out


def evaluate_radar(model, cs, device, thresholds=None, per_cap=20):
    rng = random.Random(RADAR_SEED)
    values = {}
    for cap in CAPABILITIES:
        items = _items_for(cap, rng, per_cap)
        store = MemoryStore()
        scores = []
        for it in items:
            ctrl = Controller(model, cs, device, store=store, thresholds=thresholds)
            out = ctrl.step(it["text"])
            sc = score_item(out["action"], it["action"], it["text"], ctrl.env,
                            truth_vals={int(k): v for k, v in it["truth_vals"].items()})
            if cap in ("澄清", "指代"):
                scores.append(float(out["action"]["action"] == C.ACT_CLARIFY))
            else:
                scores.append(float(sc["task_success"]))
        values[cap] = sum(scores) / len(scores)
    return values


def render_svg(values, path, title="烛龙 1.0 能力雷达"):
    caps = list(values.keys())
    n = len(caps)
    cx, cy, R = 320, 320, 240
    pts, labels, grid = [], [], []
    for ring in (0.25, 0.5, 0.75, 1.0):
        rp = []
        for i in range(n):
            ang = -math.pi / 2 + 2 * math.pi * i / n
            rp.append(f"{cx + R*ring*math.cos(ang):.1f},{cy + R*ring*math.sin(ang):.1f}")
        grid.append(f'<polygon points="{" ".join(rp)}" fill="none" stroke="#ddd" stroke-width="1"/>')
    for i, cap in enumerate(caps):
        ang = -math.pi / 2 + 2 * math.pi * i / n
        v = max(0.0, min(1.0, values[cap]))
        pts.append(f"{cx + R*v*math.cos(ang):.1f},{cy + R*v*math.sin(ang):.1f}")
        lx, ly = cx + (R + 28) * math.cos(ang), cy + (R + 28) * math.sin(ang)
        anchor = "middle"
        labels.append(f'<text x="{lx:.1f}" y="{ly:.1f}" font-size="13" text-anchor="{anchor}" fill="#333">{cap} {v:.2f}</text>')
        grid.append(f'<line x1="{cx}" y1="{cy}" x2="{cx+R*math.cos(ang):.1f}" y2="{cy+R*math.sin(ang):.1f}" stroke="#eee"/>')
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="640" height="660" viewBox="0 0 640 660">
<rect width="640" height="660" fill="#fff"/>
<text x="320" y="30" font-size="18" text-anchor="middle" fill="#111">{title}</text>
{''.join(grid)}
<polygon points="{' '.join(pts)}" fill="rgba(40,120,220,0.25)" stroke="#2878dc" stroke-width="2"/>
{''.join(labels)}
</svg>'''
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(svg)
    return path
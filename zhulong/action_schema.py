# 行动 schema（§3.5）的统一表示与序列化。
# 烛龙本体并行读出该结构；R0 尺子以自回归方式生成其序列化文本（仅作测量尺 ⛔）。
from __future__ import annotations
from . import config as C


def empty_slots():
    return [dict(present=0, source=0, start=0, end=0, copy=0) for _ in range(C.N_SLOTS)]


def make_action(action: int, tool: int = -1, slots=None, stop: int = 0, clarify=None):
    return dict(action=int(action), tool=int(tool),
                slots=slots if slots is not None else empty_slots(),
                stop=int(stop), clarify=clarify or [])


def serialize(act: dict) -> str:
    # 紧凑 ASCII 序列化，供 R0 自回归生成与解析。
    parts = [f"act={act['action']}", f"tool={act['tool']}", f"stop={act['stop']}"]
    for i, s in enumerate(act["slots"]):
        if s["source"] == 1:
            parts.append(f"s{i}={s['present']}:m{s['copy']}")
        else:
            parts.append(f"s{i}={s['present']}:{s['start']}-{s['end']}")
    if act.get("clarify"):
        parts.append("cl=" + ",".join(str(x) for x in act["clarify"]))
    return " ".join(parts)


def parse(text: str) -> dict:
    act = make_action(C.ACT_NOOP)
    try:
        for tok in text.strip().split():
            if "=" not in tok:
                continue
            k, v = tok.split("=", 1)
            if k == "act":
                act["action"] = int(v)
            elif k == "tool":
                act["tool"] = int(v)
            elif k == "stop":
                act["stop"] = int(v)
            elif k == "cl":
                act["clarify"] = [int(x) for x in v.split(",") if x != ""]
            elif k.startswith("s") and k[1:].isdigit():
                i = int(k[1:])
                if not 0 <= i < C.N_SLOTS:
                    continue
                pres, val = v.split(":", 1)
                act["slots"][i]["present"] = int(pres)
                if val.startswith("m"):
                    act["slots"][i]["source"] = 1
                    act["slots"][i]["copy"] = int(val[1:])
                else:
                    a, b = val.split("-", 1)
                    act["slots"][i]["source"] = 0
                    act["slots"][i]["start"] = int(a)
                    act["slots"][i]["end"] = int(b)
    except (ValueError, IndexError):
        pass
    return act
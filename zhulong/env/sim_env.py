# 模拟环境（§3.5/§6）：7 个工具，schema 固定，程序化真值源，可自动判分。
from __future__ import annotations
import copy
from .. import config as C
from .. import spans

# 槽位语义（8 槽）：0主对象 1日期 2时间 3编号/数量 4次对象 5次日期 6次时间 7杂项
SLOT_TITLE, SLOT_DATE, SLOT_TIME, SLOT_ID = 0, 1, 2, 3

TOOL_REQUIRED = {
    "add_event": [SLOT_TITLE, SLOT_DATE, SLOT_TIME],
    "list_events": [],
    # 取消按"主对象(标题)+日期"匹配执行，编号(slot3)仅为可选快捷路径，故必需槽=标题。
    "del_event": [SLOT_TITLE],
    "set_reminder": [SLOT_TITLE, SLOT_DATE, SLOT_TIME],
    "add_note": [SLOT_TITLE],
    "search_notes": [SLOT_TITLE],
    "ask_time": [],
}


class SimEnv:
    def __init__(self, now="2026-11-11 09:00"):
        self.now = now
        self.events = {}        # id -> {title,date,time}
        self.reminders = []     # {content,date,time}
        self.notes = []         # {content}
        self._next = 1

    def clone(self):
        return copy.deepcopy(self)

    def snapshot(self):
        ev = tuple(sorted((e["title"], e["date"], e["time"]) for e in self.events.values()))
        rm = tuple(sorted((r["content"], r["date"], r["time"]) for r in self.reminders))
        nt = tuple(sorted(n["content"] for n in self.notes))
        return (ev, rm, nt)

    def execute(self, tool: str, vals: dict):
        # vals: {slot_idx: str}
        g = lambda i: vals.get(i, "")
        if tool == "add_event":
            if not (g(0) and g(1) and g(2)):
                return {"ok": False, "err": "缺字段"}, False
            # 同标题视为改期：更新既有日程而非重复添加（与数据"改期=add_event"语义一致）。
            for eid, e in self.events.items():
                if e["title"] == g(0):
                    e["date"], e["time"] = g(1), g(2)
                    return {"ok": True, "id": eid}, True
            eid = self._next; self._next += 1
            self.events[eid] = dict(title=g(0), date=g(1), time=g(2))
            return {"ok": True, "id": eid}, True
        if tool == "list_events":
            d = g(1)
            items = [e for e in self.events.values() if not d or e["date"] == d]
            return {"ok": True, "events": items}, True
        if tool == "del_event":
            key = g(3)
            hit = None
            if key.isdigit() and int(key) in self.events:
                hit = int(key)
            else:
                for eid, e in self.events.items():
                    if e["title"] == g(0) and (not g(1) or e["date"] == g(1)):
                        hit = eid; break
            if hit is None:
                return {"ok": False, "err": "未找到"}, False
            del self.events[hit]
            return {"ok": True, "id": hit}, True
        if tool == "set_reminder":
            if not (g(0) and g(1) and g(2)):
                return {"ok": False, "err": "缺字段"}, False
            self.reminders.append(dict(content=g(0), date=g(1), time=g(2)))
            return {"ok": True}, True
        if tool == "add_note":
            if not g(0):
                return {"ok": False, "err": "缺内容"}, False
            self.notes.append(dict(content=g(0)))
            return {"ok": True}, True
        if tool == "search_notes":
            q = g(0)
            hits = [n for n in self.notes if q and q in n["content"]]
            return {"ok": True, "notes": hits}, True
        if tool == "ask_time":
            return {"ok": True, "now": self.now}, True
        return {"ok": False, "err": "未知工具"}, False


def resolve_slots(act: dict, text: str, mem_cards=None) -> dict:
    # 将读出的槽位（指针/复制）解析为字符串值（禁止逐字生成 ⛔，只指针/复制）。
    vals = {}
    for i, s in enumerate(act["slots"]):
        if not s["present"]:
            continue
        if s["source"] == 1 and mem_cards:
            idx = min(s["copy"], len(mem_cards) - 1)
            vals[i] = str(mem_cards[idx].get("content", ""))
        else:
            vals[i] = spans.to_text(text, s["start"], s["end"])
    return vals


def slot_value_set(vals: dict) -> set:
    return {(i, str(v).strip()) for i, v in vals.items() if str(v).strip()}


def slot_f1(pred_vals: dict, truth_vals: dict) -> float:
    p, t = slot_value_set(pred_vals), slot_value_set(truth_vals)
    if not p and not t:
        return 1.0
    if not p or not t:
        return 0.0
    tp = len(p & t)
    prec = tp / len(p)
    rec = tp / len(t)
    return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)


def score_item(pred_act: dict, truth_act: dict, text: str, env: SimEnv,
               mem_cards=None, truth_vals: dict | None = None):
    # 自动判分：意图准确率 / 槽位 F1 / 任务成功率。
    intent_ok = (pred_act["action"] == truth_act["action"])
    if truth_act["action"] == C.ACT_TOOL:
        intent_ok = intent_ok and (pred_act["tool"] == truth_act["tool"])
    pred_vals = resolve_slots(pred_act, text, mem_cards)
    if truth_vals is None:
        truth_vals = resolve_slots(truth_act, text, mem_cards)
    f1 = slot_f1(pred_vals, truth_vals)
    # 任务成功（P0-3 修复）：必须经由正确意图，再比对执行后的环境状态。
    # 旧实现仅比快照，no-op 工具（list_events/ask_time/search_notes）不改状态，
    # 致意图全错仍判成功（K=1 意图0/任务0.65 矛盾）。意图错则任务必败。
    success = False
    if intent_ok:
        if truth_act["action"] == C.ACT_TOOL:
            e1, e2 = env.clone(), env.clone()
            e1.execute(C.TOOL_NAMES[pred_act["tool"]] if 0 <= pred_act["tool"] < 7 else "", pred_vals)
            e2.execute(C.TOOL_NAMES[truth_act["tool"]], truth_vals)
            success = (e1.snapshot() == e2.snapshot())
        else:
            success = True
    return dict(intent_ok=bool(intent_ok), slot_f1=f1, task_success=bool(success),
                pred_vals=pred_vals, truth_vals=truth_vals)
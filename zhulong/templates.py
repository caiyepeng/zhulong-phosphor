# 面向用户的中文文案（§1/§8）：由模板 + 工具产物组装，烛龙本体不做长文生成 ⛔。
from __future__ import annotations
from . import config as C

CLARIFY_FIELD = {0: "具体事项", 1: "日期", 2: "时间", 3: "编号",
                 4: "对象", 5: "日期", 6: "时间", 7: "补充信息"}


def render(action: dict, vals: dict, tool_result: dict | None = None) -> str:
    a = action["action"]
    g = lambda i: vals.get(i, "")
    if a == C.ACT_TOOL:
        tool = C.TOOL_NAMES[action["tool"]] if 0 <= action["tool"] < 7 else ""
        ok = (tool_result or {}).get("ok", False)
        if not ok:
            return f"抱歉，「{tool}」没能完成：{(tool_result or {}).get('err', '信息不足')}。"
        if tool == "add_event":
            return f"已添加日程：{g(0)}（{g(1)} {g(2)}）。"
        if tool == "list_events":
            evs = tool_result.get("events", [])
            if not evs:
                return "这一天暂无安排。"
            return "安排如下：" + "；".join(f"{e['title']} {e['date']} {e['time']}" for e in evs) + "。"
        if tool == "del_event":
            return f"已取消日程（编号 {tool_result.get('id', '')}）。"
        if tool == "set_reminder":
            return f"已设提醒：{g(1)} {g(2)} {g(0)}。"
        if tool == "add_note":
            return f"已记下：{g(0)}。"
        if tool == "search_notes":
            ns = tool_result.get("notes", [])
            return ("找到相关笔记：" + "；".join(n["content"] for n in ns) + "。") if ns else "没有找到相关笔记。"
        if tool == "ask_time":
            return f"现在是 {tool_result.get('now', '')}。"
        return "已完成。"
    if a == C.ACT_CLARIFY:
        items = action.get("clarify") or [0]
        items = items[:2]                       # 一次最多追问 2 项（§3.6）
        ask = "、".join(CLARIFY_FIELD.get(i, "信息") for i in items)
        return f"请问{ask}是什么？"
    if a == C.ACT_TEMPLATE:
        return "好的，我明白了。"
    if a == C.ACT_ORACLE:
        return "这个问题我需要再确认一下，能补充更多细节吗？"
    if a == C.ACT_END:
        return "好的，已全部完成。"
    return "好的，明白了。"
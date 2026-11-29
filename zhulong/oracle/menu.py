# 神谕菜单（§5）：向大模型升级通道，永久保留。本任务书只要求实现接口。
# 调用协议：组装 {任务摘要,相关卡片≤3,当前槽位状态,问题} → 神谕在全新对话中回答。
# ⛔ 每次全新对话，不带任何历史；⛔ 在线推理 0 次大模型调用（本模块仅离线使用）。
# v1 默认神谕：环境变量 ORACLE_API 指定的 OpenAI chat 兼容 API；无 API 时降级为模板回复+追问，不阻塞训练。
from __future__ import annotations
import os, json, urllib.request
from .. import config as C


def assemble_prompt(task_summary, cards, slot_state, question):
    cards = cards[:3]
    card_txt = "\n".join(f"- [{c.get('type','事实')}] {c.get('content','')}" for c in cards) or "（无）"
    return (f"任务摘要：{task_summary}\n相关卡片：\n{card_txt}\n"
            f"当前槽位状态：{json.dumps(slot_state, ensure_ascii=False)}\n问题：{question}")


class OracleMenu:
    def __init__(self):
        self.api = os.environ.get("ORACLE_API", "").strip()
        self.key = os.environ.get("ORACLE_API_KEY", "").strip()
        self.model = os.environ.get("ORACLE_MODEL", "gpt-4o-mini")
        self.calls = 0
        self.fallbacks = 0

    def available(self):
        return bool(self.api)

    def ask(self, tier: str, task_summary, cards, slot_state, question):
        # ⛔ 全新对话：仅一条 user 消息，无任何历史。
        prompt = assemble_prompt(task_summary, cards, slot_state, question)
        self.calls += 1
        if not self.available():
            self.fallbacks += 1
            return dict(tier=tier, ok=False, fallback=True,
                        answer=self._fallback(question), prompt=prompt)
        try:
            body = json.dumps(dict(model=self.model,
                                   messages=[dict(role="user", content=prompt)],
                                   temperature=0.2)).encode("utf-8")
            req = urllib.request.Request(self.api.rstrip("/") + "/chat/completions",
                                         data=body, method="POST")
            req.add_header("Content-Type", "application/json")
            if self.key:
                req.add_header("Authorization", f"Bearer {self.key}")
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            answer = data["choices"][0]["message"]["content"]
            return dict(tier=tier, ok=True, fallback=False, answer=answer, prompt=prompt)
        except Exception as e:
            self.fallbacks += 1
            return dict(tier=tier, ok=False, fallback=True,
                        answer=self._fallback(question), prompt=prompt, err=str(e))

    @staticmethod
    def _fallback(question):
        # 无 API 降级：模板回复 + 追问（不阻塞训练 ⛔）。
        return f"（神谕离线降级）关于「{question}」，建议补充更多信息后再处理。"

    @staticmethod
    def select_tier(gap_type: str, high_entropy: bool):
        # 知识类缺口选 R1–R3，推理类卡壳选 R4–R6，K=20 仍高熵 → R7（§3.6）。
        if high_entropy:
            return "R7"
        return {"knowledge": "R2", "reasoning": "R5"}.get(gap_type, "R3")
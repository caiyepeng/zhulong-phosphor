# 整理环（§4，闲时/每20轮）：从 L2 抽 3–10 条相关流水 → 规则打包提示词
# → 调用教师大模型（⛔ 每次全新对话）→ 候选卡片 → 审核头（烛龙自身二分类头，阈值0.6）
# 否决不合格卡片 → 写入 L3。学习版打包属 v2；v1 为规则打包。
from __future__ import annotations
import json
import torch
from .. import config as C
from ..charset import Charset
from ..oracle.menu import OracleMenu


class Consolidator:
    def __init__(self, model, store, charset: Charset, device, oracle: OracleMenu | None = None):
        self.model = model
        self.store = store
        self.cs = charset
        self.device = device
        self.oracle = oracle or OracleMenu()

    def select_records(self, fingerprint, k=6):
        # 检索 + 显著轮选择（含笔记/事实/最近轮）。
        rel = self.store.l2.search(fingerprint, top_k=k)
        recs = [r for _, r in rel]
        if len(recs) < 3:
            recs = self.store.l2.records[-k:]
        return recs[:10]

    @staticmethod
    def pack(records):
        # v1 规则打包：固定格式（检索 + 显著轮选择 + 固定格式）。
        lines = [f"{i+1}. {r.get('raw_text','')}" for i, r in enumerate(records)]
        return ("请从以下用户流水中提炼稳定的事实/偏好/结论/教训，"
                "每条输出 JSON：{\"type\":\"事实|偏好|结论|教训\",\"content\":\"...\"}。\n"
                + "\n".join(lines))

    def propose_cards(self, records):
        prompt = self.pack(records)
        if self.oracle.available():
            res = self.oracle.ask("R6", "记忆整理", [], {}, prompt)
            cards = self._parse_cards(res.get("answer", ""))
            if cards:
                return cards
        # 无 API 或解析失败：规则提炼（不阻塞 ⛔）。
        cards = []
        for r in records:
            txt = r.get("raw_text", "")
            if txt.startswith("记住：") or "笔记" in txt:
                content = txt.replace("记住：", "").replace("记一条笔记：", "").strip()
                if content:
                    cards.append(dict(type="事实", content=content))
        return cards[:5]

    @staticmethod
    def _parse_cards(text):
        cards = []
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("{") and "content" in line:
                try:
                    o = json.loads(line)
                    if o.get("content"):
                        cards.append(dict(type=o.get("type", "事实"), content=o["content"]))
                except json.JSONDecodeError:
                    continue
        return cards

    @torch.no_grad()
    def audit(self, content):
        # 审核头：烛龙自身二分类头，阈值 0.6（§4）。
        self.model.eval()
        ids = torch.tensor([self.cs.encode(content)], dtype=torch.long, device=self.device)
        res = self.model(ids)
        prob = res["out"]["audit"].softmax(dim=-1)[0, 1].item()
        return prob, prob >= C.AUDIT_THRESHOLD

    def run(self, fingerprint):
        recs = self.select_records(fingerprint)
        if not recs:
            return []
        candidates = self.propose_cards(recs)
        accepted = []
        for card in candidates:
            fp = self._card_fp(card["content"])
            prob, ok = self.audit(card["content"])
            if ok:
                rec = self.store.l3.add_card(card["type"], card["content"], fp)
                accepted.append(rec)
        return accepted

    @torch.no_grad()
    def _card_fp(self, content):
        ids = torch.tensor([self.cs.encode(content)], dtype=torch.long, device=self.device)
        res = self.model(ids)
        return res["fingerprint"].cpu().numpy()[0]
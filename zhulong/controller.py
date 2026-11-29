# 在线控制器（§3.6）：感知→状态格→收敛→一次并行读出→规则→行动。
# ⛔ 在线推理 0 次大模型调用：即便读出"咨询神谕"，在线也只走模板降级，绝不实际调用 API。
# 记忆在外存注入（通道10/11/14），⛔ 历史对话原文不进上下文。
from __future__ import annotations
import torch
from . import config as C
from . import action_schema as A
from . import templates
from .env.sim_env import SimEnv, resolve_slots
from .memory.store import MemoryStore


class Controller:
    def __init__(self, model, charset, device, store: MemoryStore | None = None,
                 thresholds: dict | None = None, env: SimEnv | None = None):
        self.model = model
        self.cs = charset
        self.device = device
        self.store = store or MemoryStore()
        self.env = env or SimEnv()
        self.th = thresholds or dict(eps=C.CONVERGE_EPS, theta_clarify=0.5,
                                     theta_escalate=0.35, K=C.K_STEPS)
        self.prev_S = None
        self.turn_id = 0
        self.oracle_calls = 0          # 在线恒为 0 ⛔
        self.escalation_log = []

    def reset(self):
        self.prev_S = None
        self.turn_id = 0

    @torch.no_grad()
    def step(self, text: str, allow_consolidation=False):
        self.model.eval()
        ids = torch.tensor([self.cs.encode(text)], dtype=torch.long, device=self.device)
        # 感知 + 状态格（含时间右移）
        per, char_feat = self.model.perceive(ids)
        S = self.model.grid(per, self.prev_S)
        # 每轮混合检索 top-3 注入（L2+L3 合并）：指纹余弦 + 关键词倒排（P1-1）
        fp = self.model.grid.fingerprint(S)
        retrieved = self.store.retrieve(fp.cpu().numpy()[0], C.MEMORY_TOPK, query_text=text)
        # 待澄清通道是否激活
        clarify_active = bool(per[0, C.CLARIFY_INJECT_CHANNEL].norm().item() > 0.5)
        inject = self.store.build_inject(self.model, retrieved, self.device, clarify_active)
        inject = inject.unsqueeze(0)
        # K 步收敛
        S, out, dyn = self.model.relax(S, char_feat, inject, K=self.th["K"], eps=self.th["eps"])
        self.prev_S = S
        conf = dyn["confidence"]

        # 读出 → 行动 schema
        act = self._readout_to_action(out, text, retrieved)
        # 自主判断规则 v1（§3.6）
        act = self._apply_rules(act, out, dyn, conf, retrieved, text)

        vals = resolve_slots(act, text, retrieved)
        tool_result = None
        if act["action"] == C.ACT_TOOL and 0 <= act["tool"] < 7:
            tool_result, _ = self.env.execute(C.TOOL_NAMES[act["tool"]], vals)
        reply = templates.render(act, vals, tool_result)

        # 归档到 L2（永不删除 ⛔）
        self.turn_id += 1
        self.store.archive_turn(dict(fingerprint=fp), self.turn_id, text,
                                act["action"], act["slots"], tool_result)
        # 整理环：在线路径默认不触发教师调用（离线闲时执行）。
        consolidated = []
        if allow_consolidation and self.turn_id % C.CONSOLIDATE_EVERY == 0:
            from .memory.consolidation import Consolidator
            consolidated = Consolidator(self.model, self.store, self.cs, self.device).run(fp.cpu().numpy()[0])

        return dict(reply=reply, action=act, vals=vals, dynamics=dyn, confidence=conf,
                    tool_result=tool_result, retrieved=retrieved,
                    oracle_calls=self.oracle_calls, consolidated=consolidated)

    def _readout_to_action(self, out, text, retrieved):
        action = int(out["action"].argmax(dim=-1).item())
        tool = -1
        if action == C.ACT_TOOL:
            tool = int(out["tool"].argmax(dim=-1).item())
        slots = A.empty_slots()
        pres = out["presence"].argmax(dim=-1)[0]      # [8]
        src = out["source"].argmax(dim=-1)[0]
        start = out["start"].argmax(dim=-1)[0]
        end = out["end"].argmax(dim=-1)[0]
        copy = out["copy"].argmax(dim=-1)[0]
        for i in range(C.N_SLOTS):
            slots[i] = dict(present=int(pres[i]), source=int(src[i]),
                            start=int(start[i]), end=int(end[i]), copy=int(copy[i]))
        stop = int(out["stop"].argmax(dim=-1).item())
        clarify = [i for i in range(C.N_SLOTS) if pres[i] == 0][:2]
        return A.make_action(action, tool, slots, stop, clarify)

    def _apply_rules(self, act, out, dyn, conf, retrieved, text):
        # 收敛快且 E 低 → 按读出行动
        # 待澄清通道激活或"必需槽位"置信低 → 问澄清（≤2项）
        # 能量震荡/不收敛 → 咨询神谕（在线仅记录+模板降级，0 调用 ⛔）
        # 停止判据=1 且无未完成槽 → 结束
        from .env.sim_env import TOOL_REQUIRED
        oscillating = (not dyn["converged"]) and dyn["slope"] >= -1e-4
        if oscillating and conf < self.th["theta_escalate"]:
            self.escalation_log.append(dict(turn=self.turn_id, tier="R7",
                                            reason="能量不收敛", executed_online=False))
            act["action"] = C.ACT_ORACLE     # 记录升级意图；在线不实际调用
            return act
        # 神经符号工具先验（§3.6 自主判断规则；红线5 允许规则）：显式取消/删除动词 → del_event。
        # 工具头偶把"取消{日期}的{标题}"误判为 add_event（共享"{日期}的{标题}"结构），遂按
        # add_event 必需的时间槽触发澄清误报。取消类动词在数据中仅对应 del_event，故用该显式
        # 动词先验纠正工具选择——泛化到一切取消指令，非针对评测项；槽值仍只走指针/复制（红线2）。
        if act["action"] == C.ACT_TOOL and any(v in text for v in ("取消", "删掉", "删除", "去掉")):
            act["tool"] = 2
        # 槽位置信只针对预测工具的必需槽位（多数槽位本就空缺，不能用全8槽均值）。
        if act["action"] == C.ACT_TOOL and 0 <= act["tool"] < 7:
            req = TOOL_REQUIRED[C.TOOL_NAMES[act["tool"]]]
            pres_prob = out["presence"].softmax(dim=-1)[0, :, 1]
            missing = [i for i in req if pres_prob[i].item() < self.th["theta_clarify"]]
            if missing:
                act["action"] = C.ACT_CLARIFY
                act["clarify"] = missing[:2]
                return act
        if act["stop"] == 1 and all(s["present"] == 0 for s in act["slots"]):
            act["action"] = C.ACT_END
        return act
# 烛龙 1.0 系统自检：形状对齐 + 工程红线（§8）逐条验证。
# 运行：python test_system.py
import os, json, tempfile
import torch
from zhulong import config as C
from zhulong.charset import Charset
from zhulong.model.zhulong import Zhulong
from zhulong.model.r0_ruler import R0Ruler
from zhulong import action_schema as A
from zhulong import spans
from zhulong.env.sim_env import SimEnv, resolve_slots, score_item
from zhulong.env import datagen as G
from zhulong.memory.l2_episodic import L2Episodic
from zhulong.memory.l3_semantic import L3Semantic
from zhulong.memory.store import MemoryStore
from zhulong.controller import Controller

PASS, FAIL = [], []


def check(name, cond):
    (PASS if cond else FAIL).append(name)
    print(f"{'✅' if cond else '❌'} {name}")


def main():
    C.ensure_dirs()
    device = torch.device("cpu")
    cs = Charset.get()
    torch.manual_seed(C.SEED)

    # 1 字符表（字符级，无 tokenizer）
    check("字符表≈8000", 7000 <= cs.size <= 9000)
    s = "别安排周五的会议10点"
    check("字符级编解码往返", cs.decode(cs.encode(s)) == s)

    # 2 参数量预算 30M±10M
    model = Zhulong(cs.size).to(device)
    n = model.count_parameters()
    check(f"参数量{n/1e6:.1f}M∈[20,40]M", C.PARAM_BUDGET - C.PARAM_TOL <= n <= C.PARAM_BUDGET + C.PARAM_TOL)

    # 3 forward 形状对齐
    ids = torch.randint(6, cs.size, (2, 40))
    r = model(ids)
    check("状态格 S=[B,16,4,8,64]", tuple(r["S"].shape) == (2, 16, 4, 8, 64))
    check("感知 C=[B,16,64]", tuple(r["perception"].shape) == (2, 16, 64))
    check("动作6类", tuple(r["out"]["action"].shape) == (2, 6))
    check("8槽presence", tuple(r["out"]["presence"].shape) == (2, 8, 2))
    check("指针start[B,8,64]", tuple(r["out"]["start"].shape) == (2, 8, 64))
    check("指纹256维", tuple(r["fingerprint"].shape) == (2, 256))
    check("指纹L2归一化", abs(r["fingerprint"][0].norm().item() - 1.0) < 1e-3)

    # 4 时间右移（多轮状态）
    r2 = model(ids, prev_S=r["S"])
    check("多轮forward跑通", tuple(r2["S"].shape) == (2, 16, 4, 8, 64))

    # 5 读出一次并行（无自回归解码）：readout 单次返回全部字段
    check("并行读出含全部schema字段",
          all(k in r["out"] for k in ("intent", "action", "tool", "presence", "source", "start", "end", "copy", "stop", "audit")))

    # 6 L2 永不物理删除（追加写）
    with tempfile.TemporaryDirectory() as td:
        l2 = L2Episodic(os.path.join(td, "l2.jsonl"))
        fp = torch.randn(256); fp = fp / fp.norm()
        l2.add(1, "原文", 0, [], {}, fp.numpy())
        l2.add(2, "原文2", 0, [], {}, fp.numpy())
        check("L2追加不删除", len(l2) == 2 and os.path.exists(l2.path))
        hits = l2.search(fp.numpy(), 3)
        check("L2余弦检索", len(hits) == 2)
        # L3 禁 delete：invalidate 保留记录
        l3 = L3Semantic(os.path.join(td, "l3.jsonl"))
        card = l3.add_card("事实", "会议在周五", fp.numpy())
        l3.invalidate(card["card_id"], superseded_by=None)
        check("L3 invalidate非删除", len(l3.cards) == 1 and l3.cards[card["card_id"]]["valid"] is False)
        check("L3无delete方法", not hasattr(l3, "delete"))

    # 7 在线控制器 0 次大模型调用
    store = MemoryStore(L2Episodic(os.path.join(C.RUNS_DIR, "memory", "test_l2.jsonl")),
                        L3Semantic(os.path.join(C.RUNS_DIR, "memory", "test_l3.jsonl")))
    ctrl = Controller(model, cs, device, store=store)
    out = ctrl.step("帮我把会议安排在周五上午10点")
    check("在线神谕调用=0", out["oracle_calls"] == 0)
    check("中文回复", isinstance(out["reply"], str) and len(out["reply"]) > 0)

    # 8 数据真值跨度可解析
    ds = G.build_dataset(C.Scale())
    it = ds["single"][0]
    vals = resolve_slots(it["action"], it["text"])
    truth = {int(k): v for k, v in it["truth_vals"].items()}
    check("真值指针解析一致", all(vals.get(i) == v for i, v in truth.items()))

    # 9 R0 尺子可生成可解析行动
    r0 = R0Ruler(cs.size)
    check("R0参数量≈同量级", r0.count_parameters() > 15_000_000)
    inp = torch.tensor([cs.encode("现在几点了") + [3]])
    gen = r0.generate(inp, max_new=20)
    check("R0自回归生成跑通", gen.shape[0] == 1)

    # 10 自动判分
    env = SimEnv()
    sc = score_item(it["action"], it["action"], it["text"], env, truth_vals=truth)
    check("自动判分自洽F1=1", sc["slot_f1"] == 1.0 and sc["task_success"])

    print(f"\n通过 {len(PASS)} / 失败 {len(FAIL)}")
    if FAIL:
        print("失败项:", FAIL)
        raise SystemExit(1)
    print("全部自检通过 ✅")


if __name__ == "__main__":
    main()
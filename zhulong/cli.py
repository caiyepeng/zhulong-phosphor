# 烛龙 1.0 命令行入口（复现命令，§9/§11）。
# 用法示例：
#   python -m zhulong.cli all --scale demo     # 端到端真实运行（缩减步数）
#   python -m zhulong.cli all --scale full     # 规格全量（200k+100k步，需GPU）
#   python -m zhulong.cli chat --ckpt runs/checkpoints/zhulong_1.0.pt
from __future__ import annotations
import os, argparse, json, time
import torch
from . import config as C
from .charset import Charset
from .model.zhulong import Zhulong
from .model.r0_ruler import R0Ruler
from .env import datagen as G
from .train import trainer as T
from .train.stage_a import run_stage_a
from .train.stage_b import run_stage_b
from .train.stage_c import run_stage_c, k_curve
from .eval import bench as B
from .eval import radar as R
from .eval import r0_eval as RE
from .eval.report import generate_report


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cmd_charset(args):
    C.ensure_dirs()
    cs = Charset.get()
    print(f"字符表大小={cs.size}")


def cmd_data(args):
    C.ensure_dirs()
    scale = C.Scale.from_name(args.scale)
    ds = G.build_dataset(scale)
    print("数据规模:", G.save_dataset(ds))


def cmd_forward(args):
    C.ensure_dirs()
    cs = Charset.get()
    torch.manual_seed(C.SEED)
    model = Zhulong(cs.size).to(get_device())
    n = model.count_parameters()
    print(f"参数量={n/1e6:.2f}M（预算30M±10M）")
    ids = torch.randint(6, cs.size, (2, 40), device=get_device())
    res = model(ids)
    print("S", tuple(res["S"].shape), "action", tuple(res["out"]["action"].shape),
          "fp", tuple(res["fingerprint"].shape), "dyn", res["dynamics"]["steps_used"])


def _load_ds(args):
    scale = C.Scale.from_name(args.scale)
    if os.path.exists(os.path.join(C.DATA_DIR, "single.jsonl")):
        ds = dict(single=[json.loads(l) for l in open(os.path.join(C.DATA_DIR, "single.jsonl"), encoding="utf-8")],
                  clarify=[json.loads(l) for l in open(os.path.join(C.DATA_DIR, "clarify.jsonl"), encoding="utf-8")],
                  adversarial=[json.loads(l) for l in open(os.path.join(C.DATA_DIR, "adversarial.jsonl"), encoding="utf-8")],
                  rewrites=json.load(open(os.path.join(C.DATA_DIR, "rewrites.json"), encoding="utf-8")),
                  long=json.load(open(os.path.join(C.DATA_DIR, "long.json"), encoding="utf-8")))
        return ds, scale
    ds = G.build_dataset(scale)
    G.save_dataset(ds)
    return ds, scale


def _archive_memory():
    # 复现性：每次全新运行从空记忆起步；旧记忆整体归档保留（⛔ 永不物理删除）。
    mem_dir = os.path.join(C.RUNS_DIR, "memory")
    files = [f for f in ("l2_episodic.jsonl", "l3_semantic.jsonl")
             if os.path.exists(os.path.join(mem_dir, f))]
    if not files:
        return
    arch = os.path.join(mem_dir, f"archive_{int(time.time())}")
    os.makedirs(arch, exist_ok=True)
    for f in files:
        os.replace(os.path.join(mem_dir, f), os.path.join(arch, f))
    print(f"旧记忆已归档（保留不删除）: {arch}")


def cmd_all(args):
    C.ensure_dirs()
    _archive_memory()
    device = get_device()
    cs = Charset.get()
    torch.manual_seed(C.SEED)
    ds, scale = _load_ds(args)
    logger = T.JsonlLogger(os.path.join(C.LOG_DIR, f"train_{scale.name}.jsonl"))
    print(f"设备={device} 规模={scale.name}")

    model = Zhulong(cs.size).to(device)
    print(f"参数量={model.count_parameters()/1e6:.2f}M")
    t0 = time.time()
    model, _ = run_stage_a(model, ds, cs, device, scale.stage_a_steps, scale.batch_size, logger)
    model, _ = run_stage_b(model, ds, cs, device, scale.stage_b_steps, scale.batch_size, logger)
    T.save_checkpoint(model, os.path.join(C.CKPT_DIR, "zhulong_after_B.pt"))
    thresholds = run_stage_c(model, ds, cs, device, logger)
    model.conf_a.fill_(thresholds["conf_a"]); model.conf_b.fill_(thresholds["conf_b"])

    bench = B.build_bench()
    print("评测 ZhulongBench-v1 ...")
    zl_metrics, _ = B.evaluate(model, cs, device, bench, thresholds, long_turns=500)
    kc = k_curve(model, cs, device, ds["single"][:40])
    print("能力雷达 ...")
    radar_vals = R.evaluate_radar(model, cs, device, thresholds, per_cap=scale.radar_per_cap)
    R.render_svg(radar_vals, os.path.join(C.REPORT_DIR, "radar.svg"))

    print("训练 R0 尺子（同数据）...")
    r0 = R0Ruler(cs.size).to(device)
    print(f"R0 参数量={r0.count_parameters()/1e6:.2f}M")
    r0, _ = RE.train_r0(r0, ds, cs, device, scale.r0_steps, scale.batch_size, logger)
    r0_metrics = RE.evaluate_r0(r0, cs, device, bench)
    T.save_checkpoint(r0, os.path.join(C.CKPT_DIR, "r0_ruler.pt"))

    ckpt = T.save_checkpoint(model, os.path.join(C.CKPT_DIR, "zhulong_1.0.pt"),
                             extra=dict(thresholds=thresholds, scale=scale.name))
    report_path, passed, wins = generate_report(
        zl_metrics, r0_metrics, radar_vals, kc, thresholds, model.count_parameters(),
        scale.name, extra=f"- 训练耗时：{time.time()-t0:.1f}s\n- checkpoint：`{ckpt}`")
    logger.log(stage="done", passed=passed, wins=wins, ckpt=ckpt)
    logger.close()
    print(f"\n通关 {wins}/6 → {'✅' if passed else '❌'}")
    print(f"报告: {report_path}")
    print(f"checkpoint: {ckpt}")


def cmd_chat(args):
    device = get_device()
    cs = Charset.get()
    model = Zhulong(cs.size).to(device)
    ck = T.load_checkpoint(model, args.ckpt, device)
    th = ck.get("thresholds")
    from .controller import Controller
    ctrl = Controller(model, cs, device, thresholds=th)
    print(f"{C.MODEL_NAME} 已加载（在线0次大模型调用）。输入 quit 退出。")
    while True:
        try:
            text = input("你> ").strip()
        except EOFError:
            break
        if text in ("quit", "exit"):
            break
        if not text:
            continue
        out = ctrl.step(text)
        print(f"烛龙> {out['reply']}  [动作={C.ACTION_NAMES[out['action']['action']]} "
              f"置信={out['confidence']:.2f} 步数={out['dynamics']['steps_used']}]")


def main():
    p = argparse.ArgumentParser(prog="zhulong", description=C.MODEL_NAME)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("charset", "data", "forward", "all"):
        sp = sub.add_parser(name)
        sp.add_argument("--scale", default="demo", choices=["demo", "full"])
    sp = sub.add_parser("chat")
    sp.add_argument("--ckpt", default=os.path.join(C.CKPT_DIR, "zhulong_1.0.pt"))
    args = p.parse_args()
    dict(charset=cmd_charset, data=cmd_data, forward=cmd_forward,
         all=cmd_all, chat=cmd_chat)[args.cmd](args)


if __name__ == "__main__":
    main()
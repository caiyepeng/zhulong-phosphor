# 烛龙 Zhulong (Phosphor) 1.0 · 全局配置与红线常量
# 所有规格参数集中于此；红线（⛔）以注释标出，代码不得违反。
from __future__ import annotations
import os
from dataclasses import dataclass, field, asdict

# ---- 名字与版本（§2）----
MODEL_NAME = "烛龙 Zhulong (Phosphor) 1.0"
VERSION = "1.0"

# ---- 字符表（§3.1，字符级，无 tokenizer ⛔）----
TARGET_HANZI = 8000          # 约 8000 高频汉字
CHAR_EMB = 128               # 字嵌入 128 维

# ---- 感知器（§3.2）----
CONV_WIDTH = 1024            # 门控卷积隐藏宽度（用于凑足参数预算 ~30M，可微调 §10）
CONV_LAYERS = 4              # 4 层
CONV_KERNELS = (3, 5, 3, 5)  # k=3/5 交替
PERCEIVE_LEN = 64            # 下采样至长度 64 的字符特征序列
N_CHANNELS = 16              # 语义通道总数固定 16 ⛔
CHANNEL_DIM = 64             # 每条通道查询 64 维
CROSS_ATTN_LAYERS = 2        # 2 层交叉注意力（全系统唯一交叉注意力，规模必须小）
CROSS_ATTN_HEADS = 4

# ---- 状态格 L1（§3.3）----
N_LAYERS = 4                 # 抽象层：字面→词组→意图→目标
N_SLICES = 8                 # 时间切片
CELL_DIM = 64                # 每格 64 维
# S ∈ R^{16×4×8×64} ≈ 3.3 万向量维

# ---- 收敛（§3.4）----
K_STEPS = 6                  # v1 默认 K=6
K_EVAL_CURVE = (1, 3, 6, 12, 20)  # 评测须给出 K 曲线
CONV3D_KERNEL = 3            # 3×3×3 深度可分离 3D 卷积
MLP_HIDDEN = 128             # 共享双层 MLP 64→128→64
ENERGY_DELTA_WEIGHT = 0.1    # E = 读出头熵加权和 + 0.1·‖Δ‖
ENERGY_MONO_WEIGHT = 0.15    # P0-2：能量单调不增正则权重（训练超参，非冻结阈值）
CONVERGE_EPS = 1e-3          # ΔE < ε 连续 2 步判收敛（阶段 C 校准后冻结）
CONVERGE_PATIENCE = 2
CONTRACT_GATE_INIT = -1.0    # P0-2：收缩门控 logit 初值 → γ=sigmoid(-1)≈0.27<1

# ---- 读出（§3.5，一次并行，无解码循环 ⛔）----
N_ACTIONS = 6                # 调工具/问澄清/模板回复/咨询神谕/结束/无操作
N_SLOTS = 8                  # 参数槽 ×8
INTENT_DIM = 64              # 意图摘要向量 64 维
AUDIT_THRESHOLD = 0.6        # 整理环审核头阈值（§4）

# ---- 记忆（§4）----
FINGERPRINT_DIM = 256        # 状态格均值池化 256 维，L2 归一化
MEMORY_TOPK = 3              # 每轮余弦 top-3 注入
MEMORY_KEYWORD_WEIGHT = 1.5  # P1-1：混合检索关键词倒排得分权重（自研，无外部模型）
CONSOLIDATE_EVERY = 20       # 整理环：闲时/每 20 轮
L2_INJECT_CHANNELS = (10, 11)  # 相关记忆注入位
CLARIFY_INJECT_CHANNEL = 14    # 待澄清注入位

# ---- 通道语义清单（§3.2，语义不硬编码，靠训练分化；注入位对齐 §4）----
CHANNEL_NAMES = [
    "主题", "实体-人", "实体-时间", "动作", "数量", "语气", "否定", "条件",
    "优先级", "情绪", "相关记忆A", "相关记忆B", "指代", "完成判据", "待澄清", "杂项",
]

# ---- 动作类型（§3.5）----
ACTION_NAMES = ["调工具", "问澄清", "模板回复", "咨询神谕", "结束", "无操作"]
ACT_TOOL, ACT_CLARIFY, ACT_TEMPLATE, ACT_ORACLE, ACT_END, ACT_NOOP = range(6)

# ---- 工具集 v1（§3.5，共 7 个，schema 固定）----
TOOL_NAMES = ["add_event", "list_events", "del_event", "set_reminder",
              "add_note", "search_notes", "ask_time"]

# ---- 神谕梯队（§5）----
ORACLE_TIERS = {
    "R1": "≤1B (Qwen3-0.6B 等)",
    "R2": "1–2B", "R3": "3–4B", "R4": "7–9B",
    "R5": "12–20B", "R6": "26–35B (Qwen3-32B 等)", "R7": "旗舰 API",
}

# ---- 训练（§6）----
PARAM_BUDGET = 30_000_000    # 全模型 30M ± 10M
PARAM_TOL = 10_000_000
LR = 3e-4                    # AdamW lr 3e-4 余弦退火
WEIGHT_DECAY = 0.01
BATCH_SIZE = 256
TRIPLET_MARGIN = 0.2         # 跨措辞指纹不变 triplet margin 0.2
MASK_CHANNELS = 3            # 跨通道掩码重建：随机遮 3 通道
SEED = 20261111

# ---- 数据规模（§6，全量目标；SCALE 用于本机可跑通的真实缩减运行）----
FULL_DATA = dict(dialogues=50000, rewrites=5, clarify=5000,
                 adversarial=2000, long_dialogues=200, long_turns=(300, 500))
FULL_STEPS = dict(stage_a=200000, stage_b=100000)


@dataclass
class Scale:
    """运行规模旋钮。full=规格全量；demo=本机真实端到端缩减运行（诚实汇报）。
    缩减仅影响步数/数据量，不改变架构、目标函数、红线与判据。"""
    name: str = "demo"
    dialogues: int = 4000
    clarify: int = 600
    adversarial: int = 400
    long_dialogues: int = 12
    long_turns: tuple = (60, 120)
    stage_a_steps: int = 250
    stage_b_steps: int = 500
    batch_size: int = 32
    bench_items: int = 500          # ZhulongBench-v1 固定 500 题（判据冻结，不缩减）
    radar_per_cap: int = 20         # 雷达每项 20 题（冻结）
    # P0-1：R0 公平预算 = 烛龙 A+B 总步数（旧值 120 仅为烛龙 1/6，致尺子严重欠训失真）。
    r0_steps: int = 750

    @classmethod
    def full(cls):
        return cls(name="full", dialogues=50000, clarify=5000, adversarial=2000,
                   long_dialogues=200, long_turns=(300, 500),
                   stage_a_steps=200000, stage_b_steps=100000,
                   batch_size=256, r0_steps=100000)

    @classmethod
    def from_name(cls, name: str):
        return cls.full() if name == "full" else cls()


# ---- 路径 ----
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
RUNS_DIR = os.path.join(ROOT, "runs")
CKPT_DIR = os.path.join(RUNS_DIR, "checkpoints")
LOG_DIR = os.path.join(RUNS_DIR, "logs")
REPORT_DIR = os.path.join(RUNS_DIR, "report")

# ---- 红线自查清单（§8，交付前逐条核对）----
RED_LINES = [
    "无任何预训练权重/预训练tokenizer/外部embedding，一切从零训练",
    "本体无自回归解码：读出一次并行，槽位值只允许指针/复制",
    "记忆永不物理删除；历史对话原文不进上下文",
    "教师调用一律全新对话；在线推理0次大模型调用",
    "仅用 PyTorch/NumPy/faiss、卷积/门控/小规模注意力、模板与规则",
    "评测集与阈值冻结后不得为通关回改",
    "面向用户文案全部中文；代码注释中文优先",
    "诚实汇报：跑输尺子的指标如实写进报告",
]


def ensure_dirs():
    for d in (DATA_DIR, RUNS_DIR, CKPT_DIR, LOG_DIR, REPORT_DIR):
        os.makedirs(d, exist_ok=True)


def snapshot() -> dict:
    d = dict(
        model_name=MODEL_NAME, version=VERSION, char_emb=CHAR_EMB,
        conv_width=CONV_WIDTH, conv_layers=CONV_LAYERS, perceive_len=PERCEIVE_LEN,
        n_channels=N_CHANNELS, channel_dim=CHANNEL_DIM, n_layers=N_LAYERS,
        n_slices=N_SLICES, cell_dim=CELL_DIM, k_steps=K_STEPS,
        n_actions=N_ACTIONS, n_slots=N_SLOTS, fingerprint_dim=FINGERPRINT_DIM,
        lr=LR, batch_size=BATCH_SIZE, triplet_margin=TRIPLET_MARGIN,
        param_budget=PARAM_BUDGET, param_tol=PARAM_TOL, seed=SEED,
    )
    return d
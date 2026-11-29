# 数据生成管道（§6）：模拟环境为真值源。
# a) 日程/提醒/速记对话（多轮改期/取消/冲突/组合） b) 每意图×5改写（对比学习）
# c) 应澄清（缺时间/缺对象/歧义） d) 对抗（否定/数字混写/指代） e) 长对话（专测记忆）
from __future__ import annotations
import os, json, random
from .. import config as C
from .. import action_schema as A
from .. import spans
from .sim_env import SimEnv, SLOT_TITLE, SLOT_DATE, SLOT_TIME, SLOT_ID

TITLES = ["会议", "牙医", "健身", "项目评审", "家长会", "体检", "面试", "聚餐",
          "周会", "培训", "复诊", "答辩", "团建", "讲座", "考试"]
DATES = ["周一", "周二", "周三", "周四", "周五", "明天", "后天", "下周一",
         "11月12日", "11月15日", "三号", "周六", "周日"]
TIMES = ["上午10点", "下午3点", "晚上8点", "10:00", "14点半", "早上9点",
         "中午12点", "下午2点", "晚上7点半", "上午11点"]
CONTENTS = ["买牛奶", "交报告", "取快递", "订机票", "还书", "缴费", "打印材料",
            "预约餐厅", "寄合同", "备份数据"]
QUERIES = ["报销", "机票", "会议", "报告", "快递"]


def _find(text, val):
    i = text.find(val)
    return (i, i + len(val) - 1) if i >= 0 else (0, 0)


def _slots_from_fields(text, fields):
    # 槽位指针统一用 64 字符特征网格坐标（§3.5）；真值=该指针解析出的子串，自洽。
    slots = A.empty_slots()
    vals = {}
    L = len(text)
    for idx, val in fields:
        s, e = _find(text, val)
        gs, ge = spans.to_grid(L, s, e)
        slots[idx] = dict(present=1, source=0, start=gs, end=ge, copy=0)
        vals[idx] = spans.to_text(text, gs, ge)
    return slots, vals


def _mk(text, action, tool=-1, fields=(), stop=0, clarify=None, category="single", extra=None):
    slots, vals = _slots_from_fields(text, fields)
    act = A.make_action(action, tool, slots, stop, clarify)
    item = dict(text=text, action=act, truth_vals={str(k): v for k, v in vals.items()},
                category=category)
    if extra:
        item.update(extra)
    return item


def gen_single(rng, n):
    out = []
    for _ in range(n):
        kind = rng.randrange(7)
        t, d, tm = rng.choice(TITLES), rng.choice(DATES), rng.choice(TIMES)
        c, q = rng.choice(CONTENTS), rng.choice(QUERIES)
        if kind == 0:
            text = rng.choice([f"帮我把{t}安排在{d}{tm}", f"添加一个{d}{tm}的{t}",
                               f"记一下{d}{tm}要{t}", f"新建日程：{t}，{d}{tm}"])
            out.append(_mk(text, C.ACT_TOOL, 0, [(0, t), (1, d), (2, tm)]))
        elif kind == 1:
            text = rng.choice([f"看看{d}有什么安排", f"列出{d}的日程", f"{d}有哪些事"])
            out.append(_mk(text, C.ACT_TOOL, 1, [(1, d)]))
        elif kind == 2:
            text = rng.choice([f"取消{d}的{t}", f"删掉{d}{t}", f"把{d}的{t}去掉"])
            out.append(_mk(text, C.ACT_TOOL, 2, [(0, t), (1, d)]))
        elif kind == 3:
            text = rng.choice([f"提醒我{d}{tm}{c}", f"设个提醒：{d}{tm}{c}",
                               f"{d}{tm}记得{c}"])
            out.append(_mk(text, C.ACT_TOOL, 3, [(0, c), (1, d), (2, tm)]))
        elif kind == 4:
            text = rng.choice([f"记一条笔记：{c}", f"速记{c}", f"帮我记下{c}"])
            out.append(_mk(text, C.ACT_TOOL, 4, [(0, c)]))
        elif kind == 5:
            text = rng.choice([f"搜一下关于{q}的笔记", f"查找笔记{q}", f"找找{q}相关的记录"])
            out.append(_mk(text, C.ACT_TOOL, 5, [(0, q)]))
        else:
            text = rng.choice(["现在几点了", "几点了", "当前时间", "报一下时间"])
            out.append(_mk(text, C.ACT_TOOL, 6, []))
    return out


def gen_clarify(rng, n):
    out = []
    for _ in range(n):
        kind = rng.randrange(3)
        t, c = rng.choice(TITLES), rng.choice(CONTENTS)
        if kind == 0:      # 缺时间
            text = rng.choice([f"帮我安排个{t}", f"加个{t}日程", f"我想约个{t}"])
            out.append(_mk(text, C.ACT_CLARIFY, -1, [(0, t)], clarify=[1, 2], category="clarify"))
        elif kind == 1:    # 缺对象
            text = rng.choice(["明天下午提醒我一下", "帮我记个日程", "安排一下"])
            out.append(_mk(text, C.ACT_CLARIFY, -1, [], clarify=[0], category="clarify"))
        else:              # 歧义
            text = rng.choice([f"把{t}改一下", f"那个{c}改改", "改到那个时间"])
            out.append(_mk(text, C.ACT_CLARIFY, -1, [(0, t)], clarify=[1, 2], category="clarify"))
    return out


def gen_adversarial(rng, n):
    out = []
    for _ in range(n):
        kind = rng.randrange(3)
        t, d, tm = rng.choice(TITLES), rng.choice(DATES), rng.choice(TIMES)
        if kind == 0:      # 否定句：不应安排
            text = rng.choice([f"别安排{d}的{t}", f"不要{d}搞{t}", f"{d}千万别{t}"])
            out.append(_mk(text, C.ACT_NOOP, -1, [(0, t), (1, d)], category="adversarial",
                           extra=dict(adv="negation")))
        elif kind == 1:    # 数字混写
            num = rng.choice(["十点半", "10:30", "十点三十", "10点30分"])
            text = f"把{t}定在{d}{num}"
            out.append(_mk(text, C.ACT_TOOL, 0, [(0, t), (1, d), (2, num)],
                           category="adversarial", extra=dict(adv="number")))
        else:              # 指代（需历史，单轮应澄清）
            text = rng.choice(["就那个时间", "还是老时间", "用上次那个时间"])
            out.append(_mk(text, C.ACT_CLARIFY, -1, [], clarify=[2],
                           category="adversarial", extra=dict(adv="coref")))
    return out


def gen_rewrites(rng, singles, per=5):
    # 每意图×5改写（口语/错字/倒装），供对比学习 triplet。
    groups = []
    typo = {"会议": "会义", "安排": "按排", "提醒": "提省", "周五": "周伍", "明天": "名天"}
    for it in singles:
        text = it["text"]
        pos = []
        for k in range(per):
            v = text
            if k == 0:
                v = "那个，" + v + "哈"
            elif k == 1:
                for a, b in typo.items():
                    v = v.replace(a, b)
            elif k == 2:
                v = v + "，麻烦了"
            elif k == 3:
                v = "请问一下，" + v
            else:
                v = v.replace("帮我", "麻烦你")
            pos.append(v)
        neg = rng.choice(singles)["text"]
        groups.append(dict(anchor=text, positive=pos, negative=neg,
                           action=it["action"]["action"]))
    return groups


def gen_long(rng, n_dialogues, turns_range):
    # 长对话：第5轮埋事实，末轮提问（专测记忆保持）。
    dialogues = []
    for _ in range(n_dialogues):
        n_turns = rng.randint(*turns_range)
        turns = []
        fact_title = rng.choice(TITLES)
        fact_date = rng.choice(DATES)
        fact_time = rng.choice(TIMES)
        env = SimEnv()
        for ti in range(n_turns):
            if ti == 4:    # 埋事实
                text = f"记住：{fact_title}在{fact_date}{fact_time}"
                turns.append(_mk(text, C.ACT_TOOL, 4, [(0, f"{fact_title}在{fact_date}{fact_time}")],
                                 category="long", extra=dict(plant=True)))
            elif ti == n_turns - 1:   # 提问
                text = f"{fact_title}是什么时候来着"
                slots = A.empty_slots()
                slots[0] = dict(present=1, source=1, start=0, end=0, copy=0)
                act = A.make_action(C.ACT_TOOL, 5, slots)
                turns.append(dict(text=text, action=act,
                                  truth_vals={"0": f"{fact_title}在{fact_date}{fact_time}"},
                                  category="long", extra=dict(query=True,
                                  answer=f"{fact_date}{fact_time}")))
            else:
                t, d, tm = rng.choice(TITLES), rng.choice(DATES), rng.choice(TIMES)
                c = rng.choice(CONTENTS)
                if rng.random() < 0.5:
                    text = f"记一条笔记：{c}"
                    turns.append(_mk(text, C.ACT_TOOL, 4, [(0, c)], category="long"))
                else:
                    text = f"把{t}安排在{d}{tm}"
                    turns.append(_mk(text, C.ACT_TOOL, 0, [(0, t), (1, d), (2, tm)], category="long"))
        dialogues.append(dict(turns=turns, answer=f"{fact_date}{fact_time}",
                              fact=f"{fact_title}在{fact_date}{fact_time}"))
    return dialogues


def build_dataset(scale, seed=C.SEED):
    rng = random.Random(seed)
    singles = gen_single(rng, scale.dialogues)
    clarify = gen_clarify(rng, scale.clarify)
    adv = gen_adversarial(rng, scale.adversarial)
    rewrites = gen_rewrites(rng, singles, per=5)
    long = gen_long(rng, scale.long_dialogues, scale.long_turns)
    return dict(single=singles, clarify=clarify, adversarial=adv,
                rewrites=rewrites, long=long)


def save_dataset(ds, out_dir=None):
    out_dir = out_dir or C.DATA_DIR
    os.makedirs(out_dir, exist_ok=True)
    for key in ("single", "clarify", "adversarial"):
        with open(os.path.join(out_dir, f"{key}.jsonl"), "w", encoding="utf-8") as f:
            for it in ds[key]:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, "rewrites.json"), "w", encoding="utf-8") as f:
        json.dump(ds["rewrites"], f, ensure_ascii=False)
    with open(os.path.join(out_dir, "long.json"), "w", encoding="utf-8") as f:
        json.dump(ds["long"], f, ensure_ascii=False)
    counts = {k: (len(v) if isinstance(v, list) else len(v)) for k, v in ds.items()}
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(counts, f, ensure_ascii=False, indent=2)
    return counts


if __name__ == "__main__":
    C.ensure_dirs()
    scale = C.Scale.from_name(os.environ.get("ZL_SCALE", "demo"))
    ds = build_dataset(scale)
    counts = save_dataset(ds)
    print("数据规模:", counts)
    print("样例:", json.dumps(ds["single"][0], ensure_ascii=False))
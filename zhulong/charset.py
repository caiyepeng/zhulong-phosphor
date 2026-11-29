# 烛龙 · 字符表（§3.1）：字符级，无 tokenizer ⛔
# 约 8000 高频汉字（GB2312 常用字为核心）+ ASCII + 数字 + 常用标点 + <UNK> + 控制符。
from __future__ import annotations
import os, json
from . import config as C

# 控制符 / 特殊符（放在表头，索引固定）
SPECIALS = ["<PAD>", "<UNK>", "<BOS>", "<EOS>", "<SEP>", "<MASK>"]
PAD, UNK, BOS, EOS, SEP, MASK = range(6)

# 常用中文标点（全角）
CN_PUNCT = "，。！？；：、""''（）《》【】…—～·「」『』〔〕〈〉“”‘’．｜＼／＠＃￥％＆＊＋－＝＜＞"


def _gb2312_hanzi() -> list[str]:
    """解码 GB2312 汉字区（6763 个常用字），作为高频汉字核心。"""
    out = []
    for hi in range(0xB0, 0xF8):          # 16–87 区
        for lo in range(0xA1, 0xFF):      # 每区 94 位
            try:
                ch = bytes([hi, lo]).decode("gb2312")
            except UnicodeDecodeError:
                continue
            if len(ch) == 1 and "\u4e00" <= ch <= "\u9fff":
                out.append(ch)
    return out


def _extend_hanzi(core: list[str], target: int) -> list[str]:
    """以 CJK 基本区补足至约 target 个汉字（GB2312 已覆盖高频核心）。"""
    seen = set(core)
    out = list(core)
    cp = 0x4E00
    while len(out) < target and cp <= 0x9FA5:
        ch = chr(cp)
        if ch not in seen:
            seen.add(ch)
            out.append(ch)
        cp += 1
    return out


def build_vocab() -> list[str]:
    hanzi = _extend_hanzi(_gb2312_hanzi(), C.TARGET_HANZI)
    ascii_chars = [chr(c) for c in range(32, 127)]   # 含数字/字母/英文标点
    punct = [c for c in CN_PUNCT]
    vocab = SPECIALS + hanzi + ascii_chars + punct
    # 去重保序
    seen, uniq = set(), []
    for t in vocab:
        if t not in seen:
            seen.add(t)
            uniq.append(t)
    return uniq


class Charset:
    def __init__(self, vocab: list[str] | None = None):
        self.vocab = vocab if vocab is not None else build_vocab()
        self.stoi = {t: i for i, t in enumerate(self.vocab)}
        self.itos = self.vocab
        self.size = len(self.vocab)

    def encode(self, text: str, add_bos_eos: bool = False) -> list[int]:
        ids = [self.stoi.get(ch, UNK) for ch in text]
        if add_bos_eos:
            ids = [BOS] + ids + [EOS]
        return ids

    def decode(self, ids) -> str:
        out = []
        for i in ids:
            i = int(i)
            if i in (PAD, BOS, EOS, SEP, MASK):
                continue
            out.append(self.itos[i] if 0 <= i < self.size else "")
        return "".join(out)

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.vocab, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "Charset":
        with open(path, "r", encoding="utf-8") as f:
            return cls(json.load(f))

    @classmethod
    def get(cls, path: str | None = None) -> "Charset":
        path = path or os.path.join(C.DATA_DIR, "charset.json")
        if os.path.exists(path):
            return cls.load(path)
        cs = cls()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        cs.save(path)
        return cs


if __name__ == "__main__":
    C.ensure_dirs()
    cs = Charset.get()
    print(f"字符表大小 = {cs.size}（汉字核心 GB2312 + 扩展，ASCII，中文标点，控制符）")
    s = "帮我把周五的会议改到下周一上午10点，别安排周五！"
    ids = cs.encode(s)
    print("样例:", s)
    print("编码长度:", len(ids), "还原:", cs.decode(ids))
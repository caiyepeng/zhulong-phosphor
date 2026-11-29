# 指针跨度映射：原文字符坐标 ↔ 长度64字符特征坐标（§3.5 值指针）。
# P1-2：用四舍五入而非截断，使「字符→网格→字符」在 L≤64 时无损往返，
# 修复「家长会→家长」丢字。网格仍为规格固定的 64 长度特征坐标（红线2：只指针/复制）。
from __future__ import annotations
from . import config as C


def to_grid(text_len: int, start: int, end: int):
    # 原文 [start,end]（含端点）→ 64 网格坐标（四舍五入到最近网格中心）
    if text_len <= 0:
        return 0, 0
    s = round(start / text_len * C.PERCEIVE_LEN)
    e = round(end / text_len * C.PERCEIVE_LEN)
    return max(0, min(C.PERCEIVE_LEN - 1, s)), max(0, min(C.PERCEIVE_LEN - 1, e))


def to_text(text: str, s64: int, e64: int) -> str:
    # 64 网格跨度 → 原文子串（含端点回投，与 to_grid 互逆）
    L = len(text)
    if L == 0:
        return ""
    s = round(s64 / C.PERCEIVE_LEN * L)
    e = round(e64 / C.PERCEIVE_LEN * L)        # 含端点字符坐标
    s = max(0, min(L - 1, s))
    e = max(s, min(L - 1, e))
    return text[s:e + 1]
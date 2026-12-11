# -*- coding: utf-8 -*-
"""切句判据：不用起 TTS，也能估出首音。

## 为什么能不用 TTS

台账 06 标定出一条公式（2026-11-30，43 字实测拟合）：

    首音 ≈ 0.195s（模型）+ 0.7 ×（1.15s + 0.17s × 首段字数）

含义是：**首音几乎完全由「第一段多少字」决定**，每多 10 字多约 0.85 秒。
而「第一段多少字」是切句器算出来的，纯 CPU。

所以这条判据不需要 IndexTTS、不占 13G 显存、不需要等 20 秒冷启动 ——
它量的是首音的**上游原因**，不是首音本身。

2026-12-09 校准：线上 100 条首段中位 8 字 → 公式算 1.95s，实测中位 1.84s，
差 0.11s。公式够用（差的那点来自静音裁剪），所以判据可以建在它上面。

## 为什么用真切句器，不自己写一份

判据和线上行为不一致，量出来的数就没有意义 —— 这个项目已经因为
「判据与实现不符」修过四次（温度源、top_k、空回答、过期测试）。
所以直接调 `SentenceDivider`，**它就是线上跑的那个类**。

## 一个已知限制

`SentenceDivider` 是异步生成器，判据是同步函数。没有 event loop 时用
`asyncio.run`；**已在 loop 内**（运行期订阅）会退回一个简化切分，并标
`approximate=True` —— 宁可标精度，不静默给错数。
"""

import asyncio
import re

try:
    from src.open_llm_vtuber.utils.sentence_divider import SentenceDivider
    _HAS_DIVIDER = True
except Exception:                                                  # noqa: BLE001
    _HAS_DIVIDER = False

# 首段字数与段数的经验线（**只作为注释保留，不进代码**）：
#   · 首段 10 字 ≈ 首音 2.19s，15 字 ≈ 2.93s —— 超了首音会明显偏慢；
#   · 段数 >6 时每段各付一次「非字数时长」，流水线吃紧。
# 这些数**不作判据**：判据只活 `logs/probe/eval_baseline.json`（规则：阈值不进判据库）。
# 2026-12-09 体检删掉了 `FIRST_CHARS_WARN / FIRST_CHARS_ERROR / SEGMENTS_MAX` 三个常量 ——
# 它们零引用，且把阈值放在库里正好违反上面那条规矩。


def lead_time_estimate(first_chars):
    """按台账 06 的公式估首音（秒）。首段 0 字时也给一个下界。"""
    return 0.195 + 0.7 * (1.15 + 0.17 * max(0, first_chars))


_SPLIT_SIMPLE = re.compile(r"(?<=[。！？!?，、…])")


def _simple_segments(text):
    """简化切分：只按标点断，**只在没有 event loop 可用时兜底**。

    和真切句器的差别：不认 `faster_first_response` 的逗号优先、不做长句补切、
    不处理 think 标签。所以首段通常**偏长**，估出来的首音偏高 —— 偏保守，不偏乐观。
    """
    parts = [x.strip() for x in _SPLIT_SIMPLE.split(text or "") if x.strip()]
    return parts or ([text.strip()] if (text or "").strip() else [])


async def _segment_async(text):
    async def gen():
        for ch in text:
            yield ch
    divider = SentenceDivider()
    out = []
    async for item in divider.process_stream(gen()):
        t = getattr(item, "text", None)
        if t:
            out.append(t)
    return out


def segment_stats(text):
    """一段回答 → 切句结果与预估首音。

    返回：
        first_chars  首段字数
        segments     段数
        lead_time    预估首音（秒）
        approximate  True = 用了简化切分（无 loop 或切句器不可用）
    """
    t = (text or "").strip()
    if not t:
        return {"first_chars": 0, "segments": 0, "lead_time": 0.0, "approximate": False}

    approximate = False
    parts = []
    if _HAS_DIVIDER:
        try:
            asyncio.get_running_loop()
            # 已有 loop：不能 asyncio.run，退回简化切分并标注
            parts, approximate = _simple_segments(t), True
        except RuntimeError:
            try:
                parts = asyncio.run(_segment_async(t))
            except Exception:                                      # noqa: BLE001
                parts, approximate = _simple_segments(t), True
    else:
        parts, approximate = _simple_segments(t), True

    if not parts:
        return {"first_chars": 0, "segments": 0, "lead_time": 0.0,
                "approximate": approximate}

    first = len(parts[0].strip())
    return {"first_chars": first, "segments": len(parts),
            "lead_time": round(lead_time_estimate(first), 2),
            "approximate": approximate}

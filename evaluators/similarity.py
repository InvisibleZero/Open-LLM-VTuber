# -*- coding: utf-8 -*-
"""内容轴判据：**整句与参考答案的重合度**（D1 裁决，2026-12-09）。

## 为什么不是「必答点」

必答点（`gold.py`）要求预先写死「这题必须答到的 1~3 个点」，本质是**瞄准一份标准答案**。
语言没有标准答案：同一个意思可以说成「别瞎猜了」或「人工智障」，点表按谁的措辞写，
另一方就永远不命中 —— 实测 teacher 95% / 线上 45~52%，差距主要来自措辞口径，
不是模型差。继续扩同义词表就是拿测试集调参（D1 的 A2 方案被否）。

裁决（用户口径）：「回答基线是 teacher 答案 + 人工筛选出来的，直接做**整句话的权重对比**
现阶段就够了。语言没有标准答案，把约束定得客观普适就好。」

## 所以这条量什么

`answer_overlap(回答, 参考)` = 回答的字符 2-gram 里，有多少也在参考答案里出现。

- **召回口径**（分母是回答，不是并集）：参考答案通常比回答长，用 Jaccard 会让分数
  一半在量「谁长谁短」，而不是「说没说到同一件事」。
- 2-gram 而不是分词：不依赖分词器，中文短句上比分词稳；也不受语气词顺序影响太多。
- 它**不是门槛**：只作为观察值（`ref_similarity`），报告里给 p10 / p50 / 均值。
  要进门槛得先有「掉到多少才算跑偏」的实测分布 —— 现在没有，不硬设。

阈值不进本包（规则）：本文件只给 0~1 的数。
"""

import re

_WS = re.compile(r"\s+")
# 标点与语气符号不参与 n-gram：它们几乎每句都有，会把不同答案的相似度抬高。
_PUNCT = re.compile(r"[，。！？、；：…—\-·「」『』（）()\[\]【】\"'“”‘’,.!?;:~]")


def normalize(text):
    """去掉空白与标点，只留内容字。两句「说得一样」不该因为逗号位置不同而算不一样。"""
    return _PUNCT.sub("", _WS.sub("", text or ""))


def char_ngrams(text, n=2):
    """字符 n-gram 集合。`n=2` 时「别去翻」→ {别去, 去翻}。"""
    t = normalize(text)
    if len(t) < n:
        return {t} if t else set()
    return {t[i:i + n] for i in range(len(t) - n + 1)}


def answer_overlap(answer, reference, n=2):
    """回答被参考覆盖的比例（0~1，召回口径）。

    - 完全相同 → 1.0
    - 毫无共同 2-gram → 0.0
    - 回答为空 → 0.0（空回答由 B0 判死，这里不重复判）
    """
    a = char_ngrams(answer, n)
    b = char_ngrams(reference, n)
    if not a:
        return 0.0
    return round(len(a & b) / len(a), 3)


def similarity_stats(values):
    """一批重合度的分布。只给 p10 / p50 / 均值 / 样本量 —— 不判对错，不设阈值。

    p10 比均值有用：均值会被几条「恰好撞词」拉高，p10 描述的是「最不像的那批」。
    """
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return {"n": 0}

    def _pct(p):
        k = max(0, min(len(vals) - 1, int(round((len(vals) - 1) * p))))
        return vals[k]

    return {
        "n": len(vals),
        "p10": round(_pct(0.10), 3),
        "p50": round(_pct(0.50), 3),
        "mean": round(sum(vals) / len(vals), 3),
    }

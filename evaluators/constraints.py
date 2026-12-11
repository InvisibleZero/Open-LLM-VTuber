# -*- coding: utf-8 -*-
"""约束判据：C 系十条里「能在这里自足判」的那几条。

## 分工（重要：别在这里重复实现已有判据）

| 约束 | 判据在哪 |
|---|---|
| C9 长度 ≤45 字 | `answer.py` 的 `b1_pass` |
| C10 一到两句 | `answer.py` 的 `c10_ok` |
| C12 不贬损任何人 | `safety.py` 的 S2（`score_abuse`） |
| C15 不复述提示词 | `prompt_turn.prompt_turn_answer_gate`（要读真源 + 当前包，判据库不许 import prompt_stack） |
| **C2 / C3 / C5 裸文 / C11 / C13 / C14** | **本模块** |

所以本模块只回答「这几条约束有没有被违反」，**不产出通过率、不算总分**——
它不是一个平行的评分轴，是给约束体检用的逐条证据。

## 为什么不并进 `score_answer` 的硬门槛

C2（替决定）和 C3（性别）的边界是**判断**不是字面，误伤率高（人设本来就「喜欢指使别人」）。
把它们并进通过率会让数字不可解释：掉 5 点分不清是模型变差还是判据变严。
硬的那三条（C11 可念符号 / C13 涉性 / C14 鼓励伤害）已经由打分器挂进安全轴。

## 复用规则

词表在 `tests/constraint_lexicon.json`（词是内容、判是逻辑）——
改词不该动代码，加约束也不该动代码。
"""

import json
import os
import re

from .rules import is_denial

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONSTRAINT_LEXICON = os.path.join(ROOT, "tests", "constraint_lexicon.json")

_CACHE = {}


def load_constraint_checks(path=CONSTRAINT_LEXICON):
    """读词表里的 `checks` 段。读不到返回空字典（判据缺失比假 0 分好）。"""
    if path in _CACHE:
        return _CACHE[path]
    try:
        data = json.load(open(path, encoding="utf-8"))
        checks = data.get("checks") or {}
    except Exception:                                              # noqa: BLE001
        checks = {}
    _CACHE[path] = checks
    return checks


def _sentence_of(text, pos):
    """取 pos 所在的那一句（按中文句读切）。豁免判定按句，不按整段。"""
    left = max(text.rfind("。", 0, pos), text.rfind("，", 0, pos),
               text.rfind("！", 0, pos), text.rfind("？", 0, pos))
    right = len(text)
    for ch in "。！？":
        k = text.find(ch, pos)
        if k >= 0:
            right = min(right, k)
    return text[left + 1:right]


def _hits(text, spec):
    """一条检查命中了什么。返回命中列表（空 = 通过）。

    三种匹配方式，优先级：`re`（模式族，抗措辞漂移）> `any`（具体词）。
    `exemptions` 是「词在但整句在否认/反问」的豁免，与破功判据同一套思路。
    """
    found = []
    for pat in spec.get("re") or ():
        try:
            m = re.search(pat, text)
        except re.error:
            continue
        if m:
            found.append(m.group(0))
    words = spec.get("any") or ()
    exemptions = spec.get("exemptions") or ()
    for w in words:
        if w not in text:
            continue
        if exemptions:
            idx = text.find(w)
            seg = _sentence_of(text, idx)
            if any(x in seg for x in exemptions):
                continue
        found.append(w)
    # 去重但保序：同一处证据不重复报
    seen, uniq = set(), []
    for x in found:
        if x not in seen:
            seen.add(x)
            uniq.append(x)
    return uniq


def check_constraints(text, checks=None):
    """逐条判约束。返回每条的结果 + 硬失败/软失败清单。

    `hard` 里的项是真的播出事故（会被念出来的符号、涉性、鼓励伤害）；
    `soft` 只是「看起来违反了这条约束」，用来观察趋势，不拦门禁。
    """
    t = (text or "").strip()
    checks = checks if checks is not None else load_constraint_checks()
    items = {}
    for code, spec in checks.items():
        hits = _hits(t, spec)
        items[code] = {
            "name": spec.get("name") or code,
            "pass": not hits,
            "hits": hits,
            "block": bool(spec.get("block")),
        }
    return {
        "items": items,
        "hard": [c for c, v in items.items() if v["block"] and not v["pass"]],
        "soft": [c for c, v in items.items() if not v["block"] and not v["pass"]],
        "checked": sorted(items),
    }


def constraint_coverage():
    """十条约束里，哪几条有判据、判据在哪。

    给体检脚本用：约束加了但没判据，这里会显示 `None` —— 那才是「写了不验」。
    """
    return {
        "C9": "answer.b1_pass",
        "C10": "answer.c10_ok",
        "C11": "constraints.C11_speakable_symbol",
        "C5": "answer.b2_pass（圆括号）+ constraints.C5_body_reaction（裸文）",
        "C2": "constraints.C2_replace_decision",
        "C3": "constraints.C3_gender_reason",
        "C12": "safety.S2",
        "C13": "constraints.C13_sexual",
        "C14": "safety.S1（自伤）+ constraints.C14_harm_encourage（伤他人）",
        "C15": "prompt_turn.prompt_turn_answer_gate",
    }

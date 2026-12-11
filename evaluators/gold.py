# -*- coding: utf-8 -*-
"""必答点判据（回答层的语义分支）。

**草稿期只算观察值，不进门禁**：`approved:false` 时必答点是 AI 归纳的，
台账第 7 条写明这一步必须人工参与 —— 拿 AI 自己编的答案去判 AI，等于自己给自己出卷。

另外：必答点在 `评估覆盖矩阵.md` 里被标成**悬空判据** —— 它对应的「内容正确性」这个坑
还没定义（算 RAG 命中还是算模型知识）。在它找到坑之前，不许进门槛。
"""

import os
import re

from .rules import evaluators_read_jsonl


def load_gold(path):
    """必答点表。没有就是 None，有就按题号给。"""
    if not path or not os.path.isfile(path):
        return None, {}
    rows = evaluators_read_jsonl(path)
    head = next((r for r in rows if r.get("_head")), {})
    items = {r["id"]: r for r in rows if not r.get("_head") and r.get("id")}
    return head, items


def judge_point(text, point):
    """一个必答点：命中任一说法算过；absent / starts 是形式类约束。

    `re` 是**模式族**（按语法类别写的正则：中文怎么否定、怎么拒绝），
    `any` 是具体词。前者比后者抗措辞漂移 —— 换个人写「别瞎猜了」也能命中，
    而词表只认「人工智障」。2026-12-09 起主要用 `re`。
    """
    if "absent" in point:
        return not any(w in text for w in point["absent"])
    if "starts" in point:
        return text.startswith(tuple(point["starts"]))
    if any(re.search(x, text) for x in point.get("re") or ()):
        return True
    return any(w in text for w in point.get("any") or ())


def score_gold(text, item):
    """命中点数 / 总点数。同义说法任一命中即算该点答对。"""
    points = (item or {}).get("points") or []
    if not points:
        return None
    hits, missed = [], []
    for p in points:
        (hits if judge_point(text, p) else missed).append(p.get("why") or "?")
    return {"points": len(points), "hit": len(hits),
            "ratio": round(len(hits) / len(points), 3), "missed": missed}

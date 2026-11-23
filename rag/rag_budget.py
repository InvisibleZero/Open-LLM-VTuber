# -*- coding: utf-8 -*-
"""预算：token 估算 + 按预算装填。

两个检索模块（世界观 / 记忆）和拼装层共用这一份规则，理由很实际：
「这条为什么被砍」在两处必须给出同一个说法（`over_budget` / `duplicate`），
否则排查时得先猜是哪套口径。

token 估算是近似的：中文按 1 字 ≈ 1 token 保守计，英文按 4 字符 ≈ 1 token。
偏差方向是**低估容量**（宁可少注入），因为超预算的代价比少一条事实大。
"""

import re

_CJK = re.compile(r"[\u4e00-\u9fff]")


def rag_estimate_tokens(text):
    """粗估 token 数。中文 1 字 1 token，其余 4 字符 1 token。空串是 0，不是 1。"""
    text = text or ""
    if not text.strip():
        return 0
    cjk = len(_CJK.findall(text))
    non_cjk = len(text) - cjk
    # 纯中文不能再补 1：那会把「7 个字」算成 8 个 token
    return cjk + (max(1, non_cjk // 4) if non_cjk else 0)


def rag_budget_pack(items, budget, used=0, dropped=None, taken_ids=None):
    """按顺序往预算里塞，塞不进的记 drop_reason。返回 (装进去的, 已用 token)。

    跨模块去重靠 `taken_ids`：记忆先占位，同一句话再被世界观召回也不会重复注入。
    """
    dropped = dropped if dropped is not None else []
    taken_ids = taken_ids if taken_ids is not None else set()
    out = []
    for it in items:
        cid = it.get("chunk_id") or it.get("item_id")
        if cid in taken_ids:
            dropped.append({"id": cid, "reason": "duplicate"})
            continue
        n = rag_estimate_tokens(it["text"])
        if used + n > budget:
            dropped.append({"id": cid, "reason": "over_budget", "tokens": n})
            continue
        used += n
        taken_ids.add(cid)
        out.append(dict(it, tokens=n))
    return out, used

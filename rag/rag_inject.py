# -*- coding: utf-8 -*-
"""装配层：把两个模块各自产出的 prompt 片段拼成一段。

**这一层不含任何检索逻辑**。世界观怎么检索、记忆怎么查，是两个模块自己的事。
这里只回答三个问题：

1. **谁先谁后**——记忆在前。观众身份比世界设定更不可替代，预算先给它。
2. **抬头写什么**——模型得知道这段是什么、跟人设打架时听谁的。
3. **拼完占多少 token**——超预算的账要能报出来。

这么切的直接好处：以后要把记忆换成向量召回、或者把世界观换成全文检索，
只要模块仍然吐出 `{text, items, dropped, ...}`，这一层一行都不用改。

解耦之后每个模块可以单独测：给定一句问句，一个 mock encoder，
它必须自己产出正确的片段——不需要另一个模块在场。
"""

import os

from rag.rag_budget import rag_estimate_tokens  # noqa: F401  （老调用方从这里取）
from rag.rag_gate import (RAG_GATE_ENABLED, RAG_GATE_GAP_MIN,
                          RAG_GATE_RERANK_MIN)
from rag.rag_memory import rag_memory_context
from rag.rag_world import rag_world_context

# 2026-11-25：200 → 520，跟 rag_world.DEFAULT_WORLD_BUDGET 同步。
# 世界观注入单位改成「章」后，200 装不下一章（约 250 token）会被砍成半截。
DEFAULT_WORLD_TOKENS = 520      # 世界观片段的预算
DEFAULT_MEMORY_TOKENS = 120     # 记忆片段的预算，够 3 条短事实

# 注入块的抬头。调用方（主服务 / 控制台对话测试）拼在 system 人设之后，
# 所以它必须回答两个问题：这一段是什么、跟人设打架时听谁的。
#
# 2026-11-09 换 14b 后实测：模型能读到注入内容（7b 读不到），但遇到
# 「人设倾向回避」的问题时会主动放弃事实——「你妈妈现在在哪」注入了正确条目
# （改嫁去南方 / 十年没联系），它答「我怎么知道呢」并编了「偶尔寄东西」。
# 旧抬头「只在需要时自然使用，不要逐条复述」只解决「别复述」，没解决「别回避」，
# 所以这里把优先级写死：事实 > 人设情绪，且只能在事实基础上加情绪。
RAG_FACT_HEADER = (
    "\n\n【以下是你本人的既有事实。问到相关内容必须据实说出，"
    "不许回避、不许编造；没问到就不要主动提。】\n"
)


def _merged_empty_reason(mem, world, block):
    """两段都空时，到底是「本来就没东西」还是「有东西但被砍了」。"""
    if block:
        return None
    if world["empty_reason"] == "empty_index":
        return "empty_index"
    if world["empty_reason"] == "gate_rejected":
        return "gate_rejected"
    if world["empty_reason"] == "no_candidates" and mem["empty_reason"] == "no_memory":
        return "no_candidates"
    return "all_dropped"


def rag_context_build(uid, query, db_path=None, top_k=3,
                      world_tokens=DEFAULT_WORLD_TOKENS,
                      memory_tokens=DEFAULT_MEMORY_TOKENS,
                      trace_id=None, encoder=None, rerank=True,
                      gate=RAG_GATE_ENABLED, gap_min=RAG_GATE_GAP_MIN,
                      rerank_min=RAG_GATE_RERANK_MIN):
    """调两个模块 → 拼成一块。返回 dict，`block` 为空串表示这次不注入。

    注意顺序：**记忆先算、先占预算**。反过来的话，一条无关的世界观会把
    「他叫什么」挤出去——这是实测过的取舍，不是随手排序。

    `rerank` 默认开：2026-11-06 A/B 实测 r@1 65%→80%、r@3 80%→90%，
    代价是检索 p50 从 7ms 到 68ms（仍在 100ms 预算内）。它只改排序，
    不解决「该不该注入」。`gate` 现在归世界观模块管，这里只负责透传。

    **2026-11-25 起 `rerank` 在章级扩展下不再生效**：`rag_world_context` 默认
    `expand_chapters=True`，整章都注入之后重排只剩排序意义，20 条候选 CPU 约 170ms
    不值。要重排就显式传 `expand_chapters=False`（评估集那条路）。
    """
    db_path = db_path or os.environ.get("RAG_WORLD_DB")
    if not db_path:
        raise RuntimeError("没给 db_path，也没设 RAG_WORLD_DB")
    if not (query or "").strip():
        raise RuntimeError("query 不能为空")

    mem = rag_memory_context(uid, query, db_path=db_path, top_k=top_k,
                             budget=memory_tokens, encoder=encoder)
    world = rag_world_context(query, db_path=db_path, top_k=top_k,
                              budget=world_tokens, trace_id=trace_id,
                              encoder=encoder, rerank=rerank,
                              gate=gate, gap_min=gap_min, rerank_min=rerank_min)

    block = "\n".join(x for x in (mem["text"], world["text"]) if x)

    return {
        "uid": uid, "query": query, "trace_id": trace_id,
        "block": block,
        "inject_tokens": rag_estimate_tokens(block),
        # 每条都带 source（memory / world）：日志里看到「喂了 3 条」时，
        # 必须能立刻分清哪条是观众档案、哪条是世界设定，否则排查等于猜。
        "items": mem["items"] + world["items"],
        "sources": {"memory": len(mem["items"]), "world": len(world["items"])},
        "dropped": mem["dropped"] + world["dropped"],
        "empty": not block,
        "empty_reason": _merged_empty_reason(mem, world, block),
        # 闸门决定：哪条规矩放行、各是真是假、当时的原始数字。
        # 少了它，线上「为什么这轮没注入」只能靠猜。
        "gate": world["gate"],
        "world": {"candidates": world["candidates"],
                  "used_tokens": world["tokens"],
                  "empty_reason": world["empty_reason"]},
        "memory": {"hits": len(mem["items"]),
                   "used_tokens": mem["tokens"],
                   "empty_reason": mem["empty_reason"],
                   "filtered_by_status": mem["filtered_by_status"]},
        "latency": {**mem["latency"], **world["latency"]},
    }

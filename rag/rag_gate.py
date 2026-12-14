"""整批结果的闸门：这批世界观候选，到底值不值得塞进提示词。

它不是某一条召回路上的筛子，也不是重排器。位置在**所有候选汇总、重排完之后**，
看这一批整体。判断用一张可解释的决策表，不用加权总分：

    规矩 1 关键词命中   问句里有没有出现书架上的实词（BM25 命中数 > 0）
    规矩 2 有明显冠军   向量最看好的那条，比第二名领先够多
    规矩 3 精读员认可   重排后的第一名分数够高

**四条全不满足 → 不注入。任一满足 → 放行。**

2026-11-09 补了**规矩 4 实体命中**：错题本上「你妈妈现在在哪」被三条全否，
但正确答案本来就在 top2；而噪声「今天天气」的精读分 0.467 反而比它 0.059 高。
能把这两者分开的只有「问句里有没有角色相关词」。所以三条实测不够，实测后补成四条。

为什么不加权打分：三个数揉成一个总分之后，被拦下时说不清是哪一项拖的，
改参数也不知道在改哪条。决策表每次都把「哪条放行 / 哪条没过」原样返回，
出问题时能指着日志说清是哪条规矩干的，只改那一条。

边界：闸门只管**世界观候选**。观众档案是确定性事实（按 uid 查表），
不参与「相似不相似」的判断，由上层单独决定。
"""

# 2026-11-09 用 dev 练习卷（30 真问 + 15 噪声）扫 6×7 网格定出来的：
# 关闸门 = 拦噪 33% / 误挡 0%；开闸门 = 拦噪 67% / 误挡 3% / 送对 87%（不变）。
# 0.5 与 0.6 同分，取较松的 0.5，给没见过的问句留余量。
# 注意：gap 在 0.05~0.12 之间结果完全一样，说明这一版是「精读线」在起决定作用。
# 规矩 4 的词表：只放**角色设定里真实存在的概念的口语说法**。
# 故意不放「名字 / 天气 / 电影 / 股市 / 笑话 / 税」——那些是负样本里的词，
# 放进来等于把噪声当成实体放过去。词表要窄，宁可漏也别滥。
RAG_GATE_ALIASES = (
    # 人物与关系
    "沈清寒",
    "清寒",
    "沈总",
    "沈知和",
    "妹妹",
    "陈叙",
    "助理",
    "周副总",
    "林医生",
    "秘书",
    "母亲",
    "妈妈",
    "父亲",
    "爸爸",
    "家里",
    "长女",
    "女儿",
    # 组织与地点
    "清和集团",
    "集团",
    "公司",
    "办公室",
    "总部",
    "会议室",
    "粤菜馆",
    "云吞面",
    "32 层",
    "墓园",
    "仓库",
    "董事会",
    "副总",
    "零售",
    "港口",
    # 日常事物
    "黑猫",
    "合伙人",
    "咖啡",
    "香水",
    "雪松",
    "泡面",
    "轿车",
    "窗帘",
    "空调",
    "失眠",
    "安眠药",
    "威士忌",
    "签字",
    "财报",
    "商学院",
    "大学",
    "读研",
    # 不放单字（「字」会把「名字」误命中）；口语同义对应语料里的书面说法
    "多大",
    "几岁",
    "年纪",
    "年龄",
    "管公司",
    "接手",
    "念书",
    "上班",
)


def rag_gate_alias_hit(query):
    """返回命中的别名列表（空 = 没命中）。用于规矩 4，也用于日志归因。"""
    q = query or ""
    return [a for a in RAG_GATE_ALIASES if a in q]


# 线上总开关。2026-11-09 期末卷（holdout）验收未通过：
# 送对 90%→75%、误挡 15%，按既定判据「练习卷涨、期末卷也涨」不成立。
# 所以代码与归因日志都保留，但**默认不启用**；验收通过后把这里改成 True 即可。
#
# 2026-11-09 换 14b 后重测，结论变成「这道闸门可以不要」：
# 28 条真无关问题 × 不注入/top3/top5 三档，回答里出现世界观专属内容的条数
# 三档都是 2（且那 2 条是词表假阳性——问题本身就带「集团」）。
# 也就是说 14b 不会把注入的设定当成本问题的答案，注入强度对污染率零影响。
# 这道闸门原本是为了「别让弱模型被噪声带偏」，在 14b 上它没有可拦的东西。
# 建议保持 False，把调它的时间花到「注入抬头」和「persona 与事实的冲突」上。
RAG_GATE_ENABLED = False

RAG_GATE_GAP_MIN = 0.05
RAG_GATE_RERANK_MIN = 0.50


def rag_gate_extract_signals(world):
    """把一次检索的结果压成几个能直接看的数字。**不读模型、不查库**。

    单独拆出来是为了扫参数：45 条题只需要真跑一次检索，之后几百组参数
    都在这几个数字上判定，不用重复加载/精读。
    """
    bm25_hits = int((world.get("candidates") or {}).get("bm25") or 0)
    vec = (world.get("recall") or {}).get("vector") or []
    vec_scores = [float(x.get("score") or 0) for x in vec]
    vec_top1 = round(vec_scores[0], 4) if vec_scores else 0.0
    vec_gap = (
        round(vec_scores[0] - vec_scores[1], 4) if len(vec_scores) > 1 else vec_top1
    )

    results = world.get("results") or []
    rerank_top1 = None
    if results and "rerank" in results[0]:
        rerank_top1 = round(float(results[0]["rerank"]), 4)
    matched = rag_gate_alias_hit(world.get("query"))
    return {
        "bm25_hits": bm25_hits,
        "vec_top1": vec_top1,
        "vec_gap": vec_gap,
        "rerank_top1": rerank_top1,
        "reranked": bool(world.get("reranked")),
        "alias_hit": bool(matched),
        "alias_matched": matched,
    }


def rag_gate_decide_signals(
    sig, gap_min=RAG_GATE_GAP_MIN, rerank_min=RAG_GATE_RERANK_MIN
):
    """纯判定：只吃 signals，不碰检索层。矩阵扫参数走这里。"""
    rules = {
        "keyword_hit": sig.get("bm25_hits", 0) > 0,
        "clear_winner": sig.get("vec_gap", 0) >= gap_min,
        # 没开重排时不拿这条当证据：不能假装有一条没走过的路径
        "rerank_confident": bool(sig.get("reranked"))
        and sig.get("rerank_top1") is not None
        and sig["rerank_top1"] >= rerank_min,
        "entity_hit": bool(sig.get("alias_hit")),
    }
    passed = [k for k, ok in rules.items() if ok]
    has_results = sig.get("vec_top1", 0) > 0 or sig.get("bm25_hits", 0) > 0
    return {
        "inject": bool(passed) or not has_results,
        "reason": (
            "no_candidates"
            if not has_results
            else "passed_by:" + "+".join(passed)
            if passed
            else "all_rules_failed"
        ),
        "rules": rules,
        "signals": dict(sig, gap_min=gap_min, rerank_min=rerank_min),
    }


def rag_gate_decide(world, gap_min=RAG_GATE_GAP_MIN, rerank_min=RAG_GATE_RERANK_MIN):
    """输入 `rag_world_search()` 的返回值，输出闸门决定 + 可归因的理由。"""
    decision = rag_gate_decide_signals(
        rag_gate_extract_signals(world), gap_min, rerank_min
    )
    decision["scope"] = "world"
    return decision

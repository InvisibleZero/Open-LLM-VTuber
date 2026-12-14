"""世界观检索：载入 Markdown 语料 → 建索引（向量 + BM25）→ 三路召回。

对应台账第 2 条 3.1 / 3.3 / 3.5。一个模块只埋进出口：

- `rag_world_load()`  解析 Markdown，一条事实一个 chunk（R1 之前的事）
- `rag_index_build()` 建 SQLite 索引，写 `recall_index_meta`（节点 I1）
- `rag_world_search()` 查询，内部走 编码 → BM25 → 向量 → RRF（节点 R2/R4/R5/R6）

**索引里存两份东西**：向量（语义召回用）和分词结果（BM25 用）。
43 条的量级下 BM25 在内存里现算，不引 rank_bm25——多一个依赖换不来任何速度。

模型名和维度写进 `recall_index_meta`，检索时校验：对不上就报错，不静默返回
一份维度不同的垃圾结果（换模型不重建索引是最容易发生的静默故障）。
"""

import hashlib
import json
import math
import os
import re
import time
from collections import Counter
from datetime import datetime

import jieba
import numpy as np

# 编码能力不属于世界观，也不属于记忆——放在底层模块，两边共用同一份，
# 这样「换掉世界观检索」不会把记忆一起弄坏。re-export 是给老调用方留的路。
from rag.rag_encode import (
    MODEL_DIM,
    MODEL_NAME,
    QUERY_PREFIX,
    RAG_MODEL_LOAD_LOCK,
    rag_embed_texts,
)

# 闸门只判世界观候选，所以它属于这一层，不属于装配层
from rag.rag_gate import (
    RAG_GATE_ENABLED,
    RAG_GATE_GAP_MIN,
    RAG_GATE_RERANK_MIN,
    rag_gate_alias_hit,
    rag_gate_decide,
)
from rag.rag_sqlite import rag_db_connect

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RRF_K = 20
# 非扩展路径的条数早已由 `top_k` 决定（见 `rag_world_search` 的 docstring：
# expand_chapters=False 时 top_k 是条数）。这里原来有个 FALLBACK_CHUNKS = 3 把
# top_k 吃掉 —— 那是「top_k 是章数」时代留下的，代价是所有传 top_k=5/50 的
# 评估与诊断脚本只拿到 3 条，`rag_eval.py` 的 recall@5 名不副实（实为 recall@3）。
# 2026-12-09 体检删掉，改由 top_k 决定。
# 重排（可选）。2026-11-06 实测：5 个候选、CPU 上 p50 41ms / max 67ms。
# 效果是**排序变好、噪声不变**——top1 13→16、top3 16→18，但负样本仍被注入 3/5。
# 所以它替代不了「该不该注入」的判定，只是让注入的那几条更靠前。
RERANK_MODEL = "BAAI/bge-reranker-base"
# 向量路的绝对下限（2026-11-06 用 25 条评估集扫出来的）：
# 0.45 会误杀真问（「你今年多大了」「你妈妈现在在哪」直接被砍空），
# 0.35~0.38 能到 recall@5 18/20，代价是噪声只拦 2/5。
# **绝对阈值在真集上互斥**：想少误杀就得放噪声进来。所以下限只做「明显无关」的兜底，
# 真正的相关性判断交给重排——这是 0.45→0.38 的理由，不是随意放宽。
MIN_SCORE = 0.38

_FACT_RE = re.compile(r"^- (w\d-\d{3}) \[(T\d)\] (.+)$")
_CHAP_RE = re.compile(r"^## (\d+)\s*·\s*(.+)$")
_TIER_RE = re.compile(r"^层级：\s*(T\d)")
_SUM_RE = re.compile(r"^概括：\s*(.+)$")
_ENTITY_RE = re.compile(r"^### (.+)$")

# 停用词只挡高频虚词和标点，不动名词——专有名词是 BM25 的主要价值
_STOP = set("的了是在和与就都而及或一个不没有很还被把给对从到让这那你我他她它们")


def _tokenize(text):
    words = []
    for w in jieba.lcut(text):
        w = w.strip()
        if not w or w in _STOP:
            continue
        if all(not ch.isalnum() for ch in w):
            continue
        words.append(w.lower())
    return words


def rag_world_load(md_path):
    """解析语料 Markdown。返回 (chunks, skipped)。

    chunks 里每条：chunk_id / chapter / chapter_title / chapter_sum / entity /
    text / tier。格式不对的行直接跳过并计入 `skipped`，不猜——
    宁可少一条，也不要把半句话塞进索引。`skipped` 由调用方打印出来盯。
    """
    chunks, skipped = [], []
    cur_ch = cur_title = cur_sum = cur_entity = None
    with open(md_path, encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\n")
            m = _CHAP_RE.match(line)
            if m:
                cur_ch = int(m.group(1))
                cur_title = m.group(2).strip()
                cur_sum, cur_entity = "", None
                continue
            m = _SUM_RE.match(line)
            if m:
                cur_sum = m.group(1).strip()
                continue
            m = _ENTITY_RE.match(line)
            if m:
                cur_entity = m.group(1).strip()
                continue
            m = _FACT_RE.match(line)
            if m:
                cid, tier, text = m.group(1), m.group(2), m.group(3).strip()
                if cur_ch is None:
                    skipped.append((cid, "不在任何章节下"))
                    continue
                chunks.append(
                    {
                        "chunk_id": cid,
                        "chapter": cur_ch,
                        "chapter_title": cur_title,
                        "chapter_sum": cur_sum or "",
                        "entity": cur_entity or "",
                        "text": text,
                        "tier": tier,
                    }
                )
                continue
            if line.startswith("- w"):
                skipped.append((line[:20], "格式不匹配"))
    return chunks, skipped


def _embed_doc_text(chunk):
    # 前缀只放章标题（4 字），不放 40 字概括：概括比事实本身还长，
    # 会把事实的权重稀释掉。概括留给注入侧做分组标题用。
    return f"{chunk['chapter_title']}｜{chunk['text']}"


def rag_index_build(md_path, db_path):
    """重建索引（整表替换，不做增量）。返回 meta dict。"""
    t0 = time.perf_counter()
    chunks, skipped = rag_world_load(md_path)
    if not chunks:
        raise RuntimeError(f"语料里没解析出任何事实：{md_path}")

    vecs = rag_embed_texts([_embed_doc_text(c) for c in chunks])
    if vecs.shape[1] != MODEL_DIM:
        raise RuntimeError(f"模型维度 {vecs.shape[1]} 与预期 {MODEL_DIM} 不符")
    content_hash = hashlib.md5(
        "\n".join(f"{c['chunk_id']}|{c['text']}" for c in chunks).encode("utf-8")
    ).hexdigest()[:12]

    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    # 建索引是写路径，顺便把库切到 WAL（永久生效），之后读写不互斥
    con = rag_db_connect(db_path, wal=True)
    try:
        con.executescript("""
        DROP TABLE IF EXISTS world_chunk;
        DROP TABLE IF EXISTS recall_index_meta;
        CREATE TABLE world_chunk (
          chunk_id TEXT PRIMARY KEY, chapter INTEGER, chapter_title TEXT,
          chapter_sum TEXT, entity TEXT, text TEXT, tier TEXT,
          tokens TEXT, dim INTEGER, embedding BLOB);
        CREATE TABLE recall_index_meta (
          domain TEXT PRIMARY KEY, content_hash TEXT, chunk_count INTEGER,
          model TEXT, dim INTEGER, built_at TEXT, source TEXT);
        """)
        for c, v in zip(chunks, vecs):
            con.execute(
                "INSERT INTO world_chunk VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    c["chunk_id"],
                    c["chapter"],
                    c["chapter_title"],
                    c["chapter_sum"],
                    c["entity"],
                    c["text"],
                    c["tier"],
                    json.dumps(
                        _tokenize(c["text"] + c["chapter_title"]), ensure_ascii=False
                    ),
                    int(v.shape[0]),
                    v.tobytes(),
                ),
            )
        meta = {
            "domain": "world",
            "content_hash": content_hash,
            "chunk_count": len(chunks),
            "model": MODEL_NAME,
            "dim": int(vecs.shape[1]),
            "built_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "source": os.path.basename(md_path),
        }
        con.execute(
            "INSERT INTO recall_index_meta VALUES (?,?,?,?,?,?,?)", tuple(meta.values())
        )
        con.commit()
    finally:
        con.close()

    meta["build_ms"] = int((time.perf_counter() - t0) * 1000)
    meta["skipped"] = skipped
    return meta


def _index_meta(con):
    row = con.execute(
        "SELECT content_hash,chunk_count,model,dim,built_at FROM recall_index_meta "
        "WHERE domain='world'"
    ).fetchone()
    if not row:
        raise RuntimeError("索引不存在或没写 meta，先跑 rag_index_build()")
    meta = dict(zip(("content_hash", "chunk_count", "model", "dim", "built_at"), row))
    # 换模型不重建索引 = 维度相同也语义错位，这里必须拦
    if meta["model"] != MODEL_NAME or meta["dim"] != MODEL_DIM:
        raise RuntimeError(
            f"索引是 {meta['model']}({meta['dim']}维) 建的，当前模型 {MODEL_NAME}"
            f"({MODEL_DIM}维)，需重建索引"
        )
    return meta


def _bm25_scores(qtokens, docs_tokens, k1=1.5, b=0.75):
    n = len(docs_tokens)
    avgdl = sum(len(d) for d in docs_tokens) / max(n, 1)
    df = Counter()
    for d in docs_tokens:
        for t in set(d):
            df[t] += 1
    scores = []
    for d in docs_tokens:
        tf = Counter(d)
        s = 0.0
        for t in qtokens:
            if t not in tf:
                continue
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            s += (
                idf
                * tf[t]
                * (k1 + 1)
                / (tf[t] + k1 * (1 - b + b * len(d) / max(avgdl, 1)))
            )
        scores.append(s)
    return scores


def _rrf(rank_lists, k=RRF_K):
    """多路结果按 RRF 融合。rank_lists: [(source, [chunk_id...]), ...]"""
    fused, sources = {}, {}
    for source, ids in rank_lists:
        for rank, cid in enumerate(ids, 1):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + rank)
            sources.setdefault(cid, []).append(source)
    order = sorted(fused.items(), key=lambda kv: -kv[1])
    return [
        {"chunk_id": cid, "rrf": round(score, 6), "sources": sources[cid]}
        for cid, score in order
    ]


def rag_rerank_scores(query, texts):
    """cross-encoder 重排打分。模型第一次调用时加载（约 2 秒），之后复用。

    分数是模型自己的相关性判断，**只用于排序，不当作「该不该注入」的阈值**：
    实测正确条目有过 0.03 的低分、噪声条目有过 0.47 的高分，绝对值不可靠。
    """
    global _RERANKER
    try:
        ce = _RERANKER
    except NameError:
        # 和 embedding 共用一把加载锁：8 个线程同时进来会各加载一遍（实测 8 次）
        with RAG_MODEL_LOAD_LOCK:
            try:
                ce = _RERANKER
            except NameError:
                from sentence_transformers import CrossEncoder

                _RERANKER = ce = CrossEncoder(RERANK_MODEL, device="cpu")
    return [float(x) for x in ce.predict([(query, t) for t in texts])]


def _expand_allowed(query, bm25_hits):
    """章级扩展的前置判定：只认确定性信号，**不看向量分**。

    2026-11-25 在 43 条语料上实测，向量 top1 分不开「该注入」和「不该注入」：

    | 问句            | top1 分 | 该不该注入 |
    | --------------- | ------- | ---------- |
    | 你妈妈现在在哪  | 0.4176  | 该（答案 w1-003） |
    | 今天热不热      | 0.5259  | 不该（噪声反而更高） |
    | 陈叙跟了你几年  | 0.6428  | 该 |

    任何单一阈值都只能二选一地错。拿分数当扩展开关的后果很具体：
    「今天热不热」会把第 4 章 12 条日常偏好全带进去（3 条 → 23 条，污染面积 ×7）。

    所以改用两个确定性信号，任一成立才扩展：

    1. 问句里出现设定里的口语别名（妈妈 / 办公室 / 陈叙 / 黑猫…）——
       注意语料写「母亲」而观众说「妈妈」，BM25 在这里是 0，别名表才是唯一能接住的。
    2. BM25 命中 ≥2 个实词——兜住「你叫什么名字」这类别名表没收录的说法。
    """
    if rag_gate_alias_hit(query):
        return True, "alias"
    if bm25_hits >= 2:
        return True, "bm25"
    return False, "weak"


def rag_world_search(
    query,
    top_k=5,
    db_path=None,
    min_score=MIN_SCORE,
    uid=None,
    trace_id=None,
    with_detail=False,
    encoder=None,
    rerank=False,
    expand_chapters=False,
):
    """三路召回 + RRF 融合。

    `min_score` 是**向量路**的阈值（0~1），只用来过滤明显不相关；
    融合后的排序不设绝对阈值——RRF 的分数没有物理含义，不能和余弦比。

    `expand_chapters` 决定 `top_k` 的单位，**两种语义并存，调用方必须知道自己要哪种**：

    - `False`（默认）→ `top_k` 是**条数**。评估集（`scripts/rag_eval.py` 的 recall@5）
      量的就是条的命中，必须保持这个语义，否则历史和现在的数不可比。
    - `True` → `top_k` 是**章数**。先按 RRF 顺序取章，再把该章全部事实补进来
      （标 `expanded=True`）。章内没被召回的那些才是「上下文」，不是「答案」——
      43 条语料一章 10~11 条 / 约 250 token，只给其中一句必然断因果。

    开了扩展就**不跑重排**：重排是为了在候选里挑最好的那几条注入，整章都进之后
    它只剩排序意义；20 条候选在 CPU 上约 170ms，不值。

    `uid` / `trace_id` 只写进返回值（现在还没接 panel_events，等注入层一起接），
    但参数先开出来，避免接入时改签名。
    `encoder` 是测试钩子，透传给编码层，让边界测试不用加载真实模型。
    """
    db_path = db_path or os.environ.get("RAG_WORLD_DB")
    if not db_path:
        raise RuntimeError("没给 db_path，也没设 RAG_WORLD_DB")
    # 读路径不许悄悄建文件：库不存在就是「还没建索引」，得让调用方知道
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"索引文件不存在：{db_path}，先跑 rag_index_build()")
    t = {}
    t0 = time.perf_counter()
    con = rag_db_connect(db_path)
    try:
        meta = _index_meta(con)
        rows = con.execute(
            "SELECT chunk_id,chapter,chapter_title,entity,text,tier,tokens,embedding "
            "FROM world_chunk"
        ).fetchall()
    finally:
        con.close()
    ids = [r[0] for r in rows]
    if not ids:  # 索引建过但没内容：不许抛异常，要能如实报「0 命中」
        return {
            "query": query,
            "top_k": top_k,
            "uid": uid,
            "trace_id": trace_id,
            "results": [],
            "meta": meta,
            "latency": {"load_ms": round((time.perf_counter() - t0) * 1000, 2)},
            "candidates": {"vector": 0, "bm25": 0},
            "chapters": [],
            "expand_chapters": False,
            "expand_reason": "empty_index",
            "empty": True,
            "empty_reason": "empty_index",
        }
    docs_tokens = [json.loads(r[6]) for r in rows]
    mat = np.vstack([np.frombuffer(r[7], dtype=np.float32) for r in rows])

    t["load_ms"] = round((time.perf_counter() - t0) * 1000, 2)

    t1 = time.perf_counter()
    qv = rag_embed_texts([QUERY_PREFIX + query], encoder=encoder)[0]
    t["embed_ms"] = round((time.perf_counter() - t1) * 1000, 2)

    t2 = time.perf_counter()
    sims = mat @ qv
    vec_order = [ids[i] for i in np.argsort(-sims)]
    vec_scores = {ids[i]: round(float(sims[i]), 4) for i in range(len(ids))}
    vec_hits = [
        (cid, vec_scores[cid]) for cid in vec_order if vec_scores[cid] >= min_score
    ]
    # 被阈值砍掉的要记下来：不然「没召回」和「召回了被阈值砍」分不开
    vec_dropped = [
        {"chunk_id": cid, "score": vec_scores[cid]}
        for cid in vec_order
        if vec_scores[cid] < min_score
    ]
    t["vector_ms"] = round((time.perf_counter() - t2) * 1000, 2)

    t3 = time.perf_counter()
    bm = _bm25_scores(_tokenize(query), docs_tokens)
    bm_arr = np.array(bm)
    bm_order = [ids[i] for i in np.argsort(-bm_arr) if bm_arr[i] > 0]
    bm_scores = {ids[i]: round(float(bm_arr[i]), 4) for i in range(len(ids))}
    t["bm25_ms"] = round((time.perf_counter() - t3) * 1000, 2)

    fused = _rrf([("vector", [c for c, _ in vec_hits]), ("bm25", bm_order)])
    by_id = {r[0]: r for r in rows}
    recalled_ids = {x["chunk_id"] for x in fused}
    keep_chapters, expand_reason = False, "off"
    if expand_chapters and fused:
        keep_chapters, expand_reason = _expand_allowed(query, len(bm_order))
    chapters = []
    if keep_chapters:
        # top_k 在这里是**章数**：按 RRF 顺序取章，再把章内全部事实补进来。
        for x in fused:
            ch = by_id[x["chunk_id"]][1]
            if ch not in chapters:
                chapters.append(ch)
            if len(chapters) >= top_k:
                break
        kept = [x for x in fused if by_id[x["chunk_id"]][1] in chapters]
        got = {x["chunk_id"] for x in kept}
        # 同章没被召回的事实也补：rrf 记 0，sources 记 chapter，方便埋点区分
        for r in sorted(rows, key=lambda r: r[0]):
            if r[1] in chapters and r[0] not in got:
                kept.append({"chunk_id": r[0], "rrf": 0.0, "sources": ["chapter"]})
                got.add(r[0])
        kept.sort(
            key=lambda x: (chapters.index(by_id[x["chunk_id"]][1]), x["chunk_id"])
        )
        trimmed = [x for x in fused if x["chunk_id"] not in got]
    else:
        # 非扩展：`top_k` 就是条数。别在这里写死常量 —— 写死会让调用方传的
        # top_k 静默失效，而评估集量的正是「前 N 条里有没有答案」。
        kept = fused[:top_k]
        trimmed = fused[top_k:]
    out = []
    for item in kept:
        r = by_id[item["chunk_id"]]
        out.append(
            {
                "chunk_id": r[0],
                "chapter": r[1],
                "chapter_title": r[2],
                "entity": r[3],
                "text": r[4],
                "tier": r[5],
                "rrf": item["rrf"],
                "sources": item["sources"],
                "vector": vec_scores.get(r[0]),
                "bm25": bm_scores.get(r[0]),
                "expanded": keep_chapters and item["chunk_id"] not in recalled_ids,
            }
        )

    if rerank and out and not keep_chapters:
        t4 = time.perf_counter()
        rr = rag_rerank_scores(query, [x["text"] for x in out])
        for x, s in zip(out, rr):
            x["rerank"] = round(s, 4)
        out.sort(key=lambda x: -x["rerank"])
        t["rerank_ms"] = round((time.perf_counter() - t4) * 1000, 2)

    # 空召回三分：索引空 / 两路候选都没有 / 融合结果被 top_k 截掉
    if not out:
        if not vec_hits and not bm_order:
            empty_reason = "no_candidates"
        elif fused:
            empty_reason = "trimmed"  # 理论上到不了这（top_k>0 且 fused 非空），占位
        else:
            empty_reason = "filtered"
    else:
        empty_reason = None

    result = {
        "query": query,
        "top_k": top_k,
        "uid": uid,
        "trace_id": trace_id,
        "results": out,
        "meta": meta,
        "latency": t,
        "reranked": bool(rerank) and not keep_chapters,
        "chapters": chapters,
        "expand_chapters": keep_chapters,
        "expand_reason": expand_reason,
        "candidates": {"vector": len(vec_hits), "bm25": len(bm_order)},
        "empty": not out,
        "empty_reason": empty_reason,
        # 两路各自的命中序（含被裁），排查「它凭什么排第 2」用的
        "recall": {
            "vector": [{"chunk_id": c, "score": s} for c, s in vec_hits],
            "bm25": [{"chunk_id": c, "score": bm_scores[c]} for c in bm_order],
            "vector_dropped": vec_dropped,
            "trimmed": [x["chunk_id"] for x in trimmed],
        },
    }
    if with_detail:
        result["detail"] = result["recall"]
    return result


# ---------------------------------------------------------------- 模块出口
#
# 上面都是「检索」这一件事的零件。对外只暴露一个出口：输入一句用户的话，
# 输出一段可以直接拼进 prompt 的设定文本。
# 它不碰记忆、不拼抬头、不管谁先谁后——那是装配层的事。

# 2026-11-25：200 → 520。理由：注入单位从「条」改「章」后，一章 10~11 条约
# 250~270 token，200 装不下一章就被砍成半截——那等于改了等于没改。
# 520 可容两章。实测 num_ctx=32768（qwen2.5:14b，无 PARAMETER num_ctx），
# 提示词总预算 4000，520 占 13%，装得下。
DEFAULT_WORLD_BUDGET = 520


def rag_world_context(
    query,
    db_path=None,
    top_k=2,
    budget=DEFAULT_WORLD_BUDGET,
    trace_id=None,
    encoder=None,
    rerank=True,
    gate=RAG_GATE_ENABLED,
    gap_min=RAG_GATE_GAP_MIN,
    rerank_min=RAG_GATE_RERANK_MIN,
    expand_chapters=True,
):
    """世界观模块的唯一出口：用户输入 → prompt 片段。

    返回 `text` 为空串表示这一轮不注入（检索没命中 / 闸门拒绝 / 预算砍光），
    三种情况的区别在 `empty_reason`，不用调用方猜。

    闸门放在这里而不是装配层：它只看世界观候选，跟记忆无关；
    放在装配层会让装配层反过来理解世界观内部结构。

    **`top_k` 默认是章数**（`expand_chapters=True`）。要按条取的老调用方显式传
    `expand_chapters=False`——评估集那种按条量命中率的场景必须传。
    """
    from rag.rag_budget import rag_budget_pack

    db_path = db_path or os.environ.get("RAG_WORLD_DB")
    if not db_path:
        raise RuntimeError("没给 db_path，也没设 RAG_WORLD_DB")

    search = rag_world_search(
        query,
        top_k=top_k,
        db_path=db_path,
        trace_id=trace_id,
        encoder=encoder,
        rerank=rerank,
        expand_chapters=expand_chapters,
    )
    decision = rag_gate_decide(search, gap_min=gap_min, rerank_min=rerank_min)
    if not gate:
        decision = dict(decision, inject=True, reason="gate_off")

    dropped = []
    if decision["inject"]:
        src = search["results"]
    else:
        src = []
        # 可归因：整批被拒也要留下原因，不能静默丢
        for x in search["results"]:
            dropped.append(
                {
                    "id": x["chunk_id"],
                    "reason": "gate_rejected",
                    "gate_reason": decision["reason"],
                }
            )

    packed, used = rag_budget_pack(
        [
            {
                "chunk_id": x["chunk_id"],
                "text": x["text"],
                "chapter_title": x.get("chapter_title"),
                "tier": x.get("tier"),
                "rrf": x.get("rrf"),
            }
            for x in src
        ],
        budget,
        0,
        dropped,
    )

    # 按章分组：同一章的事实放一起，模型更容易看出这是「设定」不是「对话」
    # 渲染口径与全量路径共用 `_render_world_block`，两条路必须逐字一致
    text = _render_world_block(packed)

    for x in packed:
        x["source"] = "world"

    return {
        "text": text,
        "items": packed,
        "tokens": used,
        "dropped": dropped,
        "query": query,
        "candidates": search["candidates"],
        "chapters": search.get("chapters") or [],
        "expand_reason": search.get("expand_reason"),
        "empty": not text,
        # 注入了就不该有 empty_reason。原来的三元链漏了「非空」这一支，
        # 导致成功注入的轮次也报 all_dropped，埋点里看着像全被砍了。
        "empty_reason": (
            None
            if text
            else "empty_index"
            if search.get("empty_reason") == "empty_index"
            else "gate_rejected"
            if not decision["inject"]
            else "no_candidates"
            if not search["results"]
            else "all_dropped"
        ),
        "gate": decision,
        "latency": {"search_ms": round(sum(search["latency"].values()), 2)},
    }


# ---------------------------------------------------------------- 全量常驻
#
# 2026-11-25 三期：43 条 / 1025 字 / 约 1050 token 的语料，不再走检索，整块常驻。
# 理由不是「检索不好」，而是「为这 1050 token 维护一整套召回链，换来的是每一轮都可能
# 错一次」——跨章错判、判 weak 回退、别名没覆盖，三类残余失败全部由「要不要检索」带来。
#
# 检索层一行不删：评估集按条量命中要用它，杂谈底座扩张后要回来，出问题时它是唯一对照。

# 全量文本的容量上限，超了**不裁**，只置 over_budget=True 当退出信号。
# 43 条实测 1050 token；1100 留 5% 余量。真超了说明该回章级注入（见方案 A9.8）。
DEFAULT_WORLD_FULL_BUDGET = 1100


def _render_world_block(items):
    """按章分组渲染成一段设定文本。**唯一的渲染口径**，全量路径与检索路径共用。

    检索路径原来是就地分组（`rag_world_context` 里那几行），提出来是为了让两条路
    的输出逐字可比——两条渲染各写一份，迟早会分叉，而分叉的表现是「同一份事实
    换个路径读出来排版不一样」，排查时极难看出来。
    """
    grouped = {}
    for x in items:
        grouped.setdefault(x.get("chapter_title") or "设定", []).append(x["text"])
    lines = []
    for title, texts in grouped.items():
        lines.append(f"【{title}】")
        lines += [f"- {t}" for t in texts]
    return "\n".join(lines)


def rag_world_full_context(
    db_path=None, budget=DEFAULT_WORLD_FULL_BUDGET, with_short=True
):
    """全量世界观：整库读出来，按章分组，交给 prompt 常驻。

    与 `rag_world_context` 的区别只有三点：不检索、不过闸门、不按条裁剪。
    返回结构对齐它，调用方可以互换。

    `short` 是给 `prompt_compose` 降档用的短版（T1 核心事实 + 四章概括，约 195 token）。
    那是「我知道我是谁、知道有哪几章」，比整层消失体面得多。
    `over_budget=True` 不裁内容，只是信号：语料已经长到不该常驻了。
    """
    from rag.rag_budget import rag_estimate_tokens

    db_path = db_path or os.environ.get("RAG_WORLD_DB")
    if not db_path:
        raise RuntimeError("没给 db_path，也没设 RAG_WORLD_DB")
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"索引文件不存在：{db_path}，先跑 rag_index_build()")

    t0 = time.perf_counter()
    con = rag_db_connect(db_path)
    try:
        meta = _index_meta(con)
        rows = con.execute(
            "SELECT chunk_id,chapter,chapter_title,chapter_sum,entity,text,tier "
            "FROM world_chunk ORDER BY chapter, chunk_id"
        ).fetchall()
    finally:
        con.close()

    items = [
        {
            "chunk_id": r[0],
            "chapter": r[1],
            "chapter_title": r[2],
            "chapter_sum": r[3],
            "entity": r[4],
            "text": r[5],
            "tier": r[6],
            "source": "world",
        }
        for r in rows
    ]
    text = _render_world_block(items)
    tokens = rag_estimate_tokens(text)

    short, short_tokens = "", 0
    if with_short and items:
        # 短版只放两类：T1（常驻核心）+ 每章一句概括。顺序跟全量一致，方便人对照。
        core = [x for x in items if x["tier"] == "T1"]
        seen, sums = set(), []
        for x in items:
            ch = x["chapter"]
            if ch in seen or not (x.get("chapter_sum") or ""):
                continue
            seen.add(ch)
            sums.append(f"- {x['chapter_title']}：{x['chapter_sum']}")
        parts = []
        if core:
            parts.append("【核心】")
            parts += [f"- {x['text']}" for x in core]
        if sums:
            parts.append("【章节概览】")
            parts += sums
        short = "\n".join(parts)
        short_tokens = rag_estimate_tokens(short)

    return {
        "text": text,
        "short": short,
        "items": items,
        "tokens": tokens,
        "short_tokens": short_tokens,
        "chapters": sorted({x["chapter"] for x in items}),
        "meta": meta,
        "over_budget": tokens > budget,
        "budget": budget,
        "empty": not text,
        "empty_reason": None if text else "empty_index",
        "latency": {"load_ms": round((time.perf_counter() - t0) * 1000, 2)},
    }

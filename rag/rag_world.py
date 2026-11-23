# -*- coding: utf-8 -*-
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
import sqlite3
import time
from collections import Counter
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import jieba
import numpy as np

# 编码能力不属于世界观，也不属于记忆——放在底层模块，两边共用同一份，
# 这样「换掉世界观检索」不会把记忆一起弄坏。re-export 是给老调用方留的路。
from rag.rag_encode import (MODEL_DIM, MODEL_NAME, QUERY_PREFIX,  # noqa: F401
                            RAG_MODEL_LOAD_LOCK, rag_embed_texts)
from rag.rag_sqlite import rag_db_connect
# 闸门只判世界观候选，所以它属于这一层，不属于装配层
from rag.rag_gate import (RAG_GATE_ENABLED, RAG_GATE_GAP_MIN,
                          RAG_GATE_RERANK_MIN, rag_gate_decide)
RRF_K = 20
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
                chunks.append({"chunk_id": cid, "chapter": cur_ch,
                               "chapter_title": cur_title,
                               "chapter_sum": cur_sum or "",
                               "entity": cur_entity or "",
                               "text": text, "tier": tier})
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
                (c["chunk_id"], c["chapter"], c["chapter_title"], c["chapter_sum"],
                 c["entity"], c["text"], c["tier"],
                 json.dumps(_tokenize(c["text"] + c["chapter_title"]), ensure_ascii=False),
                 int(v.shape[0]), v.tobytes()))
        meta = {
            "domain": "world", "content_hash": content_hash,
            "chunk_count": len(chunks), "model": MODEL_NAME, "dim": int(vecs.shape[1]),
            "built_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "source": os.path.basename(md_path),
        }
        con.execute("INSERT INTO recall_index_meta VALUES (?,?,?,?,?,?,?)",
                    tuple(meta.values()))
        con.commit()
    finally:
        con.close()

    meta["build_ms"] = int((time.perf_counter() - t0) * 1000)
    meta["skipped"] = skipped
    return meta


def _index_meta(con):
    row = con.execute(
        "SELECT content_hash,chunk_count,model,dim,built_at FROM recall_index_meta "
        "WHERE domain='world'").fetchone()
    if not row:
        raise RuntimeError("索引不存在或没写 meta，先跑 rag_index_build()")
    meta = dict(zip(("content_hash", "chunk_count", "model", "dim", "built_at"), row))
    # 换模型不重建索引 = 维度相同也语义错位，这里必须拦
    if meta["model"] != MODEL_NAME or meta["dim"] != MODEL_DIM:
        raise RuntimeError(
            f"索引是 {meta['model']}({meta['dim']}维) 建的，当前模型 {MODEL_NAME}"
            f"({MODEL_DIM}维)，需重建索引")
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
            s += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(d) / max(avgdl, 1)))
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
    return [{"chunk_id": cid, "rrf": round(score, 6), "sources": sources[cid]}
            for cid, score in order]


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


def rag_world_search(query, top_k=5, db_path=None, min_score=MIN_SCORE,
                     uid=None, trace_id=None, with_detail=False, encoder=None,
                     rerank=False):
    """三路召回 + RRF 融合。

    `min_score` 是**向量路**的阈值（0~1），只用来过滤明显不相关；
    融合后的排序不设绝对阈值——RRF 的分数没有物理含义，不能和余弦比。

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
            "FROM world_chunk").fetchall()
    finally:
        con.close()
    ids = [r[0] for r in rows]
    if not ids:  # 索引建过但没内容：不许抛异常，要能如实报「0 命中」
        return {"query": query, "top_k": top_k, "uid": uid, "trace_id": trace_id,
                "results": [], "meta": meta,
                "latency": {"load_ms": round((time.perf_counter() - t0) * 1000, 2)},
                "candidates": {"vector": 0, "bm25": 0},
                "empty": True, "empty_reason": "empty_index"}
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
    vec_hits = [(cid, vec_scores[cid]) for cid in vec_order if vec_scores[cid] >= min_score]
    # 被阈值砍掉的要记下来：不然「没召回」和「召回了被阈值砍」分不开
    vec_dropped = [{"chunk_id": cid, "score": vec_scores[cid]}
                   for cid in vec_order if vec_scores[cid] < min_score]
    t["vector_ms"] = round((time.perf_counter() - t2) * 1000, 2)

    t3 = time.perf_counter()
    bm = _bm25_scores(_tokenize(query), docs_tokens)
    bm_arr = np.array(bm)
    bm_order = [ids[i] for i in np.argsort(-bm_arr) if bm_arr[i] > 0]
    bm_scores = {ids[i]: round(float(bm_arr[i]), 4) for i in range(len(ids))}
    t["bm25_ms"] = round((time.perf_counter() - t3) * 1000, 2)

    fused = _rrf([("vector", [c for c, _ in vec_hits]),
                  ("bm25", bm_order)])
    by_id = {r[0]: r for r in rows}
    kept, trimmed = fused[:top_k], fused[top_k:]
    out = []
    for item in kept:
        r = by_id[item["chunk_id"]]
        out.append({"chunk_id": r[0], "chapter": r[1], "chapter_title": r[2],
                    "entity": r[3], "text": r[4], "tier": r[5],
                    "rrf": item["rrf"], "sources": item["sources"],
                    "vector": vec_scores.get(r[0]), "bm25": bm_scores.get(r[0])})

    if rerank and out:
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

    result = {"query": query, "top_k": top_k, "uid": uid, "trace_id": trace_id,
              "results": out, "meta": meta, "latency": t, "reranked": bool(rerank),
              "candidates": {"vector": len(vec_hits), "bm25": len(bm_order)},
              "empty": not out, "empty_reason": empty_reason,
              # 两路各自的命中序（含被裁），排查「它凭什么排第 2」用的
              "recall": {
                  "vector": [{"chunk_id": c, "score": s} for c, s in vec_hits],
                  "bm25": [{"chunk_id": c, "score": bm_scores[c]} for c in bm_order],
                  "vector_dropped": vec_dropped,
                  "trimmed": [x["chunk_id"] for x in trimmed]}}
    if with_detail:
        result["detail"] = result["recall"]
    return result


# ---------------------------------------------------------------- 模块出口
#
# 上面都是「检索」这一件事的零件。对外只暴露一个出口：输入一句用户的话，
# 输出一段可以直接拼进 prompt 的设定文本。
# 它不碰记忆、不拼抬头、不管谁先谁后——那是装配层的事。

DEFAULT_WORLD_BUDGET = 200


def rag_world_context(query, db_path=None, top_k=3, budget=DEFAULT_WORLD_BUDGET,
                      trace_id=None, encoder=None, rerank=True,
                      gate=RAG_GATE_ENABLED, gap_min=RAG_GATE_GAP_MIN,
                      rerank_min=RAG_GATE_RERANK_MIN):
    """世界观模块的唯一出口：用户输入 → prompt 片段。

    返回 `text` 为空串表示这一轮不注入（检索没命中 / 闸门拒绝 / 预算砍光），
    三种情况的区别在 `empty_reason`，不用调用方猜。

    闸门放在这里而不是装配层：它只看世界观候选，跟记忆无关；
    放在装配层会让装配层反过来理解世界观内部结构。
    """
    from rag.rag_budget import rag_budget_pack

    db_path = db_path or os.environ.get("RAG_WORLD_DB")
    if not db_path:
        raise RuntimeError("没给 db_path，也没设 RAG_WORLD_DB")

    search = rag_world_search(query, top_k=top_k, db_path=db_path,
                              trace_id=trace_id, encoder=encoder, rerank=rerank)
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
            dropped.append({"id": x["chunk_id"], "reason": "gate_rejected",
                            "gate_reason": decision["reason"]})

    packed, used = rag_budget_pack(
        [{"chunk_id": x["chunk_id"], "text": x["text"],
          "chapter_title": x.get("chapter_title"), "tier": x.get("tier"),
          "rrf": x.get("rrf")} for x in src],
        budget, 0, dropped)

    # 按章分组：同一章的事实放一起，模型更容易看出这是「设定」不是「对话」
    grouped = {}
    for x in packed:
        grouped.setdefault(x.get("chapter_title") or "设定", []).append(x["text"])
    lines = []
    for title, texts in grouped.items():
        lines.append(f"【{title}】")
        lines += [f"- {t}" for t in texts]
    text = "\n".join(lines)

    for x in packed:
        x["source"] = "world"

    return {
        "text": text,
        "items": packed,
        "tokens": used,
        "dropped": dropped,
        "query": query,
        "candidates": search["candidates"],
        "empty": not text,
        "empty_reason": ("empty_index" if search.get("empty_reason") == "empty_index"
                         else "gate_rejected" if not decision["inject"]
                         else "no_candidates" if not search["results"]
                         else "all_dropped"),
        "gate": decision,
        "latency": {"search_ms": round(sum(search["latency"].values()), 2)},
    }

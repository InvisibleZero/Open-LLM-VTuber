# -*- coding: utf-8 -*-
"""RAG 检索层边界测试。用 mock encoder 测，不加载真实模型。

覆盖第六项埋点检测修出来的行为：空索引、阈值丢弃、版本不符、裁剪、空召回三分。
"""

import os
import sqlite3
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from rag.rag_world import (MODEL_DIM, MODEL_NAME, rag_embed_texts,
                           rag_world_search)

DB = os.path.normpath(os.path.join(ROOT, "..", "..", "..", "Workspaces",
                                   "World", "shenqinghan", "world.db"))


def _mk_db(path, rows, meta=None):
    con = sqlite3.connect(path)
    con.executescript("""
    DROP TABLE IF EXISTS world_chunk;
    DROP TABLE IF EXISTS recall_index_meta;
    CREATE TABLE world_chunk (chunk_id TEXT PRIMARY KEY, chapter INTEGER,
      chapter_title TEXT, chapter_sum TEXT, entity TEXT, text TEXT, tier TEXT,
      tokens TEXT, dim INTEGER, embedding BLOB);
    CREATE TABLE recall_index_meta (domain TEXT PRIMARY KEY, content_hash TEXT,
      chunk_count INTEGER, model TEXT, dim INTEGER, built_at TEXT, source TEXT);
    """)
    for cid, title, text, vec in rows:
        con.execute("INSERT INTO world_chunk VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (cid, 1, title, "", "", text, "T2", "[]", MODEL_DIM, vec))
    con.execute("INSERT INTO recall_index_meta VALUES (?,?,?,?,?,?,?)",
                ("world", "test", len(rows), MODEL_NAME, MODEL_DIM, "now", "t") if meta is None
                else meta)
    con.commit()
    con.close()


def _onehot(dim, idx):
    v = np.zeros(dim, dtype=np.float32)
    v[idx] = 1.0
    # 归一化后仍是指向性向量（模 1），点积即余弦
    return (v / np.linalg.norm(v)).tobytes()


def _sim_vec(dim, idx, scale=1.0):
    """构造一个与 _onehot(dim,idx) 点积为 scale 的 query 向量（scale∈[0,1]）。"""
    v = np.zeros(dim, dtype=np.float32)
    v[idx] = scale
    return v.astype(np.float32)


def test_empty_index():
    d = tempfile.mkdtemp()
    p = os.path.join(d, "e.db")
    _mk_db(p, [])
    r = rag_world_search("x", db_path=p)
    assert r["empty"] is True and r["empty_reason"] == "empty_index"
    assert r["candidates"] == {"vector": 0, "bm25": 0}


def test_threshold_drop_is_visible():
    # 两条 chunk，query 与第一条余弦 0.95、与第二条 0.10；阈值 0.5 只留第一条
    d = tempfile.mkdtemp()
    p = os.path.join(d, "e.db")
    _mk_db(p, [("a", "章", "妹妹在伦敦读书", _onehot(MODEL_DIM, 0)),
               ("b", "章", "办公室在 32 层", _onehot(MODEL_DIM, 100))])

    def enc(texts):
        return np.array([_sim_vec(MODEL_DIM, 0, 0.95) if "妹妹" in t
                         else _sim_vec(MODEL_DIM, 100, 0.10) for t in texts],
                        dtype=np.float32)

    r = rag_world_search("你妹妹", db_path=p, min_score=0.5, encoder=enc)
    # 第二条应被阈值砍掉，且能在 recall.vector_dropped 里看到
    dropped_ids = [x["chunk_id"] for x in r["recall"]["vector_dropped"]]
    assert "b" in dropped_ids, r["recall"]
    assert r["candidates"]["vector"] == 1, r["candidates"]


def test_version_mismatch_raises():
    d = tempfile.mkdtemp()
    p = os.path.join(d, "e.db")
    _mk_db(p, [("a", "章", "x", _onehot(MODEL_DIM, 0))],
           meta=("world", "t", 1, "BAAI/bge-m3", 1024, "now", "t"))
    try:
        rag_world_search("x", db_path=p)
        raise AssertionError("换模型没拦住")
    except RuntimeError as e:
        assert "bge-m3" in str(e)


def test_missing_db_raises_no_create():
    d = tempfile.mkdtemp()
    p = os.path.join(d, "nope.db")
    try:
        rag_world_search("x", db_path=p)
        raise AssertionError("文件不存在没拦")
    except FileNotFoundError:
        pass
    assert not os.path.exists(p), "读路径建了空文件"


def test_trim_is_visible():
    d = tempfile.mkdtemp()
    p = os.path.join(d, "e.db")
    rows = [(f"c{i}", "章", f"事实 {i}", _onehot(MODEL_DIM, i)) for i in range(5)]
    _mk_db(p, rows)

    def enc(texts):
        # 让 query 与 5 条都同向，融合后 5 条都进 RRF，top_k=2 裁掉 3 条
        return np.array([_sim_vec(MODEL_DIM, 0, 0.9)] * len(texts), dtype=np.float32)

    r = rag_world_search("q", db_path=p, top_k=2, min_score=0.0, encoder=enc)
    assert len(r["results"]) == 2, r["results"]
    assert len(r["recall"]["trimmed"]) >= 3, "被 top_k 裁掉的没记下来"


def test_embed_encoder_injection():
    # encoder 注入路径：不加载模型也能返回同形状
    def enc(texts):
        return np.zeros((len(texts), MODEL_DIM), dtype=np.float32)
    out = rag_embed_texts(["a", "b"], encoder=enc)
    assert out.shape == (2, MODEL_DIM)


def test_build_and_search_real_index():
    # 只验真实索引能被当前代码读到（不重训，避免加载模型）
    if not os.path.exists(DB):
        return
    r = rag_world_search("你妹妹在哪读书", top_k=3, db_path=DB)
    assert "results" in r and "empty_reason" in r


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"\n{len(fns)} tests passed")

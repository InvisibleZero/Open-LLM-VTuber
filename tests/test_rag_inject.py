# -*- coding: utf-8 -*-
"""R8 注入层的边界测试：预算、隔离、空召回三分。全用 mock encoder，不加载模型。"""

import os
import sqlite3
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from rag.rag_inject import rag_context_build, rag_estimate_tokens
from rag.rag_memory import rag_memory_seed
from rag.rag_world import MODEL_DIM, MODEL_NAME


def _onehot(idx):
    v = np.zeros(MODEL_DIM, dtype=np.float32)
    v[idx] = 1.0
    return (v / np.linalg.norm(v)).tobytes()


def _mk_db(path, chunks, mem_rows=()):
    con = sqlite3.connect(path)
    con.executescript("""
    CREATE TABLE world_chunk (chunk_id TEXT PRIMARY KEY, chapter INTEGER,
      chapter_title TEXT, chapter_sum TEXT, entity TEXT, text TEXT, tier TEXT,
      tokens TEXT, dim INTEGER, embedding BLOB);
    CREATE TABLE recall_index_meta (domain TEXT PRIMARY KEY, content_hash TEXT,
      chunk_count INTEGER, model TEXT, dim INTEGER, built_at TEXT, source TEXT);
    CREATE TABLE memory_item (item_id TEXT PRIMARY KEY, uid TEXT NOT NULL,
      kind TEXT, text TEXT, status TEXT, effective_from TEXT,
      effective_until TEXT, origin_trace TEXT, dim INTEGER, embedding BLOB);
    """)
    for i, (cid, title, text) in enumerate(chunks):
        con.execute("INSERT INTO world_chunk VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (cid, 1, title, "", "", text, "T2", "[]", MODEL_DIM, _onehot(i)))
    con.execute("INSERT INTO recall_index_meta VALUES (?,?,?,?,?,?,?)",
                ("world", "t", len(chunks), MODEL_NAME, MODEL_DIM, "now", "t"))
    for r in mem_rows:
        con.execute("INSERT INTO memory_item VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (r["item_id"], r["uid"], r.get("kind"), r["text"],
                     r.get("status", "active"), None, None, None, MODEL_DIM, _onehot(0)))
    con.commit()
    con.close()


def _vec(idx):
    """float32 单位向量（encoder 用）；`_onehot` 返回的是落盘用的 bytes。"""
    v = np.zeros(MODEL_DIM, dtype=np.float32)
    v[idx] = 1.0
    return v / np.linalg.norm(v)


def _enc(texts):
    return np.array([_vec(0)] * len(texts), dtype=np.float32)


def _fixture():
    d = tempfile.mkdtemp()
    p = os.path.join(d, "t.db")
    _mk_db(p,
           [("w1-001", "生平与身份", "沈清寒 28 岁，是本市最年轻的跨国集团总裁。"),
            ("w1-002", "生平与身份", "沈清寒 25 岁那年父亲去世，提前接手集团。")],
           [{"item_id": "m-1", "uid": "bilibili:1", "kind": "pref",
             "text": "喜欢被叫阿甲。"},
            {"item_id": "m-2", "uid": "qq:1", "kind": "pref",
             "text": "喜欢简短回答。"}])
    return p


def test_block_has_both_layers():
    p = _fixture()
    r = rag_context_build("bilibili:1", "沈清寒几岁", db_path=p, encoder=_enc, rerank=False)
    assert "【这位观众】" in r["block"]
    assert "【生平与身份】" in r["block"]
    assert r["inject_tokens"] == rag_estimate_tokens(r["block"])


def test_budget_cut_is_recorded():
    p = _fixture()
    # 预算给 5 token，塞不下任何一条事实 → 全部 over_budget
    r = rag_context_build("bilibili:1", "沈清寒几岁", db_path=p, encoder=_enc, rerank=False,
                          world_tokens=5, memory_tokens=5)
    reasons = {d["reason"] for d in r["dropped"]}
    assert "over_budget" in reasons, r["dropped"]
    assert r["block"] == ""
    assert r["empty_reason"] == "all_dropped", r["empty_reason"]


def test_uid_isolated():
    p = _fixture()
    a = rag_context_build("bilibili:1", "沈清寒几岁", db_path=p, encoder=_enc, rerank=False)
    b = rag_context_build("qq:1", "沈清寒几岁", db_path=p, encoder=_enc, rerank=False)
    assert "阿甲" in a["block"]
    assert "简短" not in a["block"]
    assert "简短" in b["block"]
    assert "阿甲" not in b["block"]


def test_unknown_uid_no_memory():
    p = _fixture()
    r = rag_context_build("bilibili:404", "沈清寒几岁", db_path=p, encoder=_enc, rerank=False)
    assert "【这位观众】" not in r["block"]
    assert r["memory"]["hits"] == 0


def test_sources_are_separable():
    """两段拼成一块之后，必须还能分清哪条是记忆、哪条是世界观。

    合流不标来源，日志里看到「喂了 3 条」就分不清是谁贡献的——
    排查「记忆到底有没有生效」时只能靠猜。
    """
    p = _fixture()
    r = rag_context_build("bilibili:1", "沈清寒几岁", db_path=p, encoder=_enc, rerank=False)
    assert r["sources"]["memory"] >= 1, r["sources"]
    assert r["sources"]["world"] >= 1, r["sources"]
    kinds = {x.get("source") for x in r["items"]}
    assert kinds == {"memory", "world"}, kinds


def test_empty_query_rejected():
    p = _fixture()
    try:
        rag_context_build("bilibili:1", "   ", db_path=p, encoder=_enc, rerank=False)
        raise AssertionError("空 query 没拦住")
    except RuntimeError:
        pass


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"\n{len(fns)} tests passed")

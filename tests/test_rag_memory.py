# -*- coding: utf-8 -*-
"""记忆模块的独立测试：不加载模型、不需要世界观模块在场。

这个文件存在的理由就是「解耦」这件事本身——如果记忆模块还得靠世界观模块
才能跑起来，这些用例根本写不出来。
"""

import os
import sqlite3
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from rag.rag_encode import MODEL_DIM
from rag.rag_memory import (_DDL, rag_memory_context, rag_memory_extract,
                            rag_memory_forget, rag_memory_list,
                            rag_memory_write)


def _enc(texts):
    """单位向量，全同向：只要不崩、条数对就行，测的不是语义排序。"""
    v = np.ones(MODEL_DIM, dtype=np.float32)
    return np.array([v / np.linalg.norm(v)] * len(texts), dtype=np.float32)


def _db():
    d = tempfile.mkdtemp()
    p = os.path.join(d, "m.db")
    con = sqlite3.connect(p)
    con.executescript(_DDL)
    con.commit()
    con.close()
    return p


def test_extract_basics():
    assert rag_memory_extract("以后叫我小王")[0]["text"] == "希望被叫「小王」"
    assert rag_memory_extract("我叫小李")[0]["text"] == "自称「小李」"
    assert rag_memory_extract("我特别喜欢甜的")[0]["text"] == "喜欢甜的"
    assert rag_memory_extract("我不喜欢香菜")[0]["text"] == "不喜欢香菜"
    assert rag_memory_extract("记住我周五不上线")[0]["kind"] == "agreement"


def test_extract_rejects_half_sentences():
    """宁可漏，不可错：记错一条会跟着观众进每一轮对话。"""
    for q in ("你叫什么名字", "我叫你别说了", "我喜欢你", "我叫什么来着", "主播你好可爱"):
        assert rag_memory_extract(q) == [], q


def test_extract_agreement_allows_negation():
    """「不上线」是正常的约定内容，不能被否定词规则误杀。"""
    got = rag_memory_extract("记住我周五不上线")
    assert len(got) == 1 and "不上线" in got[0]["text"], got


def test_write_dedup():
    p = _db()
    a = rag_memory_write("bilibili:1", "以后叫我小王", db_path=p, encoder=_enc)
    b = rag_memory_write("bilibili:1", "以后叫我小王", db_path=p, encoder=_enc)
    assert len(a["written"]) == 1
    assert b["written"] == []          # 第二遍不该再长一条
    assert len(rag_memory_list("bilibili:1", db_path=p)) == 1


def test_write_cap_archives_oldest():
    p = _db()
    for i in range(22):
        rag_memory_write("bilibili:1", f"我喜欢测试口味{i}号", db_path=p, encoder=_enc)
    active = rag_memory_list("bilibili:1", db_path=p)
    allrows = rag_memory_list("bilibili:1", db_path=p, include_inactive=True)
    assert len(active) == 20, len(active)
    assert len(allrows) == 22, len(allrows)
    assert len([x for x in allrows if x["status"] == "archived"]) == 2


def test_context_isolated_between_uids():
    p = _db()
    rag_memory_write("bilibili:a", "以后叫我阿甲", db_path=p, encoder=_enc)
    rag_memory_write("bilibili:b", "以后叫我阿乙", db_path=p, encoder=_enc)
    a = rag_memory_context("bilibili:a", "你叫我啥", db_path=p, encoder=_enc)
    b = rag_memory_context("bilibili:b", "你叫我啥", db_path=p, encoder=_enc)
    assert "阿甲" in a["text"] and "阿乙" not in a["text"]
    assert "阿乙" in b["text"] and "阿甲" not in b["text"]
    assert a["items"][0]["source"] == "memory"


def test_context_empty_for_new_viewer():
    p = _db()
    r = rag_memory_context("bilibili:404", "你叫我啥", db_path=p, encoder=_enc)
    assert r["text"] == ""
    assert r["empty_reason"] == "no_memory"


def test_context_budget_cut():
    p = _db()
    rag_memory_write("bilibili:1", "以后叫我小王", db_path=p, encoder=_enc)
    r = rag_memory_context("bilibili:1", "你叫我啥", db_path=p, encoder=_enc, budget=1)
    assert r["text"] == ""
    assert r["empty_reason"] == "all_dropped"
    assert r["dropped"][0]["reason"] == "over_budget"


def test_list_and_forget():
    p = _db()
    rag_memory_write("bilibili:1", "以后叫我小王", db_path=p, encoder=_enc)
    rows = rag_memory_list("bilibili:1", db_path=p)
    assert len(rows) == 1
    rag_memory_forget(rows[0]["item_id"], db_path=p)
    assert rag_memory_list("bilibili:1", db_path=p) == []


def test_bad_uid_rejected():
    p = _db()
    try:
        rag_memory_write("小王", "以后叫我小王", db_path=p, encoder=_enc)
        raise AssertionError("裸编号没拦住")
    except RuntimeError:
        pass


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"\n{len(fns)} tests passed")

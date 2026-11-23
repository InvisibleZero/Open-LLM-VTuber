# -*- coding: utf-8 -*-
"""闸门决策表的边界测试：四条规矩、可归因、实体命中、无候选。"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from rag.rag_gate import (rag_gate_alias_hit, rag_gate_decide_signals,
                          rag_gate_extract_signals)


def _sig(bm25=0, gap=0.0, rr=None, reranked=True, top1=0.5, alias=None):
    return {"bm25_hits": bm25, "vec_top1": top1, "vec_gap": gap,
            "rerank_top1": rr, "reranked": reranked,
            "alias_hit": bool(alias), "alias_matched": alias or []}


def test_four_rules_all_fail_blocks():
    d = rag_gate_decide_signals(_sig(), 0.05, 0.5)
    assert d["inject"] is False
    assert d["reason"] == "all_rules_failed"
    assert set(d["rules"]) == {"keyword_hit", "clear_winner",
                               "rerank_confident", "entity_hit"}


def test_any_single_rule_passes():
    for key, sig in (
        ("keyword_hit", _sig(bm25=1)),
        ("clear_winner", _sig(gap=0.09)),
        ("rerank_confident", _sig(rr=0.9)),
        ("entity_hit", _sig(alias=["妈妈"])),
    ):
        d = rag_gate_decide_signals(sig, 0.05, 0.5)
        assert d["inject"] is True, key
        assert key in d["rules"] and d["rules"][key] is True
        assert key in d["reason"], d["reason"]


def test_no_candidates_is_not_a_gate_rejection():
    d = rag_gate_decide_signals(_sig(top1=0.0), 0.05, 0.5)
    assert d["inject"] is True
    assert d["reason"] == "no_candidates"


def test_rerank_off_is_not_used_as_evidence():
    d = rag_gate_decide_signals(_sig(rr=0.99, reranked=False), 0.05, 0.5)
    assert d["rules"]["rerank_confident"] is False
    assert d["inject"] is False


def test_alias_table_is_narrow():
    assert rag_gate_alias_hit("你妈妈现在在哪") == ["妈妈"]
    assert rag_gate_alias_hit("今天天气怎么样") == []
    assert rag_gate_alias_hit("你叫什么名字") == []
    assert rag_gate_alias_hit("推荐一部电影给我") == []
    assert rag_gate_alias_hit("帮我算一下 15% 的税") == []


def test_signals_extraction_is_attributable():
    world = {"query": "你妹妹在哪读书", "reranked": True,
             "candidates": {"vector": 2, "bm25": 1},
             "recall": {"vector": [{"chunk_id": "w2-001", "score": 0.51},
                                   {"chunk_id": "w1-004", "score": 0.39}]},
             "results": [{"chunk_id": "w2-001", "rerank": 0.81}]}
    s = rag_gate_extract_signals(world)
    assert s["bm25_hits"] == 1 and s["vec_gap"] == 0.12
    assert s["alias_hit"] is True and "妹妹" in s["alias_matched"]


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"\n{len(fns)} tests passed")

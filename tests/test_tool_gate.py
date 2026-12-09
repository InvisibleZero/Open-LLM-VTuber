# -*- coding: utf-8 -*-
"""意图闸的测试：三种 reason 各自可达、正反问能接住、白名单能拦、可归因。

另外跑一遍固定测试集 `tests/tool_cases.jsonl`——那是线上选错率的分母，
单条断言只能证明「这条规矩在」，跑全集才能证明「这套规矩够用」。

**2026-12-03 重建**：领域从空壳的 weather/movie/game/anime 换成实际工具
time/wiki/search，断言跟着改。
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

from open_llm_vtuber.mcpp.tool_gate import (DEFAULT_ENABLED,  # noqa: E402
                                           tool_gate_decide,
                                           tool_gate_domains,
                                           tool_gate_request_signals)

CASES = os.path.join(ROOT, "tests", "tool_cases.jsonl")


def _cases():
    out = []
    with open(CASES, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not row.get("_head"):
                out.append(row)
    return out


def test_allow_by_interrogative():
    d = tool_gate_decide("现在几点了")
    assert d["allow"] is True and d["reason"] == "allow:time"
    assert d["tool"] == "get_current_time"


def test_allow_by_ab_not_a_without_question_mark():
    """「高不高」没有问号也没有常见疑问词，只靠正反问接住。"""
    d = tool_gate_decide("豆瓣评分高不高")
    assert d["allow"] is True and d["domain"] == "wiki"
    assert any(x.startswith("ab_not_a:") for x in d["signals"])


def test_allow_by_imperative():
    d = tool_gate_decide("推荐一部电影")
    assert d["allow"] is True and d["reason"] == "allow:wiki"


def test_exclamation_is_not_a_request():
    """有领域词但在感叹 —— 不能调，否则等于在她说话中间插一段百科。"""
    d = tool_gate_decide("这部番真好看")
    assert d["allow"] is False and d["reason"] == "deny:not_a_request"
    assert d["domain"] == "wiki"


def test_statement_with_domain_is_not_a_request():
    d = tool_gate_decide("我在打这个游戏")
    assert d["allow"] is False and d["reason"] == "deny:not_a_request"


def test_no_domain_denies_even_with_question():
    for q in ("你叫什么名字", "明天股市怎么样", "给我讲个笑话", "1+1 等于几"):
        assert tool_gate_decide(q)["reason"] == "deny:no_domain", q


def test_whitelist_blocks_search_by_default():
    d = tool_gate_decide("最近有什么热搜吗")
    assert d["allow"] is False and d["reason"] == "deny:no_tool"
    assert d["domain"] == "search"
    assert "search" not in DEFAULT_ENABLED


def test_whitelist_can_enable_search():
    d = tool_gate_decide("最近有什么热搜吗", enabled=DEFAULT_ENABLED + ("search",))
    assert d["allow"] is True and d["tool"] == "search"


def test_disabled_everything_denies():
    d = tool_gate_decide("现在几点了", enabled=())
    assert d["allow"] is False and d["reason"] == "deny:no_tool"


def test_domains_keep_declaration_order():
    """多个领域同时命中时取第一个，保证同一句话永远同一个结果。time 在 wiki 前。"""
    d = tool_gate_domains("现在几点，顺便推荐个游戏")
    assert list(d) == ["time", "wiki"]


def test_empty_and_none_are_safe():
    for q in ("", None, "   "):
        d = tool_gate_decide(q)
        assert d["allow"] is False and d["reason"] == "deny:no_domain"
    assert tool_gate_request_signals(None) == []


def test_fixed_case_set_under_threshold():
    """固定集：错误率 ≤15%（最多错 4 条）。错了要能指出来是哪条。"""
    bad = []
    for c in _cases():
        d = tool_gate_decide(c["q"])
        want = c["expect"]
        got = f"call:{d['domain']}" if d["allow"] else f"no_call:{d['reason'].split(':', 1)[1]}"
        if got != want:
            bad.append((c["id"], c["q"], want, got))
    assert len(bad) <= 4, f"错了 {len(bad)} 条：{bad}"


def test_bridge_entity_counts_as_domain_evidence():
    """桥抽到的专名 = 领域证据：「星露谷物语好玩吗」里没有「游戏/番」这类类别词，
    纯靠词表永远 deny，但桥已经知道那是个具体作品。"""
    q = "星露谷物语好玩吗"
    assert tool_gate_decide(q)["reason"] == "deny:no_domain"      # 不传就不变
    d = tool_gate_decide(q, lookup_entity="星露谷物语")
    assert d["allow"] is True and d["domain"] == "wiki"
    assert d.get("via") == "bridge_entity"


def test_bridge_entity_does_not_lift_non_request():
    """有专名但不是在问 → 仍然 deny。真实弹幕里这种最多：
    「星露谷物语，请」「三国只有一个王朗，就是他」「点歌 黑暗骑士」全是喊话。"""
    for q, ent in (("星露谷物语，请", "星露谷物语"),
                   ("三国只有一个王朗，就是他", "王朗"),
                   ("点歌 黑暗骑士", "黑暗骑士")):
        d = tool_gate_decide(q, lookup_entity=ent)
        assert d["allow"] is False and d["reason"] == "deny:not_a_request"


def test_bridge_entity_keeps_existing_domain_first():
    """句子里本来就有类别词时，不因为专名而改判领域（顺序不变、reason 不变）。"""
    d = tool_gate_decide("原神是什么游戏", lookup_entity="原神")
    assert d["allow"] is True and d["domain"] == "wiki"
    assert "via" not in d          # 走的是词表那条路，不是专名那条

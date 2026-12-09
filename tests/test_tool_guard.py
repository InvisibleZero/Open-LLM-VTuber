# -*- coding: utf-8 -*-
"""六道闸（意图闸之外五道）的测试：每道闸单独触发，改规则先在这里失败。

不依赖 MCPClient / asyncio：全是纯函数 + 一个带锁字典，跑起来是毫秒级。
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

from open_llm_vtuber.mcpp.tool_guard import (  # noqa: E402
    tool_guard_budget,
    tool_guard_cache_clear,
    tool_guard_cache_get,
    tool_guard_cache_key,
    tool_guard_cache_set,
    tool_guard_cache_size,
    tool_guard_cache_ttl,
    tool_guard_fail_kind,
    tool_guard_fail_phrase,
    tool_guard_summarize,
    tool_guard_validate_args,
)

WEATHER_SCHEMA = {
    "type": "object",
    "properties": {
        "city": {"type": "string"},
        "days": {"type": "integer"},
        "unit": {"type": "string", "enum": ["c", "f"]},
    },
    "required": ["city"],
}


# ---------------------------------------------------------------- 闸2 参数校验

def test_validate_pass():
    r = tool_guard_validate_args("get_weather", {"city": "杭州"}, WEATHER_SCHEMA)
    assert r["ok"] and r["reason"] == "ok:pass"
    assert r["args"] == {"city": "杭州"}


def test_validate_fills_default_city_when_missing():
    """模型常不带城市；补主播所在地，不报错、不让模型编。"""
    r = tool_guard_validate_args("get_weather", {}, WEATHER_SCHEMA,
                                 default_city="杭州")
    assert r["ok"] and r["reason"] == "ok:default_city"
    assert r["args"]["city"] == "杭州"


def test_validate_missing_required_without_default():
    r = tool_guard_validate_args("get_weather", {"days": 2}, WEATHER_SCHEMA)
    assert not r["ok"] and r["reason"] == "reject:missing_required"


def test_validate_bad_type():
    r = tool_guard_validate_args("get_weather", {"city": 123}, WEATHER_SCHEMA)
    assert not r["ok"] and r["reason"] == "reject:bad_type"


def test_validate_bool_is_not_integer():
    """Python 里 bool 是 int 子类，别把 True 当整数放过。"""
    r = tool_guard_validate_args("get_weather", {"city": "杭州", "days": True},
                                 WEATHER_SCHEMA)
    assert not r["ok"] and r["reason"] == "reject:bad_type"


def test_validate_bad_enum():
    r = tool_guard_validate_args("get_weather",
                                 {"city": "杭州", "unit": "k"}, WEATHER_SCHEMA)
    assert not r["ok"] and r["reason"] == "reject:bad_enum"


def test_validate_strips_unknown_fields():
    """模型多给字段不该整条失败，剥掉并记下来。"""
    r = tool_guard_validate_args("get_weather",
                                 {"city": "杭州", "nonsense": 1}, WEATHER_SCHEMA)
    assert r["ok"] and r["stripped"] == ["nonsense"]
    assert "nonsense" not in r["args"]


def test_validate_not_object():
    for bad in ([], "杭州", 5):
        r = tool_guard_validate_args("get_weather", bad, WEATHER_SCHEMA)
        assert not r["ok"] and r["reason"] == "reject:not_object"


def test_validate_none_is_empty_object():
    """模型可能给 None，当作空对象处理（由必填兜底）。"""
    r = tool_guard_validate_args("get_weather", None, WEATHER_SCHEMA,
                                 default_city="杭州")
    assert r["ok"] and r["args"]["city"] == "杭州"


# ---------------------------------------------------------------- 闸3 预算

def test_budget_known_and_default():
    assert tool_guard_budget("get_weather") == 1.5
    assert tool_guard_budget("web_search") == 2.5
    assert tool_guard_budget("never_heard_of") == 2.0


# ---------------------------------------------------------------- 闸4 缓存

def test_cache_miss_then_hit():
    tool_guard_cache_clear()
    k = tool_guard_cache_key("get_weather", {"city": "杭州"})
    assert tool_guard_cache_get(k) == (False, None)
    assert tool_guard_cache_set(k, "晴 18 度", 60) is True
    assert tool_guard_cache_get(k) == (True, "晴 18 度")


def test_cache_key_is_order_insensitive():
    a = tool_guard_cache_key("t", {"city": "杭州", "days": 2})
    b = tool_guard_cache_key("t", {"days": 2, "city": "杭州"})
    assert a == b


def test_cache_expires():
    tool_guard_cache_clear()
    k = tool_guard_cache_key("t", {"x": 1})
    tool_guard_cache_set(k, "v", ttl=10, now=1000.0)
    assert tool_guard_cache_get(k, now=1005.0) == (True, "v")
    assert tool_guard_cache_get(k, now=1011.0) == (False, None)


def test_cache_ttl_zero_does_not_store():
    tool_guard_cache_clear()
    k = tool_guard_cache_key("t", {"x": 1})
    assert tool_guard_cache_set(k, "v", ttl=0) is False
    assert tool_guard_cache_get(k) == (False, None)


def test_cache_ttl_by_tool():
    assert tool_guard_cache_ttl("get_weather") == 900
    assert tool_guard_cache_ttl("search_movie") == 21600
    assert tool_guard_cache_ttl("unknown") == 0


def test_cache_eviction_keeps_size_bounded():
    tool_guard_cache_clear()
    for i in range(600):
        tool_guard_cache_set(tool_guard_cache_key("t", {"i": i}), i, 3600)
    assert tool_guard_cache_size() <= 512


# ---------------------------------------------------------------- 闸5 摘要

def test_summarize_strips_url_and_brackets():
    s = tool_guard_summarize("晴，18度（数据来自 https://x.com/abc ）")
    assert "https" not in s and "x.com" not in s
    assert "18度" in s


def test_summarize_strips_emoji():
    s = tool_guard_summarize("今天晴天☀️，适合出门🌤")
    assert "☀" not in s and "🌤" not in s
    assert "晴天" in s


def test_summarize_truncates_to_limit():
    s = tool_guard_summarize("啊" * 200, max_chars=80)
    assert len(s) <= 81  # 80 字 + 省略号


def test_summarize_cuts_at_sentence_end():
    text = "第一句话到这里。" + "后面还有很多内容" * 20
    s = tool_guard_summarize(text, max_chars=40)
    assert s.endswith("。") or s.endswith("…")


def test_summarize_speak_map():
    s = tool_guard_summarize("气温 18°C，湿度 60%")
    assert "度" in s and "°C" not in s


def test_summarize_empty():
    assert tool_guard_summarize(None) == ""
    assert tool_guard_summarize("   ") == ""


# ---------------------------------------------------------------- 闸6 降级话术

def test_fail_phrase_all_kinds():
    for kind in ("timeout", "error", "empty"):
        p = tool_guard_fail_phrase(kind)
        assert isinstance(p, str) and len(p) > 0
        assert p in __import__(
            "open_llm_vtuber.mcpp.tool_guard", fromlist=["_TOOL_FAIL_PHRASES"]
        )._TOOL_FAIL_PHRASES[kind]


def test_fail_phrase_deterministic_with_seed():
    a = tool_guard_fail_phrase("timeout", seed=7)
    b = tool_guard_fail_phrase("timeout", seed=7)
    assert a == b


def test_fail_kind_classification():
    assert tool_guard_fail_kind(False, "晴 18 度") is None
    assert tool_guard_fail_kind(False, "   ") == "empty"
    assert tool_guard_fail_kind(True, "Error: timeout") == "timeout"
    assert tool_guard_fail_kind(True, "boom") == "error"
    assert tool_guard_fail_kind(False, "", parse_error=True) == "error"

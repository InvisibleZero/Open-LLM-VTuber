# -*- coding: utf-8 -*-
"""抽词模块单测。

重点验三件容易出错的事：
    1. 词表文件丢了/写坏了，不能变成「放行一切」（空集会让她拿「电影」去查百科）
    2. 抽不出参数时必须返回 None，不能瞎猜（「这部番叫什么」应反问）
    3. 时间域参数固定（时区写死），不需要问观众
"""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from open_llm_vtuber.mcpp import tool_entity as te   # noqa: E402


def _write(tmp_path, data):
    p = tmp_path / "words.json"
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return str(p)


# ------------------------------------------------------------------ 词表加载

def test_words_fallback_when_file_missing(tmp_path):
    """文件不存在 → 内置兜底必须非空，否则所有词都能当搜索词。"""
    w = te.tool_entity_words(str(tmp_path / "nope.json"))
    assert w["category"] and w["function"] and w["question"]
    assert "电影" in w["category"]


def test_words_fallback_when_file_broken(tmp_path):
    """文件写坏 → 不抛异常，退回兜底。"""
    p = tmp_path / "bad.json"
    p.write_text("{ 这不是合法 json", encoding="utf-8")
    w = te.tool_entity_words(str(p))
    assert "电影" in w["category"]


def test_words_merge_not_replace(tmp_path):
    """文件是增量，不是整份替换——换社区表不能把类别词冲掉。"""
    path = _write(tmp_path, {"function_words": ["咯", "喔"],
                             "category_words": ["番外"]})
    w = te.tool_entity_words(path)
    assert "咯" in w["function"]          # 文件里的
    assert "的" in w["function"]          # 内置的仍在
    assert "番外" in w["category"]        # 文件里的
    assert "电影" in w["category"]        # 内置的仍在


def test_words_reload_on_change(tmp_path):
    """改完词表不用重启：mtime 变了就该重载。"""
    path = _write(tmp_path, {"category_words": ["旧词"]})
    assert "新词" not in te.tool_entity_words(path)["category"]
    # 业务实现按 mtime 判重载，必须先记下首次 mtime，否则连写时可能落在同一时间粒度上
    first_mtime = os.path.getmtime(path)
    _write(tmp_path, {"category_words": ["旧词", "新词"]})
    # 显式推进至少 1 秒，保证 mtime 真变了（不能靠 os.utime(path, None) 碰运气）
    forced_mtime = first_mtime + 1.0
    os.utime(path, (forced_mtime, forced_mtime))
    assert os.path.getmtime(path) != first_mtime
    assert "新词" in te.tool_entity_words(path)["category"]


# ------------------------------------------------------------------ 词是否可用

@pytest.mark.parametrize("word", ["电影", "游戏", "梗", "新番", "番", "一部", "的", "什么"])
def test_category_words_not_usable(word):
    assert te.tool_entity_is_usable(word) is False


@pytest.mark.parametrize("word", ["明日方舟", "原神", "塞尔达", "文艺复兴"])
def test_real_entities_usable(word):
    assert te.tool_entity_is_usable(word) is True


def test_too_short_not_usable():
    assert te.tool_entity_is_usable("番") is False
    assert te.tool_entity_is_usable("") is False


# ------------------------------------------------------------------ 时间域

@pytest.mark.parametrize("text", ["现在几点了", "今天几号", "今天星期几", "现在时间是多少"])
def test_time_now(text):
    got = te.tool_entity_extract(text, "time")
    assert got["tool"] == "get_current_time"
    assert got["args"]["timezone"] == te.TOOL_ENTITY_DEFAULT_TIMEZONE


def test_time_days_ago():
    got = te.tool_entity_extract("三天前是几号了", "time")
    assert got == {"tool": "get_time_ago",
                   "args": {"timezone": te.TOOL_ENTITY_DEFAULT_TIMEZONE, "days_ago": 3}}


def test_time_last_week():
    got = te.tool_entity_extract("距离上周过了多久", "time")
    assert got["args"]["days_ago"] == 7


def test_time_zone_diff_returns_none():
    """时差要目标时区，拿不到就不猜，交回去反问。"""
    assert te.tool_entity_extract("我们之间有时差吗", "time") is None


# ------------------------------------------------------------------ 百科域

@pytest.mark.parametrize("text,expect", [
    ("明日方舟是什么游戏", "明日方舟"),
    ("原神的声优是谁", "原神"),
    ("塞尔达通关要多久", "塞尔达"),
    ("进击的巨人什么时候上映", "进击的巨人"),
    ("文艺复兴是什么", "文艺复兴"),
])
def test_wiki_extract_ok(text, expect):
    got = te.tool_entity_extract(text, "wiki")
    assert got["tool"] == "moegirl_search"
    assert got["args"]["query"] == expect
    assert got["next"] == "moegirl_page"


@pytest.mark.parametrize("text", [
    "这部番叫什么",        # 指代，无实体
    "这个游戏的评测怎么样",  # 指代
    "推荐一部电影",        # 只有类别词
    "最近有什么新番",       # 类别词
    "这个梗的出处是什么",    # 指代
])
def test_wiki_extract_none(text):
    assert te.tool_entity_extract(text, "wiki") is None


def test_wiki_long_sentence_returns_none():
    """长句不是「专名+疑问」结构，交给小模型兜底，不能拿整句去搜。"""
    assert te.tool_entity_extract(
        "明日方舟新出的那个角色有点难以评价", "wiki") is None


def test_unknown_domain_returns_none():
    assert te.tool_entity_extract("随便说点什么", "search") is None

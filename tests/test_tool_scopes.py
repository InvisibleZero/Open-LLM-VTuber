# -*- coding: utf-8 -*-
"""工具 scope 的单测：common 永远可见、非 common 只给命中企划、无企划时回全量。"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

from open_llm_vtuber.mcpp.tool_manager import (  # noqa: E402
    ToolManager,
    load_tool_scopes,
)

OPENAI_TOOLS = [
    {"type": "function", "function": {"name": "get_current_time"}},
    {"type": "function", "function": {"name": "moegirl_search"}},
    {"type": "function", "function": {"name": "moegirl_page"}},
]
CLAUDE_TOOLS = [
    {"name": "get_current_time"},
    {"name": "moegirl_search"},
    {"name": "moegirl_page"},
]
SCOPES = {"moegirl_search": ("qa",), "moegirl_page": ("qa",)}


def _tm():
    return ToolManager(
        formatted_tools_openai=OPENAI_TOOLS,
        formatted_tools_claude=CLAUDE_TOOLS,
        tool_scopes=SCOPES,
    )


def _names(tools, mode="OpenAI"):
    if mode == "OpenAI":
        return [t["function"]["name"] for t in tools]
    return [t["name"] for t in tools]


# ---------------------------------------------------------------- 读配置

def test_load_missing_file_returns_empty(tmp_path):
    assert load_tool_scopes(str(tmp_path / "nope.json")) == {}


def test_load_reads_scopes(tmp_path):
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"version": 1, "scopes": {
        "a": ["qa"], "b": "game", "c": []}}), encoding="utf-8")
    got = load_tool_scopes(str(p))
    assert got["a"] == ("qa",)
    assert got["b"] == ("game",)      # 字符串也接受
    assert "c" not in got             # 空列表丢弃


def test_load_broken_file_returns_empty(tmp_path):
    p = tmp_path / "s.json"
    p.write_text("{ not json", encoding="utf-8")
    assert load_tool_scopes(str(p)) == {}


# ---------------------------------------------------------------- 过滤

def test_common_always_visible():
    tm = _tm()
    assert "get_current_time" in _names(tm.get_formatted_tools("OpenAI", "chat"))
    assert "get_current_time" in _names(tm.get_formatted_tools("OpenAI", "qa"))


def test_scoped_hidden_in_other_program():
    tm = _tm()
    names = _names(tm.get_formatted_tools("OpenAI", "chat"))
    assert "moegirl_search" not in names
    assert "moegirl_page" not in names


def test_scoped_visible_in_matching_program():
    tm = _tm()
    names = _names(tm.get_formatted_tools("OpenAI", "qa"))
    assert "moegirl_search" in names and "moegirl_page" in names


def test_no_program_returns_all():
    tm = _tm()
    assert len(tm.get_formatted_tools("OpenAI")) == 3
    assert len(tm.get_formatted_tools("OpenAI", None)) == 3


def test_claude_mode_filters_too():
    tm = _tm()
    names = _names(tm.get_formatted_tools("Claude", "chat"), "Claude")
    assert names == ["get_current_time"]


def test_unknown_tool_defaults_common():
    """配置里没有的工具默认 common，必须可见（否则上线第一句就全哑）。"""
    tm = ToolManager(
        formatted_tools_openai=[{"type": "function", "function": {"name": "some_new_tool"}}],
        tool_scopes={},
    )
    assert _names(tm.get_formatted_tools("OpenAI", "chat")) == ["some_new_tool"]

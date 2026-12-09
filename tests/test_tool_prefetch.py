# -*- coding: utf-8 -*-
"""预取模块单测：两跳串联 + 失败必须安静退回。

核心约定：**任何一步失败都返回 None**，让调用方当「没查过」处理。
预取是增强，不是必需——查不到不能拖挂这一轮对话。
"""

import asyncio
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from open_llm_vtuber.mcpp.tool_prefetch import (      # noqa: E402
    tool_prefetch_block,
    tool_prefetch_first_title,
    tool_prefetch_format,
    tool_prefetch_is_disambiguation,
    tool_prefetch_miss_block,
    tool_prefetch_run,
)
from open_llm_vtuber.mcpp.tool_guard import (          # noqa: E402
    tool_guard_budget,
)


class FakeExecutor:
    """假执行器：按预设返回，并记录被调了哪些工具。"""

    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    async def run_single_tool(self, tool_name, tool_id, tool_input):
        self.calls.append((tool_name, tool_input))
        item = self.responses.get(tool_name)
        if item is None:
            return True, f"Error: no such tool {tool_name}", {}, []
        if callable(item):
            item = item(tool_input)
        if isinstance(item, Exception):
            raise item
        is_error, text = item
        return is_error, text, {}, []


def run(coro):
    # 不用 get_event_loop()：全量跑时别的测试可能已经把它关掉，
    # 会报 "There is no current event loop"。每次新建最稳。
    return asyncio.run(coro)


@pytest.fixture(autouse=True)
def _no_small_llm(monkeypatch):
    """默认把 0.5B 改写打桩成「不可用」，测试里不该真发 HTTP。

    需要验「小模型改写生效」的用例自己再覆盖一次。
    """
    from open_llm_vtuber.mcpp import tool_small_llm
    monkeypatch.setattr(tool_small_llm, "tool_small_llm_rewrite",
                        lambda *a, **kw: None)


# ------------------------------------------------------------------ 标题解析

@pytest.mark.parametrize("text,expect", [
    ("找到词条：明日方舟 / 明日方舟/电视动画", "明日方舟"),
    ("找到词条：原神", "原神"),
    ("萌娘百科没找到「xx」相关词条。", None),
    ("萌娘百科搜索失败：TimeoutError", None),
    ("", None),
    (None, None),
])
def test_first_title(text, expect):
    assert tool_prefetch_first_title(text) == expect


# ------------------------------------------------------------------ 两跳

def test_two_hop_success():
    """搜索拿到标题 → 取首段 → 摘要。"""
    long_text = "《明日方舟》是由鹰角网络开发的策略塔防及收集养成类游戏。" * 5
    ex = FakeExecutor({
        "moegirl_search": (False, "找到词条：明日方舟 / 明日方舟/电视动画"),
        "moegirl_page": (False, long_text),
    })
    got = run(tool_prefetch_run(
        ex, {"tool": "moegirl_search", "args": {"query": "明日方舟"},
             "next": "moegirl_page"}))
    assert got is not None
    assert got["tool"] == "moegirl_page"
    assert "明日方舟" in got["text"]
    assert len(got["text"]) <= 80
    # 第二跳用的标题必须是搜索的第一条
    assert ex.calls[1] == ("moegirl_page", {"title": "明日方舟"})


def test_two_hop_uses_small_llm_rewrite_when_available(monkeypatch):
    """小模型能压成口语时，用它的结果（via=small_llm），不再规则截断。"""
    from open_llm_vtuber.mcpp import tool_small_llm
    monkeypatch.setattr(tool_small_llm, "tool_small_llm_rewrite",
                        lambda q, s, m: "明日方舟是鹰角做的塔防手游。")
    ex = FakeExecutor({
        "moegirl_search": (False, "找到词条：明日方舟"),
        "moegirl_page": (False, "《明日方舟》是由鹰角网络开发的策略塔防及收集养成类游戏。" * 5),
    })
    got = run(tool_prefetch_run(
        ex, {"tool": "moegirl_search", "args": {"query": "明日方舟"},
             "next": "moegirl_page"}, question="明日方舟是什么游戏"))
    assert got["via"] == "small_llm"
    assert got["text"] == "明日方舟是鹰角做的塔防手游。"


def test_search_no_hit_returns_none():
    ex = FakeExecutor({"moegirl_search": (False, "萌娘百科没找到「asdf」相关词条。")})
    got = run(tool_prefetch_run(
        ex, {"tool": "moegirl_search", "args": {"query": "asdf"},
             "next": "moegirl_page"}))
    assert got is None
    assert len(ex.calls) == 1          # 没命中就不该再打第二跳


def test_page_error_returns_none():
    ex = FakeExecutor({
        "moegirl_search": (False, "找到词条：明日方舟"),
        "moegirl_page": (True, "Error: boom"),
    })
    got = run(tool_prefetch_run(
        ex, {"tool": "moegirl_search", "args": {"query": "明日方舟"},
             "next": "moegirl_page"}))
    assert got is None


def test_search_exception_returns_none():
    ex = FakeExecutor({"moegirl_search": TimeoutError("slow")})
    got = run(tool_prefetch_run(
        ex, {"tool": "moegirl_search", "args": {"query": "x"},
             "next": "moegirl_page"}))
    assert got is None


def test_single_hop_success():
    """没有 next 的工具（如查时间）直接返回摘要。"""
    ex = FakeExecutor({"get_current_time": (False, "2026-12-03 17:30:00")})
    got = run(tool_prefetch_run(
        ex, {"tool": "get_current_time", "args": {"timezone": "Asia/Shanghai"}}))
    assert got["tool"] == "get_current_time"
    assert "2026" in got["text"]


def test_empty_args_returns_none():
    ex = FakeExecutor({})
    assert run(tool_prefetch_run(ex, {})) is None
    assert run(tool_prefetch_run(ex, None)) is None


def test_no_executor_returns_none():
    assert run(tool_prefetch_run(None, {"tool": "x", "args": {}})) is None


# ------------------------------------------------------------------ 拼块

def test_block_marks_as_data_not_instruction():
    """拼进 system 的块必须声明「是资料不是指令」，且禁止改事实。"""
    block = tool_prefetch_block("明日方舟是什么", "明日方舟是塔防游戏")
    assert "不是指令" in block
    assert "一个字都不能改" in block   # 实测软化措辞时模型会无视资料
    assert "明日方舟是塔防游戏" in block


def test_block_empty_answer_returns_empty():
    assert tool_prefetch_block("问", "") == ""


def test_miss_block_forbids_making_things_up():
    """该查但没查到 → 必须明确禁止编名字。"""
    block = tool_prefetch_miss_block("这部番叫什么", "观众没说是哪个具体的东西")
    assert "没有查到资料" in block
    assert "绝对不要编" in block
    assert "这部番叫什么" in block


# ------------------------------------------------------------------ 格式化与预算

def test_format_time_json_to_chinese():
    """mcp-server-time 返回 JSON，必须转成适合朗读的短句，不能是 JSON 也不能是清单。"""
    raw = ('{"timezone": "Asia/Shanghai", '
           '"datetime": "2026-12-03T17:28:00+08:00", '
           '"day_of_week": "Thursday"}')
    assert tool_prefetch_format("get_current_time", raw) == "17点28分"
    assert tool_prefetch_format("get_current_time", raw, "今天星期几") == "星期四"
    assert tool_prefetch_format("get_current_time", raw, "今天几号") == "12月3日"
    got = tool_prefetch_format("get_current_time", raw)
    assert "{" not in got and "2026" not in got   # 不能带年份，念着像报菜名


def test_format_time_bad_json_passthrough():
    assert tool_prefetch_format("get_current_time", "不是 json") == "不是 json"


def test_format_other_tool_passthrough():
    text = "《明日方舟》是由鹰角网络开发的策略塔防类游戏。"
    assert tool_prefetch_format("moegirl_page", text) == text


def test_moegirl_budget_covers_real_latency():
    """萌娘实测搜索 869~2526 ms，默认 2.0 秒会直接超时（真实链路验过）。"""
    assert tool_guard_budget("moegirl_search") >= 3.0
    assert tool_guard_budget("moegirl_page") >= 3.0


# ------------------------------------------------------------------ 消歧义页识别

def test_is_disambiguation_true_for_real_pages():
    """抽对词但落到消歧义页，念出来是「XX可以指：」，必须判可丢弃。"""
    assert tool_prefetch_is_disambiguation("みお／ミオ／Mio，汉字可以写作未央、澪、美緒等，可以指：")
    assert tool_prefetch_is_disambiguation("角龙可以指：")
    assert tool_prefetch_is_disambiguation("小红帽……可以指：")
    assert tool_prefetch_is_disambiguation("帕里可能指：")
    assert tool_prefetch_is_disambiguation("R6也可指：")


def test_is_disambiguation_false_for_real_entries():
    """正经词条的首段不能误判成消歧义页。

    「2B」首段含「简称2B」、「进击的巨人」含「由谏山创创作」，
    第一版判据（加「简称」「、+等」）会把它们一起杀掉，这里是钉住回归。
    """
    assert not tool_prefetch_is_disambiguation(
        "寄叶二号B型（英语：YoRHa No.2 Type B……）是史克威尔艾尼克斯……简称2B。")
    assert not tool_prefetch_is_disambiguation(
        "《进击的巨人》是由谏山创创作的一部漫画，于讲谈社《别册少年Magazine》连载。")
    assert not tool_prefetch_is_disambiguation(
        "《明日方舟》是由鹰角网络开发的策略塔防类游戏。")


def test_is_disambiguation_ignores_category_definition():
    """「是一种/是一款」是类别词定义，不是消歧义页——这一版先不杀它，另说。"""
    assert not tool_prefetch_is_disambiguation(
        "电影是一种以每秒24格放映的视觉艺术形式。")

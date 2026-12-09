# -*- coding: utf-8 -*-
"""执行器六道闸的集成测试：用假 MCPClient 模拟真实故障，验证「挂了也有声、不拖整轮」。

为什么不用真 MCP server：治理验的是**失败路径**，真 server 很难稳定制造
「超时 / 500 / 空结果」；假客户端一条 `await asyncio.sleep()` / `raise` 就行，
且毫秒级、可复现。真链路的连通性另由跑测覆盖。
"""

import asyncio
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

from open_llm_vtuber.mcpp.tool_executor import ToolExecutor  # noqa: E402
from open_llm_vtuber.mcpp.tool_manager import ToolManager  # noqa: E402
from open_llm_vtuber.mcpp.types import FormattedTool  # noqa: E402
from open_llm_vtuber.mcpp.tool_guard import tool_guard_cache_clear  # noqa: E402

WEATHER_SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
}


class FakeMCP:
    """假 MCPClient：mode 决定这一次调用是什么结局。"""

    def __init__(self, mode="ok", text="杭州 晴 18度", delay=0.0):
        self.mode = mode
        self.text = text
        self.delay = delay
        self.calls = 0

    async def call_tool(self, server_name, tool_name, tool_args):
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.mode == "raise":
            raise RuntimeError("boom 500")
        if self.mode == "error":
            return {"metadata": {}, "content_items": [
                {"type": "error", "text": "server 500"}]}
        if self.mode == "empty":
            return {"metadata": {}, "content_items": [{"type": "text", "text": ""}]}
        return {"metadata": {}, "content_items": [
            {"type": "text", "text": self.text}]}


def make_executor(mcp, default_city="杭州"):
    tm = ToolManager(initial_tools_dict={
        "get_weather": FormattedTool(
            input_schema=WEATHER_SCHEMA, related_server="weather",
            description="天气"),
    })
    return ToolExecutor(mcp, tm, default_city=default_city)


def run(coro):
    return asyncio.run(coro)


def collect(executor, calls, caller_mode="OpenAI"):
    """跑一遍 execute_tools，收齐所有 yield 与最终结果。"""
    async def _go():
        updates, finals = [], None
        async for u in executor.execute_tools(calls, caller_mode):
            if u.get("type") == "final_tool_results":
                finals = u
            else:
                updates.append(u)
        return updates, finals
    return run(_go())


# ---------------------------------------------------------------- 正常

def test_normal_returns_summarized():
    tool_guard_cache_clear()
    mcp = FakeMCP("ok", "杭州今天晴，气温18度")
    ex = make_executor(mcp)
    updates, finals = collect(ex, [{"id": "c1", "name": "get_weather",
                                    "input": {"city": "杭州"}}])
    assert finals and finals["results"]
    content = finals["results"][0]["content"]
    assert "18" in content and "杭州" in content
    assert any(u.get("status") == "completed" for u in updates)


def test_summary_caps_length():
    tool_guard_cache_clear()
    mcp = FakeMCP("ok", "很长的天气描述" * 50)
    ex = make_executor(mcp)
    _, finals = collect(ex, [{"id": "c1", "name": "get_weather",
                              "input": {"city": "杭州"}}])
    content = finals["results"][0]["content"]
    assert len(content) <= 81


# ---------------------------------------------------------------- 超时

def test_timeout_degrades_not_raises():
    """工具卡住 → 按预算超时 → 返回降级话术，绝不把异常抛到整轮。"""
    tool_guard_cache_clear()
    mcp = FakeMCP("ok", delay=5.0)   # 比 1.5s 预算长
    ex = make_executor(mcp)
    updates, finals = collect(ex, [{"id": "c1", "name": "get_weather",
                                    "input": {"city": "杭州"}}])
    assert finals and finals["results"], "超时也必须有结果给模型"
    content = finals["results"][0]["content"]
    # 降级话术是「网有点卡」这类，不是 Error: 原文
    assert "Error" not in content
    assert any(u.get("status") == "error" for u in updates)


# ---------------------------------------------------------------- 500 / 空结果

def test_error_500_degrades():
    tool_guard_cache_clear()
    mcp = FakeMCP("raise")
    ex = make_executor(mcp)
    _, finals = collect(ex, [{"id": "c1", "name": "get_weather",
                              "input": {"city": "杭州"}}])
    content = finals["results"][0]["content"]
    assert "Error" not in content and len(content) > 0


def test_empty_result_degrades():
    tool_guard_cache_clear()
    mcp = FakeMCP("empty")
    ex = make_executor(mcp)
    _, finals = collect(ex, [{"id": "c1", "name": "get_weather",
                              "input": {"city": "杭州"}}])
    content = finals["results"][0]["content"]
    assert content.strip(), "空结果也要补一句，不能干瞪眼"


# ---------------------------------------------------------------- 参数校验

def test_missing_city_filled_from_default():
    tool_guard_cache_clear()
    mcp = FakeMCP("ok", "杭州 晴")
    ex = make_executor(mcp, default_city="杭州")
    _, finals = collect(ex, [{"id": "c1", "name": "get_weather", "input": {}}])
    # 补齐城市后应正常调用（不是报错）
    content = finals["results"][0]["content"]
    assert "晴" in content


def test_bad_arg_type_degrades_not_executes():
    tool_guard_cache_clear()
    mcp = FakeMCP("ok")
    ex = make_executor(mcp)
    _, finals = collect(ex, [{"id": "c1", "name": "get_weather",
                              "input": {"city": 123}}])
    assert mcp.calls == 0, "参数非法时不该真的调工具"
    content = finals["results"][0]["content"]
    assert content.strip()


def test_unknown_tool_degrades():
    tool_guard_cache_clear()
    mcp = FakeMCP("ok")
    ex = make_executor(mcp)
    _, finals = collect(ex, [{"id": "c1", "name": "no_such_tool",
                              "input": {}}])
    content = finals["results"][0]["content"]
    assert content.strip()


# ---------------------------------------------------------------- 缓存

def test_cache_hit_skips_network():
    tool_guard_cache_clear()
    mcp = FakeMCP("ok", "杭州 晴 18度")
    ex = make_executor(mcp)
    calls = [{"id": "c1", "name": "get_weather", "input": {"city": "杭州"}}]
    collect(ex, calls)
    first_calls = mcp.calls
    collect(ex, [{"id": "c2", "name": "get_weather", "input": {"city": "杭州"}}])
    assert mcp.calls == first_calls, "第二次同参数应命中缓存，不再调网络"


def test_cache_key_order_insensitive_at_executor():
    tool_guard_cache_clear()
    mcp = FakeMCP("ok", "晴")
    ex = make_executor(mcp)
    collect(ex, [{"id": "c1", "name": "get_weather",
                  "input": {"city": "杭州", "x": 1}}])
    n = mcp.calls
    collect(ex, [{"id": "c2", "name": "get_weather",
                  "input": {"x": 1, "city": "杭州"}}])
    assert mcp.calls == n


# ---------------------------------------------------------------- 多工具顺序

def test_multiple_calls_all_get_results():
    tool_guard_cache_clear()
    mcp = FakeMCP("ok", "晴")
    ex = make_executor(mcp)
    _, finals = collect(ex, [
        {"id": "c1", "name": "get_weather", "input": {"city": "杭州"}},
        {"id": "c2", "name": "get_weather", "input": {"city": "上海"}},
    ])
    assert len(finals["results"]) == 2

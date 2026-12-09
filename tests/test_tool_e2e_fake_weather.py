# -*- coding: utf-8 -*-
"""端到端冒烟：真起一个假天气 MCP server（stdio 子进程），真走
MCPClient → ToolExecutor，验六道闸在**真 MCP 协议**下也成立。

和 test_tool_executor_guards.py 的分工：
  - 那个用假 MCPClient，验「超时/缓存/摘要/降级」的逻辑（毫秒级、可造任意故障）；
  - 这个用真子进程 + 真协议，验「接进真链路会不会炸」（慢、只跑一条正常路径）。
两层都要有：只有 mock 会漏「协议层」的错，只有真机又造不出稳定故障。
"""

import asyncio
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

from open_llm_vtuber.mcpp.mcp_client import MCPClient  # noqa: E402
from open_llm_vtuber.mcpp.server_registry import ServerRegistry  # noqa: E402
from open_llm_vtuber.mcpp.tool_adapter import ToolAdapter  # noqa: E402
from open_llm_vtuber.mcpp.tool_executor import ToolExecutor  # noqa: E402
from open_llm_vtuber.mcpp.tool_manager import ToolManager  # noqa: E402
from open_llm_vtuber.mcpp.tool_guard import tool_guard_cache_clear  # noqa: E402

FAKE = os.path.join(ROOT, "tests", "fake_weather_mcp.py")
PY = sys.executable


def _registry(mode):
    """构造一个只含假天气 server 的注册表（不读线上 mcp_servers.json）。"""
    import json as _json
    import tempfile

    cfg = {"mcp_servers": {"fake-weather": {
        "command": PY,
        "args": [FAKE],
        "env": {"FAKE_WEATHER_MODE": mode},
        # 不要写 "timeout": 30（整数）——MCPServer.timeout 要 timedelta，
        # mcp 库会调 .total_seconds()，写整数会 AttributeError。留空走默认。
    }}}
    fd, path = tempfile.mkstemp(suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        _json.dump(cfg, f)
    return ServerRegistry(config_path=path), path


def _run_mode(mode, hard_timeout=45):
    async def _go():
        registry, cfg_path = _registry(mode)
        client = MCPClient(registry)
        try:
            adapter = ToolAdapter(registry)
            servers_info, formatted = await adapter.get_server_and_tool_info(
                ["fake-weather"])
            assert "get_weather" in formatted, f"未发现工具：{list(formatted)}"
            tm = ToolManager(initial_tools_dict=formatted)
            ex = ToolExecutor(client, tm, default_city="杭州")
            updates, finals = [], None
            async for u in ex.execute_tools(
                [{"id": "c1", "name": "get_weather",
                  "input": {"city": "杭州"}}], "OpenAI"):
                if u.get("type") == "final_tool_results":
                    finals = u
                else:
                    updates.append(u)
            return updates, finals
        finally:
            # 关闭失败不抛：mcp/anyio 在「线程内跑 asyncio」时，cancel scope
            # 可能跨任务退出而抛 RuntimeError —— 那是库的收尾问题，不是被测逻辑。
            try:
                await client.aclose()
            except Exception as e:            # noqa: BLE001
                print(f"[teardown] MCPClient 关闭异常（已忽略）：{e}", file=sys.stderr)
            try:
                os.remove(cfg_path)
            except OSError:
                pass

    # 不包 asyncio.wait_for：它会新建任务，加剧上面的 cancel scope 问题。
    return asyncio.run(_go())


def test_e2e_normal_summarized():
    """真 MCP：正常返回，脏文本被摘要（URL/括号/表情都应没了）。"""
    tool_guard_cache_clear()
    _, finals = _run_mode("normal")
    assert finals and finals["results"]
    content = finals["results"][0]["content"]
    assert "杭州" in content and "18" in content
    assert "http" not in content and "example.com" not in content
    assert "☀" not in content and "🌤" not in content


def test_e2e_empty_degrades():
    """真 MCP：空结果 → 补一句降级话术，不是空串。"""
    tool_guard_cache_clear()
    _, finals = _run_mode("empty")
    content = finals["results"][0]["content"]
    assert content.strip(), "空结果必须有话"


def test_e2e_error_degrades():
    """真 MCP：server 抛异常 → 降级话术，不把异常抛到整轮。"""
    tool_guard_cache_clear()
    _, finals = _run_mode("error")
    content = finals["results"][0]["content"]
    assert content.strip() and "Error" not in content

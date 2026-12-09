# -*- coding: utf-8 -*-
"""假天气 MCP server：给六道闸做端到端验证用，不接任何真实网络。

为什么单独一个 server 而不是在测试里 mock：这条要验的是**真 MCP 协议**
（stdio → ClientSession → call_tool）能不能把六道闸跑通，mock 掉就少验一段。

模式由环境变量 `FAKE_WEATHER_MODE` 控制：
    normal  正常返回一段带 URL/括号/表情的脏文本（顺便验摘要）
    slow    sleep 5 秒（超过 1.5s 预算，验超时降级）
    error   抛异常（验 500 类错误降级）
    empty   返回空串（验空结果降级）

用法（被 MCPClient 当 stdio server 起）：
    python fake_weather_mcp.py
"""

import os
import sys
import time

from mcp.server.fastmcp import FastMCP

MODE = os.environ.get("FAKE_WEATHER_MODE", "normal")

mcp = FastMCP("fake-weather")


@mcp.tool()
def get_weather(city: str, days: int = 1) -> str:
    """查询某城市天气。观众问今天/明天天气、要不要带伞、热不热时调用。"""
    if MODE == "slow":
        time.sleep(5)
    if MODE == "error":
        raise RuntimeError("upstream 500: weather provider unavailable")
    if MODE == "empty":
        return ""
    # 故意做得脏：带 URL、括号注释、表情——验证摘要闸会剥掉
    return (
        f"{city}今天晴，气温 18°C，湿度 60%。"
        f"（数据来源 https://example.com/weather?city={city}）"
        f"☀️ 出门记得防晒🌤，未来 {days} 天无降水。"
    )


if __name__ == "__main__":
    # FastMCP 默认走 stdio；不打印任何东西到 stdout，否则会污染协议流
    mcp.run(transport="stdio")

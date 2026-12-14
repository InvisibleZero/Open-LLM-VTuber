import asyncio
import datetime
import json
from collections.abc import AsyncIterator
from typing import (
    Any,
    Literal,
)

from loguru import logger

from .mcp_client import MCPClient
from .tool_guard import (
    tool_guard_budget,
    tool_guard_cache_get,
    tool_guard_cache_key,
    tool_guard_cache_set,
    tool_guard_cache_ttl,
    tool_guard_fail_kind,
    tool_guard_fail_phrase,
    tool_guard_summarize,
    tool_guard_validate_args,
)
from .tool_manager import ToolManager
from .types import ToolCallObject

# 工具摘要长度上限：一条工具结果进上下文前压到这么多字，防止原始 JSON 灌满上下文
_TOOL_SUMMARY_CHARS = 80


class ToolExecutor:
    def __init__(
        self,
        mcp_client: MCPClient,
        tool_manager: ToolManager,
        default_city: str | None = None,
    ):
        self._mcp_client = mcp_client
        self._tool_manager = tool_manager
        # 主播所在地：模型没给城市时用它补，不让模型编（编出来的城市天气对不上）
        self._default_city = default_city

    def parse_tool_call(self, call: dict[str, Any] | ToolCallObject) -> tuple:
        """Parse tool call from different formats.

        Returns:
            tuple: (tool_name, tool_id, tool_input, is_error, result_content, parse_error)
        """
        tool_name: str = ""
        tool_id: str = ""
        tool_input: Any = None
        is_error: bool = False
        result_content: str | dict = ""
        parse_error: bool = False

        if isinstance(call, ToolCallObject):
            tool_name = call.function.name
            tool_id = call.id
            try:
                tool_input = json.loads(call.function.arguments)
            except json.JSONDecodeError:
                logger.error(
                    f"Failed to decode OpenAI tool arguments for '{tool_name}'"
                )
                result_content = (
                    f"Error: Invalid arguments format for tool '{tool_name}'."
                )
                is_error = True
                parse_error = True
        elif isinstance(call, dict):
            tool_id = call.get("id")
            tool_name = call.get("name")
            tool_input = call.get("input", call.get("args"))

            if tool_input is None:
                logger.warning(
                    f"Empty input for tool '{tool_name}' (ID: {tool_id}). Using empty object."
                )
                tool_input = {}

            if not tool_id or not tool_name:
                logger.error(f"Invalid Dict tool call structure: {call}")
                result_content = "Error: Invalid tool call structure from LLM."
                is_error = True
                parse_error = True
        else:
            logger.error(f"Unsupported tool call type: {type(call)}")
            result_content = "Error: Unsupported tool call type."
            is_error = True
            parse_error = True

        return tool_name, tool_id, tool_input, is_error, result_content, parse_error

    def format_tool_result(
        self,
        caller_mode: Literal["Claude", "OpenAI", "Prompt"],
        tool_id: str,
        result_content: str,
        is_error: bool,
    ) -> dict[str, Any] | None:
        """Format tool result for LLM API."""
        if caller_mode == "Claude":
            # Claude expects content as a list of blocks or a simple string
            # We will return a list if there are multiple items or non-text items
            if isinstance(result_content, list):
                # Already formatted as list of blocks
                content_to_send = result_content
            elif isinstance(result_content, str) and result_content:
                # Simple text result
                content_to_send = result_content
            elif not result_content and is_error:
                # Error case, send error message as string
                content_to_send = "Error occurred during tool execution."
            else:
                # Fallback for empty or unexpected content
                content_to_send = ""

            return {
                "type": "tool_result",
                "tool_use_id": tool_id,
                "content": content_to_send,
                "is_error": is_error,
            }
        elif caller_mode == "OpenAI":
            # OpenAI expects content as a string
            return {
                "role": "tool",
                "tool_call_id": tool_id,
                "content": str(result_content),
            }
        elif caller_mode == "Prompt":
            # Prompt mode also expects a string content for now
            return {
                "tool_id": tool_id,
                "content": str(result_content),
                "is_error": is_error,
            }
        return None

    def process_tool_from_prompt_json(
        self, data: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Process tool data from JSON in prompt mode."""
        parsed_tools = []
        for item in data:
            server = item.get("mcp_server")
            tool_name = item.get("tool")
            arguments_str = item.get("arguments")
            if all([server, tool_name, arguments_str]):
                try:
                    args_dict = json.loads(arguments_str)
                    parsed_tools.append(
                        {
                            "name": tool_name,
                            "server": server,
                            "args": args_dict,
                            "id": f"prompt_tool_{len(parsed_tools)}",
                        }
                    )
                    logger.info(f"Parsed tool call from prompt JSON: {tool_name}")
                except json.JSONDecodeError:
                    logger.error(
                        "Failed to decode arguments JSON in prompt mode tool call"
                    )
                except Exception as e:
                    logger.error(f"Error processing prompt mode tool dict: {e}")
            else:
                logger.warning("Skipping invalid tool structure in prompt mode JSON")
        return parsed_tools

    async def execute_tools(
        self,
        tool_calls: list[dict[str, Any]] | list[ToolCallObject],
        caller_mode: Literal["Claude", "OpenAI", "Prompt"],
    ) -> AsyncIterator[dict[str, Any]]:
        """Execute tools and yield status updates."""
        tool_results_for_llm = []

        logger.info(f"Executing {len(tool_calls)} tool(s) for {caller_mode} caller.")
        for call in tool_calls:
            (
                tool_name,
                tool_id,
                tool_input,
                is_error,
                result_content,
                parse_error,
            ) = self.parse_tool_call(call)

            logger.info(f"Executing tool: {call}")

            # 闸2 参数校验：类型/必填/枚举，剥多余字段，城市缺失补主播所在地。
            # 校验不过不整条失败——归成一次可降级的工具错误，让模型有话说。
            reject_reason = None
            if not parse_error:
                tool_info = self._tool_manager.get_tool(tool_name)
                schema = tool_info.input_schema if tool_info else {}
                verdict = tool_guard_validate_args(
                    tool_name, tool_input, schema, default_city=self._default_city
                )
                if not verdict["ok"]:
                    reject_reason = verdict["reason"]
                    is_error = True
                    parse_error = True  # 复用解析错误的分支，走同一条降级路径
                    result_content = f"Error: 参数不合法({verdict['detail']})"
                    logger.warning(
                        f"Tool '{tool_name}' 参数校验未过：{verdict['reason']} {verdict['detail']}"
                    )
                else:
                    tool_input = verdict["args"]
                    if verdict["stripped"]:
                        logger.info(
                            f"Tool '{tool_name}' 剥掉多余参数：{verdict['stripped']}"
                        )

            if parse_error:
                logger.warning(
                    f"Skipping tool call due to parsing error: {result_content}"
                )
                # 闸6 降级：参数坏了也给一句人话，别让「调了但没声音」
                phrase = tool_guard_fail_phrase("error")
                status_update = {
                    "type": "tool_call_status",
                    "tool_id": tool_id
                    or f"parse_error_{datetime.datetime.now(datetime.timezone.utc).isoformat()}",
                    "tool_name": tool_name or "Unknown Tool",
                    "status": "error",
                    "content": phrase,
                    "timestamp": datetime.datetime.now(
                        datetime.timezone.utc
                    ).isoformat()
                    + "Z",
                }
                self._emit_tool_event(
                    tool_name,
                    tool_input,
                    cache="skip",
                    ms=0,
                    ok=False,
                    degraded=True,
                    summary_chars=0,
                    args_ok=False,
                    fail_kind=reject_reason or "parse_error",
                )
                yield status_update
                # Even on parse error, we might need to format a result for the LLM
                # Use dummy values or the error message
                formatted_result = self.format_tool_result(
                    caller_mode,
                    tool_id
                    or f"parse_error_{datetime.datetime.now(datetime.timezone.utc).isoformat()}",
                    phrase,
                    True,  # is_error
                )
                if formatted_result:
                    tool_results_for_llm.append(formatted_result)
                continue  # Skip execution logic for this call

            # Yield 'running' status before execution
            yield {
                "type": "tool_call_status",
                "tool_id": tool_id,
                "tool_name": tool_name,
                "status": "running",
                "content": f"Input: {json.dumps(tool_input)}",
                "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat()
                + "Z",
            }

            # Execute the tool
            _t_tool0 = datetime.datetime.now()
            (
                is_error,
                text_content,
                metadata,
                content_items,
            ) = await self.run_single_tool(tool_name, tool_id, tool_input)
            tool_ms = int((datetime.datetime.now() - _t_tool0).total_seconds() * 1000)

            # 闸5 摘要：原始 JSON 不进上下文。剥 URL/括号/表情、压空白、截到
            # _TOOL_SUMMARY_CHARS。只对文本做——图片等仍走原来的块结构。
            raw_text = text_content or ""
            summary_text = tool_guard_summarize(raw_text, _TOOL_SUMMARY_CHARS)

            # 闸6 降级：工具失败时把错误详情换成可念的人话，保证「挂了也有声」。
            # 成功但结果为空，也补一句——否则模型拿到空串只能干瞪眼。
            fail_kind = tool_guard_fail_kind(is_error, raw_text)
            degraded = False
            if fail_kind is not None:
                summary_text = tool_guard_fail_phrase(fail_kind)
                degraded = True
                logger.info(f"Tool '{tool_name}' 降级（{fail_kind}）：{summary_text}")

            # Determine content for status update and LLM result format
            status_content = text_content  # Default to text content
            llm_formatted_content = summary_text  # 默认给模型摘要版

            # 闸6 埋点：一次调用一条，字段对齐方案 B6。
            self._emit_tool_event(
                tool_name,
                tool_input,
                cache=(metadata or {}).get("cache", "skip"),
                ms=tool_ms,
                ok=not is_error,
                degraded=degraded,
                summary_chars=len(summary_text),
                args_ok=True,
                fail_kind=fail_kind,
            )

            if content_items:
                image_items = [
                    item for item in content_items if item.get("type") == "image"
                ]
                if image_items:
                    num_images = len(image_items)
                    status_content = (
                        f"{text_content}\n[Tool returned {num_images} image(s)]".strip()
                    )

                    if caller_mode == "Claude":
                        # Format for Claude: list of blocks
                        claude_blocks = []
                        if text_content:
                            claude_blocks.append({"type": "text", "text": text_content})
                        for item in content_items:
                            if (
                                item.get("type") == "image"
                                and "data" in item
                                and "mimeType" in item
                            ):
                                claude_blocks.append(
                                    {
                                        "type": "image",
                                        "source": {
                                            "type": "base64",
                                            "media_type": item["mimeType"],
                                            "data": item["data"],
                                        },
                                    }
                                )
                            # Add other non-text types here
                        llm_formatted_content = (
                            claude_blocks if claude_blocks else ""
                        )  # Use blocks or empty string
                    elif caller_mode in ["OpenAI", "Prompt"]:
                        llm_formatted_content = status_content

            # Prepare and yield tool call status update
            status_update = {
                "type": "tool_call_status",
                "tool_id": tool_id,
                "tool_name": tool_name,
                "status": "error" if is_error else "completed",
                "content": status_content
                if not is_error
                else f"Error: {text_content}",  # Use descriptive content or error message
                "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat()
                + "Z",
            }

            # For stagehand_navigate tool, include browser view links if available
            if tool_name == "stagehand_navigate" and not is_error:
                live_view_data = metadata.get("liveViewData", {})
                if live_view_data:
                    logger.info(
                        f"Found live view data for stagehand_navigate: {live_view_data}"
                    )
                    status_update["browser_view"] = live_view_data

            yield status_update

            # Format result for LLM and add to list
            formatted_result = self.format_tool_result(
                caller_mode, tool_id, llm_formatted_content, is_error
            )
            if formatted_result:
                tool_results_for_llm.append(formatted_result)

        logger.info(
            f"Finished executing tools with {len(tool_results_for_llm)} results."
        )
        yield {"type": "final_tool_results", "results": tool_results_for_llm}

    def _emit_tool_event(
        self,
        tool_name,
        args,
        cache,
        ms,
        ok,
        degraded,
        summary_chars,
        args_ok=True,
        fail_kind=None,
        trace_id=None,
    ):
        """闸6 埋点：一次工具调用一条，走 panel_events（异步攒批，不阻塞主流程）。

        字段对齐方案 B6。`gate`（意图闸判定）不在这里记——它在 agent 层发生，
        执行器层记了会语义漂移（deny 时根本走不到这里）。这里只记执行器层
        能确认的事实：参数过没过（args_ok）、降级 kind（fail_kind）。

        **埋点失败绝不能影响工具调用**——本项目最不能接受的是「埋点把直播搞挂」，
        所以整段包 try/except 并只 warn。
        """
        try:
            # panel_events 在项目根（run_server.py 启动，根目录在 sys.path）。
            # 埋点不许污染主流程，导入失败就只是没有埋点，不抛。
            import panel_events as _pe

            tid = trace_id or _pe.panel_events_current_trace()
            event = {
                "type": "tool_call",
                "tool": tool_name,
                "args": args if isinstance(args, dict) else {"_raw": str(args)},
                "args_ok": bool(args_ok),
                "cache": cache,
                "ms": ms,
                "ok": bool(ok),
                "degraded": bool(degraded),
                "summary_chars": int(summary_chars),
            }
            # 空值三分：None 一律整键省掉，不留 {"x": null}。
            # trace_id 拿不到就省键（主服务进程里 current_trace 恒 None）；
            # fail_kind 为 None 表示「没降级」，也省键。
            if tid:
                event["trace_id"] = tid
            if fail_kind:
                event["fail_kind"] = fail_kind
            _pe.panel_events_write(event)
        except Exception as e:  # noqa: BLE001
            try:
                logger.warning(f"tool_call 埋点失败（不影响调用）：{e}")
            except Exception:
                pass

    async def run_single_tool(
        self, tool_name: str, tool_id: str, tool_input: Any
    ) -> tuple[bool, str, dict[str, Any], list[dict[str, Any]]]:
        """Run a single tool using MCPClient.

        闸3/4 在这里落地：
          - 缓存前置：同工具同参数在 TTL 内直接返回，不碰网络；
          - 超时：按工具预算 `asyncio.wait_for`，超时抛可捕获异常，不拖整轮。

        Returns:
            tuple: (is_error, text_content, metadata, content_items)
        """
        logger.info(f"Executing tool: {tool_name} (ID: {tool_id})")
        tool_info = self._tool_manager.get_tool(tool_name)

        is_error = False
        text_content = ""
        metadata = {}
        content_items = []

        if tool_input is None:
            tool_input = {}

        if not tool_info:
            logger.error(f"Tool '{tool_name}' not found in ToolManager.")
            text_content = f"Error: Tool '{tool_name}' is not available."
            content_items = [{"type": "error", "text": text_content}]
            is_error = True
        elif not tool_info.related_server:
            logger.error(f"Tool '{tool_name}' does not have a related server defined.")
            text_content = f"Error: Configuration error for tool '{tool_name}'. No server specified."
            content_items = [{"type": "error", "text": text_content}]
            is_error = True
        else:
            # 闸4：缓存前置。键 = 工具名 + 规范化参数；TTL 按工具名分档。
            cache_key = tool_guard_cache_key(tool_name, tool_input)
            ttl = tool_guard_cache_ttl(tool_name)
            hit, cached = tool_guard_cache_get(cache_key) if ttl > 0 else (False, None)
            if hit:
                logger.info(f"Tool '{tool_name}' 缓存命中：{cache_key}")
                metadata = {"cache": "hit"}
                text_content = cached
                content_items = [{"type": "text", "text": cached}]
                return is_error, text_content, metadata, content_items

            # 闸3：按工具预算超时。超时归成可捕获错误，不抛到整轮。
            budget = tool_guard_budget(tool_name)
            try:
                result_dict = await asyncio.wait_for(
                    self._mcp_client.call_tool(
                        server_name=tool_info.related_server,
                        tool_name=tool_name,
                        tool_args=tool_input,
                    ),
                    timeout=budget,
                )

                metadata = result_dict.get("metadata", {})
                metadata["cache"] = "miss"
                content_items = result_dict.get("content_items", [])

                # Check if the first content item is an error reported by MCPClient
                if content_items and content_items[0].get("type") == "error":
                    is_error = True
                    text_content = content_items[0].get(
                        "text", "Unknown error from tool execution."
                    )
                elif content_items and content_items[0].get("type") == "text":
                    text_content = content_items[0].get("text", "")
                # If no text item is first, text_content remains ""

                if not is_error:
                    logger.info(f"Tool '{tool_name}' executed successfully.")
                    # 闸4 回填：只缓存成功且有内容的文本结果（空结果缓存没意义）
                    if ttl > 0 and text_content.strip():
                        tool_guard_cache_set(cache_key, text_content, ttl)
                    if content_items:
                        logger.info(f"Content items from tool '{tool_name}':")
                        for item in content_items:
                            item_type = item.get("type", "unknown")
                            logger.info(f"  Type: {item_type}")
                            for key, value in item.items():
                                if (
                                    key != "type" and key != "data"
                                ):  # Avoid logging large data
                                    log_value = (
                                        f"(length: {len(value)})"
                                        if isinstance(value, str) and len(value) > 100
                                        else value
                                    )
                                    logger.info(f"    {key}: {log_value}")

            except asyncio.TimeoutError:
                logger.warning(
                    f"Tool '{tool_name}' 超时（预算 {budget}s），降级为可捕获错误"
                )
                text_content = f"Error: timeout after {budget}s"
                content_items = [{"type": "error", "text": text_content}]
                is_error = True
            except (ValueError, RuntimeError, ConnectionError) as e:
                logger.exception(f"Error executing tool '{tool_name}': {e}")
                text_content = f"Error executing tool '{tool_name}': {e}"
                content_items = [{"type": "error", "text": text_content}]
                is_error = True
            except Exception as e:
                logger.exception(f"Unexpected error executing tool '{tool_name}': {e}")
                text_content = f"Unexpected error executing tool '{tool_name}': {e}"
                content_items = [{"type": "error", "text": text_content}]
                is_error = True

        return is_error, text_content, metadata, content_items

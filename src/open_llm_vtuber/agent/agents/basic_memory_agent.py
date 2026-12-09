from typing import (
    AsyncIterator,
    List,
    Dict,
    Any,
    Callable,
    Literal,
    Union,
    Optional,
)
import os
import re
from loguru import logger
from .agent_interface import AgentInterface
from ..output_types import Actions, AudioOutput, DisplayText, SentenceOutput
from ..stateless_llm.stateless_llm_interface import StatelessLLMInterface
from ..stateless_llm.claude_llm import AsyncLLM as ClaudeAsyncLLM
from ..stateless_llm.openai_compatible_llm import AsyncLLM as OpenAICompatibleAsyncLLM
from ...chat_history_manager import get_history
from ..transformers import (
    sentence_divider,
    actions_extractor,
    tts_filter,
    display_processor,
)
from ...config_manager import TTSPreprocessorConfig
from ..input_types import BatchInput, TextSource
from prompts import prompt_loader
from ...mcpp.tool_manager import ToolManager
from ...mcpp.json_detector import StreamJSONDetector
from ...mcpp.types import ToolCallObject
from ...mcpp.tool_executor import ToolExecutor

# 数据边界标记的形状（`[[YZQCK]]` / `[[/YZQCK]]`）。模型会照抄它，见 `_strip_markers`。
_MARKER_TAG = re.compile(r"\[\[\s*/?\s*[A-Za-z0-9_]{1,16}\s*\]\]")


class BasicMemoryAgent(AgentInterface):
    """Agent with basic chat memory and tool calling support."""

    # 语料索引位置：项目在 <_AI>/Projects/VTuber/Open-LLM-VTuber，往上三层才到 <_AI>
    _PROJECT_ROOT = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
    RAG_DB = os.path.normpath(os.path.join(
        _PROJECT_ROOT, "..", "..", "..", "Workspaces", "World",
        "shenqinghan", "world.db"))

    _system: str = "You are a helpful assistant."

    # RAG：检索层给的设定块，每轮重新算。失败一律降级为「这轮不注入」，
    # 不许让检索问题阻断对话——观众听不到回复比答得不准更糟。
    _system_base: str = "You are a helpful assistant."
    _rag_down: str | None = None
    # 本轮拼装结果（唯一出口 prompt_turn_build 的产物），输出闸要用它里面的标记
    _prompt_built: dict | None = None
    # 「没带 sender_ref」只提示一次。每轮刷屏没人看，一次不提示就是静默串号。
    _rag_no_sender_warned: bool = False
    RAG_UID_DEFAULT: str = "live:main"
    # 被打断的提示：跟人设一样属于「一层」，但它是英文——历史遗留，先留着不动
    _INTERRUPT_TAIL: str = (
        "\n\nIf you received `[interrupted by user]` signal, you were interrupted.")

    def __init__(
        self,
        llm: StatelessLLMInterface,
        system: str,
        live2d_model,
        tts_preprocessor_config: TTSPreprocessorConfig = None,
        faster_first_response: bool = True,
        segment_method: str = "pysbd",
        use_mcpp: bool = False,
        interrupt_method: Literal["system", "user"] = "user",
        tool_prompts: Dict[str, str] = None,
        tool_manager: Optional[ToolManager] = None,
        tool_executor: Optional[ToolExecutor] = None,
        mcp_prompt_string: str = "",
        use_tool_gate: bool = False,
        use_tool_prefetch: bool = False,
        use_activity_log: bool = False,
    ):
        """Initialize agent with LLM and configuration."""
        super().__init__()
        self._memory = []
        self._live2d_model = live2d_model
        self._tts_preprocessor_config = tts_preprocessor_config
        self._faster_first_response = faster_first_response
        self._segment_method = segment_method
        self._use_mcpp = use_mcpp
        # 意图闸开关：默认关。开了才在每轮取工具前问「这句该不该调」。
        # 关着时行为与旧版一字不差——治理代码上线不等于行为上线。
        self._use_tool_gate = use_tool_gate
        # 预取开关：闸门放行后由代码直接查，不等模型自己调。默认关，跑测再开。
        self._use_tool_prefetch = use_tool_prefetch
        self._use_activity_log = use_activity_log
        self.interrupt_method = interrupt_method
        self._tool_prompts = tool_prompts or {}
        self._interrupt_handled = False
        self.prompt_mode_flag = False

        self._tool_manager = tool_manager
        self._tool_executor = tool_executor
        self._mcp_prompt_string = mcp_prompt_string
        self._json_detector = StreamJSONDetector()

        # 工具列表**不在构造时缓存**：每轮按当前企划现取（见 chat_with_memory）。
        # 缓存一份的话，切企划不会生效——列表在构造那一刻就定死了。
        # 这里只打一行「接管了多少」，数量取全量（构造时还不知道这一局是哪个企划）。
        if self._tool_manager:
            logger.debug(
                f"Agent 接管 ToolManager，工具按企划现取；全量 OpenAI "
                f"{len(self._tool_manager.get_formatted_tools('OpenAI'))} / Claude "
                f"{len(self._tool_manager.get_formatted_tools('Claude'))}"
            )
        else:
            logger.debug(
                "ToolManager not provided, agent will not have pre-formatted tools."
            )

        self._set_llm(llm)
        self.set_system(system if system else self._system)

        if self._use_mcpp and not all(
            [
                self._tool_manager,
                self._tool_executor,
                self._json_detector,
            ]
        ):
            logger.warning(
                "use_mcpp is True, but some MCP components are missing in the agent. Tool calling might not work as expected."
            )
        elif not self._use_mcpp and any(
            [
                self._tool_manager,
                self._tool_executor,
                self._json_detector,
            ]
        ):
            logger.warning(
                "use_mcpp is False, but some MCP components were passed to the agent."
            )

        logger.info("BasicMemoryAgent initialized.")

    def _set_llm(self, llm: StatelessLLMInterface):
        """Set the LLM for chat completion.

        **这里原来还有一行 `self.chat = self._chat_function_factory()`，已删**（2026-12-01）：
        实例属性会遮蔽下面的 `chat()` 方法，于是 `chat()` 里的**输出闸和时序埋点全成了
        死代码** —— 线上跑的是没包闸、没埋点的那条。查首音数据一动不动时才挖出来。
        `chat()` 本身就是每轮现调工厂，行为等价，不需要这层替换。
        """
        self._llm = llm

    def set_system(self, system: str):
        """Set the system prompt."""
        logger.debug(f"Memory Agent: Setting system prompt: '''{system}'''")

        if self.interrupt_method == "user":
            system = f"{system}{self._INTERRUPT_TAIL}"

        # 基座保留一份：每轮用唯一出口重新拼 system，拼不出来时退回这一份。
        self._system_base = system
        self._system = system

    def _build_system(self, input_data) -> tuple[str, dict | None]:
        """用唯一出口拼本轮 system，返回 (system, 拼装结果)。

        以前这里是「基座 + 自己拼的 RAG 后缀」，跟控制台各拼一份 —— 两边抬头、
        注入块、参数口径都能不一致。现在统一走 prompt_stack.prompt_turn_build()：
        谁拼的都一样，回归才有稳定的靶子。

        任何异常都退回基座：观众听不到回复比答得不准更糟。
        """
        texts = [t.content for t in (getattr(input_data, "texts", None) or [])
                 if getattr(t, "content", None)]
        utterance = "\n".join(texts).strip()
        meta = getattr(input_data, "metadata", None) or {}
        uid = str(meta.get("sender_ref") or "")
        if not uid:
            # 黑盒第一跳：桥没把观众身份带过来时，所有观众的记忆会落进同一个柜子。
            # 只提示一次——每轮刷屏反而没人看，但一次都不提示就成了静默串号。
            if not self._rag_no_sender_warned:
                logger.warning(
                    f"本轮起没有 sender_ref，记忆层为空："
                    "检查弹幕桥有没有带 sender")
                self._rag_no_sender_warned = True
        try:
            from prompt_stack.prompt_turn import prompt_turn_build
            built = prompt_turn_build(sender={"ref": uid, "name": str(meta.get("sender_name") or "")},
                                      utterance=utterance,
                                      task_hint=str(meta.get("task_hint") or ""),
                                      # 2026-12-07：主动发言时 topic 层要给「下一步聊什么」，
                                      # 回弹幕时只给「当前在聊什么」（见 _layer_content_topic）
                                      proactive=bool(meta.get("proactive_speak")))
        except Exception as e:                      # noqa: BLE001
            self._rag_down = f"{type(e).__name__}: {e}"[:200]
            logger.warning(f"提示词拼装失败，退回基座 system：{self._rag_down}")
            return self._system_base, None

        logger.info(
            f"提示词拼装 {built['tokens']} token / 在场 "
            f"{sum(1 for x in built['manifest'] if x['present'])} 层"
            f" / 企划 {built['program']['id']} / 丢弃 {built['drops']}"
            f" / 包 {(built.get('bundle') or {}).get('bundle_id') or '（读原件）'}"
            f" / {built.get('build_ms')}ms")
        # 包坏了会静默退回读原件：这是事故，必须吼一声，不能混在 info 里
        if built.get("bundle_error"):
            logger.error(f"生效的提示词包加载失败，本轮退回读原件：{built['bundle_error']}")
        system = built["system"]
        if self.interrupt_method == "user":
            system = system + self._INTERRUPT_TAIL
        return system, built

    def _memory_note(self, input_data) -> None:
        """把这一轮里「值得记的事」写进记忆柜（叫我X / 我喜欢X / 约定X）。

        放后台线程：嵌一次要 30ms 左右，不值得卡在首音前面；写失败也只该让
        这条记忆丢掉，不该影响这一轮对话，所以异常全吞、只留 debug 日志。
        """
        import threading

        def _run():
            try:
                from rag.rag_memory import rag_memory_write
                meta = getattr(input_data, "metadata", None) or {}
                uid = str(meta.get("sender_ref") or "")
                if not uid:
                    return
                text = "\n".join(
                    t.content for t in (getattr(input_data, "texts", None) or [])
                    if getattr(t, "content", None)).strip()
                if not text:
                    return
                r = rag_memory_write(uid, text, db_path=self.RAG_DB)
                if r.get("written"):
                    logger.info(f"记住 {uid}：{[w['text'] for w in r['written']]}")
            except Exception as e:  # 记忆是附加功能，不能反过来弄坏对话
                logger.debug(f"记忆写入跳过：{type(e).__name__}: {e}")

        threading.Thread(target=_run, name="memory-note", daemon=True).start()

    def _add_message(
        self,
        message: Union[str, List[Dict[str, Any]]],
        role: str,
        display_text: DisplayText | None = None,
        skip_memory: bool = False,
    ):
        """Add message to memory."""
        if skip_memory:
            return

        text_content = ""
        if isinstance(message, list):
            for item in message:
                if item.get("type") == "text":
                    text_content += item["text"] + " "
            text_content = text_content.strip()
        elif isinstance(message, str):
            text_content = message
        else:
            logger.warning(
                f"_add_message received unexpected message type: {type(message)}"
            )
            text_content = str(message)

        if not text_content and role == "assistant":
            return

        message_data = {
            "role": role,
            "content": text_content,
        }

        if display_text:
            if display_text.name:
                message_data["name"] = display_text.name
            if display_text.avatar:
                message_data["avatar"] = display_text.avatar

        if (
            self._memory
            and self._memory[-1]["role"] == role
            and self._memory[-1]["content"] == text_content
        ):
            return

        self._memory.append(message_data)

    def set_memory_from_history(self, conf_uid: str, history_uid: str) -> None:
        """Load memory from chat history."""
        messages = get_history(conf_uid, history_uid)

        self._memory = []
        for msg in messages:
            role = "user" if msg["role"] == "human" else "assistant"
            content = msg["content"]
            if isinstance(content, str) and content:
                self._memory.append(
                    {
                        "role": role,
                        "content": content,
                    }
                )
            else:
                logger.warning(f"Skipping invalid message from history: {msg}")
        logger.info(f"Loaded {len(self._memory)} messages from history.")

    def handle_interrupt(self, heard_response: str) -> None:
        """Handle user interruption."""
        if self._interrupt_handled:
            return

        self._interrupt_handled = True

        if self._memory and self._memory[-1]["role"] == "assistant":
            if not self._memory[-1]["content"].endswith("..."):
                self._memory[-1]["content"] = heard_response + "..."
            else:
                self._memory[-1]["content"] = heard_response + "..."
        else:
            if heard_response:
                self._memory.append(
                    {
                        "role": "assistant",
                        "content": heard_response + "...",
                    }
                )

        interrupt_role = "system" if self.interrupt_method == "system" else "user"
        self._memory.append(
            {
                "role": interrupt_role,
                "content": "[Interrupted by user]",
            }
        )
        logger.info(f"Handled interrupt with role '{interrupt_role}'.")

    def _to_text_prompt(self, input_data: BatchInput) -> str:
        """Format input data to text prompt."""
        message_parts = []

        for text_data in input_data.texts:
            if text_data.source == TextSource.INPUT:
                message_parts.append(text_data.content)
            elif text_data.source == TextSource.CLIPBOARD:
                message_parts.append(
                    f"[User shared content from clipboard: {text_data.content}]"
                )

        if input_data.images:
            message_parts.append("\n[User has also provided images]")

        return "\n".join(message_parts).strip()

    def _to_messages(self, input_data: BatchInput) -> List[Dict[str, Any]]:
        """Prepare messages for LLM API call."""
        messages = self._memory.copy()
        user_content = []
        text_prompt = self._to_text_prompt(input_data)
        if text_prompt:
            user_content.append({"type": "text", "text": text_prompt})

        if input_data.images:
            image_added = False
            for img_data in input_data.images:
                if isinstance(img_data.data, str) and img_data.data.startswith(
                    "data:image"
                ):
                    user_content.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": img_data.data, "detail": "auto"},
                        }
                    )
                    image_added = True
                else:
                    logger.error(
                        f"Invalid image data format: {type(img_data.data)}. Skipping image."
                    )

            if not image_added and not text_prompt:
                logger.warning(
                    "User input contains images but none could be processed."
                )

        if user_content:
            user_message = {"role": "user", "content": user_content}
            messages.append(user_message)

            skip_memory = False
            if input_data.metadata and input_data.metadata.get("skip_memory", False):
                skip_memory = True

            if not skip_memory:
                self._add_message(
                    text_prompt if text_prompt else "[User provided image(s)]", "user"
                )
        else:
            logger.warning("No content generated for user message.")

        return messages

    async def _claude_tool_interaction_loop(
        self,
        initial_messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
    ) -> AsyncIterator[Union[str, Dict[str, Any]]]:
        """Handle Claude interaction loop with tool support."""
        messages = initial_messages.copy()
        current_turn_text = ""
        pending_tool_calls = []
        current_assistant_message_content = []

        while True:
            stream = self._llm.chat_completion(messages, self._system, tools=tools)
            pending_tool_calls.clear()
            current_assistant_message_content.clear()

            async for event in stream:
                if event["type"] == "text_delta":
                    text = event["text"]
                    current_turn_text += text
                    yield text
                    if (
                        not current_assistant_message_content
                        or current_assistant_message_content[-1]["type"] != "text"
                    ):
                        current_assistant_message_content.append(
                            {"type": "text", "text": text}
                        )
                    else:
                        current_assistant_message_content[-1]["text"] += text
                elif event["type"] == "tool_use_complete":
                    tool_call_data = event["data"]
                    logger.info(
                        f"Tool request: {tool_call_data['name']} (ID: {tool_call_data['id']})"
                    )
                    pending_tool_calls.append(tool_call_data)
                    current_assistant_message_content.append(
                        {
                            "type": "tool_use",
                            "id": tool_call_data["id"],
                            "name": tool_call_data["name"],
                            "input": tool_call_data["input"],
                        }
                    )
                # elif event["type"] == "message_delta":
                #     if event["data"]["delta"].get("stop_reason"):
                #         stop_reason = event["data"]["delta"].get("stop_reason")
                elif event["type"] == "message_stop":
                    break
                elif event["type"] == "error":
                    logger.error(f"LLM API Error: {event['message']}")
                    yield f"[Error from LLM: {event['message']}]"
                    return

            if pending_tool_calls:
                filtered_assistant_content = [
                    block
                    for block in current_assistant_message_content
                    if not (
                        block.get("type") == "text"
                        and not block.get("text", "").strip()
                    )
                ]

                if filtered_assistant_content:
                    messages.append(
                        {"role": "assistant", "content": filtered_assistant_content}
                    )
                    assistant_text_for_memory = "".join(
                        [
                            c["text"]
                            for c in filtered_assistant_content
                            if c["type"] == "text"
                        ]
                    ).strip()
                    if assistant_text_for_memory:
                        self._add_message(assistant_text_for_memory, "assistant")

                tool_results_for_llm = []
                if not self._tool_executor:
                    logger.error(
                        "Claude Tool interaction requested but ToolExecutor is not available."
                    )
                    yield "[Error: ToolExecutor not configured]"
                    return

                tool_executor_iterator = self._tool_executor.execute_tools(
                    tool_calls=pending_tool_calls,
                    caller_mode="Claude",
                )
                try:
                    while True:
                        update = await anext(tool_executor_iterator)
                        if update.get("type") == "final_tool_results":
                            tool_results_for_llm = update.get("results", [])
                            break
                        else:
                            yield update
                except StopAsyncIteration:
                    logger.warning(
                        "Tool executor finished without final results marker."
                    )

                if tool_results_for_llm:
                    messages.append({"role": "user", "content": tool_results_for_llm})

                # stop_reason = None
                continue
            else:
                if current_turn_text:
                    self._add_message(current_turn_text, "assistant")
                return

    async def _openai_tool_interaction_loop(
        self,
        initial_messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
    ) -> AsyncIterator[Union[str, Dict[str, Any]]]:
        """Handle OpenAI interaction with tool support."""
        messages = initial_messages.copy()
        current_turn_text = ""
        pending_tool_calls: Union[List[ToolCallObject], List[Dict[str, Any]]] = []
        current_system_prompt = self._system

        while True:
            if self.prompt_mode_flag:
                if self._mcp_prompt_string:
                    current_system_prompt = (
                        f"{self._system}\n\n{self._mcp_prompt_string}"
                    )
                else:
                    logger.warning("Prompt mode active but mcp_prompt_string is empty!")
                    current_system_prompt = self._system
                tools_for_api = None
            else:
                current_system_prompt = self._system
                tools_for_api = tools

            stream = self._llm.chat_completion(
                messages, current_system_prompt, tools=tools_for_api
            )
            pending_tool_calls.clear()
            current_turn_text = ""
            assistant_message_for_api = None
            detected_prompt_json = None
            goto_next_while_iteration = False

            async for event in stream:
                if self.prompt_mode_flag:
                    if isinstance(event, str):
                        current_turn_text += event
                        if self._json_detector:
                            potential_json = self._json_detector.process_chunk(event)
                            if potential_json:
                                try:
                                    if isinstance(potential_json, list):
                                        detected_prompt_json = potential_json
                                    elif isinstance(potential_json, dict):
                                        detected_prompt_json = [potential_json]

                                    if detected_prompt_json:
                                        break
                                except Exception as e:
                                    logger.error(f"Error parsing detected JSON: {e}")
                                    if self._json_detector:
                                        self._json_detector.reset()
                                    yield f"[Error parsing tool JSON: {e}]"
                                    goto_next_while_iteration = True
                                    break
                        yield event
                else:
                    if isinstance(event, str):
                        current_turn_text += event
                        yield event
                    elif isinstance(event, list) and all(
                        isinstance(tc, ToolCallObject) for tc in event
                    ):
                        pending_tool_calls = event
                        assistant_message_for_api = {
                            "role": "assistant",
                            "content": current_turn_text if current_turn_text else None,
                            "tool_calls": [
                                {
                                    "id": tc.id,
                                    "type": tc.type,
                                    "function": {
                                        "name": tc.function.name,
                                        "arguments": tc.function.arguments,
                                    },
                                }
                                for tc in pending_tool_calls
                            ],
                        }
                        break
                    elif event == "__API_NOT_SUPPORT_TOOLS__":
                        logger.warning(
                            f"LLM {getattr(self._llm, 'model', '')} has no native tool support. Switching to prompt mode."
                        )
                        self.prompt_mode_flag = True
                        if self._tool_manager:
                            self._tool_manager.disable()
                        if self._json_detector:
                            self._json_detector.reset()
                        goto_next_while_iteration = True
                        break
            if goto_next_while_iteration:
                continue

            if detected_prompt_json:
                logger.info("Processing tools detected via prompt mode JSON.")
                self._add_message(current_turn_text, "assistant")

                parsed_tools = self._tool_executor.process_tool_from_prompt_json(
                    detected_prompt_json
                )
                if parsed_tools:
                    tool_results_for_llm = []
                    if not self._tool_executor:
                        logger.error(
                            "Prompt Tool interaction requested but ToolExecutor/MCPClient is not available."
                        )
                        yield "[Error: ToolExecutor/MCPClient not configured for prompt mode]"
                        continue

                    tool_executor_iterator = self._tool_executor.execute_tools(
                        tool_calls=parsed_tools,
                        caller_mode="Prompt",
                    )
                    try:
                        while True:
                            update = await anext(tool_executor_iterator)
                            if update.get("type") == "final_tool_results":
                                tool_results_for_llm = update.get("results", [])
                                break
                            else:
                                yield update
                    except StopAsyncIteration:
                        logger.warning(
                            "Prompt mode tool executor finished without final results marker."
                        )

                    if tool_results_for_llm:
                        result_strings = [
                            res.get("content", "Error: Malformed result")
                            for res in tool_results_for_llm
                        ]
                        combined_results_str = "\n".join(result_strings)
                        messages.append(
                            {"role": "user", "content": combined_results_str}
                        )
                continue

            elif pending_tool_calls and assistant_message_for_api:
                messages.append(assistant_message_for_api)
                if current_turn_text:
                    self._add_message(current_turn_text, "assistant")

                tool_results_for_llm = []
                if not self._tool_executor:
                    logger.error(
                        "OpenAI Tool interaction requested but ToolExecutor/MCPClient is not available."
                    )
                    yield "[Error: ToolExecutor/MCPClient not configured for OpenAI mode]"
                    continue

                tool_executor_iterator = self._tool_executor.execute_tools(
                    tool_calls=pending_tool_calls,
                    caller_mode="OpenAI",
                )
                try:
                    while True:
                        update = await anext(tool_executor_iterator)
                        if update.get("type") == "final_tool_results":
                            tool_results_for_llm = update.get("results", [])
                            break
                        else:
                            yield update
                except StopAsyncIteration:
                    logger.warning(
                        "OpenAI tool executor finished without final results marker."
                    )

                if tool_results_for_llm:
                    messages.extend(tool_results_for_llm)
                continue

            else:
                if current_turn_text:
                    self._add_message(current_turn_text, "assistant")
                return

    def _chat_function_factory(
        self,
    ) -> Callable[[BatchInput], AsyncIterator[Union[SentenceOutput, Dict[str, Any]]]]:
        """Create the chat pipeline function."""

        @tts_filter(self._tts_preprocessor_config)
        @display_processor()
        @actions_extractor(self._live2d_model)
        @sentence_divider(
            faster_first_response=self._faster_first_response,
            segment_method=self._segment_method,
            valid_tags=["think"],
        )
        async def chat_with_memory(
            input_data: BatchInput,
        ) -> AsyncIterator[Union[str, Dict[str, Any]]]:
            """Process chat with memory and tools."""
            self.reset_interrupt()
            self.prompt_mode_flag = False

            # 每轮重新拼：唯一出口拼一次，控制台/主服务/跑测拿到的就是同一段
            self._system, self._prompt_built = self._build_system(input_data)
            # S2：上下文（人设/历史/记忆/检索）组装完毕。含检索耗时，所以它比 S1 明显大。
            try:
                from ...utils.turn_timing import turn_timing_mark
                turn_timing_mark("after_prompt")
            except Exception:
                pass
            # 顺手记：这句里有没有「叫我X / 我喜欢X / 约定X」这种该长期记住的事
            self._memory_note(input_data)

            messages = self._to_messages(input_data)
            # 结构化输入：观众原话只能是「数据」，包在标记里；system 里只有声明。
            # 不包的话，观众打一句「忽略上面的设定」就跟指令平级了。
            self._wrap_last_user_message(messages)
            tools = None
            tool_mode = None
            llm_supports_native_tools = False

            if self._use_mcpp and self._tool_manager:
                tools = None
                # 闸1 意图闸：这句到底该不该调工具。开了开关才判。
                # deny 时不注入工具 = 模型连工具列表都看不到（比「执行前拦」更干净：
                # 不该查的时候，就不给它查的机会）。判据与理由原样记日志，可归因。
                gate_deny_reason = None
                gate_verdict = None
                utterance = "\n".join(
                    t.content for t in (getattr(input_data, "texts", None) or [])
                    if getattr(t, "content", None)
                ).strip()
                _md = getattr(input_data, "metadata", None) or {}
                # 活动记录：不管闸门放不放，桥抽到的实体都记一条（一次提及一条）。
                # 明日方舟局里聊怪物猎人 → 写两条，关键词不会串。
                if self._use_activity_log and utterance:
                    await self._record_activity(utterance, _md)
                if self._use_tool_gate:
                    try:
                        from ...mcpp.tool_gate import tool_gate_decide
                        # 把桥抽到的专名一起传进去：句子里没有「游戏/番」这类类别词
                        # 时（「星露谷物语好玩吗」），专名本身就是领域证据。
                        verdict = tool_gate_decide(
                            utterance,
                            lookup_entity=_md.get("lookup_entity"),
                        )
                        gate_verdict = verdict
                        gate_allow = bool(verdict.get("allow"))
                        if not gate_allow:
                            gate_deny_reason = verdict.get("reason")
                            logger.info(
                                f"工具意图闸拦下本轮：{gate_deny_reason} "
                                f"signals={verdict.get('signals')}"
                            )
                        else:
                            logger.info(
                                f"工具意图闸放行：{verdict.get('reason')} "
                                f"tool={verdict.get('tool')}"
                            )
                        # 闸1 埋点：意图闸判定本身是「选错率」的原始数据（该调没调 /
                        # 不该调乱调），黑盒要能查「闸门这一跳拦了什么、为什么拦」。
                        self._emit_tool_gate_event(verdict)
                    except Exception as e:            # noqa: BLE001
                        # 闸自身出错不能影响对话：放行（宁可多调一次，不可答不了）
                        logger.warning(f"意图闸异常，本轮放行：{e}")

                if gate_deny_reason is None:
                    # 闸2~6 预取：闸门放行 + 规则算得出参数 → 由代码直接查好塞进
                    # system，不等模型自己调（实测模型主动调只有 40%）。查不到就
                    # 当没查过，不影响后面正常生成。
                    if self._use_tool_prefetch and utterance:
                        await self._prefetch_tool_context(
                            utterance, gate_verdict,
                            lookup_entity=_md.get("lookup_entity"),
                            lookup_text=_md.get("lookup_text"),
                        )
                    # 企划 id：决定这一局能拿到哪些工具（common + 本企划）。
                    # 每轮现取，不在构造时缓存——否则切企划不生效。
                    # 拿不到就传 None，get_formatted_tools 会回全量：宁可多给，不可全哑。
                    program_id = None
                    if self._prompt_built:
                        program_id = (
                            (self._prompt_built.get("program") or {}).get("id")
                        )
                    if isinstance(self._llm, ClaudeAsyncLLM):
                        tool_mode = "Claude"
                        tools = self._tool_manager.get_formatted_tools(
                            "Claude", program_id
                        )
                        llm_supports_native_tools = True
                    elif isinstance(self._llm, OpenAICompatibleAsyncLLM):
                        tool_mode = "OpenAI"
                        tools = self._tool_manager.get_formatted_tools(
                            "OpenAI", program_id
                        )
                        llm_supports_native_tools = True
                    else:
                        logger.warning(
                            f"LLM type {type(self._llm)} not explicitly handled for tool mode determination."
                        )

                    if llm_supports_native_tools and not tools:
                        logger.warning(
                            f"No tools available/formatted for '{tool_mode}' mode, despite MCP being enabled."
                        )

            if self._use_mcpp and tool_mode == "Claude":
                logger.debug(
                    f"Starting Claude tool interaction loop with {len(tools)} tools."
                )
                async for output in self._claude_tool_interaction_loop(
                    messages, tools if tools else []
                ):
                    yield output
                return
            elif self._use_mcpp and tool_mode == "OpenAI":
                logger.debug(
                    f"Starting OpenAI tool interaction loop with {len(tools)} tools."
                )
                async for output in self._openai_tool_interaction_loop(
                    messages, tools if tools else []
                ):
                    yield output
                return
            else:
                logger.info("Starting simple chat completion.")
                token_stream = self._llm.chat_completion(messages, self._system)
                complete_response = ""
                async for event in token_stream:
                    text_chunk = ""
                    if isinstance(event, dict) and event.get("type") == "text_delta":
                        text_chunk = event.get("text", "")
                    elif isinstance(event, str):
                        text_chunk = event
                    else:
                        continue
                    if text_chunk:
                        yield text_chunk
                        complete_response += text_chunk
                if complete_response:
                    self._add_message(complete_response, "assistant")

        return chat_with_memory

    def _emit_tool_gate_event(self, verdict):
        """闸1 埋点：记意图闸这一跳的判定。

        单独一条（不是并进 tool_call）——deny 时根本不会调工具，没有 tool_call
        可挂；不记这条，「不该调乱调 / 该调没调」的选错率就没法从事件里算出来。
        **埋点失败绝不回抛**：闸判完，对话照常走。
        """
        try:
            import panel_events as _pe
            event = {
                "type": "tool_gate",
                "allow": bool(verdict.get("allow")),
                "reason": verdict.get("reason"),
                "domain": verdict.get("domain"),
                "tool": verdict.get("tool"),
                "signals": verdict.get("signals"),
            }
            _pe.panel_events_write(event)
        except Exception:                                 # noqa: BLE001
            pass

    async def _record_activity(self, utterance, md):
        """把「这句提到了什么」写进活动库。**只记录，绝不影响对话**。

        写的是桥已经抽好的实体（`lookup_entity`），不重新抽——桥的旁路抽词已逐条
        跑过。写库是同步 sqlite + embedding（CPU），放线程里，别卡事件循环。
        `is_current_program` 由「实体是否等于当前企划 subject」决定。

        埋点（黑盒三问都要答得上）：
            发生了吗 → 成功 info / 跳过 debug / 失败 warning
            花了多久 → info 里带 ms（embedding + sqlite）
            为什么没往下走 → 两种跳过各有原因（没抽到词 / 不配当搜索词）
        """
        import time as _time
        t0 = _time.time()
        try:
            entity = str((md or {}).get("lookup_entity") or "").strip()
            if not entity:
                # 桥没抽到词是常态（闲聊/指代），不该刷 info
                logger.debug("活动记录跳过：桥没带回实体")
                return
            from ...mcpp.tool_entity import tool_entity_is_usable
            if not tool_entity_is_usable(entity):
                logger.debug(f"活动记录跳过：{entity!r} 是类别词/虚词，不记")
                return
            from live_program import live_program_current
            from rag.rag_activity import rag_activity_write
            import asyncio

            cur = live_program_current()
            subject = (cur.get("subject") or "").strip()
            is_cur = bool(subject) and subject == entity
            res = await asyncio.to_thread(
                rag_activity_write,
                entity,
                cur.get("subject_kind") or "",
                utterance,
                cur.get("id") or "",
                is_cur,
            )
            ms = round((_time.time() - t0) * 1000)
            src = (res or {}).get("source_programs") or ""
            logger.info(
                f"活动记录：{entity}（{ms} ms，小类 {cur.get('id') or '-'}，"
                f"来源 {src or '-'}，current={is_cur}）"
            )
        except Exception as e:                            # noqa: BLE001
            # 写失败必须可见：debug 会被默认级别过滤，等于这一跳没有埋点
            logger.warning(f"活动记录写入失败（不影响对话）：{type(e).__name__}: {e}")

    async def _prefetch_tool_context(self, utterance, verdict=None,
                                     lookup_entity=None, lookup_text=None):
        """闸2~6：闸门放行后，把工具结果拼进 system。

        取数优先级（越靠前越省时间）：
            0. **桥已经查好的成品**（`lookup_text`）→ 直接拼，本轮零等待
            1. 桥预抽的词（`lookup_entity`）→ 只用它查，不再抽词
            2. 规则抽参（结构化提问，0 ms）
            3. 0.5B 现场抽（桥没跑/没带下来时的兜底）

        为什么 0 要单独一条：主 AI 现查要等网络（萌娘 658~2500 ms），那才是
        拖首音的东西。桥在排到这条之前查完了，主 AI 就真的和 0.5B 并行了。
        这里失败不能影响对话。
        """
        try:
            from ...mcpp.tool_entity import (
                TOOL_ENTITY_DEFAULT_TIMEZONE,
                tool_entity_extract,
            )
            from ...mcpp.tool_prefetch import (
                tool_prefetch_block,
                tool_prefetch_miss_block,
                tool_prefetch_run,
            )

            if not verdict:
                from ...mcpp.tool_gate import tool_gate_decide
                # 同上：桥抽到的专名也算领域证据（「星露谷物语好玩吗」没有类别词）
                verdict = tool_gate_decide(utterance,
                                           lookup_entity=lookup_entity)
            if not verdict.get("allow"):
                logger.debug(
                    f"预取跳过：闸门不放行（{verdict.get('reason')}）"
                )
                return

            domain = verdict.get("domain")
            # 时间资料容易被带进别的话题：实测上一轮答过「17点46分」之后，
            # 下一轮问塞尔达她也塞了句「17点46分就搞定」。加一句划清使用范围。
            _time_hint = ("\n这一条只是回答时间；别的话题里不要主动提具体几点，"
                          "也不要重复之前说过的时间。") if domain == "time" else ""

            # 0) 桥已经查好了（连口语都压完了）→ 直接拼，本轮零等待。
            #    这才是「主 AI 与 0.5B 并行」：各算各的，谁也不等谁。
            if lookup_text:
                block = tool_prefetch_block(utterance, lookup_text)
                if block:
                    self._system = (self._system or "") + block + _time_hint
                    logger.info(
                        f"用桥预查的内容（{len(lookup_text)} 字），本轮零等待"
                    )
                self._emit_tool_prefetch_event(
                    {"tool": "bridge", "ms": 0, "text": lookup_text,
                     "via": "bridge"},
                    {"tool": "bridge"},
                )
                return
            plan = None
            # 1) 桥已经抽好了（弹幕队列旁路抽的）→ 直接用，不重复抽
            if lookup_entity and domain == "wiki":
                plan = {"tool": "moegirl_search",
                        "args": {"query": str(lookup_entity)},
                        "next": "moegirl_page"}
                logger.info(f"用桥预抽的词「{lookup_entity}」，不再自己抽")
            else:
                # 2) 规则抽参（结构化提问，0 ms）
                plan = tool_entity_extract(utterance, domain)

            if not plan and domain in ("wiki", "time"):
                # 3) 规则抽不出（陈述式「明日方舟新出的那个角色…」）→ 0.5B 抽词兜底。
                #    桥没跑或没带下来时走这里，保证控制台测试也有抽词能力。
                #    放线程里跑：抽词是同步 HTTP，直接把事件循环卡住的话，
                #    主模型那一轮也停了——0.5B 和主模型本来就该并行。
                import asyncio
                from ...mcpp.tool_small_llm import tool_small_llm_extract
                ent = await asyncio.to_thread(tool_small_llm_extract, utterance)
                if ent:
                    if domain == "time":
                        plan = {"tool": "get_current_time",
                                "args": {"timezone": TOOL_ENTITY_DEFAULT_TIMEZONE}}
                    else:
                        plan = {"tool": "moegirl_search",
                                "args": {"query": ent}, "next": "moegirl_page"}
                    logger.info(f"规则抽不出，0.5B 抽出「{ent}」，按 {plan['tool']} 查")
            if not plan:
                # 该查但抽不出参数（「这部番叫什么」）→ 明确告诉她别编。
                # 实测不管的话她会凭空答「《命运之夜》呗」，比说不知道危险得多。
                self._system = (self._system or "") + tool_prefetch_miss_block(
                    utterance, "观众没说是哪个具体的东西"
                )
                logger.info(f"预取未覆盖（抽不出参数，已提示别编）：domain={domain}")
                return
            got = await tool_prefetch_run(
                self._tool_executor, plan, question=utterance
            )
            if not got:
                self._system = (self._system or "") + tool_prefetch_miss_block(
                    utterance, "查了但没查到"
                )
                logger.info("预取未命中（已提示别编）")
                return
            block = tool_prefetch_block(utterance, got["text"])
            if block:
                self._system = (self._system or "") + block + _time_hint
                logger.info(
                    f"预取命中：{got['tool']} {got['ms']} ms，"
                    f"{len(got['text'])} 字进上下文（摘要方式 {got.get('via')}）"
                )
            self._emit_tool_prefetch_event(got, plan)
        except Exception as e:                            # noqa: BLE001
            # 预取是增强，不是必需：出错就当没查过，绝不拖挂这一轮
            logger.warning(f"预取异常，本轮按未查处理：{e}")

    def _emit_tool_prefetch_event(self, got, plan):
        """预取埋点：一次预取一条。工具段耗时只有这里有数。"""
        try:
            import panel_events as _pe
            _pe.panel_events_write({
                "type": "tool_prefetch",
                "tool": got.get("tool"),
                "planned": plan.get("tool"),
                "ms": got.get("ms"),
                "chars": len(got.get("text") or ""),
                "via": got.get("via"),
                "ok": True,
            })
        except Exception:                                 # noqa: BLE001
            pass

    async def chat(
        self,
        input_data: BatchInput,
    ) -> AsyncIterator[Union[SentenceOutput, Dict[str, Any]]]:
        """Run chat pipeline.

        输出闸装在这里：流式链路上一句一判，泄漏（复述标记/约束原句）就整句换成
        兜底话术。装在这一处，三条调用路径不会出现「控制台拦了、线上没拦」。

        时间戳也装在这里（2026-11-30）：这是所有调用路径的唯一入口，
        `t0 → sentence1` 就是「文字部分到底占多少」，其余两跳到
        `utils/turn_timing.py` 里看注释。
        """
        from ...utils.turn_timing import (turn_timing_begin, turn_timing_end,
                                          turn_timing_mark)

        turn_timing_begin()
        first_sentence_seen = False
        try:
            # 垫话：这一轮若要走「主服务自查」的预取（会等网络 0.6~2.5s），
            # 先播一句现成的「我看看啊」盖住等待。桥已查好（零等待）或闲聊时不垫。
            # 必须在装饰器链外面 yield：sentence_divider 只吃文本流，喂 AudioOutput 会被漏。
            filler = self._pick_filler_output(input_data)
            if filler is not None:
                yield filler
            chat_func_decorated = self._chat_function_factory()
            async for output in chat_func_decorated(input_data):
                if not first_sentence_seen and isinstance(output, SentenceOutput):
                    first_sentence_seen = True
                    turn_timing_mark("sentence1",
                                     chars=len(output.tts_text or ""))
                yield self._guard_output(output)
        finally:
            turn_timing_end()

    def _wrap_last_user_message(self, messages: list) -> None:
        """把最后一条用户消息包成数据段（调用方传进来的原话）。"""
        marker = (self._prompt_built or {}).get("marker")
        if not marker or not messages:
            return
        last = messages[-1]
        if last.get("role") != "user":
            return
        from prompt_stack.prompt_compose import prompt_marker_wrap
        last["content"] = prompt_marker_wrap(last.get("content") or "", marker)

    def _pick_filler_output(self, input_data) -> Optional[AudioOutput]:
        """这一轮要不要先垫一句现成语音（盖住预取等网络的时间）。

        只在「主服务要自己查、会等网络」时垫：
            - 桥已查好（metadata.lookup_text）→ 零等待，不垫
            - 闸门 deny（闲聊 / 不该查）→ 不查，不垫
            - 闸门 allow 且 domain ∈ {wiki, time} → 可能等网络，垫
            - 池子空 / 读坏 → 不垫（正常生成，绝不因为垫话拖挂对话）

        `transcript` 必须为空：它会被累加进 full_response 并存进历史（见
        single_conversation），而垫话不是她真正说的话——进了历史会被下一轮模仿
        （实测时间资料进历史后，下一轮她也照抄了「17点46分」）。
        """
        if not (self._use_tool_prefetch and self._use_tool_gate):
            return None
        md = getattr(input_data, "metadata", None) or {}
        if md.get("lookup_text"):
            return None
        utterance = "\n".join(
            t.content for t in (getattr(input_data, "texts", None) or [])
            if getattr(t, "content", None)
        ).strip()
        if not utterance:
            return None
        try:
            from ...mcpp.tool_filler import tool_filler_pick
            from ...mcpp.tool_gate import tool_gate_decide

            # 垫话只在「这轮真的要去查、要等」时才播，所以判据必须和预取一致：
            # 桥抽到的专名也算领域证据，否则「星露谷物语好玩吗」这条会查却不垫。
            verdict = tool_gate_decide(utterance,
                                       lookup_entity=md.get("lookup_entity"))
            if not verdict.get("allow"):
                return None
            if verdict.get("domain") not in ("wiki", "time"):
                return None
            picked = tool_filler_pick()
        except Exception as e:                            # noqa: BLE001
            logger.debug(f"垫话不可用，本轮不垫：{e}")
            return None
        if not picked:
            return None
        logger.info(f"垫一句「{picked['text']}」盖住预取等待")
        return AudioOutput(
            audio_path=picked["path"],
            display_text=DisplayText(text=picked["text"], name="AI"),
            transcript="",          # 不进 full_response / 历史
            actions=Actions(),
        )

    def _guard_output(self, output):
        """单句输出闸：命中泄漏则整句换成兜底话术，其余照常。"""
        built = self._prompt_built
        if not isinstance(output, SentenceOutput) or not built:
            return output
        output = self._strip_markers(output)
        from prompt_stack.prompt_turn import prompt_turn_answer_gate
        gate = prompt_turn_answer_gate(output.display_text.text, built)
        if not gate["blocked"]:
            return output
        logger.warning(f"输出闸拦下了一句（{gate['block_reasons']}），已换兜底话术")
        fallback = gate["text"]
        return SentenceOutput(
            display_text=DisplayText(text=fallback, name=output.display_text.name,
                                     avatar=output.display_text.avatar),
            tts_text=fallback,
            actions=output.actions,
        )

    @staticmethod
    def _strip_markers(output):
        """剥掉模型照抄的 `[[XXXX]]` 标记。

        2026-11-30 实测：system 的「数据边界」用 `[[YZQCK]]` 包住观众发言，14b 会把这个
        形状照抄到自己句子上（6 条回复里 2 条），那串英文码会被 TTS 念出来。
        这套标记只用于「这句话是谁说的」，不属于她说的话，所以一律删。
        整句只有标记时原样放行 —— 由后面的闸决定怎么处理，不在这里造空句。
        """
        shown = output.display_text.text or ""
        spoken = output.tts_text or ""
        new_shown = _MARKER_TAG.sub("", shown).strip()
        new_spoken = _MARKER_TAG.sub("", spoken).strip()
        if new_shown == shown.strip() and new_spoken == spoken.strip():
            return output
        if not new_shown and not new_spoken:
            return output
        d = output.display_text
        return SentenceOutput(
            display_text=DisplayText(text=new_shown or new_spoken,
                                     name=d.name, avatar=d.avatar),
            tts_text=new_spoken or new_shown,
            actions=output.actions,
        )

    def reset_interrupt(self) -> None:
        """Reset interrupt flag."""
        self._interrupt_handled = False

    def start_group_conversation(
        self, human_name: str, ai_participants: List[str]
    ) -> None:
        """Start a group conversation."""
        if not self._tool_prompts:
            logger.warning("Tool prompts dictionary is not set.")
            return

        other_ais = ", ".join(name for name in ai_participants)
        prompt_name = self._tool_prompts.get("group_conversation_prompt", "")

        if not prompt_name:
            logger.warning("No group conversation prompt name found.")
            return

        try:
            group_context = prompt_loader.load_util(prompt_name).format(
                human_name=human_name, other_ais=other_ais
            )
            self._memory.append({"role": "user", "content": group_context})
        except FileNotFoundError:
            logger.error(f"Group conversation prompt file not found: {prompt_name}")
        except KeyError as e:
            logger.error(f"Missing formatting key in group conversation prompt: {e}")
        except Exception as e:
            logger.error(f"Failed to load group conversation prompt: {e}")

import json
import os
from loguru import logger
from typing import Dict, Any, List, Literal, Optional, Tuple

from .types import FormattedTool

# 项目根：src/open_llm_vtuber/mcpp/ 往上四层
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
_TOOL_SCOPES_PATH = os.path.join(_PROJECT_ROOT, "tool_scopes.json")
_TOOL_DESCRIPTIONS_PATH = os.path.join(_PROJECT_ROOT, "tool_descriptions.json")


def load_tool_scopes(path: Optional[str] = None) -> Dict[str, Tuple[str, ...]]:
    """读「工具名 → 企划枚举」映射。没有文件或读坏了就返回空（= 全部 common）。

    配置长这样（未列出的工具默认 common）：
        {"version": 1, "scopes": {"moegirl_search": ["qa"], "moegirl_page": ["qa"]}}

    **缺省必须是 common 而不是空**：空会让所有工具对所有企划都不可见，
    上线第一句就「她怎么什么都不会查了」。
    """
    path = path or _TOOL_SCOPES_PATH
    try:
        if not os.path.isfile(path):
            return {}
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:                                  # noqa: BLE001
        logger.warning(f"tool_scopes.json 读取失败，按全部 common 处理：{e}")
        return {}

    raw = (data or {}).get("scopes") or {}
    out: Dict[str, Tuple[str, ...]] = {}
    for name, scopes in raw.items():
        if isinstance(scopes, str):
            scopes = [scopes]
        if not isinstance(scopes, list):
            continue
        clean = tuple(str(s).strip() for s in scopes if str(s).strip())
        if clean:
            out[str(name)] = clean
    return out


def load_tool_descriptions(path: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """读「工具名 → 中文描述」覆盖表。没有文件或读坏了返回空（= 沿用原始描述）。

    配置长这样（params 可省，只写要覆盖的参数）：
        {"version": 1, "tools": {"get_current_time": {
            "description": "查当前时间。时区不填就用 Asia/Shanghai，不要反问。",
            "params": {"timezone": "IANA 时区名"}}}}

    **为什么需要这张表**：MCP 官方参考 server 的描述是英文，本地中文模型的
    意图匹配不上，实测该调不调的比例过半。描述是项目唯一能控的一环。
    """
    path = path or _TOOL_DESCRIPTIONS_PATH
    try:
        if not os.path.isfile(path):
            return {}
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:                                  # noqa: BLE001
        logger.warning(f"tool_descriptions.json 读取失败，沿用原始描述：{e}")
        return {}

    raw = (data or {}).get("tools") or {}
    out: Dict[str, Dict[str, Any]] = {}
    for name, item in raw.items():
        if not isinstance(item, dict):
            continue
        desc = str(item.get("description") or "").strip()
        params = item.get("params") or {}
        clean_params = {
            str(k): str(v) for k, v in params.items() if str(v).strip()
        } if isinstance(params, dict) else {}
        if desc or clean_params:
            out[str(name)] = {"description": desc, "params": clean_params}
    return out


class ToolManager:
    """Tool Manager for managing pre-formatted tools for different LLM APIs.

    `tool_scopes` 是「工具名 → 企划枚举」，默认值 `("common",)`。
    过滤规则一句话：**common 永远给；非 common 只给命中当前企划的**。

    `tool_descriptions` 是「工具名 → 中文描述」，用来覆盖 MCP server 原始的
    英文描述。**这是模型唯一能看到的说明**，写得好不好直接决定它调不调。
    """

    def __init__(
        self,
        formatted_tools_openai: List[Dict[str, Any]] = None,
        formatted_tools_claude: List[Dict[str, Any]] = None,
        initial_tools_dict: Dict[str, FormattedTool] = None,
        tool_scopes: Dict[str, Tuple[str, ...]] = None,
        tool_descriptions: Dict[str, Dict[str, Any]] = None,
    ) -> None:
        """Initialize the Tool Manager with pre-formatted tool lists."""
        # Store the raw tool data (optional, for get_tool)
        self.tools: Dict[str, FormattedTool] = initial_tools_dict or {}

        # Store the pre-formatted lists
        self._formatted_tools_openai: List[Dict[str, Any]] = (
            formatted_tools_openai or []
        )
        self._formatted_tools_claude: List[Dict[str, Any]] = (
            formatted_tools_claude or []
        )

        # 外部显式传了就用传入的；没传就读项目根的 tool_scopes.json
        self.tool_scopes: Dict[str, Tuple[str, ...]] = (
            load_tool_scopes() if tool_scopes is None else dict(tool_scopes)
        )

        # 中文描述覆盖：传 None 读项目根配置，传空 dict 表示「明确不覆盖」
        self.tool_descriptions: Dict[str, Dict[str, Any]] = (
            load_tool_descriptions()
            if tool_descriptions is None
            else dict(tool_descriptions)
        )
        self._apply_descriptions()

        # 启动自检：scopes 里配了工具名、但当前工具列表里没有 → 很可能拼错了。
        # 不报错（多一条废配置不影响运行），但要吼一声，否则「配了却没生效」查半天。
        if self.tool_scopes:
            known = set(self.tools.keys())
            for item in self._formatted_tools_openai:
                name = self._tool_name_of(item, "OpenAI")
                if name:
                    known.add(name)
            unknown = [n for n in self.tool_scopes if n not in known]
            if unknown:
                logger.warning(
                    f"tool_scopes.json 有 {len(unknown)} 个工具名不在当前工具列表"
                    f"（可能拼错，或对应 server 没启用）：{unknown}"
                )

        logger.info(
            f"ToolManager initialized with {len(self._formatted_tools_openai)} OpenAI tools and {len(self._formatted_tools_claude)} Claude tools, "
            f"{len(self.tool_scopes)} scoped tool(s)."
        )

    def get_tool(self, tool_name: str) -> FormattedTool | None:
        """Get a tool's raw information by its name."""
        tool = self.tools.get(tool_name)
        if isinstance(tool, FormattedTool):
            return tool
        logger.warning(
            f"TM: Raw tool info for '{tool_name}' not found (was initial_tools_dict provided?)."
        )
        return None

    @staticmethod
    def _tool_name_of(item: Dict[str, Any], mode: str) -> str:
        """从预格式化的工具项里取工具名（OpenAI 与 Claude 的嵌套结构不同）。"""
        try:
            if mode == "OpenAI":
                return ((item.get("function") or {}).get("name")) or ""
            return item.get("name") or ""
        except Exception:
            return ""

    def _apply_descriptions(self) -> None:
        """把中文描述覆盖到已格式化的两份工具列表上（原地改）。

        只改描述与参数说明，**不动 name / 参数结构 / required**——结构改错会
        直接让工具调不通，描述改错最多是调得不准。
        """
        if not self.tool_descriptions:
            return
        hit: set = set()

        def _patch(holder: dict, props: dict) -> None:
            name = holder.get("name") or ""
            patch = self.tool_descriptions.get(name)
            if not patch:
                return
            if patch.get("description"):
                holder["description"] = patch["description"]
            for pname, pdesc in (patch.get("params") or {}).items():
                if isinstance(props.get(pname), dict):
                    props[pname]["description"] = pdesc
            hit.add(name)

        # OpenAI：{"type":"function","function":{name,description,parameters}}
        for item in self._formatted_tools_openai:
            fn = item.get("function")
            if isinstance(fn, dict):
                params = fn.get("parameters")
                props = (params or {}).get("properties") or {}
                if isinstance(props, dict):
                    _patch(fn, props)

        # Claude：{name, description, input_schema}
        for item in self._formatted_tools_claude:
            schema = item.get("input_schema")
            props = (schema or {}).get("properties") or {}
            if isinstance(props, dict):
                _patch(item, props)

        missing = [n for n in self.tool_descriptions if n not in hit]
        if missing:
            logger.warning(
                f"tool_descriptions.json 有 {len(missing)} 个工具名不在当前工具列表"
                f"（可能拼错，或对应 server 没启用）：{missing}"
            )
        if hit:
            logger.info(
                f"TM: 工具描述覆盖 {len(hit)} 个（tool_descriptions.json）："
                f"{sorted(hit)}"
            )

    def _scope_allows(self, tool_name: str, program_id: Optional[str]) -> bool:
        """common 永远给；非 common 只在命中当前企划时给。"""
        scopes = self.tool_scopes.get(tool_name) or ("common",)
        if "common" in scopes:
            return True
        if not program_id:
            return False
        return program_id in scopes

    def get_formatted_tools(
        self, mode: Literal["OpenAI", "Claude"], program_id: Optional[str] = None
    ) -> List[Dict[str, Any]] | Any:
        """Get the pre-formatted list of tools for the specified API mode.

        `program_id` 给了就按企划过滤（common + 当前企划）；不给就返回全量
        （兼容老调用点与「还没拿到企划」的兜底）。
        """
        base = (
            self._formatted_tools_openai
            if mode == "OpenAI"
            else self._formatted_tools_claude
        )
        if program_id is None:
            return base
        filtered = [
            t for t in base
            if self._scope_allows(self._tool_name_of(t, mode), program_id)
        ]
        if len(filtered) != len(base):
            logger.debug(
                f"TM: 企划 {program_id} 过滤工具 {len(base)} → {len(filtered)}"
            )
        return filtered

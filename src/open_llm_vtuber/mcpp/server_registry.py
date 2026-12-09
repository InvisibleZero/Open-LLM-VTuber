"""MCP Server Manager for Open-LLM-Vtuber."""

import shutil
import json

from pathlib import Path
from typing import Dict, Optional, Union, Any
from loguru import logger

from .types import MCPServer
from .utils.path import validate_file

DEFAULT_CONFIG_PATH = "mcp_servers.json"

# 项目根：src/open_llm_vtuber/mcpp/server_registry.py 往上三层
_PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _resolve_command(cmd):
    """把相对 command 按项目根补全；裸命令（uvx/npx/node）原样返回。

    为什么需要：`mcp_servers.json` 里本地 server 的 python 路径如果写死绝对路径，
    项目一挪就起不来。这里让配置可以写相对项目根的路径。
    """
    if not isinstance(cmd, str):
        return cmd
    if cmd in ("uvx", "npx", "node"):
        return cmd
    p = Path(cmd)
    if p.is_absolute():
        return str(p)
    return str((_PROJECT_ROOT / cmd).resolve())


def _resolve_arg(arg):
    """只补「明显是本地文件」的参数：以 ./ 开头或以 .py 结尾。

    **不能按「含 / 就补」判断**：`--local-timezone=Asia/Shanghai` 含 /，
    但它不是路径，补了就把参数改坏了。
    """
    if not isinstance(arg, str):
        return arg
    if arg.startswith("./") or arg.startswith(".\\") or arg.endswith(".py"):
        return str((_PROJECT_ROOT / arg).resolve())
    return arg


class ServerRegistry:
    """MCP Server Manager for managing server files."""

    def __init__(self, config_path: str | Path = DEFAULT_CONFIG_PATH) -> None:
        """Initialize the MCP Server Manager."""
        try:
            config_path = validate_file(config_path, ".json")
        except ValueError:
            logger.error(
                f"MCPSR: File '{config_path}' does not exist, or is not a json file."
            )
            raise ValueError(
                f"MCPSR: File '{config_path}' does not exist, or is not a json file."
            )

        self.config: Dict[str, Union[str, dict]] = json.loads(
            config_path.read_text(encoding="utf-8")
        )

        self.servers: Dict[str, MCPServer] = {}

        self.npx_available = self._detect_runtime("npx")
        self.uvx_available = self._detect_runtime("uvx")
        self.node_available = self._detect_runtime("node")

        self.load_servers()

    def _detect_runtime(self, target: str) -> bool:
        """Check if a runtime is available in the system PATH."""
        founded = shutil.which(target)
        return True if founded else False

    def load_servers(self) -> None:
        """Load servers from the config file."""
        servers_config: Dict[str, Dict[str, Any]] = self.config.get("mcp_servers", {})
        if servers_config == {}:
            logger.warning("MCPSR: No servers found in the config file.")
            return

        for server_name, server_details in servers_config.items():
            if "command" not in server_details or "args" not in server_details:
                logger.warning(
                    f"MCPSR: Invalid server details for '{server_name}'. Ignoring."
                )
                continue

            command = _resolve_command(server_details["command"])
            resolved_args = [_resolve_arg(a) for a in server_details["args"]]
            if command == "npx":
                if not self.npx_available:
                    logger.warning(
                        f"MCPSR: npx is not available. Cannot load server '{server_name}'."
                    )
                    continue
            elif command == "uvx":
                if not self.uvx_available:
                    logger.warning(
                        f"MCPSR: uvx is not available. Cannot load server '{server_name}'."
                    )
                    continue

            elif command == "node":
                if not self.node_available:
                    logger.warning(
                        f"MCPSR: node is not available. Cannot load server '{server_name}'."
                    )
                    continue

            self.servers[server_name] = MCPServer(
                name=server_name,
                command=command,
                args=resolved_args,
                env=server_details.get("env", None),
                cwd=server_details.get("cwd", None),
                timeout=server_details.get("timeout", None),
            )
            logger.debug(f"MCPSR: Loaded server: '{server_name}'.")

    def remove_server(self, server_name: str) -> None:
        """Remove a server from the available servers."""
        try:
            self.servers.pop(server_name)
            logger.info(f"MCPSR: Removed server: {server_name}")
        except KeyError:
            logger.warning(f"MCPSR: Server '{server_name}' not found. Cannot remove.")

    def get_server(self, server_name: str) -> Optional[MCPServer]:
        """Get the server by name."""
        return self.servers.get(server_name, None)

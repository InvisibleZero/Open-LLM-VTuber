# -*- coding: utf-8 -*-
"""提示词分层栈：本项目所有「往 system / messages 里加东西」的唯一出口。

分三层看：

    数据层    layers.yaml（层表）+ 企划库/状态文件        ← 现在这一层
    领域层    组装、裁剪、双挂、标记替换（纯函数，可单测）
    接口层    prompt_compose_for_turn()：三个调用点唯一的入口，附带输出闸

分层不是为了好看，是为了「改一处不伤另一处」：
每层只有一个权威来源、一个消费者、一条冲突规则。

这一步（数据层）只读不写 prompt —— 先把「现在八层各占多少」量出来。
"""

from prompt_stack.prompt_layers import (              # noqa: F401
    LAYERS_PATH,
    WORLD_DIR,
    PromptLayerSpecError,
    prompt_layer_budget_total,
    prompt_layer_by_id,
    prompt_layer_source_check,
    prompt_layer_spec,
)
# 企划已独立到 live_program 包（唯一不进包、可拆卸的内容）。这里只做转发，
# 保证 `from prompt_stack import live_program_current` 这类老 import 仍可用。
from live_program import (                            # noqa: F401
    LIVE_PROGRAM_LIB,
    LIVE_PROGRAM_STATE,
    live_program_current,
    live_program_ensure,
    live_program_lib,
    live_program_set,
    live_program_set_subject,
    live_program_state,
    live_program_write,
)

__all__ = [
    "LAYERS_PATH", "WORLD_DIR", "PromptLayerSpecError",
    "prompt_layer_spec", "prompt_layer_budget_total", "prompt_layer_by_id",
    "prompt_layer_source_check",
    "LIVE_PROGRAM_LIB", "LIVE_PROGRAM_STATE",
    "live_program_lib", "live_program_write", "live_program_state",
    "live_program_current", "live_program_set", "live_program_set_subject",
    "live_program_ensure",
]

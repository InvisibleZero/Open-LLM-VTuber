# -*- coding: utf-8 -*-
"""直播企划（可拆卸、不进包）：这一局在干什么 + 当前对象。

**为什么独立成包、不塞进 prompt_stack**：
    企划是**唯一不进包**的内容——包冻结的是「她是谁 / 怎么说话 / 层表参数」，
    而企划每场直播都可能换，打包一次就固定住等于每场都要重新出包。所以它必须
    可拆卸、可独立热切（只读写两个 json，不重启主服务），也就能独立测试与回归。

**依赖方向**：prompt_stack → live_program（单向）。本包只依赖标准库，
不依赖 prompt_stack / rag / agent，删掉它整个项目仍能起（只是没有企划层）。

对外：live_program_lib() / live_program_write() / live_program_state() /
      live_program_current() / live_program_set() / live_program_set_subject() /
      live_program_subject_option_add() / live_program_subject_option_remove() /
      live_program_ensure()
"""

from live_program.store import (          # noqa: F401
    LIVE_PROGRAM_DEFAULT_ID,
    LIVE_PROGRAM_DEFAULT_ITEMS,
    LIVE_PROGRAM_LIB,
    LIVE_PROGRAM_STATE,
    live_program_current,
    live_program_ensure,
    live_program_lib,
    live_program_resolve,
    live_program_set,
    live_program_set_subject,
    live_program_state,
    live_program_subject_option_add,
    live_program_subject_option_remove,
    live_program_write,
)

__all__ = [
    "LIVE_PROGRAM_DEFAULT_ITEMS", "LIVE_PROGRAM_DEFAULT_ID",
    "LIVE_PROGRAM_LIB", "LIVE_PROGRAM_STATE",
    "live_program_lib", "live_program_write", "live_program_state",
    "live_program_current", "live_program_resolve",
    "live_program_set", "live_program_set_subject",
    "live_program_subject_option_add", "live_program_subject_option_remove",
    "live_program_ensure",
]

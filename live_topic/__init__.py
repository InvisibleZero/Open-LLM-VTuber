# -*- coding: utf-8 -*-
"""直播分支主题包的对外入口。

和 live_program 一样，桥 / 主服务都用 `from live_topic import xxx` 这一种写法，
不直接摸 store 内部。
"""

from .store import (
    DEFAULT_MAX_TURNS,
    live_topic_add_said,
    live_topic_advance,
    live_topic_current,
    live_topic_has_paused,
    live_topic_reset,
    live_topic_restore_branch,
    live_topic_save_branch,
    live_topic_should_switch,
    live_topic_write,
)

__all__ = [
    "DEFAULT_MAX_TURNS",
    "live_topic_add_said", "live_topic_advance", "live_topic_current",
    "live_topic_has_paused", "live_topic_reset", "live_topic_restore_branch",
    "live_topic_save_branch", "live_topic_should_switch", "live_topic_write",
]

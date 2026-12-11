# -*- coding: utf-8 -*-
"""长任务状态：TASK 容器的忙闲判定与对外状态摘要。

从 panel.py 的「长任务」段抽出，刻意不依赖 panel / panel_events：

- 任务容器由调用方注入（panel 的 TASK 仍是唯一存放处，写侧也在 panel）；
- 进程 poll 由调用方注入，不注入时从 ``state["proc"].poll`` 取；
- 本模块只读容器，不改写任何字段，也不自行启动 / 停止进程。

关键行为（与旧 panel 逐字一致，勿改）：

- busy：``running`` 为真直接算忙；否则 proc 不存在算闲，存在则看 ``poll() is None``；
- status：忙时带回任务名，停下时 name 一律 None，step 用空串兜底。
"""


def busy(state, *, poll=None):
    """当前是否有长任务在跑。"""
    if state.get("running"):
        return True
    proc = state.get("proc")
    if not proc:
        return False
    return (poll or proc.poll)() is None


def status(state, *, busy_fn=None, poll=None):
    """给 /api/state 的任务摘要。busy_fn 用于保留调用方的同名替换点。"""
    running = busy_fn() if busy_fn is not None else busy(state, poll=poll)
    return {"running": running, "name": state["name"] if running else None,
            "step": state.get("step") or ""}

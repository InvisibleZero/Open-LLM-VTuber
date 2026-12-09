# -*- coding: utf-8 -*-
"""游戏适配器目录。

每个游戏一个子包，子包里必须有一个 `adapter.py`，实现这些钩子：

    observe(host, prof, im, b64)     读屏 → 结构化状态
    sane(prof, state)                状态物理上可能吗
    decide(host, prof, state)        状态 → 一个动作名
    action_keys(prof, action)        动作名 → 按键序列
    before_input(host, prof, hwnd)   按键前的准备（比如进纯键盘模式）

外加可选：
    run_state_text(host, prof, kb)   当局账本摘要

通用层用 `load_adapter(prof)` 按 profile 的 `adapter` 字段（缺省用 `id`）加载，
**不需要知道是哪个游戏**。
"""

import importlib


def load_adapter(prof):
    """按 profile 加载适配器模块。找不到就报清楚。"""
    game = str(prof.get("adapter") or prof.get("id") or "").strip()
    if not game:
        raise ValueError("profile 里没有 adapter/id，无法确定用哪个游戏适配器")
    try:
        mod = importlib.import_module(f"games.{game}.adapter")
    except ImportError as e:
        raise ImportError(
            f"找不到 games/{game}/adapter.py（profile 声明的是 {game!r}）: {e}")
    for fn in ("observe", "sane", "decide", "action_keys"):
        if not hasattr(mod, fn):
            raise ImportError(f"games/{game}/adapter.py 缺少必须实现的 {fn}()")
    # 可选钩子：配置自检（界面名/层名/动作名）。有就调，没有就算了。
    if hasattr(mod, "validate"):
        mod.validate(prof)
    return mod

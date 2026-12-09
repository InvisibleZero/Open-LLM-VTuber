# -*- coding: utf-8 -*-
"""垫话池：工具调用等待时先播一句现成语音，盖住网络延迟。

为什么用现成 wav，而不是让 TTS 现合成：
    TTS 合成一句要 5.4 秒（实测 43 字），而垫话的意义就是「0 延迟出声」。
    所以垫话是离线预生成的音频（`assets/filler/`，6 句、共 8.37 秒），直接播。
    模型那边照常生成正文，垫话只负责把「等网络」这段空白填上。

为什么要独立模块：
    agent 不该知道 wav 放在哪、怎么轮换；换音色重新生成时，只要替换
    `assets/filler/` 与 `_meta.json`，代码一行不动。和 `tool_entity` 同样的
    解耦理由（词表 vs 规则、音频 vs 播放入口）。

对外三个函数：
    `tool_filler_items()`  读池子（带 mtime 缓存，过滤掉文件已不存在的）
    `tool_filler_pick()`   轮换取一条，返回 {path, text, seconds} 或 None
    `tool_filler_reset()`  重置轮换指针（测试用，线上用不到）
"""

import json
import os
from typing import Any, Dict, List, Optional

from loguru import logger

# src/open_llm_vtuber/mcpp/ 往上四层是项目根
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
_FILLER_DIR = os.path.join(_PROJECT_ROOT, "assets", "filler")
_META_PATH = os.path.join(_FILLER_DIR, "_meta.json")

_CACHE: Dict[str, Any] = {"mtime": None, "items": None}
# 轮换指针：「我看看啊」连播两条会很怪，所以顺序轮换，不随机（也可复现）
_pick_index = -1


def _load_items() -> List[Dict[str, Any]]:
    if not os.path.isfile(_META_PATH):
        return []
    try:
        with open(_META_PATH, "r", encoding="utf-8") as f:
            meta = json.load(f) or {}
    except Exception as e:                                  # noqa: BLE001
        # 元数据坏了不能拖垮对话：当作没有垫话，直接不播
        logger.warning(f"filler _meta.json 读取失败，本轮不垫话：{e}")
        return []

    items: List[Dict[str, Any]] = []
    for it in meta.get("items") or []:
        name = str(it.get("file") or "").strip()
        if not name:
            continue
        path = os.path.join(_FILLER_DIR, name)
        if not os.path.isfile(path):
            # 元数据里登记了但文件被删了 —— 跳过，别让 prepare_audio_payload 抛
            logger.warning(f"垫话音频不存在，跳过：{path}")
            continue
        items.append({
            "path": path,
            "text": str(it.get("text") or "").strip(),
            "seconds": it.get("seconds"),
        })
    return items


def tool_filler_items() -> List[Dict[str, Any]]:
    """读池子。按 mtime 缓存：换音色重生成后，文件一变下次自动重载。"""
    try:
        mtime = os.path.getmtime(_META_PATH) if os.path.isfile(_META_PATH) else None
    except OSError:
        mtime = None
    if _CACHE["mtime"] == mtime and _CACHE["items"] is not None:
        return _CACHE["items"]
    items = _load_items()
    _CACHE.update({"mtime": mtime, "items": items})
    return items


def tool_filler_pick() -> Optional[Dict[str, Any]]:
    """轮换取一条垫话。池子空就返回 None（= 不垫，正常生成）。

    返回 {"path": 绝对路径, "text": 念的那句话, "seconds": 时长}。
    `text` 用于前端显示；**不要拿它当 transcript 存历史**（见 agent 侧说明）。
    """
    global _pick_index
    items = tool_filler_items()
    if not items:
        return None
    _pick_index = (_pick_index + 1) % len(items)
    return dict(items[_pick_index])


def tool_filler_reset() -> None:
    """重置轮换指针（测试用）。"""
    global _pick_index
    _pick_index = -1

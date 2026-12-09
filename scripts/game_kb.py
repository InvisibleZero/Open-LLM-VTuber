# -*- coding: utf-8 -*-
"""通用知识库加载器：把一个目录里的 json 文件读成「表」。

**它不认识任何具体游戏**：
    · 有哪些表？—— 目录里有什么 json 就有哪些表（文件名去掉 .json 就是表名）
    · 表里什么结构、怎么查、怎么拼成 prompt？—— 那是游戏层的事
      （见 `games/<游戏>/kb.py`）

这样做的好处：换一个游戏，只要把它的 json 放进去，这个文件一行都不用改。
之前这里硬编码了 `cards` / `keywords` / `monsters` / `relics` 四张表，
那是杀戮尖塔的结构 —— 换个游戏这些表根本不存在。

对外：
    kb_load(game_id)          读一整个目录（带缓存），返回 {game_id, dir, tables, <表名>}
    kb_table(kb, name)        取一张表（不存在返回 {}）
    kb_stats(kb)              各表多少条
    kb_match_name(raw, table) 通用名字匹配（精确优先，否则取被包含的最长名）
    kb_strip_number(text)     「飞蝇菌子 47/49」→「飞蝇菌子」
"""

import json
import os
import re
import threading

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KB_DIR = os.path.join(_PROJECT_ROOT, "game_kb")

_cache = {}
_cache_lock = threading.Lock()


def _read_json(path, fallback):
    if not os.path.isfile(path):
        return fallback
    with open(path, "r", encoding="utf-8") as f:
        try:
            data = json.load(f)
        except Exception:                                 # noqa: BLE001
            return fallback
    # 去掉 `_meta` / `_note` 这类说明键，别让它们混进数据
    if isinstance(data, dict):
        return {k: v for k, v in data.items() if not k.startswith("_")}
    return fallback


def kb_load(game_id, force=False):
    """读一整个知识库目录。**表名 = 文件名**，不预设有哪些表。"""
    with _cache_lock:
        if not force and game_id in _cache:
            return _cache[game_id]
    d = os.path.join(KB_DIR, str(game_id))
    kb = {"game_id": game_id, "dir": d, "tables": {}}
    if os.path.isdir(d):
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".json") or fn.endswith(".bak"):
                continue
            name = fn[:-5]
            data = _read_json(os.path.join(d, fn), {})
            kb["tables"][name] = data
            # 同时按表名直接挂一份，方便 `kb["cards"]` 这种写法（游戏层自己知道表名）
            kb[name] = data
    with _cache_lock:
        _cache[game_id] = kb
    return kb


def kb_table(kb, name):
    """取一张表。不存在返回空 dict（不抛，让调用方自己决定要不要降级）。"""
    return (kb or {}).get("tables", {}).get(name) or (kb or {}).get(name) or {}


def kb_stats(kb):
    """各表多少条。不写死表名，目录里有几张表就报几张。"""
    return {name: len(v or {}) for name, v in ((kb or {}).get("tables") or {}).items()}


def kb_strip_number(text):
    """「飞蝇菌子 47/49」→「飞蝇菌子」。

    只去掉「数字/数字」这种血量式后缀 —— 这是通用写法（很多游戏血条都这么表示），
    不做游戏特定处理。没有这种后缀就原样返回。
    """
    return re.split(r"\d+\s*/\s*\d+", str(text or ""))[0].strip()


def kb_match_name(raw, table):
    """在一张表里找最匹配的一项。返回 (命中名, 值)；找不到返回 (None, None)。

    规则：
        · 精确匹配优先
        · 否则找「表里的名字出现在原文里」的最长那个（支持「飞蝇菌子 47/49」）
    只做这一种模糊，**不做编辑距离** —— 那会把「史莱姆」错配到「树叶史莱姆（小）」。
    """
    key = kb_strip_number(raw)
    if not key:
        return None, None
    table = table or {}
    if key in table:
        return key, table[key]
    best = ""
    for name in table:
        if len(name) >= 2 and name in key and len(name) > len(best):
            best = name
    if best:
        return best, table[best]
    return None, None

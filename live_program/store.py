# -*- coding: utf-8 -*-
"""直播企划库：这一局在干什么（杂谈 / 游戏 / reaction）。

和「直播档案」的分工必须分清，否则会做出一个每次切企划都失声十几秒的东西：

    直播档案（上播）  决定「她是谁」——模型 / 人设 / 音色 / 会话标识，写 conf 并重启主服务
    直播企划（这里）  决定「这一局在干嘛」——轮次级热切换，只读一个状态文件，不重启

所以企划**不进 conf**：conf 是上播写下去的快照，企划写进去就等于把「谁的配置」和
「哪一局的配置」混成一份，下次上播还会盖掉它。

对外：live_program_lib() / live_program_write() / live_program_current() /
      live_program_set() / live_program_ensure()
"""

import json
import os
import re
import threading

_HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(_HERE, ".."))

LIVE_PROGRAM_LIB = os.path.join(PROJECT_ROOT, "live_program_lib.json")
LIVE_PROGRAM_STATE = os.path.join(PROJECT_ROOT, "live_program_state.json")

_PROGRAM_ID_RE = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")
_RAG_POLICIES = ("on", "off", "world_only", "memory_only")

# 三条起步企划：没有它们，第一次开播就无从选起。
# 文案刻意留短——企划是「这一局的任务与范围」，长描述属于人设。
DEFAULT_PROGRAMS = [
    {
        "id": "chat",
        "label": "杂谈",
        "note": "默认局：聊天、回应弹幕，世界观与记忆都开",
        "task_text": "现在是杂谈环节：跟观众闲聊，回应弹幕。",
        "style_override": "",
        "max_chars_per_segment": 0,
        "rag_policy": "on",
    },
    {
        "id": "game",
        "label": "游戏",
        "note": "边玩边说，句子更短；世界观检索关掉（游戏问题不需要角色设定）",
        "task_text": "现在是游戏环节：你在打游戏，一边打一边跟观众说话，句子要短。",
        "style_override": "",
        "max_chars_per_segment": 30,
        "rag_policy": "world_only",
    },
    {
        "id": "reaction",
        "label": "看片",
        "note": "边看边反应，允许长一点的感叹；记忆开着（要认出老观众）",
        "task_text": "现在是看片环节：你正在和观众一起看视频，边看边评论。",
        "style_override": "",
        "max_chars_per_segment": 0,
        "rag_policy": "on",
    },
]

_cache = {"lib_mtime": None, "state_mtime": None, "item": None}
_cache_lock = threading.Lock()


def _read_json(path, fallback):
    if not os.path.isfile(path):
        return fallback
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else fallback
    except Exception:          # 文件写坏了按默认处理，但 current() 会标注出来
        return fallback


def _write_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def _item_check(item):
    """返回问题描述；None 表示这条企划合法。"""
    pid = (item or {}).get("id")
    if not isinstance(pid, str) or not _PROGRAM_ID_RE.match(pid):
        return f"企划 id 只能用 小写字母开头、字母数字 _ -，32 字以内：{pid!r}"
    if not (item.get("label") or "").strip():
        return f"企划 {pid} 缺 label"
    if item.get("rag_policy") not in _RAG_POLICIES:
        return f"企划 {pid} 的 rag_policy 只能是 {_RAG_POLICIES}"
    mcs = item.get("max_chars_per_segment")
    if not isinstance(mcs, int) or mcs < 0:
        return f"企划 {pid} 的 max_chars_per_segment 必须是非负整数（0 = 不限）"
    return None


def live_program_ensure():
    """库里没有企划就落一份默认的（三条起步）。

    这是数据层的「迁移」动作：老项目里根本没有这个文件，第一次跑要能自己长出来，
    而不是等界面报错。
    """
    if os.path.isfile(LIVE_PROGRAM_LIB):
        return live_program_lib()
    lib = {"version": 1, "items": [dict(x) for x in DEFAULT_PROGRAMS]}
    _write_json(LIVE_PROGRAM_LIB, lib)
    return lib


def live_program_lib():
    """读企划库；缺文件时返回默认三条（不落盘，落盘走 live_program_ensure）。"""
    lib = _read_json(LIVE_PROGRAM_LIB, None)
    if not lib or not isinstance(lib.get("items"), list) or not lib["items"]:
        lib = {"version": 1, "items": [dict(x) for x in DEFAULT_PROGRAMS]}
    lib["items"] = [x for x in lib["items"] if isinstance(x, dict)]
    return lib


def live_program_write(lib):
    """整库写回。先全量校验，任一条不合法就整体拒绝——不许半好半坏地落盘。"""
    items = (lib or {}).get("items")
    if not isinstance(items, list) or not items:
        raise ValueError("企划库至少要有一条企划")
    ids = set()
    for item in items:
        bad = _item_check(item)
        if bad:
            raise ValueError(bad)
        if item["id"] in ids:
            raise ValueError(f"企划 id 重复：{item['id']}")
        ids.add(item["id"])
    _write_json(LIVE_PROGRAM_LIB, {"version": 1, "items": items})
    with _cache_lock:
        _cache.update({"lib_mtime": None, "state_mtime": None, "item": None})
    return {"ok": True, "items": len(items)}


def live_program_state():
    """当前生效：{"on_air": id}。没有就是空串，由 current() 回落到默认局。"""
    st = _read_json(LIVE_PROGRAM_STATE, {}) or {}
    onair = str(st.get("on_air") or "")
    return {"on_air": onair}


def live_program_set(program_id):
    """切企划。只写状态文件，**不重启主服务** —— 这是它和「上播」的根本区别。

    校验过库再写：切到一个不存在的 id，等于这一局没有任何企划层。
    """
    pid = str(program_id or "").strip()
    items = live_program_lib()["items"]
    if not any(x.get("id") == pid for x in items):
        raise ValueError(f"没有这个企划：{pid!r}")
    _write_json(LIVE_PROGRAM_STATE, {"on_air": pid})
    with _cache_lock:
        _cache.update({"state_mtime": None, "item": None})
    return {"ok": True, "on_air": pid}


def _state_mtime():
    try:
        return os.path.getmtime(LIVE_PROGRAM_STATE)
    except OSError:
        return None


def _lib_mtime():
    try:
        return os.path.getmtime(LIVE_PROGRAM_LIB)
    except OSError:
        return None


def live_program_current():
    """本轮该用哪条企划。返回 {id, label, note, task_text, style_override,
    max_chars_per_segment, rag_policy, source}。

    `source` 说明这份是从哪来的：on_air（状态文件）/ default（没设或设坏了）。
    切换靠文件 mtime 判断，不轮询、不重启——每轮一次 stat 的成本可以忽略。
    """
    smt, lmt = _state_mtime(), _lib_mtime()
    with _cache_lock:
        if _cache["item"] is not None and _cache["state_mtime"] == smt and _cache["lib_mtime"] == lmt:
            return dict(_cache["item"])

    lib = live_program_lib()
    items = lib["items"]
    by_id = {x.get("id"): x for x in items}
    onair = live_program_state()["on_air"]
    source = "on_air"
    item = by_id.get(onair)
    if item is None:
        # 没设、或者设了一个已经被删掉的 id：回落到第一条，并标明来源
        source = "default"
        item = items[0]

    out = {k: item.get(k) for k in ("id", "label", "note", "task_text",
                                    "style_override", "max_chars_per_segment",
                                    "rag_policy")}
    out["source"] = source
    with _cache_lock:
        _cache.update({"lib_mtime": lmt, "state_mtime": smt, "item": dict(out)})
    return out

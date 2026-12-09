# -*- coding: utf-8 -*-
"""当局账本：把「这一局手里有哪些资源」记成文件，别每次去翻游戏界面。

## 为什么需要它（用户提的设计）

卡牌资源管理类游戏里，**玩家的资源是可控、可观测的**：初始牌组是固定的，
加牌/删牌/拿遗物都是离散事件。所以不需要每次都打开卡组界面读一遍 ——
按界面读既慢（开界面 + 读屏 2~3 秒）、又不准（牌多了要滚动，实测只读到 5+5，
把中和/生存者漏了）。记成账本后，选卡/删卡时直接读文件。

## 分层（**这一层不认识任何具体游戏**）

    企划层 live_program
      └─ 企划类型 category=game
           └─ 游戏 profile  (game_profiles/<游戏>.yaml)
                └─ 本模块 + run_state 声明     ← 通用容器
                     └─ game_kb/<游戏>/starter_decks.json  ← 该游戏的初始值

本模块只认两种**抽象形态**，字段名叫什么、有几类，全由 profile 的
`run_state.resources` 声明：

    counter  带数量的资源（可增/减/升级）—— 比如牌组
    set      有无型资源                   —— 比如遗物、药水

所以这里**不会出现 deck / relics / 卡牌 / 遗物** 这些词：那些都是配置里的 key。

## 数据文件

    runs/current.json          当前这一局
    runs/history/<run_id>.json 一局结束归档（可选）

## 一条纪律

账本的价值全在「准」。所以每次读屏能对账的时候，用
`run_state_reconcile()` 覆盖一次并记 `reconciled`；没对过账的账本，
摘要里会明确标「未对账」，避免 AI 把推算值当事实。
"""

import json
import os
import threading
import time

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN_DIR = os.path.join(_PROJECT_ROOT, "runs")
CURRENT = os.path.join(RUN_DIR, "current.json")

_lock = threading.Lock()


# ---------------------------------------------------------------- 读写

def run_state_load():
    """读当前账本。没有就返回 None（不是空 dict，方便调用方区分「没开账本」）。"""
    if not os.path.isfile(CURRENT):
        return None
    try:
        with open(CURRENT, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:                                     # noqa: BLE001
        return None


def run_state_save(state):
    os.makedirs(RUN_DIR, exist_ok=True)
    tmp = CURRENT + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(state, f, ensure_ascii=False, indent=1)
    os.replace(tmp, CURRENT)                    # 原子替换，避免写一半被读到
    return CURRENT


def run_state_archive():
    """把当前账本归档到 history/。返回归档路径（没账本返回 None）。"""
    st = run_state_load()
    if not st:
        return None
    d = os.path.join(RUN_DIR, "history")
    os.makedirs(d, exist_ok=True)
    fn = os.path.join(d, f"{st.get('run_id') or time.strftime('%Y%m%d-%H%M%S')}.json")
    with open(fn, "w", encoding="utf-8", newline="\n") as f:
        json.dump(st, f, ensure_ascii=False, indent=1)
    return fn


# ---------------------------------------------------------------- 建账

def _mk_counter(items):
    out = []
    for it in items or []:
        if isinstance(it, str):
            out.append({"name": it, "count": 1, "upgraded": 0})
            continue
        name = str(it.get("name") or "").strip()
        if not name:
            continue
        out.append({"name": name,
                    "count": int(it.get("count") or 1),
                    "upgraded": int(it.get("upgraded") or 0)})
    return out


def run_state_start(starter, cfg, game_id, character_id="", ascension=None,
                    source="starter"):
    """按初始配置建一份新账本。返回账本 dict（**不自动存盘**，由调用方决定）。

    `starter`  是 starter_decks.json 里对应角色那一条
    `cfg`      是 profile 的 run_state 段（含 resources 声明）
    """
    res_cfg = cfg.get("resources") or {}
    st = {
        "run_id": time.strftime("%Y%m%d-%H%M%S"),
        "game": game_id,
        "character": starter.get("label") or character_id,
        "character_id": character_id,
        "ascension": ascension,
        "scalars": dict(starter.get("scalars") or {}),
        "resources": {},
        "events": [],
        # starter=按初始配置推算，screen=从游戏界面读来的
        "basis": source,
        "reconciled": source != "starter",
    }
    for rname, rcfg in res_cfg.items():
        items = (starter.get("resources") or {}).get(rname) or []
        if (rcfg.get("kind") or "set") == "counter":
            st["resources"][rname] = _mk_counter(items)
        else:
            st["resources"][rname] = [str(x) for x in items if str(x).strip()]

    # 进阶附加（门槛不到就忽略）
    extra = starter.get("ascension_extra") or {}
    if extra and ascension is not None:
        try:
            need = int(extra.get("min_ascension") or 0)
        except (TypeError, ValueError):
            need = 0
        if ascension >= need:
            for rname, items in (extra.get("resources") or {}).items():
                if (res_cfg.get(rname) or {}).get("kind") == "counter":
                    st["resources"].setdefault(rname, []).extend(_mk_counter(items))
                else:
                    st["resources"].setdefault(rname, []).extend(
                        str(x) for x in items if str(x).strip())
            st["events"].append({"ts": _now(), "kind": "ascension_extra",
                                 "ascension": ascension})
    st["events"].append({"ts": _now(), "kind": "start", "basis": source})
    return st


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


# ---------------------------------------------------------------- 增量

def run_state_add(state, resource, name, n=1, source=""):
    """给 counter 型资源加 n 份（name 已在则累加）。返回改后的条目。"""
    name = (name or "").strip()
    if not name:
        return None
    arr = state["resources"].setdefault(resource, [])
    for it in arr:
        if isinstance(it, dict) and it.get("name") == name:
            it["count"] = int(it.get("count") or 0) + int(n)
            _log(state, "add", resource, name, n, source)
            return it
    it = {"name": name, "count": int(n), "upgraded": 0}
    arr.append(it)
    _log(state, "add", resource, name, n, source)
    return it


def run_state_remove(state, resource, name, n=1, source=""):
    """给 counter 型资源减 n 份，减到 0 就把条目删掉。返回是否真的减掉了。"""
    name = (name or "").strip()
    arr = state["resources"].get(resource) or []
    for it in arr:
        if isinstance(it, dict) and it.get("name") == name:
            it["count"] = int(it.get("count") or 0) - int(n)
            if it["count"] <= 0:
                arr.remove(it)
            _log(state, "remove", resource, name, n, source)
            return True
    _log(state, "remove_miss", resource, name, n, source)
    return False


def run_state_upgrade(state, resource, name, n=1, source=""):
    """把某资源里的 name 升级 n 份（不超过它的数量）。返回是否成功。"""
    name = (name or "").strip()
    for it in state["resources"].get(resource) or []:
        if isinstance(it, dict) and it.get("name") == name:
            cap = int(it.get("count") or 0)
            cur = int(it.get("upgraded") or 0)
            it["upgraded"] = min(cap, cur + int(n))
            _log(state, "upgrade", resource, name, n, source)
            return it["upgraded"] > cur
    _log(state, "upgrade_miss", resource, name, n, source)
    return False


def run_state_set_toggle(state, resource, name, add=True, source=""):
    """给 set 型资源加/去一个名字。"""
    name = (name or "").strip()
    if not name:
        return False
    arr = state["resources"].setdefault(resource, [])
    if add:
        if name in arr:
            return False
        arr.append(name)
        _log(state, "set_add", resource, name, 1, source)
        return True
    if name in arr:
        arr.remove(name)
        _log(state, "set_remove", resource, name, 1, source)
        return True
    return False


def run_state_set_scalar(state, key, value, source=""):
    state.setdefault("scalars", {})[key] = value
    _log(state, "scalar", str(key), str(value), 0, source)


def _log(state, kind, resource, name, n, source):
    state.setdefault("events", []).append(
        {"ts": _now(), "kind": kind, "resource": resource,
         "name": name, "n": n, "source": source})
    # 事件列表只留最近 300 条，别让账本文件无限长
    if len(state["events"]) > 300:
        del state["events"][:len(state["events"]) - 300]


# ---------------------------------------------------------------- 对账

def run_state_reconcile(state, resource, names, source="screen"):
    """用界面上读到的名单覆盖某个 counter/set 资源，并标成「已对账」。

    `names` 是读屏拿到的名字列表（**同名的重复几次就传几次**）。
    返回 (变化列表, 是否一致)。变化列表形如 ['+背刺', '-打击']。
    """
    kind = "set"
    old = state["resources"].get(resource) or []
    if old and isinstance(old[0], dict):
        kind = "counter"

    from collections import Counter
    screen = Counter([str(x).strip() for x in (names or []) if str(x).strip()])
    if kind == "counter":
        book = Counter()
        upgraded = {}
        for it in old:
            book[it["name"]] = int(it.get("count") or 0)
            upgraded[it["name"]] = int(it.get("upgraded") or 0)
        diff = []
        for nm in sorted(set(book) | set(screen)):
            d = screen.get(nm, 0) - book.get(nm, 0)
            if d > 0:
                diff.append(f"+{nm}×{d}")
            elif d < 0:
                diff.append(f"-{nm}×{-d}")
        new = [{"name": nm, "count": c, "upgraded": min(upgraded.get(nm, 0), c)}
               for nm, c in screen.items() if c > 0]
        state["resources"][resource] = new
    else:
        book = set(old)
        scr = set(screen)
        diff = [f"+{n}" for n in sorted(scr - book)] + \
               [f"-{n}" for n in sorted(book - scr)]
        state["resources"][resource] = sorted(scr)

    state["reconciled"] = True
    state["basis"] = source
    _log(state, "reconcile", resource, ",".join(diff)[:200] or "一致", 0, source)
    return diff, not diff


def run_state_self_check(state, cfg):
    """账本自身的可疑点（不是和游戏比，只是看数字是否自洽）。返回警告列表。"""
    warns = []
    for rname, rcfg in (cfg.get("resources") or {}).items():
        items = state.get("resources", {}).get(rname) or []
        if (rcfg.get("kind") or "set") != "counter":
            continue
        for it in items:
            if int(it.get("upgraded") or 0) > int(it.get("count") or 0):
                warns.append(f"{rname} 里 {it['name']} 升级数({it['upgraded']})"
                             f"超过持有数({it['count']})")
            if int(it.get("count") or 0) <= 0:
                warns.append(f"{rname} 里 {it['name']} 数量为 {it['count']}（应删掉）")
    if not state.get("reconciled"):
        warns.append("这份账本**从未和游戏对过账**（按初始配置推算的），"
                     "中间拿牌/删牌可能没记上")
    return warns


# ---------------------------------------------------------------- 摘要

def run_state_summary(state, cfg, type_of=None, max_items=40):
    """账本 → 给决策模型看的摘要。`type_of(name)` 是可选的分组回调。

    `type_of` 由调用方传（通常是查知识库拿「这张是什么类型」），
    本模块不知道也不关心游戏里的类型叫什么。
    """
    if not state:
        return ""
    lines = []
    scalars = state.get("scalars") or {}
    head = []
    if state.get("character"):
        head.append(str(state["character"]))
    for k, label in (("act", "第几幕"), ("floor", "层数"),
                     ("gold", "金币"), ("max_hp", "血量上限")):
        if scalars.get(k) not in (None, ""):
            head.append(f"{label} {scalars[k]}")
    if head:
        lines.append("【当局进度】" + " · ".join(head))

    for rname, rcfg in (cfg.get("resources") or {}).items():
        items = state.get("resources", {}).get(rname) or []
        label = rcfg.get("label") or rname
        if not items:
            lines.append(f"{label}：空")
            continue
        if (rcfg.get("kind") or "set") == "counter":
            total = sum(int(i.get("count") or 0) for i in items)
            lines.append(f"{label}（共 {total} 份）：")
            if rcfg.get("group_by") == "type" and type_of:
                groups = {}
                for it in items:
                    t = type_of(it["name"]) or "其他"
                    groups.setdefault(t, []).append(it)
                for t in sorted(groups):
                    arr = groups[t]
                    got = sum(int(i.get("count") or 0) for i in arr)
                    parts = []
                    for it in sorted(arr, key=lambda x: -int(x.get("count") or 0)):
                        s = (f"{it['name']}×{it['count']}"
                             if int(it.get("count") or 0) > 1 else it["name"])
                        if int(it.get("upgraded") or 0) > 0:
                            s += f"(升级{it['upgraded']})"
                        parts.append(s)
                    lines.append(f"  {t} {got}：" + "、".join(parts[:max_items]))
            else:
                parts = []
                for it in items[:max_items]:
                    s = (f"{it['name']}×{it['count']}"
                         if int(it.get("count") or 0) > 1 else it["name"])
                    parts.append(s)
                lines.append("  " + "、".join(parts))
        else:
            lines.append(f"{label}：" + "、".join(items[:max_items]))
    return "\n".join(lines)

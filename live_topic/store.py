# -*- coding: utf-8 -*-
"""直播分支主题：这一局「正在聊什么」推到哪一步了。

和企划的分工必须分清，否则会把「这一局干什么」和「这一支聊到哪」混成一份：

    直播企划（live_program）  这一局是游戏 / 视频 / 杂谈，怎么演  —— 人切换
    分支主题（这里）          这一支聊的是什么、已经说过什么、下一步往哪  —— 自动推进

**为什么需要它**：主动发言时模型必须知道「我刚才说过什么」，否则会重复自己
（proactive 发言默认不进历史，模型是真的看不见）。而回弹幕时模型只需要知道
「当前在聊什么」，不需要「下一步该聊什么」——后者会诱导它忽略观众。

所以本模块只提供数据，**两种场景各取一部分**，渲染在 prompt_turn 里分开做。

三层结构（跟企划的大类/小类/对象一个道理，但这里是话题树）：

    root_topic   这一局的根话题（由企划的 task_text / subject 派生）
      └─ branch  当前分支小主题（如「芙莉莲的节奏」）
           ├─ said      已经说过的要点（**只存要点，不存全文**，否则 prompt 预算炸）
           └─ next_hint 下一步可以往哪聊

**said 为什么只存要点**：一轮回复 20~45 字，五轮就是 200 字，全存进 prompt
topic 层 200 token 的预算立刻超。所以每条压成 10 字以内的要点。

对外：live_topic_current() / live_topic_advance() / live_topic_reset() /
      live_topic_save_branch() / live_topic_restore_branch()
"""

import json
import os
import re
import threading
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_HERE, ".."))

LIVE_TOPIC_STATE = os.path.join(_PROJECT_ROOT, "live_topic_state.json")
# 被打断时保存的分支快照：聊完弹幕要接着聊，得先把它存下来
LIVE_TOPIC_PAUSED = os.path.join(_PROJECT_ROOT, "live_topic_paused.json")

DEFAULT_MAX_TURNS = 5          # 一个分支最多聊几轮，超了换分支
MAX_SAID = 8                   # said 最多留几条要点（超了丢最旧的）
MAX_HINT_CHARS = 40            # 要点 / 下一步的字符上限

# 默认状态：没设过就是空的，桥不会主动说话
_EMPTY = {
    "root_topic": "",
    "branch": "",
    "said": [],
    "next_hint": "",
    "turns": 0,
    "max_turns": DEFAULT_MAX_TURNS,
    "updated_at": "",
}

_cache = {"mtime": None, "state": None}
_cache_lock = threading.Lock()


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _read_json(path, fallback):
    if not os.path.isfile(path):
        return fallback
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else fallback
    except Exception:          # 文件写坏按默认处理，current() 会把 source 标成 broken
        return fallback


def _write_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def _clip(s, n=MAX_HINT_CHARS):
    """压成要点：去换行、去多余空白、截断。"""
    s = re.sub(r"\s+", "", str(s or "")).strip()
    return s[:n]


def _clean_state(raw):
    """把任意输入归一成合法状态。缺字段补默认，类型不对就丢掉。"""
    if not isinstance(raw, dict):
        return dict(_EMPTY)
    said = raw.get("said")
    if not isinstance(said, list):
        said = []
    said = [_clip(x) for x in said if _clip(x)][-MAX_SAID:]
    try:
        turns = int(raw.get("turns") or 0)
    except (TypeError, ValueError):
        turns = 0
    try:
        max_turns = int(raw.get("max_turns") or DEFAULT_MAX_TURNS)
    except (TypeError, ValueError):
        max_turns = DEFAULT_MAX_TURNS
    return {
        "root_topic": _clip(raw.get("root_topic")),
        "branch": _clip(raw.get("branch")),
        "said": said,
        "next_hint": _clip(raw.get("next_hint")),
        "turns": max(0, turns),
        "max_turns": max(1, max_turns),
        "updated_at": str(raw.get("updated_at") or ""),
    }


def _mtime():
    try:
        return os.path.getmtime(LIVE_TOPIC_STATE)
    except OSError:
        return None


def live_topic_current():
    """当前分支主题。返回 (state, source)。

    source：`state`（读到了）/ `empty`（没设过或文件缺）。
    **热切换靠 mtime**：跟 live_program 一个路子，改文件不用重启。
    """
    mt = _mtime()
    with _cache_lock:
        if _cache["state"] is not None and _cache["mtime"] == mt:
            return dict(_cache["state"]), "state"
    raw = _read_json(LIVE_TOPIC_STATE, None)
    if raw is None:
        return dict(_EMPTY), "empty"
    st = _clean_state(raw)
    with _cache_lock:
        _cache["state"] = st
        _cache["mtime"] = mt
    return dict(st), "state"


def live_topic_write(state):
    """整份写入（内部用；对外请用 advance / reset）。"""
    st = _clean_state(state)
    st["updated_at"] = _now()
    _write_json(LIVE_TOPIC_STATE, st)
    with _cache_lock:
        _cache["state"] = st
        _cache["mtime"] = _mtime()
    return st


def live_topic_reset(root_topic="", branch="", max_turns=DEFAULT_MAX_TURNS):
    """开一个新分支（换局 / 换话题时调）。said 清空，turns 归零。"""
    return live_topic_write({
        "root_topic": root_topic,
        "branch": branch,
        "said": [],
        "next_hint": "",
        "turns": 0,
        "max_turns": max_turns,
    })


def live_topic_advance(said_point="", next_hint=""):
    """推进一轮：记一条要点、turns+1、换下一步提示。

    `said_point` 空着也行 —— 主动发言有时只是「嗯」了一声，没有实质内容，
    这时只涨 turns、不记要点，避免 said 里塞满「嗯」「那个」。
    """
    st, _ = live_topic_current()
    if said_point:
        point = _clip(said_point)
        if point:
            st["said"] = (st["said"] + [point])[-MAX_SAID:]
    if next_hint:
        st["next_hint"] = _clip(next_hint)
    st["turns"] = int(st.get("turns") or 0) + 1
    return live_topic_write(st)


def live_topic_add_said(said_point=""):
    """只记一条要点，**不涨 turns**（回弹幕时用）。

    为什么要跟 advance 分开：turns 是「这个分支自说自话多久了该换」，
    只该由主动发言推进。回弹幕时观众在带节奏，不该因为回了三句弹幕
    就把分支判成「聊够了」——那会把话题换得太快。
    """
    point = _clip(said_point)
    if not point:
        return live_topic_current()[0]
    st, _ = live_topic_current()
    st["said"] = (st["said"] + [point])[-MAX_SAID:]
    return live_topic_write(st)


def live_topic_should_switch():
    """这一支是不是该换/该回根话题了。"""
    st, _ = live_topic_current()
    return int(st.get("turns") or 0) >= int(st.get("max_turns") or DEFAULT_MAX_TURNS)


# ---------------- 打断：保存 / 恢复 ----------------

def live_topic_save_branch():
    """被打断时把当前分支存一份，聊完弹幕再接着聊。

    为什么单独存一个文件而不是直接留在 state 里：state 是「当前正在聊的」，
    打断后当前正在聊的是观众的弹幕，分支主题处于「挂起」——两个状态不能混。
    """
    st, src = live_topic_current()
    if src != "state" or not (st.get("branch") or st.get("root_topic")):
        return None
    st["paused_at"] = _now()
    _write_json(LIVE_TOPIC_PAUSED, st)
    return st


def live_topic_restore_branch():
    """聊完弹幕，把挂起的分支取回来。没有挂起的就返回 None。"""
    if not os.path.isfile(LIVE_TOPIC_PAUSED):
        return None
    raw = _read_json(LIVE_TOPIC_PAUSED, None)
    if not raw:
        return None
    st = _clean_state(raw)
    live_topic_write(st)
    try:
        os.remove(LIVE_TOPIC_PAUSED)
    except OSError:
        pass
    return st


def live_topic_has_paused():
    return os.path.isfile(LIVE_TOPIC_PAUSED)

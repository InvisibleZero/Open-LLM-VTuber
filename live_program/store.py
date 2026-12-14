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
_PROJECT_ROOT = os.path.abspath(os.path.join(_HERE, ".."))

LIVE_PROGRAM_LIB = os.path.join(_PROJECT_ROOT, "live_program_lib.json")
LIVE_PROGRAM_STATE = os.path.join(_PROJECT_ROOT, "live_program_state.json")

# id 允许点号：小类用「大类.小类」表达层级（如 game.play）
_PROGRAM_ID_RE = re.compile(r"^[a-z][a-z0-9_.-]{0,31}$")
_RAG_POLICIES = ("on", "off", "world_only", "memory_only")
# 当前对象的类型：决定「这个游戏/视频」能不能映射到它
# （杂谈的 subject 是话题，不该被「这个游戏」映射，否则会拿「聊聊新番」去查游戏）
_SUBJECT_KINDS = ("game", "video", "topic")

# 企划是三层：大类 → 小类 → 当前对象，**后者是前者的分支，不是并列维度**：
#   大类（category）  这一局是干什么的：游戏 / 视频 / 杂谈
#   小类（sub）       具体类型：二游 / RPG / 恐怖游戏 … —— **决定提示词（怎么演）**
#   当前对象           该小类下的具体实例：明日方舟 / 原神 —— **向量库的关键词（查什么）**
#
# 所以候选对象挂在**小类**上（`subjects`），不是全局共享：
# 「二游」下面是明日方舟/原神，「恐怖游戏」下面是生化危机 —— 切小类时候选跟着换。
# 真实出现的对象由 rag_activity 按 program_id（= 小类 id）记，两条路径汇成同一份候选。
#
# **小类 prompt 管「怎么演」，不管「是什么」**：「反应要大、别剧透」是行为指导；
# 「明日方舟是鹰角做的」是内容知识，该走 RAG/百科，塞进来就变成会过期的第二份权威。
#
# 文档约定：
#   category  所属大类 id（大类自己填自己的 id；小类填父大类 id）
#   sub       小类名（大类为空串）
#   verb      搭配 subject 用（玩 / 看 / 聊）
#   subjects  该小类的候选对象列表（可空；运行时出现的会经 activity 表补充）
LIVE_PROGRAM_DEFAULT_ITEMS = [
    # ===== 大类：游戏 =====
    {
        "id": "game",
        "category": "game",
        "sub": "",
        "label": "游戏",
        "verb": "玩",
        "note": "边玩边说，句子更短；世界观检索关掉（游戏问题不需要角色设定）",
        "task_text": "你在打游戏，一边打一边跟观众说话，句子要短。",
        "style_override": "",
        "max_chars_per_segment": 30,
        "rag_policy": "world_only",
    },
    {
        "id": "game.play",
        "category": "game",
        "sub": "play",
        "label": "玩游戏",
        "verb": "玩",
        "note": "游戏大类的默认小类；二游 / RPG / 恐怖 等类型再加小类",
        "task_text": "你在玩游戏，边玩边回应弹幕。",
        "style_override": "",
        "max_chars_per_segment": 30,
        "rag_policy": "world_only",
        "subjects": [],
    },
    # ===== 大类：视频 =====
    {
        "id": "video",
        "category": "video",
        "sub": "",
        "label": "视频",
        "verb": "看",
        "note": "边看边反应，允许长一点的感叹；记忆开着（要认出老观众）",
        "task_text": "你正在和观众一起看视频，边看边评论。",
        "style_override": "",
        "max_chars_per_segment": 0,
        "rag_policy": "on",
    },
    {
        "id": "video.watch",
        "category": "video",
        "sub": "watch",
        "label": "看视频",
        "verb": "看",
        "note": "视频大类的默认小类；动画 / 电影 / 鬼畜 等类型再细分时加小类",
        "task_text": "你在和观众一起看视频，边看边聊。",
        "style_override": "",
        "max_chars_per_segment": 0,
        "rag_policy": "on",
        "subjects": [],
    },
    # ===== 大类：杂谈 =====
    {
        "id": "chat",
        "category": "chat",
        "sub": "",
        "label": "杂谈",
        "verb": "聊",
        "note": "默认局：聊天、回应弹幕，世界观与记忆都开",
        "task_text": "现在是杂谈环节：跟观众闲聊，回应弹幕。",
        "style_override": "",
        "max_chars_per_segment": 0,
        "rag_policy": "on",
    },
    {
        "id": "chat.talk",
        "category": "chat",
        "sub": "talk",
        "label": "闲聊",
        "verb": "聊",
        "note": "杂谈大类的默认小类；问答 / 复盘 等再细分时加小类",
        "task_text": "你跟观众闲聊，回应弹幕。",
        "style_override": "",
        "max_chars_per_segment": 0,
        "rag_policy": "on",
        "subjects": [],
    },
]

# 没设 on_air 时回落到哪条（必须是上面存在的 id）
LIVE_PROGRAM_DEFAULT_ID = "chat"

_cache = {"lib_mtime": None, "state_mtime": None, "item": None}
_cache_lock = threading.Lock()

# 大类 → 当前对象的类型。观众说「这个游戏/视频」时能不能映射到 subject，靠它判断：
# 杂谈局里观众说「这个游戏」，subject 是话题（kind=topic），不该被硬映射成游戏去查。
_CATEGORY_SUBJECT_KIND = {"game": "game", "video": "video", "chat": "topic"}


def _subject_kind_of(category):
    return _CATEGORY_SUBJECT_KIND.get(str(category or ""), "")


# ---------------- 主动说话的节奏（2026-12-07）----------------
# **为什么按小类给不同默认，而不是一套通用规则**：
#   杂谈局没画面可看，只能靠话题推进 → 间隔短、按分支主题聊
#   游戏/视频局靠画面驱动，但现在**没有视觉能力**（全项目零截图代码），
#   硬让它在没画面时说，只会瞎编 → 先设 silent，等视觉接上再改 content_driven
#
# 字段含义：
#   mode          topic_branch（按分支主题聊）/ content_driven（看画面说）/ silent（不主动说）
#   idle_after_s  静默多少秒后主动开口
#   min_gap_s     两次主动发言的最小间隔（防自嗨）
#   max_streak    连续主动说几次后降频（间隔翻倍）
_IDLE_MODES = ("topic_branch", "content_driven", "silent")

# 大类默认。小类想不一样，就在库里写 idle_policy 覆盖。
_IDLE_POLICY_BY_CATEGORY = {
    "chat": {
        "mode": "topic_branch",
        "idle_after_s": 15,
        "min_gap_s": 30,
        "max_streak": 3,
    },
    "game": {"mode": "silent", "idle_after_s": 45, "min_gap_s": 60, "max_streak": 2},
    "video": {"mode": "silent", "idle_after_s": 45, "min_gap_s": 60, "max_streak": 2},
}
_IDLE_POLICY_FALLBACK = {
    "mode": "silent",
    "idle_after_s": 45,
    "min_gap_s": 60,
    "max_streak": 2,
}


def _idle_policy_of(raw, category):
    """把库里的 idle_policy 归一化；没写就按大类取默认。

    只认 mode / idle_after_s / min_gap_s / max_streak 四个键，
    其他键忽略（写错了不该让整条企划作废）。
    """
    base = dict(
        _IDLE_POLICY_BY_CATEGORY.get(str(category or ""), _IDLE_POLICY_FALLBACK)
    )
    if not isinstance(raw, dict):
        return base
    mode = raw.get("mode")
    if isinstance(mode, str) and mode in _IDLE_MODES:
        base["mode"] = mode
    for key, lo, hi in (
        ("idle_after_s", 5, 600),
        ("min_gap_s", 5, 900),
        ("max_streak", 1, 20),
    ):
        v = raw.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            base[key] = max(lo, min(hi, int(v)))
    return base


def _read_json(path, fallback):
    if not os.path.isfile(path):
        return fallback
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else fallback
    except Exception:  # 文件写坏了按默认处理，但 current() 会标注出来
        return fallback


def _write_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def _subjects_clean(raw):
    """候选对象列表归一：去空、去重、保序。非列表一律当空（老文件没有这个字段）。"""
    if not isinstance(raw, (list, tuple)):
        return []
    seen, out = set(), []
    for x in raw:
        s = str(x or "").strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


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
    cat = item.get("category")
    if cat is not None and (not isinstance(cat, str) or not _PROGRAM_ID_RE.match(cat)):
        return f"企划 {pid} 的 category 不合法：{cat!r}"
    if item.get("sub") is not None and not isinstance(item.get("sub"), str):
        return f"企划 {pid} 的 sub 必须是字符串"
    sk = item.get("subject_kind")
    if sk is not None and sk not in _SUBJECT_KINDS:
        return f"企划 {pid} 的 subject_kind 只能是 {_SUBJECT_KINDS}"
    # 候选对象挂在**小类**上（大类不需要）：不合法就让整库写入失败，别半好半坏地落盘
    subs = item.get("subjects")
    if subs is not None and (
        not isinstance(subs, list) or any(not isinstance(x, str) for x in subs)
    ):
        return f"企划 {pid} 的 subjects 必须是字符串列表"
    return None


def live_program_ensure():
    """库里没有企划就落默认；老版本（v1 扁平 chat/game/reaction/qa）自动升到 v2。

    这是数据层的「迁移」动作：老项目里根本没有这个文件，第一次跑要能自己长出来；
    老包里是扁平四次、没有大类/小类/verb，v2 要补上，否则 current() 读不出层级。
    """
    if os.path.isfile(LIVE_PROGRAM_LIB):
        lib = _read_json(LIVE_PROGRAM_LIB, None) or {}
        if lib.get("version") == 2:
            return live_program_lib()
        # v1 → v2：备份后重建。老 task_text 若手工改过会丢，所以留 .v1.bak 备查。
        try:
            os.replace(LIVE_PROGRAM_LIB, LIVE_PROGRAM_LIB + ".v1.bak")
        except OSError:
            pass
        return _write_default_lib()
    return _write_default_lib()


def _write_default_lib():
    lib = {"version": 2, "items": [dict(x) for x in LIVE_PROGRAM_DEFAULT_ITEMS]}
    _write_json(LIVE_PROGRAM_LIB, lib)
    return lib


def live_program_lib():
    """读企划库；缺文件 / 版本过老时返回 v2 默认（不落盘，落盘走 live_program_ensure）。

    注意：`live_program_ensure` 目前只有测试在调，生产启动没人调它，所以这里必须
    自己做版本归一——否则老 v1 文件（chat/game/reaction/qa、没有 category/verb）
    会被原样读出来，current() 的层级合并就落空。
    """
    lib = _read_json(LIVE_PROGRAM_LIB, None)
    if (
        not lib
        or not isinstance(lib.get("items"), list)
        or not lib["items"]
        or lib.get("version") != 2
    ):
        lib = {"version": 2, "items": [dict(x) for x in LIVE_PROGRAM_DEFAULT_ITEMS]}
    lib["items"] = [x for x in lib["items"] if isinstance(x, dict)]
    # 老 v2 文件里小类没有 subjects（该字段是后加的）：读时统一补空列表，
    # 免得调用方每次都要 get(..., []) 判 None
    for x in lib["items"]:
        if x.get("sub"):
            x["subjects"] = _subjects_clean(x.get("subjects"))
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
    _write_json(LIVE_PROGRAM_LIB, {"version": 2, "items": items})
    with _cache_lock:
        _cache.update({"lib_mtime": None, "state_mtime": None, "item": None})
    return {"ok": True, "items": len(items)}


def live_program_state():
    """当前生效：{"on_air": id, "subject": 当前对象, "subject_kind": 类型}。

    subject 就是「这一局在玩/看在聊什么」（游戏名 / 视频名 / 话题）。
    on_air 为空由 current() 回落到默认局；subject 为空时 current() 会提示反问。
    """
    st = _read_json(LIVE_PROGRAM_STATE, {}) or {}
    return {
        "on_air": str(st.get("on_air") or ""),
        "subject": str(st.get("subject") or ""),
        "subject_kind": str(st.get("subject_kind") or ""),
    }


def live_program_set(program_id):
    """切企划。只写状态文件，**不重启主服务** —— 这是它和「上播」的根本区别。

    校验过库再写：切到一个不存在的 id，等于这一局没有任何企划层。
    **切企划会清空 subject**：换环节大概率也换了对象，留着会把「在玩明日方舟」
    串到下一局。subject 由操作者另调 live_program_set_subject() 填。
    """
    pid = str(program_id or "").strip()
    items = live_program_lib()["items"]
    if not any(x.get("id") == pid for x in items):
        raise ValueError(f"没有这个企划：{pid!r}")
    _write_json(LIVE_PROGRAM_STATE, {"on_air": pid, "subject": "", "subject_kind": ""})
    with _cache_lock:
        _cache.update({"state_mtime": None, "item": None})
    return {"ok": True, "on_air": pid}


def live_program_set_subject(subject, subject_kind=""):
    """设「当前对象」（这一局在玩/看在聊什么），**不动企划**。

    当前对象是**小类的分支**——它归属 on_air 指向的那个小类，同时是向量库的关键词
    （activity_item.keyword 用它，按 program_id=小类 id 分组）。

    subject_kind（game/video/topic）决定「这个游戏/视频」能不能映射到它：
    杂谈的话题不该被「这个游戏」映射，否则会拿「聊聊新番」去查游戏。
    不传就按当前小类所属大类推断，操作者不用管。
    """
    subject = str(subject or "").strip()
    kind = str(subject_kind or "").strip()
    if kind and kind not in _SUBJECT_KINDS:
        raise ValueError(f"subject_kind 只能是 {_SUBJECT_KINDS}，收到 {kind!r}")
    if not kind and subject:
        # 只在真有对象时推断；清空对象（subject=""）时 kind 必须一起空
        kind = _subject_kind_of((live_program_current() or {}).get("category"))
    st = live_program_state()
    _write_json(
        LIVE_PROGRAM_STATE,
        {
            "on_air": st["on_air"],
            "subject": subject,
            "subject_kind": kind,
        },
    )
    with _cache_lock:
        _cache.update({"state_mtime": None, "item": None})
    return {"ok": True, "subject": subject, "subject_kind": kind}


def live_program_subject_option_add(sub_id, name):
    """给某个**小类**加一个候选对象（写 lib，不动 state）。

    候选对象 = 「这个小类下可能出现的实例」（二游 → 明日方舟/原神）。
    它只用于面板下拉；真实出现过的由 rag_activity 按 program_id 记，界面合并展示。
    已存在就幂等返回，不报错（重复点＋不该炸）。
    """
    sid = str(sub_id or "").strip()
    s = str(name or "").strip()
    if not s:
        raise ValueError("对象名不能为空")
    lib = live_program_lib()
    target = next((x for x in lib["items"] if x.get("id") == sid), None)
    if target is None:
        raise ValueError(f"没有这个小类：{sid!r}")
    if not target.get("sub"):
        raise ValueError(f"{sid} 是大类，候选对象要挂在小类上")
    subs = _subjects_clean(target.get("subjects"))
    if s in subs:
        return {"ok": True, "id": sid, "subjects": subs, "existed": True}
    subs.append(s)
    target["subjects"] = subs
    live_program_write(lib)
    return {"ok": True, "id": sid, "subjects": subs, "existed": False}


def live_program_subject_option_remove(sub_id, name):
    """从某个小类的候选里删一个对象（只动 lib，不删 activity 记录）。

    **两种来源都要处理**：候选 = 小类配置的 subjects ∪ 该小类活动记录里出现过的。
    只删配置里的那种（`s in subs`）会让「从弹幕里学来的对象」删不掉——
    界面上点了没反应，因为配置里本来就没有它，真正该动的是 state 和活动记录。

    删的正好是当前对象时，**自动选候选里剩下的第一个**，而不是清空：
    删一个对象不该顺手把这一局的对象也弄没了。只剩一个都删没了才清空。
    """
    sid = str(sub_id or "").strip()
    s = str(name or "").strip()
    lib = live_program_lib()
    target = next((x for x in lib["items"] if x.get("id") == sid), None)
    if target is None:
        raise ValueError(f"没有这个小类：{sid!r}")
    subs = _subjects_clean(target.get("subjects"))
    in_config = s in subs
    if in_config:
        subs = [x for x in subs if x != s]
        target["subjects"] = subs
        live_program_write(lib)
    switched = False
    st = live_program_state()
    if st["subject"] == s and st["on_air"] == sid:
        nxt = subs[0] if subs else ""
        live_program_set_subject(nxt)
        switched = bool(nxt)
    return {
        "ok": True,
        "id": sid,
        "subjects": subs,
        "existed": in_config,
        "subject": live_program_state()["subject"],
        "switched": switched,
    }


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


def live_program_resolve(items, on_air):
    """在一组企划里解析「实际生效的那一条」，返回 (item, source)。

    **on_air 停在大类上就落到该大类的第一个小类**：当前对象是小类的分支，
    停在大类上就没有对象归属（活动记录无处挂、UI 没法选对象）。
    所以「切到游戏」等于「切到游戏的第一个小类」，提示词仍按小类继承大类。

    两处必须共用这一份逻辑，否则包内冻结的 programs 和运行时 live_program_lib
    会各算各的（实测会让「切回原企划 system 指纹没复原」）。
    """
    by_id = {x.get("id"): x for x in (items or [])}
    item = by_id.get(on_air)
    source = "on_air"
    if item is None:
        source = "default"
        item = by_id.get(LIVE_PROGRAM_DEFAULT_ID) or (items[0] if items else None)
        if item is None:
            return None, source
    if not item.get("sub"):
        kids = [
            x for x in items if x.get("category") == item.get("id") and x.get("sub")
        ]
        if kids:
            item = kids[0]
    return item, source


def live_program_current():
    """本轮该用哪条企划，并把「大类 + 小类 + 当前对象」合并成一份。

    返回：{id, label, note, task_text, style_override, max_chars_per_segment,
           rag_policy, category, sub, verb, subject, subject_kind, source}

    合并规则（小类优先、大类兜底）：task_text / style_override / rag_policy /
    max_chars_per_segment 小类给了就用小类的，没给就继承所属大类。这样加小类
    只需写「和默认不一样的那几句」，不用整段抄。

    `source`：on_air（状态文件）/ default（没设或设坏了）。切企划靠 mtime 判断。
    """
    smt, lmt = _state_mtime(), _lib_mtime()
    with _cache_lock:
        if (
            _cache["item"] is not None
            and _cache["state_mtime"] == smt
            and _cache["lib_mtime"] == lmt
        ):
            return dict(_cache["item"])

    st = live_program_state()
    lib = live_program_lib()
    items = lib["items"]
    by_id = {x.get("id"): x for x in items}
    item, source = live_program_resolve(items, st["on_air"])

    item = item or {}
    cat_id = item.get("category") or item.get("id")
    cat = by_id.get(cat_id) or item

    def _pick(key, default=None):
        """小类有就用小类的，否则继承大类。空串也算「没给」。"""
        v = item.get(key)
        if v is None or (isinstance(v, str) and not v.strip()):
            v = cat.get(key)
        return default if v is None else v

    out = {
        "id": item.get("id"),
        "label": item.get("label"),
        "note": item.get("note"),
        "task_text": (_pick("task_text", "") or "").strip(),
        "style_override": _pick("style_override", "") or "",
        # 0 是有效值（不限），不能用 or 兜底
        "max_chars_per_segment": _pick("max_chars_per_segment", 0),
        "rag_policy": _pick("rag_policy", "on") or "on",
        "category": cat_id,
        "sub": item.get("sub") or "",
        "verb": _pick("verb", "") or "",
        "subject": st["subject"],
        # 类型由大类推断，不用操作者手填：game→game / video→video / chat→topic。
        # 没有对象时不推断（没对象就没有对象类型，空着更诚实）。
        "subject_kind": (st["subject_kind"] or _subject_kind_of(cat_id))
        if st["subject"]
        else "",
        # 候选对象挂在**当前小类**上；当前是大类（还没选小类）时没有候选
        "subjects": _subjects_clean(item.get("subjects")) if item.get("sub") else [],
        # 主动说话的节奏（2026-12-07）。**不在库里写也能用** —— 按大类给默认，
        # 这样不碰手工配过的 live_program_lib.json，也不会因为缺字段就哑掉。
        "idle_policy": _idle_policy_of(_pick("idle_policy"), cat_id),
        "source": source,
    }
    with _cache_lock:
        _cache.update({"lib_mtime": lmt, "state_mtime": smt, "item": dict(out)})
    return out

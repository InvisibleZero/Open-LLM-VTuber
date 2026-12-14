"""六道闸里「意图闸之外」的五道，全是纯规则：不读模型、不碰网络、不碰 EventLoop。

意图闸（该不该调）在 `tool_gate.py`；这里管「调的时候」：
    闸2 参数校验   `tool_guard_validate_args` —— 类型/必填/枚举，剥多余字段，
                   城市缺失补主播所在地，不让模型编。
    闸3 预算超时   `_TOOL_BUDGETS` + `tool_guard_budget` —— 按工具名取秒数，
                   超时由执行器 `asyncio.wait_for` 抛可捕获异常，不抛到整轮。
    闸4 缓存       `tool_guard_cache_*` —— 键 = 工具名 + 规范化参数，带 TTL。
    闸5 摘要可念   `tool_guard_summarize` —— 原始 JSON 不进上下文：剥 URL/括号/
                   表情，压空白，截到 max_chars。
    闸6 降级话术   `tool_guard_fail_phrase` —— 超时/报错/空结果三类各一组，
                   保证「工具挂了也有话出来」，由执行器塞回模型。

为什么单独一个文件、而不是塞进 `tool_executor.py`：执行器依赖 MCPClient 与
asyncio，单测要起假会话；这里全是纯函数 + 一个带锁的字典，`pytest` 里一条一条
触发，改规则先在小测里失败，不用等真机。

**留一个口子**：schema 用 MCP 原始的 JSON Schema（`properties` / `required`），
不另造一套，避免「adapter 一套、校验再一套」漂移。
"""

import json
import re
import threading
import time

# ---------------------------------------------------------------- 闸3 预算与闸4 TTL

# 工具名 → 超时秒数。两种场景要分开看：
#   模型自己调 → 靠垫话盖住，秒数短一点无所谓，超了就降级说话术；
#   预取直驱   → 这一轮要等结果，预算必须覆盖真实 P95，否则等于没做。
# 萌娘实测：搜索 869~2526 ms（Cloudflare 抖动）、取首段 1720 ms。
# 原来走默认 2.0 秒，实测直接超时（真实链路验过），所以单独给。
_TOOL_BUDGETS = {
    "get_weather": 1.5,
    "search_movie": 1.5,
    "search_game": 1.5,
    "search_anime": 1.5,
    "web_search": 2.5,
    "moegirl_search": 3.5,
    "moegirl_page": 3.0,
}
_DEFAULT_BUDGET = 2.0

# 工具名 → 缓存秒数。会变的才缓存，且按变化速度分档；0 表示不缓存。
_TOOL_CACHE_TTL = {
    "get_weather": 15 * 60,  # 天气 15 分钟
    "search_movie": 6 * 3600,  # 影视 6 小时
    "search_game": 6 * 3600,  # 游戏 6 小时
    "search_anime": 6 * 3600,  # 番剧 6 小时
    "web_search": 5 * 60,  # 开放域 5 分钟，时效强
}
_DEFAULT_CACHE_TTL = 0


def tool_guard_budget(tool_name):
    """这个工具最多等几秒。"""
    return _TOOL_BUDGETS.get(tool_name, _DEFAULT_BUDGET)


def tool_guard_cache_ttl(tool_name):
    """这个工具的缓存活几秒；0 = 不缓存。"""
    return _TOOL_CACHE_TTL.get(tool_name, _DEFAULT_CACHE_TTL)


# ---------------------------------------------------------------- 闸2 参数校验

_TYPE_OK = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
}


def tool_guard_validate_args(tool_name, args, schema, default_city=None):
    """校验并规范化参数，返回决策表（与 `tool_gate` 同一种写法：可归因）。

    返回 {ok, args, reason, detail, stripped}：
      reason  `ok:pass` / `ok:default_city` / `reject:not_object` /
              `reject:missing_required` / `reject:bad_type` / `reject:bad_enum`
      args    规范化后的参数（剥掉 schema 没声明的字段）
      stripped 被剥掉的字段名，便于日志里看出模型多给了什么

    城市缺失补 `default_city` 而不是报错：模型十次有八次不带城市，报错等于把
    「能答的问题」变成「答不了」。**不让模型编城市**——编出来的城市查到的天气
    跟她所在的地方对不上，比不答更糟。
    """
    schema = schema or {}
    props = schema.get("properties") or {}
    required = schema.get("required") or []
    base = {"ok": False, "args": {}, "reason": "ok:pass", "detail": "", "stripped": []}

    if args is None:
        args = {}
    if not isinstance(args, dict):
        return dict(
            base,
            reason="reject:not_object",
            detail=f"参数应为对象，实际 {type(args).__name__}",
        )

    clean = {}
    stripped = []

    # 1) 剥掉 schema 没声明的字段：additionalProperties=False 时模型多给的会被拒，
    #    这里主动剥，等价于「宽进严出」，不因为多一个字段就整条失败。
    for key, value in args.items():
        if key in props:
            clean[key] = value
        else:
            stripped.append(key)

    # 2) 必填：缺了就补默认城市，其余直接拒
    for key in required:
        if key not in clean or clean[key] in (None, ""):
            if key in ("city", "location") and default_city:
                clean[key] = default_city
            else:
                return dict(
                    base,
                    reason="reject:missing_required",
                    detail=f"缺少必填参数 {key}",
                    stripped=stripped,
                )

    # 3) 类型 + 枚举：对给了值的字段逐项验
    for key, value in list(clean.items()):
        spec = props.get(key) or {}
        want = spec.get("type")
        if want and want in _TYPE_OK and not _TYPE_OK[want](value):
            return dict(
                base,
                reason="reject:bad_type",
                detail=f"{key} 应为 {want}，实际 {type(value).__name__}",
                stripped=stripped,
            )
        enum = spec.get("enum")
        if enum is not None and value not in enum:
            return dict(
                base,
                reason="reject:bad_enum",
                detail=f"{key}={value!r} 不在允许值 {enum}",
                stripped=stripped,
            )

    reason = (
        "ok:default_city"
        if any(
            clean.get(k) == default_city and (args.get(k) in (None, ""))
            for k in ("city", "location")
            if k in clean
        )
        else "ok:pass"
    )
    return {
        "ok": True,
        "args": clean,
        "reason": reason,
        "detail": "",
        "stripped": stripped,
    }


# ---------------------------------------------------------------- 闸4 缓存

_CACHE_LOCK = threading.Lock()
_CACHE = {}  # key -> (expire_at, value)
_CACHE_MAX = 512  # 上限，防直播久了无限涨


def tool_guard_cache_key(tool_name, args):
    """缓存键 = 工具名 + 规范化参数（键排序、紧凑 JSON），同一问法必命中同一条。"""
    try:
        body = json.dumps(
            args or {}, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
    except (TypeError, ValueError):
        body = str(args)
    return f"{tool_name}|{body}"


def tool_guard_cache_get(key, now=None):
    """命中返回 (True, value)，未命中/过期返回 (False, None)。"""
    now = time.time() if now is None else now
    with _CACHE_LOCK:
        item = _CACHE.get(key)
        if item is None:
            return False, None
        expire_at, value = item
        if expire_at <= now:
            _CACHE.pop(key, None)
            return False, None
        return True, value


def tool_guard_cache_set(key, value, ttl, now=None):
    """写缓存。ttl<=0 直接不写（这些工具本来就不该缓存）。"""
    if not ttl or ttl <= 0:
        return False
    now = time.time() if now is None else now
    with _CACHE_LOCK:
        if len(_CACHE) >= _CACHE_MAX:
            # 简单清一半：直播场景缓存不是命脉，过期与容量二选一即可
            for k in list(_CACHE)[: _CACHE_MAX // 2]:
                _CACHE.pop(k, None)
        _CACHE[key] = (now + ttl, value)
    return True


def tool_guard_cache_clear():
    """测试与「切换音色/城市」这类需要作废缓存的场合用。"""
    with _CACHE_LOCK:
        _CACHE.clear()


def tool_guard_cache_size():
    with _CACHE_LOCK:
        return len(_CACHE)


# ---------------------------------------------------------------- 闸5 摘要可念

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_BRACKET_RE = re.compile(r"[（(【\[〔][^）)】\]〕]*[）)】\]〕]")
_OPEN_BRACKETS = "（(【[〔"
_CLOSE_BRACKETS = "）)】]〕"


def _strip_brackets(s: str) -> str:
    """按嵌套深度剥掉所有括号段。

    **正则做不到这件事**：百科写成「（英语：X，日语：Y（よみ），韩语：Z）」，
    正则从第一个 `（` 匹配到第一个 `）`，会把内层和前半截一起吃掉，剩下
    「，韩语：Z）」这种没有开括号的残片，再也匹配不到——实测原神那条就是
    这么念出「《原神》，韩语：원신）是一款…」的。
    按深度扫描没有这个毛病，顺带还能丢掉不配对的右括号。
    """
    out = []
    depth = 0
    for ch in s:
        if ch in _OPEN_BRACKETS:
            depth += 1
            continue
        if ch in _CLOSE_BRACKETS:
            if depth > 0:
                depth -= 1
            continue
        if depth == 0:
            out.append(ch)
    return "".join(out)


_EMOJI_RE = re.compile(
    "["
    "\U0001f000-\U0001faff"  # 表情、符号、交通、补充符号
    "\U00002600-\U000027bf"  # 杂项符号、装饰符号
    "\U00002190-\U000021ff"  # 箭头
    "\U0000fe00-\U0000fe0f"  # 变体选择符
    "\U0001f1e6-\U0001f1ff"  # 区域指示符（国旗）
    "]+"
)
_WS_RE = re.compile(r"\s+")
# 可念性：把不适合直接念的写法换成人话。只做确定无歧义的几条，
# 不做「英文缩写全表」——那需要词典，宁可少换，不可换错。
_SPEAK_MAP = (
    ("°C", "度"),
    ("℃", "度"),
    ("km/h", "公里每小时"),
    ("m/s", "米每秒"),
    ("AQI", "空气质量指数"),
    ("PM2.5", "细颗粒物"),
    ("%", "％"),
)
_SENT_END = "。！？.!?；;"


def tool_guard_summarize(text, max_chars=80):
    """把工具返回压成「能直接念」的一行：剥 URL/括号/表情，压空白，按句截断。

    **原始 JSON 不进上下文**是这条闸的全部意义：Steam 评论、搜索摘要里有
    广告、外链、脏话，原样塞回去既烧 token 又可能被念出来。
    """
    if text is None:
        return ""
    s = str(text)
    s = _URL_RE.sub("", s)
    # 剥括号用深度扫描，不用正则——嵌套括号正则会留残渣（见 _strip_brackets 注释）
    s = _strip_brackets(s)
    s = _EMOJI_RE.sub("", s)
    for a, b in _SPEAK_MAP:
        s = s.replace(a, b)
    s = _WS_RE.sub(" ", s).strip()
    if not s:
        return ""
    if len(s) <= max_chars:
        return s
    cut = s[:max_chars]
    # 尽量在句末标点处收，读起来不像被腰斩
    pos = max(cut.rfind(ch) for ch in _SENT_END)
    if pos >= max_chars // 2:
        return cut[: pos + 1]
    return cut.rstrip() + "…"


# ---------------------------------------------------------------- 闸6 降级话术

# 三类失败各一组；执行器按失败类型挑一条塞回模型，模型据此出声。
# 不预合成音频（垫话池）也先能跑：话术进上下文，由模型正常生成，
# 只是少了「0 延迟垫一句」的体验——那是下一步接真源时的事。
_TOOL_FAIL_PHRASES = {
    "timeout": (
        "网有点卡，这个我等下再帮你看。",
        "等我一下，我这边有点慢。",
        "这个查得有点久，一会儿再说。",
    ),
    "error": (
        "这个我这边查不到，换个说法我再试试。",
        "哎，这个没查着，等下再帮你看看。",
        "这边出了点小问题，回头再帮你查。",
    ),
    "empty": (
        "好像没找到相关的，你换个问法试试？",
        "这个我这边没搜到呢。",
        "没查到什么有用的，要不再说具体点？",
    ),
}


def tool_guard_fail_phrase(kind, seed=None):
    """按失败类型挑一句降级话术。同一次失败固定一句（seed 决定），便于复现。"""
    phrases = _TOOL_FAIL_PHRASES.get(kind) or _TOOL_FAIL_PHRASES["error"]
    if seed is None:
        seed = int(time.time() * 1000)
    return phrases[seed % len(phrases)]


def tool_guard_fail_kind(is_error, text, parse_error=False):
    """把一次工具结果归成 timeout / error / empty 三类，供话术与埋点用。"""
    if parse_error:
        return "error"
    if is_error:
        low = (text or "").lower()
        if "timeout" in low or "timed out" in low or "超时" in (text or ""):
            return "timeout"
        return "error"
    if not (text or "").strip():
        return "empty"
    return None

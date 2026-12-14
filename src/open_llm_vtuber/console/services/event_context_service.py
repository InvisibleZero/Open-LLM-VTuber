"""埋点上下文与路由 span 的判定逻辑。

从 panel.py 的埋点域抽出，刻意不依赖 panel / panel_events：
- 版本三元组（代码 / 模型 / 配置指纹）的登记回调、conf 路径、mtime 读取、
  模型名读取、指纹计算都由调用方注入；
- ``_CODE_VERSION`` / ``_CTX_MTIME`` 仍由 panel 持有，本模块只接收旧值、
  返回新值，保证外部对 panel 变量的观察与替换不变；
- 服务不 import panel / panel_events，也不自行读取真实配置。

关键行为（与旧 panel 逐字一致，勿改）：
- 代码版本只在状态为 None 时取一次；
- 每个请求都调，但只有 conf 的 mtime 变化时才重读模型并重算配置指纹；
- conf 不存在（OSError）时只登记代码版本，不更新 mtime；
- 快照和写入路由不抄 payload；保存配置只记允许列表中的字段名；
- 轮询路由只把最小耗时抬高到设定值并打 ``poll=True``；
- 返回 ``{ok: False}`` 的接口记为失败，消息取 ``msg``，缺省 ``ok=False``。
"""

import hashlib
import json

from .config_service import CONF_FIELDS, get_path, load_conf

# Only operational settings are fingerprinted — never credentials or their
# configured flags, URLs (which can embed credentials), or raw YAML text.
_FINGERPRINT_FIELDS = (
    "llm.provider",
    "llm.model",
    "llm.temperature",
    "llm.keep_alive",
    "llm.faster_first_response",
    "llm.unload_at_exit",
    "tts.tts_model",
    "index.speaker",
    "index.emo_alpha",
    "index.max_tokens",
    "live.room_ids",
)


def code_version(*, root, run, timeout=5):
    """取 git 短哈希；取不到或输出为空都写 ``unknown``。"""
    try:
        out = run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return (out.stdout or "").strip() or "unknown"
    except Exception:
        return "unknown"


def config_hash(*, conf):
    """取允许列表中非敏感配置的指纹；读不到就 ``unknown``。"""
    try:
        config = load_conf(conf)
        fields = {
            key: get_path(config, CONF_FIELDS[key]) for key in _FINGERPRINT_FIELDS
        }
        return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[
            :12
        ]
    except Exception:
        return "unknown"


def refresh_event_context(
    *,
    code_state,
    ctx_mtime,
    code_version,
    set_context,
    conf,
    getmtime,
    load_model,
    config_hash,
    on_code_state=None,
    on_ctx_mtime=None,
):
    """登记版本三元组，返回更新后的 ``(code_state, ctx_mtime)``。

    ``code_state`` 为 None 时调用一次 ``code_version`` 并登记；
    ``ctx_mtime`` 与当前 mtime 相同就直接返回，不重读 conf。

    ``on_code_state`` / ``on_ctx_mtime`` 在状态真正变化时回调，调用方
    （panel）借此保持旧实现的时序：代码版本先写入、mtime 在算模型前写入，
    即使后续登记回调抛异常，已写入的全局状态也与旧实现一致。
    """
    if code_state is None:
        code_state = code_version()
        if on_code_state is not None:
            on_code_state(code_state)
        set_context(code=code_state)
    try:
        mtime = getmtime(conf)
    except OSError:
        return code_state, ctx_mtime
    if mtime == ctx_mtime:
        return code_state, ctx_mtime
    ctx_mtime = mtime
    if on_ctx_mtime is not None:
        on_ctx_mtime(ctx_mtime)
    try:
        model = load_model() or ""
    except Exception:
        model = ""
    set_context(model=model, config=config_hash())
    return code_state, ctx_mtime


def route_span(
    path, method, payload, *, snapshot_routes, poll_routes, poll_slow_ms, refresh, span
):
    """开一条路由 span；写入路由不抄原始请求，轮询路由只留慢的。"""
    extra = {}
    if method == "POST":
        # Never copy a mutation body. For config saves the allowed field names
        # are enough to identify the change, even before validation succeeds.
        if path == "/api/save" and isinstance(payload, dict):
            extra["config_fields"] = {
                key: True for key in payload if key in CONF_FIELDS
            }
    elif path not in snapshot_routes and payload is not None:
        extra["payload"] = payload
    refresh()
    sp = span(path, kind="route", method=method, **extra)
    if path in poll_routes:
        sp.min_duration_ms = poll_slow_ms
        sp.set("poll", True)
    return sp


def mark_span(sp, result):
    """接口返回 {ok: False} 也算失败 —— 它没抛异常，但对用户就是没成功。"""
    if isinstance(result, dict) and result.get("ok") is False:
        sp.fail(result.get("msg") or "ok=False")

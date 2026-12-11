# -*- coding: utf-8 -*-
"""面板 HTTP 查询域：日志增量、轮次快照、轮次标记、音色文件二进制。

从 panel.py 的 GET / 二进制返回段抽出，刻意不依赖 panel / panel_events：
- 日志容器、锁、轮次事件函数、音色路径解析与音频读取都由调用方注入；
- 本模块只做过滤、限流与返回值组装，不读真实日志、不碰真实存档。

保留旧 panel 的动态替换点：调用方每次请求时传入当前命名空间里的对象，
测试 monkeypatch panel.LOG / panel.voice_file / panel_events.* 仍然生效。
"""


def logs_since(q, *, log, lock):
    after = int((q.get("after") or ["0"])[0])
    with lock:
        items = [e for e in log if e["i"] > after]
        last = log[-1]["i"] if log else 0
    return {"items": items, "last": last}


def turns_recent(q, *, turn_recent, symptoms):
    try:
        limit = int((q.get("limit") or ["50"])[0])
    except (TypeError, ValueError):
        limit = 50
    limit = max(1, min(200, limit))
    return {"ok": True,
            "items": turn_recent(limit),
            "symptoms": symptoms}


def turn_detail(q, *, turn_get):
    trace_id = (q.get("trace_id") or [""])[0]
    turn = turn_get(trace_id)
    if not turn:
        return {"ok": False, "msg": "没有这一轮，可能已过 7 天保留期"}
    return {"ok": True, "turn": turn}


def turn_mark(body, *, turn_mark_fn):
    body = body or {}
    return turn_mark_fn(
        body.get("trace_id") or "", body.get("symptom") or "", body.get("note") or "")


def voice_ref_bytes(q, *, voice_file, audio_bytes):
    p = voice_file((q.get("name") or [""])[0])
    return audio_bytes(p) if p else None

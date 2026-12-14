"""对话测试与聊天日志：测试一轮问答、历史文件读写、当前组合与身份解析。

从 panel.py 的「对话测试 / 聊天日志」段抽出，刻意不依赖 panel / panel_events：

- 提示词拼装 / 输出闸 / 快照 / 测包加载、HTTP 出口、事件写入、trace、md5、
  时钟、历史文件路径、conf / 当前档案 / 路径取值全部由调用方注入；
- 本模块只做编排与字段组装，不自行读真实配置、不联网、不写真实聊天记录、
  不启动模型 / TTS / 服务 / 实播。

关键行为（与旧 panel 逐字一致，勿改）：

- chat_test 先取当前 trace（没有就新建），bundle_id 有值时加载包、失败包一层
  ``RuntimeError("测包失败：…")``；拼装只走注入的 build；HTTP 失败仍按 record
  写一份 ``status="fail"`` 快照，并把 built 挂到异常 ``prompt_built`` 上再抛；
  成功时先过输出闸再写快照，返回键与旧实现一致；record=False 时两种出口都不写；
- chat_log_read 只留 role 为 user / assistant 的 dict，非 dict 顶层按列表处理，
  读失败返回空，最后截到 CHAT_LOG_MAX 条；
- chat_log_write 写 ``{"version": 1, "items": …}``，UTF-8 中文不转义、indent=1，
  先写 ``.tmp`` 再 os.replace；
- chat_combo 全部读 conf，音色取文件名去扩展名，空音色给空串；
- chat_log_get / chat_clear 的返回键与固定文案不变；
- sender_parse 空值给 operator / bench 固定身份，ref 必须是「渠道:编号」，
  reply_duty 只允许三值，非法值直接抛。
"""

import json
import os

CHAT_LOG_MAX = 50
CHAT_CTX_TURNS = 6

# 回应义务三值。不能有第四种，也不能默认成 must ——
# 「这条必须回」只有渠道侧知道（SC 必然 must、普通弹幕必然 optional、黑名单 ignore）。
REPLY_DUTIES = ("must", "optional", "ignore")


def chat_test(
    prompt,
    model=None,
    history=None,
    record=True,
    sender=None,
    prefetched_rag=None,
    bundle_id=None,
    *,
    build,
    answer_gate,
    snapshot,
    load_bundle=None,
    bundle_error_cls=(),
    open_chat,
    ollama_base,
    events_turn,
    events_current_trace,
    events_trace_id,
    md5_hex,
    time_module,
):
    """一次问答：拼装 → 请求 Ollama → 输出闸 → 按开关写快照。

    失败轮也留快照（`status="fail"`），并把拼装结果挂到异常 `prompt_built`，
    让调用方补写完整快照时不丢「当时注入了什么」。
    """
    t0 = time_module.time()
    # 跟当前请求共用一条 trace，快照才和那次路由事件挂得上；不在请求里时才新建。
    trace_id = events_current_trace() or events_trace_id()
    bundle = None
    if bundle_id:
        try:
            bundle = load_bundle(str(bundle_id))
        except bundle_error_cls as e:
            raise RuntimeError(f"测包失败：{e}") from e
    built = build(
        sender=sender or {"ref": "self:operator", "name": "控制台测试"},
        utterance=prompt,
        history=history,
        model=model,
        prefetched_rag=prefetched_rag,
        bundle=bundle,
    )
    system = built["system"]
    messages = built["messages"]
    options = {
        "num_predict": built["params"]["num_predict"],
        "temperature": built["params"]["temperature"],
    }
    model = built["params"]["model"]

    try:
        data = open_chat(
            ollama_base + "/api/chat",
            {
                "model": model,
                "messages": messages,
                "stream": False,
                "options": options,
            },
            timeout=180,
        )
    except Exception as e:
        # 失败也要留一份快照：这一轮「问了但没答」正是要复盘的对象，
        # 只记成功轮等于把最该看的丢掉。
        if record:
            events_turn(
                {
                    "trace_id": trace_id,
                    "channel": "chat_test",
                    "sender": {
                        "ref": "self:operator",
                        "name": "控制台测试",
                        "reply_duty": "optional",
                    },  # chat_test 不走渠道，固定 self
                    "input": {"raw": prompt, "hash": md5_hex(prompt)},
                    "prompt": {
                        "system": system,
                        "history_turns": len(history or []),
                        "messages": messages,
                        "layers": built["manifest"],
                        "tokens": built["tokens"],
                        "system_hash": built["system_hash"],
                        "program": built["program"],
                        "bundle": built.get("bundle"),
                        "bundle_error": built.get("bundle_error") or "",
                    },
                    "params": {
                        "model": model,
                        "temperature": options.get("temperature"),
                    },
                    "output": None,
                    "audio": None,
                    "durations": {"gen_ms": int((time_module.time() - t0) * 1000)},
                    "status": "fail",
                    "error": f"{type(e).__name__}: {e}"[:400],
                }
            )
        # 把这轮的拼装结果挂到异常上：调用方（chat_say）也要写一份失败快照，
        # 不带上层清单的话，「问了但没答」的那一轮就看不出当时注入了什么。
        try:
            e.prompt_built = built
        except Exception:
            pass
        raise
    msg = (data.get("message") or {}).get("content", "")
    elapsed = round(time_module.time() - t0, 2)
    # 输出闸：泄漏（复述标记/约束原句）拦下换兜底话术，自称 AI 只记录
    gate = answer_gate(msg, built)
    reply = gate["text"]
    if record:
        events_turn(
            {
                "trace_id": trace_id,
                "channel": "chat_test",
                "sender": {
                    "ref": "self:operator",
                    "name": "控制台测试",
                    "reply_duty": "optional",
                },
                "input": {"raw": prompt, "hash": md5_hex(prompt)},
                "prompt": {
                    "system": system,
                    "history_turns": len(history or []),
                    "messages": messages,
                    # 层清单 / 包 / 耗时 / 闸 统一由 snapshot 出，
                    # 界面和脚本别再各写一份（写两份迟早对不上）。
                    **snapshot(built, gate),
                },
                "params": {
                    "model": model,
                    "temperature": options.get("temperature"),
                    "num_predict": options.get("num_predict"),
                    "persona_hash": md5_hex(system),
                },
                "output": {
                    "text": reply,
                    "chars": len(reply),
                    "raw_text": msg if gate["blocked"] else None,
                },
                "audio": None,  # 这一轮不合成，音频走 chat_say 那条快照
                "durations": {
                    "gen_ms": int(elapsed * 1000),
                    "total_ms": int(elapsed * 1000),
                },
                "status": "ok",
            }
        )
    return {
        "ok": True,
        "reply": reply,
        "elapsed": elapsed,
        "model": model,
        "trace_id": trace_id,
        "system": system,
        "messages": messages,
        "temperature": options.get("temperature"),
        "num_predict": options.get("num_predict"),
        "layers": built["manifest"],
        "prompt_tokens": built["tokens"],
        "system_hash": built["system_hash"],
        "program": built["program"],
        "audit": built["audit"],
        "gate": gate,
        "bundle": built.get("bundle"),
        "bundle_error": built.get("bundle_error") or "",
        "build_ms": built.get("build_ms"),
    }


def chat_log_read(
    *, log_path, max_items=CHAT_LOG_MAX, json_module=json, open_func=open
):
    """读聊天测试记录；缺文件 / 坏 JSON 返回空，只留 user / assistant。"""
    try:
        with open_func(log_path, encoding="utf-8") as f:
            data = json_module.load(f)
    except (OSError, ValueError):
        return []
    items = data.get("items") if isinstance(data, dict) else data
    out = [
        x
        for x in (items or [])
        if isinstance(x, dict) and x.get("role") in ("user", "assistant")
    ]
    return out[-max_items:]


def chat_log_write(
    items,
    *,
    log_path,
    max_items=CHAT_LOG_MAX,
    json_module=json,
    os_module=os,
    open_func=open,
):
    """原子写聊天测试记录：先写 .tmp 再 os.replace。"""
    tmp = log_path + ".tmp"
    with open_func(tmp, "w", encoding="utf-8") as f:
        json_module.dump(
            {"version": 1, "items": items[-max_items:]}, f, ensure_ascii=False, indent=1
        )
    os_module.replace(tmp, log_path)


def chat_combo(
    *,
    load_conf,
    active_chara,
    get_path,
    conf_fields,
    basename=os.path.basename,
    splitext=os.path.splitext,
):
    """卡头顶那行「现在聊的是哪套」。全部读 conf，和「上播」写的是同一份数据。"""
    conf = load_conf()
    who = active_chara() or {}
    spk = str(get_path(conf, conf_fields["index.speaker"], "") or "")
    temp = get_path(conf, conf_fields["llm.temperature"], None)
    return {
        "model": get_path(conf, conf_fields["llm.model"], "") or "",
        "persona": who.get("name") or "",
        "voice": splitext(basename(spk))[0] if spk else "",
        "temperature": temp,
    }


def chat_log_get(
    *, max_items=CHAT_LOG_MAX, ctx_turns=CHAT_CTX_TURNS, read_items, combo
):
    """日志页数据：记录 + 当前组合 + 上限 / 上下文轮数。"""
    return {
        "ok": True,
        "items": read_items(),
        "combo": combo(),
        "max": max_items,
        "ctx_turns": ctx_turns,
    }


def chat_clear(*, write_items):
    """清空聊天测试记录。"""
    write_items([])
    return {"ok": True, "msg": "记录已清空", "items": []}


def sender_parse(raw, bench=False, *, reply_duties=REPLY_DUTIES):
    """把调用方给的身份规整成快照里的 sender。非法值直接抛，不静默修正。

    ref 必须是 `渠道:编号` 复合键 —— 平台的用户编号各自独立，
    只存编号会让不同渠道的同号用户串成一个人（这是第 14 条记忆模块的主键契约）。
    """
    if not raw:
        return (
            {"ref": "self:bench", "name": "跑测", "reply_duty": "optional"}
            if bench
            else {
                "ref": "self:operator",
                "name": "控制台测试",
                "reply_duty": "optional",
            }
        )
    if not isinstance(raw, dict):
        raise RuntimeError("sender 必须是对象")
    ref = str(raw.get("ref") or "").strip()
    duty = str(raw.get("reply_duty") or "optional").strip()
    channel, _, ident = ref.partition(":")
    if not channel or not ident:
        raise RuntimeError("sender.ref 必须是「渠道:编号」，例如 bilibili:12345")
    if duty not in reply_duties:
        raise RuntimeError(
            f"sender.reply_duty 只能是 {'/'.join(reply_duties)}，收到「{duty}」"
        )
    return {"ref": ref, "name": str(raw.get("name") or ident), "reply_duty": duty}

"""对话编排：模型预热、一轮问答 + 朗读、文本清理、情感向量解析。

从 panel.py 的「预热 / 对话测试」段抽出，刻意不依赖 panel / panel_events：

- 配置读取与字段映射、聊天记录读写、身份解析、检索、记忆写入、单轮问答、
  组合、TTS 合成、文本清理、事件 / trace / hash、时钟、测包配置加载
  全部由调用方注入；
- 本模块只做编排与字段组装，不自行读真实配置、不联网、不加载模型、不合成
  音频、不写真实记录、不起线程、不启动服务或实播。

关键行为（与旧 panel 逐字一致，勿改）：

- llm_warmup 读 conf 的 llm.model，空则不请求也不记日志；否则向固定
  /api/generate 发空 prompt + num_predict=0 + keep_alive=30m，300 秒超时，
  成功记 ``LLM 预热完成 模型 毫秒ms``、失败记 ``LLM 预热失败（首条会等模型加载）：…``，
  两者都是 model 标签且异常不外抛；
- chat_say 空提示词直接抛「先说点什么」；bench=True 读同一份记录但不带历史、
  不写记忆、不写记录，频道记 probe；模型失败时用异常上的 prompt_built 补一份
  status=fail 快照再原样抛出；成功轮先写记录再写快照，快照写失败直接外抛；
- TTS 关闭时仍写一份 audio=None 的快照；开启后先清理文本，无可读文字记固定
  原因；合成失败降级为 degraded、文字照常返回；合成成功补 audio 与 synth_ms；
- tts_text 五个开关缺省视为 True（值为 None 也算 True），先按开关删括号 /
  书名号 / 星号 / 尖括号，再按开关删特殊字符，空白折叠、纯标点返回空串；
- parse_emo_vector 接受列表 / 元组 / 逗号串（中英文逗号都认），逐项转非负
  float、非法项记 0.0，最多保留 8 项。

所有模型 / TTS / 网络 / 快照 / 记录 / 时钟都不在本模块内部产生，由调用方注入。
"""

import json
import re
import urllib.request

WARMUP_URL = "http://127.0.0.1:11434/api/generate"
WARMUP_TIMEOUT = 300


def llm_warmup(
    *,
    load_conf,
    get_path,
    conf_fields,
    log,
    clock,
    json_module=json,
    urllib_request=urllib.request,
):
    """预热生成模型：发空 prompt + num_predict=0，只让 ollama 读权重。

    14b 权重 9G，首次调用要 5~10 秒；控制台点「对话测试」会干等。
    rag_warmup 只管 embedding / rerank，模型冷启动归这里。
    """
    t0 = clock()
    try:
        conf = load_conf()
        name = get_path(conf, conf_fields["llm.model"], "")
        if not name:
            return
        body = json_module.dumps(
            {
                "model": name,
                "prompt": "",
                "keep_alive": "30m",
                "options": {"num_predict": 0},
            }
        ).encode()
        req = urllib_request.Request(
            WARMUP_URL, data=body, headers={"Content-Type": "application/json"}
        )
        urllib_request.build_opener(urllib_request.ProxyHandler({})).open(
            req, timeout=WARMUP_TIMEOUT
        ).read()
        log(f"LLM 预热完成 {name} {int((clock() - t0) * 1000)}ms", "model")
    except Exception as e:  # noqa: BLE001
        log(f"LLM 预热失败（首条会等模型加载）：{e}", "model")


def chat_say(
    body,
    *,
    load_conf,
    get_path,
    conf_fields,
    chat_log_read,
    chat_log_write,
    chat_log_max,
    ctx_turns,
    sender_parse,
    rag_for_turn,
    memory_note,
    chat_test,
    chat_combo,
    index_synth,
    tts_text,
    parse_emo_vector,
    events_turn,
    events_current_trace,
    events_trace_id,
    md5_hex,
    clock,
    time_module,
    load_bundle_conf=None,
):
    """聊一句。TTS 挂了也把文字返回，不要让整个请求失败。

    这一轮同时写一份**完整快照**（含「没合成」时的原因）——「回了但不对」
    这类故障只能靠原件复盘，摘要不足以判断是生成坏了还是合成坏了。
    """
    prompt = (body.get("prompt") or "").strip()
    if not prompt:
        raise RuntimeError("先说点什么")
    sender = sender_parse(body.get("sender"), bench=bool(body.get("bench")))
    bundle_id = str((body.get("bundle_id") or "").strip()) or None

    t_start = clock()
    # bench=True 是跑测调用：每轮独立、不读写 chat_test_history。
    # 带上下文会让第 20 条比第 1 条慢，20 条之间就不可比了。
    bench = bool(body.get("bench"))
    items = chat_log_read()
    history = (
        []
        if bench
        else [
            {"role": x["role"], "content": x.get("content") or ""}
            for x in items[-ctx_turns * 2 :]
        ]
    )

    # 检索在这里发生，而且**失败不能让对话挂掉**：索引没建、模型没下、显存不够
    # 都只会让这一轮少一段设定，不该让观众听不到回复。
    rag = rag_for_turn(sender["ref"], prompt)
    # 控制台也写记忆，不然「按人记」这条链路在页面上验不了。
    # 跑测不写：20 条探针句会堆进记忆柜，污染真人的记录。
    if not bench:
        memory_note(sender["ref"], prompt)
    t_gen0 = clock()
    # record=False：快照由下面统一写（带音频），否则一轮会被记两次
    try:
        j = chat_test(
            prompt,
            None,
            history,
            record=False,
            sender=sender,
            prefetched_rag={
                "memory": rag["memory"],
                "world": rag["world"],
                "latency": rag["latency"],
            },
            bundle_id=bundle_id,
        )
    except Exception as e:
        # 「问了但模型没答」正是最该复盘的一轮，不能因为抛异常就什么都不留。
        # 拼装结果在异常上带着（chat_test 挂的），否则这一轮看不出当时注入了什么。
        built = getattr(e, "prompt_built", None) or {}
        events_turn(
            {
                "trace_id": events_current_trace() or events_trace_id(),
                "channel": "probe" if bench else "chat_test",
                "sender": sender,
                "input": {"raw": prompt, "hash": md5_hex(prompt)},
                "prompt": {
                    "system": built.get("system"),
                    "layers": built.get("manifest"),
                    "tokens": built.get("tokens"),
                    "system_hash": built.get("system_hash"),
                    "program": built.get("program"),
                }
                if built
                else None,
                "params": built.get("params"),
                "output": None,
                "audio": None,
                "durations": {"gen_ms": int((clock() - t_start) * 1000)},
                "status": "fail",
                "error": f"{type(e).__name__}: {e}"[:400],
            }
        )
        raise
    t_gen = clock()

    now = time_module.time()
    if not bench:
        items.append({"role": "user", "content": prompt, "ts": now})
        items.append(
            {
                "role": "assistant",
                "content": j["reply"],
                "ts": now,
                "model": j["model"],
                "elapsed": j["elapsed"],
            }
        )
        items = items[-chat_log_max:]
        chat_log_write(items)

    out = {
        "ok": True,
        "reply": j["reply"],
        "model": j["model"],
        "elapsed": j["elapsed"],
        "audio": None,
        "tts_error": None,
        "items": items,
        "combo": chat_combo(),
        "trace_id": j["trace_id"],
    }

    def write_turn(clean=None, audio=None, synth_s=None, tts_error=None):
        """三个出口都要写：没要朗读 / 没可读文字 / 正常合成完。

        只记成功轮等于丢掉最该看的。
        """
        events_turn(
            {
                "trace_id": j["trace_id"],
                "channel": "probe" if bench else "chat_test",
                "sender": sender,
                "input": {"raw": prompt, "hash": md5_hex(prompt)},
                "prompt": {
                    "system": j.get("system", ""),
                    "history_turns": len(history),
                    "messages": j.get("messages", []),
                    # 分层清单：哪几层在场、各多少 token、放在哪、内容指纹。
                    # 没有它，「这次改动到底动没动那一层」只能靠猜。
                    "layers": j.get("layers"),
                    "tokens": j.get("prompt_tokens"),
                    "system_hash": j.get("system_hash"),
                    "program": j.get("program"),
                    "audit": j.get("audit"),
                    # 包与耗时：复盘时「这句话是哪个产物说的、拼装花了多久」
                    "bundle": j.get("bundle"),
                    "bundle_error": j.get("bundle_error") or "",
                    "build_ms": j.get("build_ms"),
                    # 输出闸结论：有没有被拦、因为什么。没有它，
                    # 「观众看到的是原话还是兜底话术」在复盘里分不出来。
                    "gate": {
                        "blocked": (j.get("gate") or {}).get("blocked"),
                        "reasons": (j.get("gate") or {}).get("reasons"),
                    },
                },
                "params": {
                    "model": j["model"],
                    "temperature": j.get("temperature"),
                    "num_predict": j.get("num_predict"),
                    "requested_tts": bool(body.get("tts")),
                },
                # 检索这一跳：不注入也要留痕，否则「为什么这条回答没用到设定」查不出来
                "recall": {
                    "status": rag["status"],
                    "inject_tokens": rag["inject_tokens"],
                    "items": rag["items"],
                    "dropped": rag["dropped"],
                    "sources": rag.get("sources"),
                    "gate": rag.get("gate"),
                    "latency": rag["latency"],
                    "error": rag["error"],
                },
                "output": {
                    "text": j["reply"],
                    "chars": len(j["reply"]),
                    "tts_text": clean,
                    # 被闸换掉时把原话留下来，否则「拦得对不对」没法复核
                    "raw_text": (
                        (j.get("gate") or {}).get("original")
                        if (j.get("gate") or {}).get("blocked")
                        else None
                    ),
                },
                "audio": audio,
                "durations": {
                    # gen_ms 只算模型那一段：检索耗时单独记，否则跑测的「模型耗时」被检索污染
                    "gen_ms": int((t_gen - t_gen0) * 1000),
                    "retrieval_ms": int((t_gen0 - t_start) * 1000),
                    "synth_ms": int(synth_s * 1000) if synth_s else None,
                    "total_ms": int((clock() - t_start) * 1000),
                },
                "status": "degraded" if tts_error else "ok",
                "error": (tts_error or None),
            }
        )

    if not body.get("tts"):
        write_turn()
        return out

    conf = load_conf()
    clean = tts_text(j["reply"], conf)
    if not clean:
        out["tts_error"] = "回复里没有可读文字（可能整句都在括号里）"
        write_turn(clean="", tts_error=out["tts_error"])
        return out
    try:
        # 测包时音色 / 情感参数从包里取（包是产物，读它才叫「测这个包」）；
        # 没指定包才读 conf。
        synth = {}
        if bundle_id:
            synth = load_bundle_conf(bundle_id)

        def _cfg(key, dflt=None):
            return (
                synth[key] if key in synth else get_path(conf, conf_fields[key], dflt)
            )

        r = index_synth(
            {
                "text": clean,
                "speaker": str(_cfg("index.speaker", "") or ""),
                "emo_vector": parse_emo_vector(_cfg("index.emo_vector", "")),
                "emo_alpha": _cfg("index.emo_alpha", 1.0) or 1.0,
                "interval_silence": _cfg("index.interval_silence", 200) or 200,
                "max_tokens": _cfg("index.max_tokens", 120) or 120,
                "timeout": _cfg("index.timeout", 300) or 300,
            }
        )
        out.update(
            {
                "audio": r["audio"],
                "duration": r["duration"],
                "voice": r["voice"],
                "tts_elapsed": r["elapsed"],
                "tts_text": clean,
            }
        )
        write_turn(
            clean=clean,
            audio={
                "ref": r["audio"],
                "duration_s": r.get("duration"),
                "missing": False,
            },
            synth_s=r.get("elapsed"),
        )
    except Exception as e:  # noqa: BLE001
        out["tts_error"] = str(e)
        write_turn(clean=clean, tts_error=str(e))
    return out


# 文本清理要对齐直播链路的 preproc 配置，否则「（笑）」这种动作描写会被念出来。


def tts_text(text, conf=None, *, load_conf, get_path, conf_fields):
    """按 preproc 开关清理待合成文本；只剩标点也算空。"""
    conf = conf if conf is not None else load_conf()

    def flag(k, default=True):
        v = get_path(conf, conf_fields[k], default)
        return True if v is None else bool(v)

    out = str(text or "")
    if flag("preproc.ignore_parentheses"):
        out = re.sub(r"[（(][^）)]*[）)]", "", out)
    if flag("preproc.ignore_brackets"):
        out = re.sub(r"[【\[][^】\]]*[】\]]", "", out)
    if flag("preproc.ignore_asterisks"):
        out = re.sub(r"\*[^*]*\*", "", out)
    if flag("preproc.ignore_angle_brackets"):
        out = re.sub(r"<[^>]*>", "", out)
    if flag("preproc.remove_special_char"):
        out = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9，。！？、；：…—~,.!?;: ]", "", out)
    out = re.sub(r"[ \t]+", " ", out).strip()
    # 只剩标点也算空
    if not re.search(r"[\u4e00-\u9fffA-Za-z0-9]", out):
        return ""
    return out


def parse_emo_vector(v):
    """把 "0.1,0.2" / 列表规整成最多 8 个非负 float。"""
    if isinstance(v, (list, tuple)):
        raw = list(v)
    else:
        raw = [p for p in str(v or "").replace("，", ",").split(",")]
    out = []
    for x in raw:
        try:
            out.append(max(0.0, float(x)))
        except (TypeError, ValueError):
            out.append(0.0)
    return out[:8]

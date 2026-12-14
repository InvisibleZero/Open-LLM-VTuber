"""线上 Pack 与播出控制：出包 / 上播 / 下线 / 删除 / 开播 / 停播。

从 panel.py 的「线上 Pack（三期）」段抽出，刻意不依赖 panel / panel_events：
- prompt_stack 的包读写、conf 读写、模型指纹、显存信息、角色存档、音色池、
  端口探测、主服务与弹幕桥的启停、日志、线程工厂全部由调用方注入；
- 本模块只做校验、编排与文案，不 import 任何面板代码，也不自行写 conf、
  启动 / 停止进程、构建 / 激活包或触发真实直播。

关键行为（与旧 panel 逐字一致，勿改）：
- pack_view 只读：老包与线上温度不一致时标 temperature_off，active 只裁四个字段；
- pack_build_view 的校验顺序依次是 存档 → conf_uid → 音色 → 模型 → 权重清单 →
  温度 → 回答长度，任何一条失败都不出包；温度 / 长度只认存档；
- pack_go_on_air 依次校验通行证、包指纹、模型权重、conf_uid，再激活包、写 conf；
  写 conf 失败要把生效包回滚到上一个；主服务本来在跑才重启；
- pack_delete 不碰 conf / 服务，只转发包删除结果；
- pack_off_air 只停主服务，生效包与配置不动；
- broadcast_start 按「包 → 主服务 → 桥」分阶段报错，预热线程只负责调度；
- _llm_warm_and_log 的失败只记日志，不改变开播结果；
- broadcast_stop 只停桥。
"""

import os
import re

MAIN_PORT = 12393

_CONF_UID_RE = re.compile(r"^[a-z][a-z0-9_-]{2,23}$")


def pack_view(
    _body=None,
    *,
    active_fn,
    drift_fn,
    list_fn,
    state_fn,
    conf_read_fn,
    persona_lib_fn,
    model_vram_info_fn,
    live_profile_models_fn,
    is_proto_fn,
    list_voices_fn,
    index_blend,
    vram_total_gb,
    tts_reserve_gb,
):
    """线上 Pack 列表：谁能上播、现在播的是谁、原件漂没漂。**只读**。"""
    active = active_fn()
    _live = conf_read_fn().get("temperature")
    live_temp = float(_live) if _live is not None else None
    items = list_fn()
    # 老包是「照存档 0.75 冻的」，跟线上的 0.3 对不上。列表里必须当场标出来：
    # 点开播就是把 0.75 写回 conf，而这个差值平时看谁都正常。
    for it in items:
        pt = (it.get("params") or {}).get("temperature")
        it["temperature_off"] = bool(
            live_temp is not None
            and pt is not None
            and abs(float(pt) - live_temp) > 1e-9
        )
    return {
        "ok": True,
        "items": items,
        "temperature_now": live_temp,
        "on_air": state_fn().get("active") or "",
        "active": (
            {
                "bundle_id": active["bundle_id"],
                "fingerprint": active["fingerprint"],
                "passed_at": ((active.get("regression") or {}).get("passed_at")),
                "conf_uid": (active.get("deploy") or {}).get("conf_uid"),
            }
            if active
            else None
        ),
        "drift": drift_fn(),
        # 出包表单的候选：全部来自各自的**权威来源**，只在这一刻读一次。
        # 音色只给 blend 里的成品 —— 出包接口只收这一种，候选里混进原件（上传素材）
        # 会让下拉默认选中一个必定被拒的项，看起来像"出包按钮坏了"。
        "personas": [x.get("name") for x in persona_lib_fn()["items"]],
        # 模型只给训练产物（lora_ 前缀）。原型（deepseek-r1:32b 等从 registry 拉的）
        # 不进下拉 —— 用户只管自己训出来的模型，基座/第三方模型不参与上播。
        # 仍带体积：下拉里要能当场看出「这个跟 TTS 抢不抢显存」。
        "models": [
            model_vram_info_fn(x)
            for x in live_profile_models_fn()
            if not is_proto_fn(x)
        ],
        "vram": {"total_gb": vram_total_gb, "tts_reserve_gb": tts_reserve_gb},
        "voices": [
            {"name": v.get("name"), "path": v.get("path")}
            for v in list_voices_fn()
            if os.path.dirname(os.path.abspath(v.get("path") or "")) == index_blend
        ],
    }


def pack_build_view(
    body,
    *,
    persona_for_bundle_fn,
    voice_file_fn,
    index_blend,
    is_proto_fn,
    model_layer_digests_fn,
    bundle_build_fn,
    prompt_short_hash_fn,
    num_predict_default,
    model_vram_info_fn,
    log,
):
    """出 Pack：角色存档（正文/名字/形象/会话标识/温度/长度）+ 模型 + 音色 → 包（未验）。"""
    body = body if isinstance(body, dict) else {}

    try:
        persona = persona_for_bundle_fn(body.get("persona"))
    except ValueError as e:
        return {"ok": False, "msg": str(e)}

    # 会话标识跟角色存档走：conf_uid 是存档字段，决定聊天历史/记忆域。
    pid = str(persona.get("conf_uid") or "").strip()
    if not _CONF_UID_RE.match(pid):
        return {
            "ok": False,
            "msg": f"角色存档「{persona['name']}」没配会话标识（conf_uid）——"
            f"去「角色基本信息」页填一个（3~24 位小写字母/数字/连字符）再出包",
        }

    voice_ref = str(body.get("voice") or "").strip()
    speaker = voice_file_fn(voice_ref) if voice_ref else ""
    if not speaker:
        return {"ok": False, "msg": f"音色池里没有「{voice_ref or '（空）'}」"}
    # 只有 blend 里的混合音色能上播：原件（上传素材）是给拼音色用的，不是成品。
    # 以前是因为 conf 只能指 blend；现在音色会被复制进包，但这条业务规则不变。
    if os.path.dirname(os.path.abspath(speaker)) != os.path.abspath(index_blend):
        return {
            "ok": False,
            "msg": "只有 voices\\blend\\ 里的混合音色能进 Pack（原件是素材，不是成品）",
        }

    model = str(body.get("model") or "").strip()
    # 服务端也拦一道：只能上播自己训的模型（lora_ 前缀）。前端下拉已经过滤，
    # 但绕过前端直接 POST 也得挡住 —— 原型（deepseek-r1:32b 等）不参与上播。
    if is_proto_fn(model):
        return {
            "ok": False,
            "msg": f"只能上播自己训练出来的模型（lora_ 前缀），「{model}」是原型，不在可选范围",
        }
    digests = model_layer_digests_fn(model)
    if not digests.get("weight"):
        return {"ok": False, "msg": f"读不到模型「{model}」的清单，记不了权重指纹"}

    t = persona.get("text") or ""
    # 温度 / 回答长度：跟角色存档走，出包不再手填。存档的采样参数是唯一真源，
    # conf 的 llm.temperature 只是上播时从包同步过去的影子值（见 pack_conf_payload）。
    _params = persona.get("params") or {}
    temp_used = _params.get("temperature")
    if temp_used is None:
        return {
            "ok": False,
            "msg": "角色存档没配温度（temperature）——去「角色基本信息 → 采样参数」补上再出包",
        }
    try:
        temp_used = float(temp_used)
    except (TypeError, ValueError):
        return {"ok": False, "msg": f"角色存档的温度不是数字：{temp_used}"}
    if not (0.0 <= temp_used <= 2.0):
        return {"ok": False, "msg": f"温度要在 0~2 之间，存档里是 {temp_used}"}

    np_used = _params.get("num_predict")
    if np_used is None:
        np_used = num_predict_default
    try:
        np_used = int(float(np_used))
    except (TypeError, ValueError):
        return {"ok": False, "msg": f"角色存档的回答长度不是数字：{np_used}"}
    if not (16 <= np_used <= 512):
        return {
            "ok": False,
            "msg": f"回答长度要在 16~512 token 之间，存档里是 {np_used}",
        }

    bundle = bundle_build_fn(
        note=str(body.get("note") or "").strip(),
        persona_text=t,
        persona_from=persona["name"],
        model=model,
        temperature=temp_used,
        num_predict=np_used,
        deploy={
            "conf_uid": pid,
            "character_name": (persona.get("character_name") or ""),
            "human_name": (persona.get("human_name") or ""),
            "live2d": (persona.get("live2d") or ""),
            "voice_speaker": speaker,
            "model_digest": digests["weight"],
        },
    )
    vram = model_vram_info_fn(model)
    log(
        f"出 Pack {bundle['bundle_id']}：人设 {persona['name']} / 模型 {model} / "
        f"温度 {bundle['params']['temperature']} / 长度 {bundle['params']['num_predict']} / "
        f"音色 {os.path.basename(speaker)} / 会话 {pid}（未验，不能上播）",
        "live",
    )
    if vram.get("fits") is False:
        log(
            f"出 Pack 显存提醒：{model} {vram['note']}（允许出包，开播大概率 OOM）",
            "live",
        )
    return {
        "ok": True,
        "pack_id": bundle["bundle_id"],
        "fingerprint": bundle["fingerprint"],
        "persona_hash": prompt_short_hash_fn(t),
        "temperature": bundle["params"]["temperature"],
        "num_predict": bundle["params"]["num_predict"],
        "vram": vram,
        "next": f"python scripts/prompt_bundle_regression.py --bundle {bundle['bundle_id']}",
    }


def pack_go_on_air(
    body,
    *,
    bundle_error,
    bundle_load,
    pack_conf_payload,
    bundle_activate,
    bundle_state,
    model_layer_digests,
    apply_conf,
    port_open,
    stop_server,
    start_server,
    log,
):
    """上播：**唯一输入是 Pack**。不读角色存档、不读音色池、不读 conf 当来源。"""
    body = body if isinstance(body, dict) else {}
    pid = str(body.get("id") or "").strip()
    try:
        pack = bundle_load(pid)
    except bundle_error as e:
        return {"ok": False, "msg": f"包用不了：{e}"}

    reg = pack.get("regression") or {}
    if not reg.get("passed"):
        return {"ok": False, "msg": f"包 {pid} 没通过回归门槛，不能上播"}
    if reg.get("fingerprint") and reg["fingerprint"] != pack["fingerprint"]:
        return {"ok": False, "msg": "包内容与通行证不符（指纹不同），不能上播"}

    model = (pack.get("params") or {}).get("model") or ""
    want_digest = (pack.get("deploy") or {}).get("model_digest") or ""
    digests = model_layer_digests(model)
    if not digests.get("weight"):
        return {
            "ok": False,
            "msg": f"包 {pid} 要的模型「{model}」不在了（被删或改了名）",
        }
    if want_digest and digests["weight"] != want_digest:
        return {
            "ok": False,
            "msg": f"包 {pid} 出包之后「{model}」的权重被换过（同名重训？），"
            f"得重新出包并跑门槛",
        }

    payload = pack_conf_payload(pack)
    if not (payload.get("character.conf_uid") or "").strip():
        return {"ok": False, "msg": "包里没有会话标识（conf_uid），不能上播"}

    prev = bundle_state().get("active") or ""
    try:
        bundle_activate(pid)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "msg": f"切换生效包失败，线上没变：{e}"}
    try:
        n = apply_conf(payload)
    except Exception as e:  # noqa: BLE001
        if prev:
            try:
                bundle_activate(prev)
            except Exception:
                pass
        return {"ok": False, "msg": f"写配置失败，线上没变：{e}"}

    was_running = port_open(MAIN_PORT)
    if was_running:
        stop_server()
        start_server()
    log(
        f"上播 Pack {pid}：写 conf {n} 项，会话 {payload['character.conf_uid']}，"
        f"主服务{'已重启' if was_running else '本来没在跑'}",
        "live",
    )
    return {
        "ok": True,
        "msg": f"已上播 {pid}（写 conf {n} 项）"
        + ("，主服务已重启" if was_running else ""),
        "pack_id": pid,
        "conf_keys": n,
    }


def pack_delete(body, *, bundle_error, bundle_delete, log):
    """删一个 Pack：真删文件和没人再引用的音色副本，不碰 conf、不停服务。"""
    body = body if isinstance(body, dict) else {}
    pid = str(body.get("id") or "").strip()
    if not pid:
        return {"ok": False, "msg": "没选包（id 为空）"}
    try:
        r = bundle_delete(pid)
    except bundle_error as e:
        return {"ok": False, "msg": str(e)}
    dropped = r.get("orphan_voices") or []
    log(
        f"删包 {pid}（备注：{r.get('note') or '—'}）"
        + (f"，清掉没人引用的音色 {len(dropped)} 个" if dropped else ""),
        "live",
    )
    return {
        "ok": True,
        "msg": f"已删除 {pid}"
        + (f"，清掉音色副本 {len(dropped)} 个" if dropped else ""),
        "bundle_id": pid,
        "orphan_voices": dropped,
    }


def pack_off_air(_body=None, *, bundle_state, port_open, stop_server, log):
    """下线：停主服务，生效包和配置都不动。"""
    pid = bundle_state().get("active") or ""
    if not pid:
        return {"ok": False, "msg": "现在没有生效的 Pack"}
    was_running = port_open(MAIN_PORT)
    if was_running:
        stop_server()
    log(
        f"下线 Pack {pid}：主服务{'已停止' if was_running else '本来没在跑'}，配置未改",
        "live",
    )
    return {"ok": True, "msg": f"{pid} 已下线（配置没动，生效包还指着它）"}


def broadcast_start(
    body,
    *,
    bundle_state,
    go_on_air,
    port_open,
    start_server,
    bridge_start,
    warm_fn,
    thread_factory,
    log,
):
    """开播 = 上播 + 起弹幕桥。面板上唯一会「放观众进来」的动作。"""
    body = body if isinstance(body, dict) else {}
    pid = str(body.get("id") or bundle_state().get("active") or "").strip()
    if not pid:
        return {
            "ok": False,
            "stage": "pack",
            "msg": "还没有生效的 Pack：先出包、跑门槛，再开播",
        }

    on_air = go_on_air({"id": pid})
    if not on_air.get("ok"):
        return {
            "ok": False,
            "stage": "pack",
            "msg": "没能开播：" + (on_air.get("msg") or ""),
        }

    if not port_open(MAIN_PORT):
        sv = start_server()
        if not sv.get("ok"):
            return {
                "ok": False,
                "stage": "server",
                "msg": f"配置已上播（{pid}），但主服务没起来：{sv.get('msg')}",
            }

    br = bridge_start()
    if not br.get("ok"):
        return {
            "ok": False,
            "stage": "bridge",
            "msg": f"配置已上播（{pid}），主服务在跑，但桥没起来：{br.get('msg')}",
        }

    log(f"开播 {pid}：配置已写、主服务在跑、桥已启动", "live")

    # 预热放后台：加载 15G 约 20 秒，别让「开播」这个请求卡在那里。
    # 它落在「桥已启动、观众还没进来」这个缝里，正好不占任何人的时间。
    thread_factory(target=warm_fn, daemon=True).start()

    return {
        "ok": True,
        "pack_id": pid,
        "warm": "started",
        "msg": f"已开播：{pid}（配置已写、主服务在跑、桥已启动，模型正在预热）",
    }


def llm_warm_and_log(*, warm, log):
    """开播后的后台预热。失败只记日志：它只是省时间，不参与能不能播。"""
    try:
        r = warm()
    except Exception as e:  # noqa: BLE001
        log(f"预热异常（不影响开播）：{type(e).__name__}: {e}", "live")
        return
    if r.get("ok"):
        log(
            f"预热完成 {r.get('model')}："
            f"{'本来就在显存里' if r.get('already') else str(r.get('ms')) + 'ms'}",
            "live",
        )
    else:
        log(f"预热失败（不影响开播）：{r.get('msg')}", "live")


def broadcast_stop(_body=None, *, bridge_stop, log):
    """停播 = 只停弹幕桥。主服务、配置、生效包都不动。"""
    log("live.on_air.stop")
    r = bridge_stop()
    if not r.get("ok"):
        return {"ok": False, "stage": "bridge", "msg": r.get("msg") or "桥没在运行"}
    log("停播：只停桥，主服务与配置未动", "live")
    return {"ok": True, "msg": "已停播（只停了弹幕桥；主服务和配置都没动）"}

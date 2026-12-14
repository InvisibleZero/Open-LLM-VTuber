"""直播档案生命周期：建档 / 复制 / 归档删除 / 上播键值 / 退役入口 /
下线 / 模型扫描 / 包绑定 / 视图汇总。

从 panel.py 的直播档案生命周期段抽出，刻意不依赖 panel / panel_events：
- 档案库与状态读写、id 校验、快照组装、日志、归档目录、聊天历史目录、
  模型清单目录、音色池、模型指纹、提示词包列举 / 状态全部由调用方注入；
- 本模块只做编排与纯函数计算，不启动服务、不写 conf、不上播，
  也不 import prompt_stack。

关键行为（与旧 panel 逐字一致，勿改）：
- build 是唯一拼档案记录的地方，label 空回退 id，created_at 用本地时间，
  forked_from 初始为空串；
- create / fork 的 body 非 dict 按空处理，id 先 strip 再 lower，错误文案不变；
- delete 只归档不真删，确认文字必须一字不差等于 id，正在上播先拒绝；
  归档失败时档案保持原样；
- payload 只算不落盘，人设正文取自包，有拦截抛 ValueError，warnings 只放行不拦截；
- go_on_air 已退役，只回一句指路，不做任何写操作；
- off_air 只停主服务、不动 conf，ever 原样保留；
- models 直接扫清单目录，不问 Ollama，缺失目录跳过、重复去重、结果排序；
- bind_bundle 只绑当前已验包，模型对不上就拒；
- view 只汇总读取结果，不产生副作用。
"""

import os
import shutil
import time


def live_profile_build(
    pid,
    label,
    note,
    persona,
    model,
    voice,
    *,
    persona_snapshot,
    voice_snapshot,
    model_snapshot,
    bundle_snapshot,
):
    """按四个选择生成一份快照记录。这里是唯一会拼记录的地方。"""
    return {
        "id": pid,
        "label": (label or "").strip() or pid,
        "note": (note or "").strip(),
        "created_at": time.strftime("%Y-%m-%d %H:%M"),
        "persona": persona_snapshot(persona),
        "voice": voice_snapshot(voice),
        "model": model_snapshot(model),
        # 绑当前已验的包（没有就不绑，上播时会明确拒绝，而不是偷偷用别的包）
        "prompt_bundle": bundle_snapshot(),
        "forked_from": "",
    }


def live_profile_create(body, *, lib_fn, check_id, build, write_lib, log):
    body = body if isinstance(body, dict) else {}
    pid = str(body.get("id") or "").strip().lower()
    lib = lib_fn()
    err = check_id(pid, lib)
    if err:
        return {"ok": False, "msg": err}
    try:
        rec = build(
            pid,
            body.get("label"),
            body.get("note"),
            body.get("persona"),
            body.get("model"),
            body.get("voice"),
        )
    except ValueError as e:
        return {"ok": False, "msg": str(e)}
    lib["items"].append(rec)
    write_lib(lib)
    log(
        f"新建直播档案 {pid}：{rec['label']}（人设 {rec['persona']['from']} / "
        f"模型 {rec['model']['name']} / 音色 {rec['voice']['name']}）",
        "live",
    )
    return {"ok": True, "msg": f"已建档案「{rec['label']}」", "id": pid}


def live_profile_fork(body, *, lib_fn, check_id, build, write_lib, log):
    """复制一份 = 用原档案预填，生成一份**全新**档案。

    原档案一个字节都不动；新档案从「草稿」开始（has_been_on_air=False），
    所以复制出来的东西出了事可以随便删，不会牵连正在播的那份。
    """
    body = body if isinstance(body, dict) else {}
    src_id = str(body.get("from") or "").strip()
    lib = lib_fn()
    src = next((x for x in lib["items"] if (x.get("id") or "") == src_id), None)
    if not src:
        return {"ok": False, "msg": f"没有「{src_id}」这份档案"}
    pid = str(body.get("id") or "").strip().lower()
    err = check_id(pid, lib)
    if err:
        return {"ok": False, "msg": err}
    # 没传的那几格沿用原档案：复制一份的常见用法就是「只改一个字段」
    persona = body.get("persona") or (src.get("persona") or {}).get("from")
    model = body.get("model") or (src.get("model") or {}).get("name")
    voice = body.get("voice") or (src.get("voice") or {}).get("speaker")
    try:
        rec = build(pid, body.get("label"), body.get("note"), persona, model, voice)
    except ValueError as e:
        return {"ok": False, "msg": str(e)}
    rec["forked_from"] = src_id
    lib["items"].append(rec)
    write_lib(lib)
    log(
        f"复制直播档案 {src_id} → {pid}（人设 {rec['persona']['from']} / "
        f"模型 {rec['model']['name']} / 音色 {rec['voice']['name']}）",
        "live",
    )
    return {
        "ok": True,
        "msg": f"已从「{src.get('label') or src_id}」复制出「{rec['label']}」",
        "id": pid,
    }


def live_profile_delete(
    body, *, lib_fn, onair, write_lib, write_json, archive_dir, chat_history, log
):
    """删除 = 归档。档案记录 + 它的聊天历史一起搬进归档目录，界面上消失、硬盘上还在。

    真删不提供入口：要彻底清掉自己去归档目录手删。这条是有意的 —— 档案里装着
    「这个人是怎么说话的」，误删一次就没法复原，而多留几 MB 的代价基本为零。
    """
    body = body if isinstance(body, dict) else {}
    pid = str(body.get("id") or "").strip()
    lib = lib_fn()
    it = next((x for x in lib["items"] if (x.get("id") or "") == pid), None)
    if not it:
        return {"ok": False, "msg": "没有这份档案"}
    if pid == onair():
        return {"ok": False, "msg": "这份正在上播，先下线再删"}
    # 手敲 id 而不是敲「确认删除」：固定词会被肌肉记忆敲过去，敲 id 会真的看一眼删的是谁
    if str(body.get("confirm") or "").strip() != pid:
        return {"ok": False, "msg": f"确认文字不对：要一字不差地敲 {pid}"}
    stamp = time.strftime("%Y%m%d-%H%M%S")
    dest = os.path.join(archive_dir, f"{pid}__{stamp}")
    hist = os.path.join(chat_history, pid)
    moved = False
    try:
        os.makedirs(dest, exist_ok=True)
        write_json(
            os.path.join(dest, "snapshot.json"),
            dict(it, deleted_at=time.strftime("%Y-%m-%d %H:%M")),
        )
        if os.path.isdir(hist):
            shutil.move(hist, os.path.join(dest, "chat_history"))
            moved = True
    except OSError as e:
        return {"ok": False, "msg": f"归档失败（{e}），档案没删"}
    lib["items"] = [x for x in lib["items"] if (x.get("id") or "") != pid]
    write_lib(lib)
    log(
        f"删除直播档案 {pid}：已归档到 {os.path.basename(dest)}"
        f"（聊天历史{'一起归档' if moved else '不存在，没搬'}）",
        "live",
    )
    return {
        "ok": True,
        "msg": f"已归档「{it.get('label') or pid}」"
        + ("，聊天历史一起封存" if moved else "")
        + "。要彻底删除得自己去归档目录",
    }


def live_profile_payload(it, bundle, *, layer_digests, index_blend, emo_conf):
    """把一份快照翻成「要写进 conf 的整组键值」。不落盘，先算完 —— 有拦截就一条都别写。

    人设正文从**包**里取（线上真正在用的那份），档案只提供角色名/称呼/形象。
    返回 (payload, warnings)。warnings 是「放行但要说一句」的事，拦截直接抛 ValueError。
    """
    warnings = []
    model = it.get("model") or {}
    name = (model.get("name") or "").strip()
    layers = layer_digests(name)
    if not layers.get("weight"):
        raise ValueError(f"「{name}」的模型清单已经不在了（被删或改了名），上不了播")
    if layers["weight"] != (model.get("weight") or ""):
        raise ValueError(
            "这份档案要的权重已经被替换过（同名模型重训过或重新打包过），"
            "上不了播。想用新权重，就复制一份档案重新锁定"
        )
    if (
        model.get("params")
        and layers.get("params")
        and layers["params"] != model.get("params")
    ):
        warnings.append("建档案之后这个模型的参数包被改过（手感变了，权重没动）")

    voice = it.get("voice") or {}
    sp = (voice.get("speaker") or "").strip()
    if not sp or not os.path.isfile(sp):
        raise ValueError(f"档案用的音色文件不见了：{sp or '（空路径）'}")
    if os.path.dirname(os.path.abspath(sp)) != os.path.abspath(index_blend):
        raise ValueError("档案里的音色不在 voices\\blend\\ 里，线上播不出来")

    persona = it.get("persona") or {}
    # 正文从包里来：conf 的 persona_prompt 现在只服务裸跑/训练/测试，
    # 这里写它只为让 conf 自洽，线上每轮 system 由包拼。
    prompt = (bundle.get("static") or {}).get("persona") or ""
    if not prompt.strip():
        raise ValueError("包里的身份层是空的 —— 这个包不能上播")
    if (bundle.get("static") or {}).get("persona_from"):
        warnings.append(
            f"线上身份来自包（{bundle['static']['persona_from']}），不是档案里的那份"
        )

    payload = {
        # 会话标识一起换：chat_history 按它分目录，换了档案就是换了一个记忆域
        "character.conf_uid": it.get("id") or "",
        "character.persona_prompt": prompt,
        "llm.model": name,
        "index.speaker": os.path.abspath(sp),
    }
    for src, key in (
        ("character_name", "character.character_name"),
        ("human_name", "character.human_name"),
        ("live2d", "character.live2d_model_name"),
    ):
        if persona.get(src):
            payload[key] = persona[src]
    t = (persona.get("params") or {}).get("temperature")
    if t is not None:
        payload["llm.temperature"] = float(t)
    if voice.get("emo"):
        payload.update(emo_conf(voice["emo"]))
    return payload, warnings


def live_profile_go_on_air(body):
    """【已退役 2026-11-12】直播档案不再是上播入口。

    上播现在只认「线上 Pack」：`pack_go_on_air()`。留着这条路等于又开一个
    写 conf 的入口，Pack 就封不住人。这里只回一句话指路，不做任何写操作。
    """
    return {
        "ok": False,
        "msg": "直播档案已退役：上播请去「直播间 → 线上 Pack」，选一个通过门槛的 Pack 点「上播」。"
        "（这份入口不再写 conf，留着为了给旧页面一句能看懂的提示）",
    }


def live_profile_off_air(
    _body, *, onair, port_open, stop_server, read_state, set_state, log
):
    """下线：只停主服务，**不动 conf**。

    不动配置是有意的：下次启动还是这套，不会因为「下线了」而变成半截状态。
    要让线上换人，只能上播另一份档案。
    """
    pid = onair()
    if not pid:
        return {"ok": False, "msg": "现在没有在播的档案"}
    was_running = port_open(12393)
    if was_running:
        stop_server()
    set_state("", [x for x in read_state()["ever"]])
    log(
        f"下线 {pid}：主服务{'已停止' if was_running else '本来没在跑'}，conf 未改",
        "live",
    )
    return {
        "ok": True,
        "msg": f"「{pid}」已下线"
        + ("，主服务已停止" if was_running else "（主服务本来没在跑）")
        + "；配置没动，重新上播同一份或换一份都可以",
    }


def live_profile_models(*, manifest_dirs):
    """建档案能选的模型：直接扫清单目录，**不问 Ollama**。

    /api/tags 在 Ollama 没开时要等到超时（本机实测 0.5 秒，因为端口是静默丢弃不是拒绝），
    而这只是一张「能选哪些模型」的下拉。清单目录才是真实库存，扫一遍几毫秒。
    """
    out = set()
    for base in manifest_dirs:
        if not os.path.isdir(base):
            continue
        for repo in os.listdir(base):
            rp = os.path.join(base, repo)
            if not os.path.isdir(rp):
                continue
            for tag in os.listdir(rp):
                if os.path.isfile(os.path.join(rp, tag)):
                    out.add(f"{repo}:{tag}")
    return sorted(out)


def live_profile_bind_bundle(body, *, lib_fn, bundle_snapshot, write_lib, log):
    """把**当前验过的包**绑到某份档案上（旧档案迁移用）。

    为什么要有这一步：出包分发是后加的，之前的档案里没有 `prompt_bundle`；
    没有它上播会被拒（正确，但会让人卡住）。这里给一条明确的迁移路径，
    而不是让上播「找不到包就随便用一个」。
    """
    body = body if isinstance(body, dict) else {}
    pid = str(body.get("id") or "").strip()
    lib = lib_fn()
    it = next((x for x in lib["items"] if (x.get("id") or "") == pid), None)
    if not it:
        return {"ok": False, "msg": f"没有「{pid}」这份档案"}
    snap = bundle_snapshot()
    if not snap:
        return {"ok": False, "msg": "现在没有验过的提示词包 —— 先出包并跑门槛，再来绑"}
    model = ((it.get("model") or {}).get("name") or "").strip()
    if snap.get("model") and model and snap["model"] != model:
        return {
            "ok": False,
            "msg": f"包是用「{snap['model']}」验的，这份档案用「{model}」，绑了也上不了播。"
            f"要么换模型，要么用这个模型重出包",
        }
    it["prompt_bundle"] = snap
    write_lib(lib)
    log(
        f"档案 {pid} 绑提示词包 {snap['bundle_id']}（指纹 {snap['fingerprint']}）",
        "live",
    )
    return {
        "ok": True,
        "msg": f"已绑 {snap['bundle_id']}（身份层指纹 {snap['persona_hash']}）",
    }


def live_profile_view(
    _body,
    *,
    list_fn,
    onair_fn,
    models_fn,
    archive_dir,
    chat_dir,
    bundle_list,
    bundle_state,
):
    return {
        "ok": True,
        "items": list_fn(),
        "on_air": onair_fn(),
        "models": models_fn(),
        "archive_dir": archive_dir,
        "chat_dir": chat_dir,
        # 界面上要说清：这几张包是「可绑的候选」，不是「当前一定在用」
        "bundles": bundle_list(),
        "active_bundle": bundle_state().get("active") or "",
    }

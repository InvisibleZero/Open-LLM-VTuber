"""面板 HTTP 业务域：保存门、角色/训练档案覆盖、弹幕桥配置、任务终止、状态汇总。

从 panel.py 的 HTTP 业务段抽出，刻意不依赖 panel / panel_events：
- 所有路径、容器、读写函数、状态查询都由调用方注入；
- 本模块只做校验、编排和返回结构组装，不启动服务、不读真实日志；
- 返回的字典键、错误消息与旧 panel 逐字一致，路由表和前端依赖这些形状。

保留旧 panel 的动态替换点：调用方在每次请求时把当前命名空间里的函数传进来，
测试 monkeypatch panel.save_conf 依赖的 apply_conf / persona_save / train_sync 等
仍然生效。
"""

import os


def save_conf(body, *, check_scope, apply_conf):
    """通用保存门：必须带 __kind，只放行该页签作用域内的键。

    __kind 混在扁平 payload 里（而不是包一层 {kind, values}）是为了不改所有
    data-k 收集逻辑 —— collect() 出来的就是 {配置键: 值}，塞一个 __kind 而已。
    """
    kind = str(body.pop("__kind", "") or "").strip()
    if not kind:
        raise ValueError("保存请求缺少 __kind —— 服务端不知道这是哪个页签在存")
    check_scope(kind, body)
    n = apply_conf(body)
    return {"ok": True, "msg": f"已保存 {n} 项到 conf.yaml，重启服务后生效"}


def save_chara(body, *, persona_save):
    """「保存角色基本信息」= 把这一页的六样覆盖保存进下拉选中的角色存档。

    2026-10-21 起本页**不再写 conf.yaml**：线上组合（模型 / 人设 / 音色）的唯一出口
    是直播间页的「上播」。这里只写 persona_lib.json —— 哪怕覆盖的正是正在直播的
    那份存档，conf 里的旧值也不动，要生效得回直播间页重新上播。
    模型不在这六样里：v7 起存档不记模型，前端就算还带上来也会被忽略。
    """
    target = (body.get("persona") or "").strip()
    if not target:
        return {
            "ok": False,
            "msg": "先在「角色存档」下拉里选中要覆盖的那份；想新建请填名字点「存为角色存档」",
        }
    out = persona_save(
        {
            "name": target,
            "overwrite": True,  # 目标就是下拉里选中的那份，覆盖是本意
            "system_prompt": body.get("system_prompt"),
            "style_system": body.get("style_system"),
            "params": body.get("params")
            if isinstance(body.get("params"), dict)
            else {},
            "character_name": body.get("character_name"),
            "human_name": body.get("human_name"),
            "live2d": body.get("live2d"),
        }
    )
    if out.get("ok"):
        out["msg"] = (
            f"已保存到角色存档「{out.get('name') or target}」"
            f"（只写存档库，conf 未动；要上线回直播间页点「上播」）"
        )
    return out


def train_overwrite(body, *, train_sync):
    """把训练页两个框的内容**覆盖保存回当前选中的那份训练档案**。

    和 `train_save()` 的分工（两个都写 train_lib，但语义不同）：
    · `train_overwrite`（本函数）：目标就是下拉里已经选中的那份，直接盖，不问重名 ——
      训练页的「保存训练档案」和点「训练 LoRA」前的自动落盘都走它；
    · `train_save`：用于「存为训练档案」新建，或者用户手打名字时做重名确认。
    以前叫 `save_train`，和 `train_save` 只差一个词序，看代码极易混。

    两样东西的去处（都不碰 conf.yaml）：
    · train_prompt  → 两个身份：teacher 补答案时读的 system，也是每条样本的 system
    · style_system  → 只约束 teacher 怎么写答案；teacher 的输出算 loss，所以会间接进权重
    采样参数和线上提示词归「角色基本信息」页（角色存档），这里不再收。
    """
    style = body.get("style_system")
    if style is None:
        style = body.get("system", "")  # 旧页面（刷新前缓存）还在用这个键
    out = {
        "ok": True,
        "msg": "训练档案已存 ——人设和 teacher输出约束下次训练时进权重；"
        "线上要用的提示词和采样参数在「角色基本信息」页",
    }
    out.update(
        train_sync(
            (body.get("persona") or "").strip(),
            {
                "train_prompt": body.get("train_prompt", ""),
                "style_system": style,
            },
        )
    )
    # 没选中档案 = 这次改动没有任何地方落库。以前这里照样返回 ok，前端于是弹
    # 「已存」并清掉未保存提示，用户以为存住了 —— 实际什么都没写。改成失败。
    if not out.get("sync"):
        out["ok"] = False
        out["msg"] = (
            out.get("sync_msg")
            or "这次改动没落库：先在「训练档案库」下拉里选一份，或填名字点「存为训练档案」新建"
        )
    return out


def save_bridge_conf(body, *, live_bridge_write, live_bridge_status, ctl):
    try:
        live_bridge_write(body.get("values") or {}, body.get("sensitive"))
    except ValueError as e:
        # 校验失败是「用户填错」，不是服务器故障：回 200 + ok:false，
        # 前端照常弹红字，别让人看到 "ValueError:" 这种内部字样
        return {"ok": False, "msg": str(e)}
    # 存盘不等于生效：桥的常量是进程起来那一刻读的，还跑着的桥手里是旧值。
    # 这里记一笔，界面据此标黄 —— 否则「改完存了」和「线上真变了」分不清。
    if live_bridge_status()["running"]:
        ctl.bridge_dirty = True
        return {
            "ok": True,
            "msg": "已保存。线上那条桥还在用旧值，点「重启弹幕桥」才生效",
        }
    ctl.bridge_dirty = False
    return {"ok": True, "msg": "已保存，下次启动弹幕桥时生效"}


def task_route(body, *, task_busy, task_state, kill_tree):
    """只剩「终止当前任务」。

    2026-10-21：原来的 gen_data / clean_data / train / merge / gguf 五个分支是第二套
    训练入口，前端早就只发 stop（真正的流水线在 trian_lora_go 里一步步串起来），
    留着等于两条路各写一遍参数、谁也不知道哪条在跑，故删。
    """
    name = body.get("name")

    if name == "stop":
        if task_busy():
            p = task_state.get("proc")
            if p is not None and p.poll() is None:
                kill_tree(p.pid)
            task_state["running"] = False
            return {"ok": True, "msg": "已终止当前任务（流水线会在这一步停下）"}
        return {"ok": False, "msg": "没有在跑的任务"}
    return {"ok": False, "msg": f"未知任务 {name}"}


def state_all(
    *,
    state_conf,
    parse_modelfile,
    live_bridge_parse,
    ollama_status,
    train_base_list,
    hf_base,
    base_tag,
    modelfile_path,
    gguf_dir,
    latest_adapter,
    train_dir,
    dataset_clean,
    conf_scopes,
    persona_list,
    train_list,
    train_default,
    live2d_dir,
    bridge_fields,
    param_meta,
    num_params,
    proto_flags,
    model_meta_read,
    seeds_list,
    quant_tags,
    server_status,
    live_bridge_status,
    desk_status,
    task_status,
    index_status,
    corpus_status,
    source_summary,
    source_label,
    source_hint,
    source_kinds,
    emo_names,
    conf_path,
    bridge_py,
    adapter_dir,
):
    conf = state_conf()
    mf = parse_modelfile()
    br = live_bridge_parse()
    oll = ollama_status()
    models = oll["models"]
    bases = train_base_list()
    # 默认基座：官方 7B 在列表里就用它，否则退回常量（前端至少有个能显示的）
    base_default = next((b for b in bases if b["default"]), None) or {
        "path": hf_base,
        "name": os.path.basename(hf_base) or "base",
        "tag": base_tag(hf_base),
        "ready": os.path.isdir(hf_base),
        "reason": "",
        "size_gb": 0.0,
        "default": True,
    }
    files = {
        "modelfile": os.path.exists(modelfile_path()),
        "gguf": [f for f in os.listdir(gguf_dir)] if os.path.isdir(gguf_dir) else [],
        "adapter": bool(latest_adapter()),
        "dataset": {},
        "llamacpp": os.path.isdir(os.path.join(train_dir, "llamacpp")),
    }
    for f in ("train.jsonl", "val.jsonl"):
        p = os.path.join(dataset_clean, f)
        n = 0
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8", errors="replace") as fh:
                n = sum(1 for _ in fh)
        files["dataset"][f] = n
    return {
        "conf": conf,
        "conf_scopes": {
            k: sorted(v) for k, v in conf_scopes.items()
        },  # 每个页签能写哪些配置项
        "personas": persona_list(),  # 角色存档（只含运行层）
        "train_libs": train_list(),  # 训练档案（只含训练层）
        "train_default": train_default(),
        "live2d_models": (
            sorted(
                d
                for d in os.listdir(live2d_dir)
                if os.path.isdir(os.path.join(live2d_dir, d))
            )
            if os.path.isdir(live2d_dir)
            else []
        ),
        "modelfile": mf,
        "bridge": br,
        "bridge_meta": bridge_fields,
        "param_meta": param_meta,
        "num_params": num_params,
        "models": models,
        "protos": proto_flags(models),
        "model_meta": model_meta_read(),
        "seeds": seeds_list(),
        "train_base": base_default,  # 默认那份（老字段，前端还有地方直接读它）
        "train_bases": bases,  # 全部候选：训练页的基座下拉用这个
        "quants": quant_tags,
        "status": {
            "server": server_status(),
            "bridge": live_bridge_status(),
            "ollama": oll,
            "desk": desk_status(),
            "task": task_status(),
        },
        "index": index_status(),
        "corpus": corpus_status(),
        "sources": source_summary(),  # 训练素材三源（训练库 / 我说的话 / 直播历史）
        "source_kinds": [
            {"kind": k, "label": source_label[k], "hint": source_hint[k]}
            for k in source_kinds
        ],
        "emo_names": emo_names,
        "files": files,
        "paths": {
            "conf": conf_path,
            "modelfile": modelfile_path(),
            "bridge": bridge_py,
            "train": train_dir,
            "gguf": gguf_dir,
            "adapter": adapter_dir,
        },
    }


def selftest_all(*, parse_modelfile, live_bridge_parse, port_open):
    out = {}
    out["conf_parse"] = True
    try:
        parse_modelfile()
        out["modelfile_parse"] = True
    except Exception as e:
        out["modelfile_parse"] = str(e)
    try:
        live_bridge_parse()
        out["bridge_parse"] = True
    except Exception as e:
        out["bridge_parse"] = str(e)
    out["ollama"] = port_open(11434)
    out["server"] = port_open(12393)
    return out

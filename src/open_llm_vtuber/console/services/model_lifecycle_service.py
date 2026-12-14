"""模型生命周期：线上 Modelfile 组装、重建、预热与预热接口。

从 panel.py 的「模型重建 / 测试」段抽出，刻意不依赖 panel / panel_events：
- 配置读取、路径取值、人设拆分、当前档案、默认参数、参数归一、Modelfile 写入、
  日志、任务容器、忙闲判定、端口探测、进程创建、线程、时钟全部由调用方注入；
- 本模块只做判定与编排，不 import 任何面板代码，也不自行读真实配置、
  启动或停止任何真实进程、不联网。

关键行为（与旧 panel 逐字一致，勿改）：
- assemble：提示词取 ``character.persona_prompt``，拆分后 style 只来自旧哨兵尾巴；
  有 style 且有人设时用两段换行拼接，无人设时单用 style；参数以 DEFAULT_MF_PARAMS
  为底、用归一后的档案参数覆盖；写入后面向 ``model`` 通道记一条组装日志，
  返回 ``{"system", "style", "params"}``；
- rebuild：忙 / Ollama 未起时各返回固定文案；先组装、再 ``ollama stop``（60 秒），
  然后写 ``TASK["name"]="重建模型"``、``TASK["proc"]=Popen(...)``，用后台线程
  逐行转发日志，成功（returncode 0）时补一条「重启服务后完全生效」提示；
  返回 ``{"ok": True, "msg": "正在重建模型，看日志"}``；
- warm：模型名 ``model`` 优先、否则取 conf 的 ``model``；空则返回固定文案；
  keep_alive 缺省 -1；先查 /api/ps（5 秒），命中即返回 ``already`` 且 ms=0；
  否则 /api/chat 拉一次（900 秒），异常返回 ``类型: 消息``（截 160 字），
  成功返回毫秒耗时；
- warm_view：只把 body 里的 model 取出转发给 warm，成功 / 失败各记一条 ``live`` 日志，
  原样返回 warm 结果。
"""

OLLAMA_PORT = 11434
REBUILD_STOP_TIMEOUT = 60
WARM_PS_TIMEOUT = 5
WARM_CHAT_TIMEOUT = 900


def assemble_modelfile(
    *,
    load_conf,
    get_path,
    conf_fields,
    split_persona,
    active_chara,
    default_params,
    num_params,
    coerce_param,
    write_modelfile,
    log,
):
    """线上 Modelfile = 角色页的提示词 + 采样参数。

    这个文件是派生物：两个页签都不直接写它，只有重建线上模型前现组装一次。
    v8 起「提示词」和「输出约束」合并成一个字段，所以这里不再从存档读输出约束；
    ``style`` 只可能来自旧 conf 里那两行哨兵分隔出来的尾巴（历史数据）。
    """
    raw = get_path(load_conf(), conf_fields["character.persona_prompt"], "") or ""
    persona, style_in_conf = split_persona(raw)
    chara = active_chara() or {}
    style = (style_in_conf or "").strip()
    # 裸跑看到的是给人读的 system，不要带哨兵标记（那只用于 conf 里分段存储）
    system = persona
    if style:
        system = (persona + "\n\n" + style).strip() if persona else style
    params = dict(default_params)
    # num_params 把值统一成了 float（为了比较），写进 Modelfile 前要还原成整数，
    # 否则 num_predict / num_ctx 会变成 120.0 这种形式
    params.update(
        {
            k: coerce_param(k, v)
            for k, v in num_params(chara.get("params") or {}).items()
        }
    )
    write_modelfile(system, params)
    log(
        "线上 Modelfile 已组装：系统提示词 %d 字 + 输出约束 %d 字 + %d 个采样参数"
        % (len(persona), len(style), len(params)),
        "model",
    )
    return {"system": system, "style": style, "params": params}


def rebuild_model(
    model_name,
    *,
    busy,
    task,
    port_open,
    assemble,
    exe,
    env,
    modelfile_path,
    log,
    subprocess,
    create_new_process_group,
    thread_factory,
    dirname,
):
    """卸载同名模型后按当前 Modelfile 重新 create，日志走后台线程转发。"""
    if busy():
        return {"ok": False, "msg": f"已有任务在跑：{task['name'] or '（未命名任务）'}"}
    if not port_open(OLLAMA_PORT):
        return {"ok": False, "msg": "Ollama 没在运行，先启动它"}
    # 先按两个库的当前内容重写 Modelfile，再 create —— 免得拿旧文件重建出旧人格
    assemble()
    # keep_alive=-1 时模型常驻，不卸载会用旧权重
    subprocess.run(
        [exe, "stop", model_name],
        env=env,
        capture_output=True,
        timeout=REBUILD_STOP_TIMEOUT,
    )
    log(f"已卸载 {model_name}，开始重建…", "model")
    task["name"] = "重建模型"
    task["proc"] = subprocess.Popen(
        [exe, "create", model_name, "-f", modelfile_path()],
        cwd=dirname(modelfile_path()),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        creationflags=create_new_process_group,
    )

    p = task["proc"]

    def pump():
        for line in p.stdout:
            log(line, "model")
        p.wait()
        log(f"重建结束 returncode={p.returncode}", "model")
        if p.returncode == 0:
            log("提示：服务里正在跑的对话仍用旧上下文，重启服务后完全生效", "model")

    thread_factory(target=pump, daemon=True).start()
    return {"ok": True, "msg": "正在重建模型，看日志"}


def llm_warm(model=None, keep_alive=None, *, read_conf, base, open_url, time_module):
    """把模型先搬进显存，省掉「第一条弹幕先愣 19 秒」。

    ``keep_alive`` 不传就跟随主服务（conf 里是 -1，永不卸载）：预热完 5 分钟就凉
    等于没热。已在显存里直接返回 ``already``，不重复占一次加载。
    """
    conf = read_conf()
    model = (model or conf.get("model") or "").strip()
    if not model:
        return {
            "ok": False,
            "msg": "不知道预热哪个模型（conf 里 ollama_llm.model 是空的）",
        }
    if keep_alive is None:
        keep_alive = -1

    try:
        ps = open_url(base + "/api/ps", timeout=WARM_PS_TIMEOUT)
        for m in ps.get("models") or []:
            if model in ((m.get("name") or ""), (m.get("model") or "")):
                return {"ok": True, "already": True, "model": model, "ms": 0}
    except Exception:  # noqa: BLE001  查不到就老实加载一遍
        pass

    body = {
        "model": model,
        "messages": [{"role": "user", "content": "在吗"}],
        "stream": False,
        "keep_alive": keep_alive,
        "options": {"num_predict": 1, "temperature": 0},
    }
    t0 = time_module.time()
    try:
        open_url(base + "/api/chat", body, timeout=WARM_CHAT_TIMEOUT)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "model": model, "msg": f"{type(e).__name__}: {e}"[:160]}
    return {
        "ok": True,
        "already": False,
        "model": model,
        "ms": int((time_module.time() - t0) * 1000),
    }


def llm_warm_view(body, *, warm, log):
    """接口：预热。上播后自动调一次，也可以手动点。"""
    want = str((body or {}).get("model") or "").strip() or None
    r = warm(model=want)
    if r.get("ok"):
        log(
            f"预热模型 {r.get('model')}："
            f"{'本来就在显存里' if r.get('already') else str(r.get('ms')) + 'ms'}",
            "live",
        )
    else:
        log(f"预热失败：{r.get('msg')}", "live")
    return r

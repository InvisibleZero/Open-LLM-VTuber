"""Ollama 运行态：模型列表、版本、进程名、状态、启停、卸载与预热。

从 panel.py 的 Ollama 管理段抽出，刻意不依赖 panel / panel_events：
- HTTP 打开、端口探测、PID 查询、进程启动时间、spawn / kill / sleep、
  时钟、日志、Ctl 容器、配置读取、模型列表与协议判定全部由调用方注入；
- 本模块只做判定与编排，不 import 任何面板代码，也不自行启动/停止进程。

关键行为（与旧 panel 逐字一致，勿改）：
- /api/ps 与 /api/version 固定 1.5 秒超时，任何异常都吞掉（分别返回 [] / None）；
- proc_name 用 tasklist CSV 首列，8 秒超时，非 CSV 或异常都返回 None；
- status 固定端口 11434：source 由「端口开着 + 监听 PID 是否等于自有进程」推出，
  只有外部进程才查 tasklist，models/protos/loaded 的调用顺序与旧字典一致；
- start 先拒已占用端口，再查 exe 是否存在，spawn 后最多 60 × 0.5 秒等端口、
  再最多 20 × 0.5 秒等 /api/version；
- stop 先停自有进程，再最多 3 轮按端口 PID 兜底；每轮 kill→log→sleep(0.8)，
  最后按端口是否还开着给文案；
- unload 逐个发 keep_alive=0（30 秒超时），任一失败立即返回；
- warm 空提示词 keep_alive=-1（180 秒超时），模型名回落到 conf 的 llm.model。
"""

OLLAMA_PORT = 11434
PS_TIMEOUT = 1.5
VERSION_TIMEOUT = 1.5
PROC_TIMEOUT = 8
START_POLLS = 60
READY_POLLS = 20
POLL_INTERVAL = 0.5
STOP_GRACE = 0.8
STOP_POLLS = 3
UNLOAD_TIMEOUT = 30
WARM_TIMEOUT = 180


def ps(*, base, open_url):
    """已加载进显存的模型。size 是实际占用，vram 是其中在显存里的部分。"""
    try:
        data = open_url(base + "/api/ps", timeout=PS_TIMEOUT)
    except Exception:
        return []
    out = []
    for m in data.get("models", []):
        size = int(m.get("size") or 0)
        vram = int(m.get("size_vram") or 0)
        out.append(
            {
                "name": m.get("name") or m.get("model") or "",
                "size": size,
                "vram": vram,
                "gpu_pct": round(100 * vram / size) if size else 0,
                "until": m.get("expires_at") or "",
                "family": (m.get("details") or {}).get("parameter_size") or "",
                "quant": (m.get("details") or {}).get("quantization_level") or "",
            }
        )
    return out


def version(*, base, open_url):
    try:
        return (open_url(base + "/api/version", timeout=VERSION_TIMEOUT) or {}).get(
            "version"
        )
    except Exception:
        return None


def proc_name(pid, *, run):
    try:
        out = run(
            ["tasklist", "/FI", f"PID eq {int(pid)}", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            timeout=PROC_TIMEOUT,
            errors="replace",
        ).stdout.strip()
        if out.startswith('"'):
            return out.split('","')[0].strip('"')
    except Exception:
        pass
    return None


def status(
    *,
    port_open,
    port_pid,
    ctl,
    proc_start_time,
    proc_name,
    models,
    version,
    ps,
    proto_flags,
    exe,
    models_dir,
    strftime,
    localtime,
):
    """Ollama 状态 —— 概览卡与 /api/ollama/status 的唯一数据源。"""
    running = port_open(OLLAMA_PORT)
    pid = port_pid(OLLAMA_PORT) if running else None
    managed = bool(ctl.ollama and ctl.ollama.poll() is None)
    # 面板进程还活着、且监听端口的正是它 → 归属面板
    mine = bool(managed and pid and pid == ctl.ollama.pid)
    if not running:
        source = "off"
    elif mine:
        source = "panel"
    else:
        source = "external"
    started = proc_start_time(pid) if running else None
    loaded_models = models() if running else []
    return {
        "running": running,
        "pid": pid,
        "port": OLLAMA_PORT,
        "source": source,
        "managed": managed,
        "proc": proc_name(pid)
        if (running and not mine)
        else ("ollama.exe" if mine else None),
        "started": round(started, 0) if started else None,
        "started_at": strftime("%H:%M", localtime(started)) if started else None,
        "version": version() if running else None,
        "models": loaded_models,
        "protos": proto_flags(loaded_models),
        "loaded": ps() if running else [],
        "exe": exe,
        "models_dir": models_dir,
    }


def start(
    *, port_open, status, exists, exe, ai_root, ctl, spawn, sleep, version, log, dirname
):
    if port_open(OLLAMA_PORT):
        st = status()
        who = (
            "本面板托管的"
            if st["source"] == "panel"
            else "已存在的（托盘程序 / 上次会话）"
        )
        return {"ok": False, "msg": f"11434 已被{who}进程占用，不用重复启动"}
    if not exists(exe):
        return {"ok": False, "msg": f"找不到 {exe}"}
    ctl.ollama = spawn([exe, "serve"], dirname(exe) or ai_root, "ollama", detached=True)
    for _ in range(START_POLLS):
        sleep(POLL_INTERVAL)
        if port_open(OLLAMA_PORT):
            # 端口开了不代表 API 就绪（首次启动还要初始化后端），等 /api/version 应答
            for _ in range(READY_POLLS):
                if version():
                    break
                sleep(POLL_INTERVAL)
            log("Ollama 已就绪（模型在第一次请求时才加载）", "ollama")
            return {"ok": True, "msg": "Ollama 已启动，模型在第一次对话时才加载"}
    return {"ok": True, "msg": "已启动，但端口还没就绪，看日志确认"}


def stop(*, port_open, port_pid, kill_tree, sleep, ctl, log):
    killed = set()
    if ctl.ollama and ctl.ollama.poll() is None:
        killed.add(ctl.ollama.pid)
        kill_tree(ctl.ollama.pid)
        ctl.ollama = None
        log("已停止 Ollama（本面板启动的进程）", "ollama")
    sleep(STOP_GRACE)
    for _ in range(STOP_POLLS):
        if not port_open(OLLAMA_PORT):
            break
        pid = port_pid(OLLAMA_PORT)
        if not pid or pid in killed:
            break
        killed.add(pid)
        kill_tree(pid)
        log(f"已停止占用 11434 的进程 PID={pid}", "ollama")
        sleep(STOP_GRACE)
    ok = not port_open(OLLAMA_PORT)
    return {
        "ok": True,
        "msg": "Ollama 已停止" if ok else "仍在运行，可能被托盘程序重新拉起",
    }


def unload(model=None, *, ps, base, open_url, log):
    """把模型从显存里踢出去（keep_alive=0），腾给 IndexTTS 用。"""
    loaded = ps()
    names = [model] if model else [m["name"] for m in loaded]
    if not names:
        return {"ok": False, "msg": "显存里没有加载中的模型"}
    done = []
    for n in names:
        try:
            open_url(
                base + "/api/generate",
                {"model": n, "keep_alive": 0},
                timeout=UNLOAD_TIMEOUT,
            )
            done.append(n)
        except Exception as e:
            return {"ok": False, "msg": f"{n} 卸载失败：{e}"}
    log(f"已卸载模型：{', '.join(done)}", "ollama")
    return {"ok": True, "msg": f"已卸载 {', '.join(done)}，显存已释放"}


def warm(model=None, *, state_conf, port_open, base, open_url, log, time_module):
    """空提示词预热：把模型提前加载进显存，第一条弹幕不用等。"""
    name = (model or "").strip() or (state_conf().get("llm.model") or "")
    if not name:
        return {"ok": False, "msg": "没指定模型"}
    if not port_open(OLLAMA_PORT):
        return {"ok": False, "msg": "Ollama 没启动"}
    t0 = time_module.time()
    try:
        open_url(
            base + "/api/generate",
            {"model": name, "prompt": "", "keep_alive": -1},
            timeout=WARM_TIMEOUT,
        )
    except Exception as e:
        return {"ok": False, "msg": f"预热失败：{e}"}
    log(f"已预热 {name}（{time_module.time() - t0:.1f}s）", "ollama")
    return {
        "ok": True,
        "msg": f"{name} 已加载进显存，用时 {time_module.time() - t0:.1f}s",
    }

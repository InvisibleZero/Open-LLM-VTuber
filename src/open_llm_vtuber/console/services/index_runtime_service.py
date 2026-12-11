# -*- coding: utf-8 -*-
"""IndexTTS-2 运行态：健康探针、进程启动时间、音频时长、状态汇总与启停。

从 panel.py 的 IndexTTS 运行态域抽出，刻意不依赖 panel / panel_events：
- 端口探测、HTTP 打开、进程查询、spawn / kill / sleep、日志、Ctl 容器、
  conf 读取与字段表全部由调用方注入；
- 本模块只做判定与编排，不 import 任何面板代码，也不自行启动/停止进程。

关键行为（与旧 panel 逐字一致，勿改）：
- 健康探针固定打 127.0.0.1:{port}/health，默认超时 1.5 秒，任何异常都吞掉返回 None；
- proc_start_time 只在 pid 为真时调 kernel32（PROCESS_QUERY_LIMITED_INFORMATION），
  FILETIME 换算 unix 后再关句柄，任何失败返回 None；
- wav_duration 用 wave 读帧数 / 采样率，四舍五入两位，读不了返回 None；
- index_status 只在端口开着时探健康；ready 看 health.ok，loading = running and not ready；
  voices 与 conf_speaker 的读取顺序保持旧字典字面量的求值顺序；
- start_index 先拒占用端口，再依次查 venv 与 tts_server.py，最后 spawn；
- stop_index 先停自有进程，再最多 3 轮按端口 PID 兜底；每轮 kill→log→sleep(0.8)，
  最后按端口是否还开着给文案。
"""

DEFAULT_HEALTH_TIMEOUT = 1.5
STOP_GRACE = 0.8
STOP_POLLS = 3


def health(*, port, open_url, timeout=DEFAULT_HEALTH_TIMEOUT):
    """探一次 IndexTTS 健康接口；服务没起或返回异常时都当成「还没好」。"""
    try:
        return open_url(f"http://127.0.0.1:{port}/health", timeout=timeout)
    except Exception:
        return None


def proc_start_time(pid, *, win_dll=None):
    """进程启动的 unix 时间戳（ctypes，比 powershell 快且不用装 psutil）。

    win_dll 是给测试留的注入点：默认仍用 ctypes.WinDLL，平台调用不变。
    """
    if not pid:
        return None
    try:
        import ctypes
        from ctypes import wintypes

        loader = ctypes.WinDLL if win_dll is None else win_dll
        k32 = loader("kernel32", use_last_error=True)
        h = k32.OpenProcess(0x1000, False, int(pid))   # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return None
        try:
            c, e, k, u = (wintypes.FILETIME() for _ in range(4))
            ok = k32.GetProcessTimes(h, ctypes.byref(c), ctypes.byref(e),
                                     ctypes.byref(k), ctypes.byref(u))
            if not ok:
                return None
            ticks = (c.dwHighDateTime << 32) | c.dwLowDateTime
            return ticks / 1e7 - 11644473600      # FILETIME -> unix
        finally:
            k32.CloseHandle(h)
    except Exception:
        return None


def wav_duration(path, *, wave_open=None):
    try:
        opener = wave_open
        if opener is None:
            import wave
            opener = wave.open
        with opener(path, "rb") as w:
            return round(w.getnframes() / max(w.getframerate(), 1), 2)
    except Exception:
        return None


def status(*, port, port_open, health, list_voices,
           get_path, load_conf, conf_fields):
    """语音页 / 概览卡要的 TTS 状态。

    2026-10-21 清掉四个没人读的字段：`voice_dir` / `pack_dir` / `venv` / `alive`
    都只是「地址和目录」的重复，前端一个都没引用；`last_any` / `last_vtuber`
    （服务端上报的最近一次合成）同样零引用 —— 真正的归属展示走 conf_speaker。
    """
    running = port_open(port)
    h = health() if running else None
    ready = bool(h and h.get("ok"))
    return {
        "running": running,
        "ready": ready,
        "loading": running and not ready,
        "port": port,
        "device": (h or {}).get("device"),
        "load_time": (h or {}).get("load_time"),
        # 加载完服务会自己跑一次热身。首次推理比之后慢 20 秒左右，这段状态必须
        # 让界面看得见，否则「就绪」二字会骗人（点了才发现要等半分钟）。
        "warm": (h or {}).get("warm") or {},
        "calls": (h or {}).get("calls", 0),
        "voices": list_voices(),
        # 当前线上音色（conf 里的值），概览「线上音色」那行和语音页的对照都用它
        "conf_speaker": get_path(
            load_conf(), conf_fields["index.speaker"], "") or "",
        # 以前这里还带一份主服务的 server_probe()，只为让概览「重启主服务」按钮
        # 拿 stale 标提示语。主服务状态归 status.server（/api/state 里已有），
        # IndexTTS 的接口只回 IndexTTS 的事（2026-10-22）。
    }


def start(*, port, port_open, exists, index_py, index_server,
          index_tts_dir, spawn, ctl):
    if port_open(port):
        return {"ok": False, "msg": f"{port} 端口已被占用，服务可能已经在跑"}
    if not exists(index_py):
        return {"ok": False, "msg": f"找不到 IndexTTS 的 venv：{index_py}"}
    if not exists(index_server):
        return {"ok": False, "msg": f"找不到 {index_server}"}
    ctl.index = spawn([index_py, index_server, "--port", str(port)],
                      index_tts_dir, "indextts")
    # 加载约 15 秒，之后服务会自己再跑一次热身（约 20 秒）把首次推理的一次性
    # 开销吃掉。这段时间界面上是「预热中」，点合成会被拦住，别让人白等半分钟。
    return {"ok": True, "msg": "正在加载 IndexTTS-2，约 15 秒后端口就绪、再约 20 秒热身完成"}


def stop(*, port, port_open, port_pid, kill_tree, sleep, ctl, log):
    killed = set()
    if ctl.index and ctl.index.poll() is None:
        killed.add(ctl.index.pid)
        kill_tree(ctl.index.pid)
        ctl.index = None
        log("已停止 IndexTTS-2（本面板启动的进程）", "indextts")
    sleep(STOP_GRACE)
    # 兜底：面板记的 pid 不一定就是真正监听端口的那个
    # （比如之前从 bat / 别处拉起过，端口被另一个进程占着）
    for _ in range(STOP_POLLS):
        if not port_open(port):
            break
        pid = port_pid(port)
        if not pid or pid in killed:
            break
        killed.add(pid)
        kill_tree(pid)
        log(f"已停止占用 {port} 的进程 PID={pid}", "indextts")
        sleep(STOP_GRACE)
    ok = not port_open(port)
    return {"ok": True,
            "msg": "已停止 IndexTTS-2" if ok else "仍在运行，可能被别的进程拉起"}

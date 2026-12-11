# -*- coding: utf-8 -*-
"""主服务（run_server.py，12393）的运行时：状态汇总、启动与停止。

从 panel.py 的主服务运行时域抽出，刻意不依赖 panel / panel_events：
- 端口探测、PID 查询、启动时间、conf 路径与 mtime、spawn、kill、sleep、
  日志、Ctl 容器全部由调用方注入；
- 本模块只做判定与编排，不 import 任何面板代码，也不自行启动/停止进程。

关键行为（与旧 panel 逐字一致，勿改）：
- running 只看 12393 端口，不看 PID：PID 偶尔拿不到，端口开着就是能连；
  没开时不查 PID，也不再判启动时间；
- stale 容差 5 秒：进程刚起来那几秒自己会写一次 conf，别当成用户改动；
- 时间展示仍是本地时区的 %H:%M，没有启动时间 / conf 时间就不展示；
- start 先拒绝已占用的端口，再 spawn，最多等 80 × 0.5 秒（40 秒）；
- stop 先停自有进程，否则按端口 PID 停外部进程；无论哪条分支都 sleep(1)，
  最后再按端口是否还开着给文案。
"""

MAIN_PORT = 12393
WAIT_POLLS = 80
WAIT_INTERVAL = 0.5
STALE_TOLERANCE = 5
STOP_GRACE = 1


def status(*, port_open, port_pid, proc_start_time, conf, getmtime,
           strftime, localtime):
    """主服务状态 —— 概览「运行状态」卡的唯一数据源。

    以前这里只有 running/pid/port，更全的探测塞在 `/api/index/status` 的
    返回里，导致「重启主服务」按钮的提示语要去 IndexTTS 的接口拿主服务数据。
    2026-10-22 合并：这里给全，index_status 不再代发。
    """
    running = port_open(MAIN_PORT)
    pid = port_pid(MAIN_PORT) if running else None
    started = proc_start_time(pid)
    try:
        conf_mtime = getmtime(conf)
    except OSError:
        conf_mtime = None
    stale = bool(
        started and conf_mtime and conf_mtime > started + STALE_TOLERANCE)
    return {
        "running": running,
        "pid": pid,
        "port": MAIN_PORT,
        "started": round(started, 0) if started else None,
        "started_at":
            strftime("%H:%M", localtime(started)) if started else None,
        "conf_changed_at":
            strftime("%H:%M", localtime(conf_mtime)) if conf_mtime else None,
        "stale": stale,
    }


def start(*, port_open, spawn, sleep, ctl, root, uv_exe):
    if port_open(MAIN_PORT):
        return {"ok": False, "msg": "12393 已在运行，先停止再启动"}
    ctl.server = spawn([uv_exe, "run", "run_server.py"], root, "server")
    # 等端口起来（最多 40 秒）
    for _ in range(WAIT_POLLS):
        sleep(WAIT_INTERVAL)
        if port_open(MAIN_PORT):
            return {"ok": True, "msg": "服务已启动 http://localhost:12393"}
    return {"ok": True, "msg": "已启动，但端口还没就绪，看日志确认"}


def stop(*, port_pid, kill_tree, sleep, port_open, ctl, log):
    if ctl.server and ctl.server.poll() is None:
        kill_tree(ctl.server.pid)
        ctl.server = None
        log("已停止服务（本面板启动的进程）", "server")
    else:
        pid = port_pid(MAIN_PORT)
        if pid:
            kill_tree(pid)
            log(f"已停止占用 12393 的进程 PID={pid}", "server")
    sleep(STOP_GRACE)
    return {"ok": True,
            "msg": "已停止" if not port_open(MAIN_PORT)
            else "仍在运行，可能被别的进程拉起"}

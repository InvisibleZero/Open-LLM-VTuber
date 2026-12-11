# -*- coding: utf-8 -*-
"""弹幕桥 live_bridge.py 的运行时：pid 心跳、状态汇总、启动与停止。

从 panel.py 的 live_bridge 运行时域抽出，刻意不依赖 panel / panel_events：
- pid 路径与新鲜阈值、Ctl 容器、端口探测、conf 读取、spawn、kill、log、
  os.remove 全部由调用方注入；
- 本模块只做判定与编排，不 import 任何面板代码，也不自行启动进程。

关键行为（与旧 panel 逐字一致，勿改）：
- pid 文件靠 mtime 判活，不按 PID 查进程；过期、缺失、坏内容一律 (0, False)；
- running 只看自己手里的 bridge_proc，poll() 为 None 才算活着；
- status 的 own/external/running/dirty 组合与 pid 取值保持不变；
- start 先查是否在跑、端口 12393、直播间号，再 spawn 并清 dirty；
- stop 先停自有进程，否则按 pid 文件停外部进程；停成功后才删 pid 文件，
  删除失败（OSError）不影响「已停止」的返回。
"""

import os
import re
import time

MAIN_PORT = 12393


def _read_pid(path):
    with open(path, encoding="utf-8") as f:
        return int((f.read() or "0").strip() or 0)


def pid_file(pid_path, fresh, *, now=None, getmtime=None, read_pid=None):
    """读 pid 文件，返回 (进程号, 还在喘气吗)。

    桥每 30 秒摸一次文件时间戳，所以「时间戳新鲜」就等于它还活着。
    不用「按 PID 查进程」是因为被强杀时不删文件，PID 也可能被复用；
    而时间戳自己会过期，天然不会认错。
    """
    now_fn = time.time if now is None else now
    mtime_fn = os.path.getmtime if getmtime is None else getmtime
    read_fn = _read_pid if read_pid is None else read_pid
    try:
        if now_fn() - mtime_fn(pid_path) > fresh:
            return 0, False
        pid = read_fn(pid_path)
        return pid, pid > 0
    except (OSError, ValueError):
        return 0, False


def running(ctl):
    return bool(ctl.bridge_proc and ctl.bridge_proc.poll() is None)


def status(*, running, pid_file, ctl):
    """一份完整状态，给 /api/state 和前端共用。

    running  有没有桥在跑（自己起的 + 外面起的都算）
    own      这次面板起的，句柄在手，停起来最干脆
    external 靠 pid 文件认出来的，也能停，只是不归这次启动管
    dirty    参数存了但桥还在跑旧值 —— 界面必须提醒重启，否则「改了没生效」
    """
    own = running()
    pid, alive = pid_file()
    ext = (not own) and alive
    return {
        "running": own or ext,
        "own": own,
        "external": ext,
        "pid": (ctl.bridge_proc.pid if own else (pid if ext else 0)),
        "dirty": bool(ctl.bridge_dirty) and (own or ext),
    }


def start(*, status, port_open, load_conf, get_path, conf_fields,
          spawn, ctl, root, uv_exe, log):
    log("live.bridge.start")
    if status()["running"]:
        return {"ok": False, "msg": "弹幕桥已经在跑了"}
    if not port_open(MAIN_PORT):
        return {"ok": False, "msg": "主服务没启动，弹幕桥连不上"}
    # 没填直播间号时桥起来也会立刻自己退出。以前这里直接回「已启动」，
    # 用户看着绿灯几秒后自己灭，只能去翻日志找原因 —— 挡在门口更省事。
    try:
        rooms = get_path(load_conf(), conf_fields["live.room_ids"], [])
    except Exception:              # noqa: BLE001
        rooms = []
    if isinstance(rooms, str):
        rooms = re.split(r"[,，\s]+", rooms)
    if not [r for r in (rooms or []) if str(r).strip()]:
        return {"ok": False, "msg": "还没填直播间号，先到「直播间」页填上再启动"}
    ctl.bridge_proc = spawn(
        [uv_exe, "run", "python", "scripts/live_bridge.py"], root, "bridge")
    ctl.bridge_dirty = False       # 新起的进程读的就是刚存进去的值
    return {"ok": True, "msg": "弹幕桥已启动"}


def stop(*, running, pid_file, kill_tree, ctl, log, remove, pid_path):
    log("live.bridge.stop")
    stopped = False
    if running():
        kill_tree(ctl.bridge_proc.pid)
        ctl.bridge_proc = None
        stopped = True
    else:
        pid, alive = pid_file()
        if alive:
            log(f"停止外部启动的弹幕桥（进程 {pid}）", "bridge")
            kill_tree(pid)
            stopped = True
    if not stopped:
        return {"ok": False, "msg": "弹幕桥没在运行"}
    try:
        remove(pid_path)           # 留着新鲜时间戳会让下一次误判成「还在跑」
    except OSError:
        pass
    log("已停止弹幕桥", "bridge")
    return {"ok": True, "msg": "已停止"}

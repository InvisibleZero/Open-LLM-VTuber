"""进程与端口基础操作：端口探测、PID 查询、进程树结束、子进程拉起。

从 panel.py 的进程管理域抽出，刻意不依赖 panel / panel_events：
- socket 类、subprocess.run / Popen、线程工厂、日志、环境变量与
  creationflags 全部由调用方注入；
- 本模块只做系统调用与输出泵，不 import 面板代码，也不自行决定启动哪些服务。

关键行为（与旧 panel 逐字一致，勿改）：
- ``port_open`` 只看 ``connect_ex`` 是否为 0，超时值原样透传；
- ``port_pid`` 用 Windows ``netstat -ano``，只认 ``":端口 "`` + LISTENING 行，
  PID 取该行最后一列；命令失败返回 None；
- ``kill_tree`` 固定 ``taskkill /F /T /PID``，20 秒超时；
- ``spawn`` 先写一行 ``$ 命令 (cwd=...)``，默认只加新进程组，
  detached 时再叠加 DETACHED_PROCESS；stdout / stderr 合流由后台线程泵出，
  进程结束后再写一行退出码。
"""

import socket
import subprocess


def port_open(port, host="127.0.0.1", timeout=0.5, *, socket_cls=socket.socket):
    with socket_cls(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        return s.connect_ex((host, port)) == 0


def port_pid(port, *, run=subprocess.run):
    """找出监听指定端口的进程 PID（Windows netstat）。"""
    try:
        out = run(
            ["netstat", "-ano"],
            capture_output=True,
            text=True,
            timeout=10,
            errors="replace",
        ).stdout
    except Exception:
        return None
    for line in out.splitlines():
        if f":{port} " in line and "LISTENING" in line:
            parts = line.split()
            if parts:
                try:
                    return int(parts[-1])
                except ValueError:
                    pass
    return None


def kill_tree(pid, *, run=subprocess.run):
    run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True, timeout=20)


def spawn(
    cmd,
    cwd,
    tag,
    detached=False,
    *,
    log,
    base_env,
    popen,
    thread_factory,
    new_process_group,
    detached_process,
):
    """拉起子进程并把 stdout / stderr 泵进日志。"""
    log(f"$ {' '.join(cmd)}  (cwd={cwd})", tag)
    flags = new_process_group
    if detached:
        flags |= detached_process
    p = popen(
        cmd,
        cwd=cwd,
        env=base_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        creationflags=flags,
    )

    def pump():
        for line in p.stdout:
            log(line, tag)
        p.wait()
        log(f"[进程退出] returncode={p.returncode}", tag)

    thread_factory(target=pump, daemon=True).start()
    return p

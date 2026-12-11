# -*- coding: utf-8 -*-
"""panel 主服务运行时（状态 / 启动 / 停止）特征测试。

先对旧 panel.server_status / start_server / stop_server 跑通并记录基线，
再迁移到 console/services/server_runtime_service.py；同一批用例保持通过，证明：
- running 仍按 12393 端口判断，pid 仍由 port_pid 提供，不按 PID 推 running；
- 启动时间容差仍是 5 秒（conf 在进程启动后 5 秒内写入不算用户改动）；
- 状态返回的键、取值与 %H:%M 时间格式逐字不变；
- start 的拒绝文案、spawn 参数、80 次 × 0.5 秒等待与两条返回文案不变；
- stop 的自有 / 外部进程分支、kill→log→sleep→port_open 顺序与最终文案不变；
- panel 仍是 CONF、port_open、port_pid、proc_start_time、_spawn、kill_tree、
  time.sleep、log、Ctl、ROOT、UV_EXE 的替换点；
- 服务不反向 import panel / panel_events，依赖全部由调用方注入。

所有端口探测、进程句柄、spawn、kill、sleep 全部假实现，CONF 落 tmp_path；
不联网、不启动或停止任何真实进程、不读写真实日志。
"""

import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import panel  # noqa: E402

# 固定的假进程启动时间，让 started / started_at / stale 可精确断言。
EPOCH = 1_700_000_000.0


class FakeProc:
    def __init__(self, pid, returncode=None):
        self.pid = pid
        self._returncode = returncode

    def poll(self):
        return self._returncode


def _fresh_ctl():
    """每个用例一份新的 Ctl 类，避免类属性在用例之间残留。"""
    return type("FakeCtl", (), {"server": None})


class Port:
    """可编排返回值的 port_open：先按喂进去的序列返回，耗尽后返回 default。"""

    def __init__(self, events):
        self.calls = []
        self.values = []
        self.default = False
        self._events = events

    def feed(self, *values):
        self.values.extend(values)

    def __call__(self, port, host="127.0.0.1", timeout=0.5):
        self.calls.append(port)
        self._events.append(("port", port))
        if self.values:
            return self.values.pop(0)
        return self.default


@pytest.fixture
def env(tmp_path, monkeypatch):
    """把三个函数用到的依赖全部换成 tmp_path / 记录器。"""
    conf = tmp_path / "conf.yaml"
    events = []
    port = Port(events)
    state = {
        "conf": conf,
        "port": port,
        "events": events,
        "pid_calls": [],
        "start_calls": [],
        "spawns": [],
        "kills": [],
        "sleeps": [],
        "logs": [],
        "procs": {"pid": 4321, "started": EPOCH, "spawn_pid": 4321},
    }

    def fake_port_pid(p):
        state["pid_calls"].append(p)
        return state["procs"]["pid"]

    def fake_proc_start_time(pid):
        state["start_calls"].append(pid)
        if pid is None:
            return None
        return state["procs"]["started"]

    def fake_spawn(cmd, cwd, tag, detached=False):
        state["spawns"].append({"cmd": cmd, "cwd": cwd, "tag": tag,
                                "detached": detached})
        events.append(("spawn", tag))
        return FakeProc(state["procs"]["spawn_pid"])

    def fake_kill_tree(pid):
        state["kills"].append(pid)
        events.append(("kill", pid))

    def fake_sleep(seconds):
        state["sleeps"].append(seconds)
        events.append(("sleep", seconds))

    def fake_log(text, tag="panel"):
        state["logs"].append((tag, text))
        events.append(("log", tag, text))
        return str(text).rstrip("\n")

    monkeypatch.setattr(panel, "CONF", str(conf))
    monkeypatch.setattr(panel, "port_open", port)
    monkeypatch.setattr(panel, "port_pid", fake_port_pid)
    monkeypatch.setattr(panel, "proc_start_time", fake_proc_start_time)
    monkeypatch.setattr(panel, "_spawn", fake_spawn)
    monkeypatch.setattr(panel, "kill_tree", fake_kill_tree)
    monkeypatch.setattr(panel.time, "sleep", fake_sleep)
    monkeypatch.setattr(panel, "log", fake_log)
    monkeypatch.setattr(panel, "Ctl", _fresh_ctl())

    def write_conf(mtime=None):
        conf.write_text("x: 1\n", encoding="utf-8")
        if mtime is not None:
            import os

            os.utime(conf, (mtime, mtime))
        return conf

    state["write_conf"] = write_conf
    state["ctl"] = panel.Ctl
    return state


def _hhmm(ts):
    return time.strftime("%H:%M", time.localtime(ts))


# ---------------------------------------------------------------- server_status

def test_status_not_running(env):
    out = panel.server_status()
    assert out == {
        "running": False, "pid": None, "port": 12393,
        "started": None, "started_at": None,
        "conf_changed_at": None, "stale": False,
    }
    assert env["port"].calls == [12393]
    assert env["pid_calls"] == []          # 没开就不查 PID
    assert env["start_calls"] == [None]    # 仍会调一次，传 None


def test_status_running_fresh_conf(env):
    env["write_conf"](EPOCH + 2)
    env["port"].default = True
    out = panel.server_status()
    assert out == {
        "running": True, "pid": 4321, "port": 12393,
        "started": EPOCH,
        "started_at": _hhmm(EPOCH),
        "conf_changed_at": _hhmm(EPOCH + 2),
        "stale": False,
    }
    assert env["port"].calls == [12393]
    assert env["pid_calls"] == [12393]
    assert env["start_calls"] == [4321]


@pytest.mark.parametrize("offset,stale", [(2, False), (9, True), (3600, True)])
def test_status_stale_uses_five_second_tolerance(env, offset, stale):
    env["write_conf"](EPOCH + offset)
    env["port"].default = True
    assert panel.server_status()["stale"] is stale


def test_status_running_without_pid(env):
    env["port"].default = True
    env["procs"]["pid"] = None
    env["procs"]["started"] = None
    env["write_conf"](EPOCH + 3600)
    out = panel.server_status()
    assert out["running"] is True
    assert out["pid"] is None
    assert out["started"] is None
    assert out["started_at"] is None
    assert out["stale"] is False           # 没启动时间就不判 stale
    assert env["start_calls"] == [None]


def test_status_missing_conf(env):
    env["port"].default = True
    out = panel.server_status()
    assert out["conf_changed_at"] is None
    assert out["stale"] is False


def test_status_conf_getmtime_oserror(env, monkeypatch):
    env["port"].default = True

    def boom(_):
        raise OSError("gone")

    monkeypatch.setattr(panel.os.path, "getmtime", boom)
    out = panel.server_status()
    assert out["conf_changed_at"] is None
    assert out["stale"] is False


def test_status_zero_start_time_treated_as_missing(env):
    env["write_conf"](EPOCH + 3600)
    env["port"].default = True
    env["procs"]["started"] = 0
    out = panel.server_status()
    assert out["started"] is None
    assert out["started_at"] is None
    assert out["stale"] is False


# ---------------------------------------------------------------- start_server

def test_start_refuses_when_port_already_open(env):
    env["port"].default = True
    assert panel.start_server() == {
        "ok": False, "msg": "12393 已在运行，先停止再启动"}
    assert env["port"].calls == [12393]
    assert env["sleeps"] == []
    assert env["spawns"] == []


def test_start_spawns_with_expected_args_and_waits(env):
    env["port"].feed(False, True)
    out = panel.start_server()
    assert out == {"ok": True, "msg": "服务已启动 http://localhost:12393"}
    assert env["spawns"] == [{
        "cmd": [panel.UV_EXE, "run", "run_server.py"],
        "cwd": panel.ROOT,
        "tag": "server",
        "detached": False,
    }]
    assert env["ctl"].server.pid == env["procs"]["spawn_pid"]
    assert env["sleeps"] == [0.5]
    assert env["events"] == [
        ("port", 12393), ("spawn", "server"),
        ("sleep", 0.5), ("port", 12393),
    ]


def test_start_waits_until_port_ready(env):
    env["port"].feed(False, False, False, True)
    out = panel.start_server()
    assert out == {"ok": True, "msg": "服务已启动 http://localhost:12393"}
    assert env["sleeps"] == [0.5, 0.5, 0.5]
    assert env["port"].calls == [12393] * 4


def test_start_times_out_after_eighty_polls(env):
    out = panel.start_server()
    assert out == {"ok": True, "msg": "已启动，但端口还没就绪，看日志确认"}
    assert env["sleeps"] == [0.5] * 80
    assert env["port"].calls == [12393] * 81     # 先查一次 + 每轮一次
    assert len(env["spawns"]) == 1
    assert env["ctl"].server.pid == env["procs"]["spawn_pid"]


# ---------------------------------------------------------------- stop_server

def test_stop_own_proc_kills_and_clears(env):
    env["ctl"].server = FakeProc(111, None)
    env["port"].feed(False)
    out = panel.stop_server()
    assert out == {"ok": True, "msg": "已停止"}
    assert env["kills"] == [111]
    assert env["ctl"].server is None
    assert env["logs"] == [("server", "已停止服务（本面板启动的进程）")]
    assert env["pid_calls"] == []
    assert env["events"] == [
        ("kill", 111),
        ("log", "server", "已停止服务（本面板启动的进程）"),
        ("sleep", 1),
        ("port", 12393),
    ]


def test_stop_own_proc_port_still_open(env):
    env["ctl"].server = FakeProc(111, None)
    env["port"].feed(True)
    assert panel.stop_server() == {
        "ok": True, "msg": "仍在运行，可能被别的进程拉起"}
    assert env["kills"] == [111]


def test_stop_exited_own_falls_back_to_port_pid(env):
    env["ctl"].server = FakeProc(111, 0)
    env["procs"]["pid"] = 222
    env["port"].feed(True)
    out = panel.stop_server()
    assert out == {"ok": True, "msg": "仍在运行，可能被别的进程拉起"}
    assert env["kills"] == [222]
    assert env["pid_calls"] == [12393]
    assert env["logs"] == [("server", "已停止占用 12393 的进程 PID=222")]
    assert env["ctl"].server is not None       # else 分支不清句柄
    assert env["events"] == [
        ("kill", 222),
        ("log", "server", "已停止占用 12393 的进程 PID=222"),
        ("sleep", 1),
        ("port", 12393),
    ]


def test_stop_external_pid_without_own_proc(env):
    env["procs"]["pid"] = 333
    env["port"].feed(False)
    out = panel.stop_server()
    assert out == {"ok": True, "msg": "已停止"}
    assert env["kills"] == [333]
    assert env["logs"] == [("server", "已停止占用 12393 的进程 PID=333")]


def test_stop_when_idle(env):
    env["procs"]["pid"] = None
    env["port"].feed(False)
    out = panel.stop_server()
    assert out == {"ok": True, "msg": "已停止"}
    assert env["kills"] == []
    assert env["logs"] == []
    assert env["sleeps"] == [1]
    assert env["port"].calls == [12393]


# ---------------------------------------------------------------- 服务独立测试

SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _service():
    """延迟导入服务，保证迁移前也能先跑 panel 基线用例。"""
    from open_llm_vtuber.console.services import server_runtime_service
    return server_runtime_service


def test_service_imports_without_panel_or_panel_events():
    code = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "import open_llm_vtuber.console.services.server_runtime_service as s\n"
        "assert 'panel' not in sys.modules, 'service 反向导入了 panel'\n"
        "assert 'panel_events' not in sys.modules, 'service 反向导入了 panel_events'\n"
        "assert s.MAIN_PORT == 12393\n"
    ) % str(SRC)
    subprocess.run([sys.executable, "-c", code], cwd=str(ROOT),
                   check=True, capture_output=True, text=True)


def test_service_status_full_payload():
    svc = _service()
    calls = {"ports": [], "pids": []}
    out = svc.status(
        port_open=lambda p: calls["ports"].append(p) or True,
        port_pid=lambda p: calls["pids"].append(p) or 111,
        proc_start_time=lambda pid: 1000.0,
        conf="C",
        getmtime=lambda _: 1002.0,
        strftime=lambda fmt, ts: f"{fmt}@{ts}",
        localtime=lambda ts: ts)
    assert calls == {"ports": [12393], "pids": [12393]}
    assert out == {
        "running": True, "pid": 111, "port": 12393,
        "started": 1000.0,
        "started_at": "%H:%M@1000.0",
        "conf_changed_at": "%H:%M@1002.0",
        "stale": False,
    }


def test_service_status_not_running_skips_pid():
    svc = _service()
    out = svc.status(
        port_open=lambda p: False,
        port_pid=lambda p: pytest.fail("没开不该查 PID"),
        proc_start_time=lambda pid: None,
        conf="C", getmtime=lambda _: 1002.0,
        strftime=lambda fmt, ts: f"{fmt}@{ts}", localtime=lambda ts: ts)
    assert out == {
        "running": False, "pid": None, "port": 12393,
        "started": None, "started_at": None,
        # conf 的 mtime 与旧实现一致：不管服务开没开都读
        "conf_changed_at": "%H:%M@1002.0", "stale": False,
    }


def test_service_status_stale_tolerance_and_conf_oserror():
    svc = _service()

    def status_with(mtime):
        return svc.status(
            port_open=lambda p: True, port_pid=lambda p: 1,
            proc_start_time=lambda pid: 1000.0, conf="C",
            getmtime=lambda _: mtime,
            strftime=lambda fmt, ts: "X", localtime=lambda ts: ts)

    assert status_with(1005.0)["stale"] is False
    assert status_with(1005.5)["stale"] is True

    def bad_getmtime(_):
        raise OSError("gone")

    out = svc.status(
        port_open=lambda p: True, port_pid=lambda p: 1,
        proc_start_time=lambda pid: 1000.0, conf="C",
        getmtime=bad_getmtime,
        strftime=lambda fmt, ts: "X", localtime=lambda ts: ts)
    assert out["conf_changed_at"] is None
    assert out["stale"] is False


def test_service_start_spawns_then_waits_for_port():
    svc = _service()
    ctl = _fresh_ctl()
    calls = {"ports": [], "sleeps": [], "spawns": []}
    seq = [False, False, True]

    def port_open(p):
        calls["ports"].append(p)
        return seq.pop(0)

    def spawn(cmd, cwd, tag, detached=False):
        calls["spawns"].append((cmd, cwd, tag, detached))
        return FakeProc(77)

    out = svc.start(port_open=port_open, spawn=spawn,
                    sleep=calls["sleeps"].append, ctl=ctl,
                    root="R", uv_exe="UV")
    assert out == {"ok": True, "msg": "服务已启动 http://localhost:12393"}
    assert calls["ports"] == [svc.MAIN_PORT] * 3
    assert calls["sleeps"] == [svc.WAIT_INTERVAL] * 2
    assert calls["spawns"] == [
        (["UV", "run", "run_server.py"], "R", "server", False)]
    assert ctl.server.pid == 77


def test_service_start_refuses_before_spawn():
    svc = _service()
    ctl = _fresh_ctl()
    spawned = []
    out = svc.start(
        port_open=lambda p: True,
        spawn=lambda *a, **k: spawned.append(a), sleep=lambda s: None,
        ctl=ctl, root="R", uv_exe="UV")
    assert out == {"ok": False, "msg": "12393 已在运行，先停止再启动"}
    assert spawned == []
    assert ctl.server is None


def test_service_start_times_out_after_eighty_polls():
    svc = _service()
    ctl = _fresh_ctl()
    sleeps = []
    out = svc.start(
        port_open=lambda p: False,
        spawn=lambda cmd, cwd, tag, detached=False: FakeProc(88),
        sleep=sleeps.append, ctl=ctl, root="R", uv_exe="UV")
    assert out == {"ok": True, "msg": "已启动，但端口还没就绪，看日志确认"}
    assert sleeps == [svc.WAIT_INTERVAL] * svc.WAIT_POLLS
    assert ctl.server.pid == 88


def test_service_stop_own_proc_kills_then_checks_port():
    svc = _service()
    ctl = _fresh_ctl()
    ctl.server = FakeProc(9)
    events = []

    def log(text, tag="panel"):
        events.append(("log", tag, text))

    out = svc.stop(
        port_pid=lambda p: events.append(("pid", p)),
        kill_tree=lambda pid: events.append(("kill", pid)),
        sleep=lambda s: events.append(("sleep", s)),
        port_open=lambda p: events.append(("port", p)) or False,
        ctl=ctl, log=log)
    assert out == {"ok": True, "msg": "已停止"}
    assert ctl.server is None
    assert events == [
        ("kill", 9),
        ("log", "server", "已停止服务（本面板启动的进程）"),
        ("sleep", 1),
        ("port", 12393),
    ]


def test_service_stop_external_pid_and_still_running():
    svc = _service()
    ctl = _fresh_ctl()
    killed, logs, sleeps = [], [], []
    out = svc.stop(
        port_pid=lambda p: 55, kill_tree=killed.append,
        sleep=sleeps.append, port_open=lambda p: True, ctl=ctl,
        log=lambda text, tag="panel": logs.append((tag, text)))
    assert out == {"ok": True, "msg": "仍在运行，可能被别的进程拉起"}
    assert killed == [55]
    assert logs == [("server", "已停止占用 12393 的进程 PID=55")]
    assert sleeps == [1]


def test_service_stop_idle_does_not_kill():
    svc = _service()
    ctl = _fresh_ctl()
    killed, logs, sleeps = [], [], []
    out = svc.stop(
        port_pid=lambda p: None, kill_tree=killed.append,
        sleep=sleeps.append, port_open=lambda p: False, ctl=ctl,
        log=lambda text, tag="panel": logs.append((tag, text)))
    assert out == {"ok": True, "msg": "已停止"}
    assert killed == [] and logs == []
    assert sleeps == [1]

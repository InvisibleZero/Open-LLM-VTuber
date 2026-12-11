# -*- coding: utf-8 -*-
"""panel 弹幕桥运行时（pid 心跳 / 状态 / 启停）特征测试。

先对旧 panel.live_bridge_pid_file / running / status / start / stop 跑通，
再迁移到 console/services/bridge_runtime_service.py；同一批用例保持通过，证明：
- pid 新鲜度、过期/坏 pid、自有/外部进程判定与返回结构逐字不变；
- start/stop 的拒绝文案、spawn 参数、kill/remove 调用与日志标签不变；
- panel 仍是 Ctl、BRIDGE_PID、BRIDGE_PID_FRESH、port_open、get_path、
  load_conf、CONF_FIELDS、_spawn、kill_tree、log、ROOT、UV_EXE、os.remove
  以及 live_bridge_status/running/pid_file 的替换点；
- 服务不反向 import panel / panel_events，依赖全部由调用方注入。

所有 pid 文件落 tmp_path；spawn/port_open/kill_tree/remove 全部换成假实现，
不启动真实进程、不碰端口、不读写真实 logs/bridge.pid。
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import panel  # noqa: E402


class FakeProc:
    def __init__(self, pid, returncode=None):
        self.pid = pid
        self._returncode = returncode

    def poll(self):
        return self._returncode


class FakeCtl:
    bridge_proc = None
    bridge_dirty = False


def _fresh_ctl():
    """每个用例一份新的 Ctl 类，避免类属性在用例之间残留。"""
    return type("FakeCtl", (), {"bridge_proc": None, "bridge_dirty": False})


@pytest.fixture
def env(tmp_path, monkeypatch):
    """把运行时依赖全部换成 tmp_path / 记录器。"""
    pid_path = tmp_path / "bridge.pid"
    state = {
        "pid_path": pid_path,
        "port": True,
        "ports": [],
        "rooms": [123],
        "spawns": [],
        "spawn_pid": 4321,
        "kills": [],
        "removes": [],
        "remove_exc": None,
        "logs": [],
    }

    def fake_port_open(port, host="127.0.0.1", timeout=0.5):
        state["ports"].append(port)
        return state["port"]

    def fake_load_conf():
        return {"live_config": {"bilibili_live": {"room_ids": state["rooms"]}}}

    def fake_spawn(cmd, cwd, tag, detached=False):
        state["spawns"].append({"cmd": cmd, "cwd": cwd, "tag": tag,
                                "detached": detached})
        return FakeProc(state["spawn_pid"])

    def fake_kill_tree(pid):
        state["kills"].append(pid)

    def fake_log(text, tag="panel"):
        state["logs"].append((tag, text))
        return str(text).rstrip("\n")

    def fake_remove(path):
        state["removes"].append(str(path))
        if state["remove_exc"] is not None:
            raise state["remove_exc"]

    monkeypatch.setattr(panel, "BRIDGE_PID", str(pid_path))
    monkeypatch.setattr(panel, "BRIDGE_PID_FRESH", 90)
    monkeypatch.setattr(panel, "Ctl", _fresh_ctl())
    monkeypatch.setattr(panel, "port_open", fake_port_open)
    monkeypatch.setattr(panel, "load_conf", fake_load_conf)
    monkeypatch.setattr(panel, "_spawn", fake_spawn)
    monkeypatch.setattr(panel, "kill_tree", fake_kill_tree)
    monkeypatch.setattr(panel, "log", fake_log)
    monkeypatch.setattr(panel.os, "remove", fake_remove)

    def write_pid(text, age=0):
        pid_path.write_text(text, encoding="utf-8")
        if age:
            stamp = __import__("time").time() - age
            os.utime(pid_path, (stamp, stamp))
        return pid_path

    def set_proc(pid=4321, returncode=None):
        panel.Ctl.bridge_proc = FakeProc(pid, returncode)
        return panel.Ctl.bridge_proc

    def configure(**kw):
        state.update(kw)
        return state

    state["write_pid"] = write_pid
    state["set_proc"] = set_proc
    state["configure"] = configure
    return state


# ---------------------------------------------------------------- pid 心跳

def test_pid_file_fresh_heartbeat(env):
    env["write_pid"]("1234\n")
    assert panel.live_bridge_pid_file() == (1234, True)


def test_pid_file_stale_heartbeat(env):
    env["write_pid"]("1234\n", age=200)
    assert panel.live_bridge_pid_file() == (0, False)


def test_pid_file_missing(env):
    assert panel.live_bridge_pid_file() == (0, False)


def test_pid_file_bad_content(env):
    env["write_pid"]("not-a-pid\n")
    assert panel.live_bridge_pid_file() == (0, False)


def test_pid_file_empty_content(env):
    env["write_pid"]("   \n")
    assert panel.live_bridge_pid_file() == (0, False)


def test_pid_file_zero_pid_not_alive(env):
    env["write_pid"]("0\n")
    assert panel.live_bridge_pid_file() == (0, False)


def test_pid_file_negative_pid_not_alive(env):
    env["write_pid"]("-5\n")
    assert panel.live_bridge_pid_file() == (-5, False)


def test_pid_file_reads_injected_path_only(env, tmp_path):
    env["write_pid"]("77\n")
    panel.live_bridge_pid_file()
    assert env["pid_path"].exists()
    assert env["pid_path"].parent == tmp_path


# ---------------------------------------------------------------- running

def test_running_without_proc(env):
    assert panel.live_bridge_running() is False


def test_running_with_live_proc(env):
    env["set_proc"](111, None)
    assert panel.live_bridge_running() is True


def test_running_with_exited_proc(env):
    env["set_proc"](111, 1)
    assert panel.live_bridge_running() is False


# ---------------------------------------------------------------- status

def test_status_own_proc(env):
    env["set_proc"](111, None)
    assert panel.live_bridge_status() == {
        "running": True, "own": True, "external": False, "pid": 111,
        "dirty": False,
    }


def test_status_own_proc_dirty(env):
    env["set_proc"](111, None)
    panel.Ctl.bridge_dirty = True
    assert panel.live_bridge_status()["dirty"] is True


def test_status_external_pid(env):
    env["write_pid"]("222\n")
    assert panel.live_bridge_status() == {
        "running": True, "own": False, "external": True, "pid": 222,
        "dirty": False,
    }


def test_status_external_dirty(env):
    env["write_pid"]("222\n")
    panel.Ctl.bridge_dirty = True
    assert panel.live_bridge_status()["dirty"] is True


def test_status_none(env):
    env["write_pid"]("222\n", age=200)
    panel.Ctl.bridge_dirty = True
    assert panel.live_bridge_status() == {
        "running": False, "own": False, "external": False, "pid": 0,
        "dirty": False,
    }


def test_status_exited_own_falls_back_to_external(env):
    env["set_proc"](111, 1)
    env["write_pid"]("222\n")
    out = panel.live_bridge_status()
    assert out["own"] is False and out["external"] is True
    assert out["pid"] == 222


# ---------------------------------------------------------------- start

def test_start_refuses_when_already_running(env):
    env["set_proc"](111, None)
    assert panel.live_bridge_start() == {"ok": False, "msg": "弹幕桥已经在跑了"}
    assert env["spawns"] == []
    assert env["ports"] == []


def test_start_refuses_when_port_closed(env):
    env["configure"](port=False)
    assert panel.live_bridge_start() == {
        "ok": False, "msg": "主服务没启动，弹幕桥连不上"}
    assert env["ports"] == [12393]
    assert env["spawns"] == []


@pytest.mark.parametrize("rooms", [None, [], ["  "], "", " , ，"])
def test_start_refuses_without_rooms(env, rooms):
    env["configure"](rooms=rooms)
    assert panel.live_bridge_start() == {
        "ok": False, "msg": "还没填直播间号，先到「直播间」页填上再启动"}
    assert env["spawns"] == []


def test_start_accepts_comma_string_rooms(env):
    env["configure"](rooms="123, 456")
    assert panel.live_bridge_start()["ok"] is True
    assert len(env["spawns"]) == 1


def test_start_spawns_bridge_with_expected_args(env):
    env["configure"](rooms=[123])
    panel.Ctl.bridge_dirty = True
    out = panel.live_bridge_start()
    assert out == {"ok": True, "msg": "弹幕桥已启动"}
    assert env["spawns"] == [{
        "cmd": [panel.UV_EXE, "run", "python", "scripts/live_bridge.py"],
        "cwd": panel.ROOT,
        "tag": "bridge",
        "detached": False,
    }]
    assert panel.Ctl.bridge_proc.pid == env["spawn_pid"]
    assert panel.Ctl.bridge_dirty is False


def test_start_logs_before_checks(env):
    env["set_proc"](111, None)
    panel.live_bridge_start()
    assert env["logs"][0] == ("panel", "live.bridge.start")


def test_start_load_conf_failure_refuses(env, monkeypatch):
    def boom():
        raise RuntimeError("conf 坏了")

    monkeypatch.setattr(panel, "load_conf", boom)
    assert panel.live_bridge_start() == {
        "ok": False, "msg": "还没填直播间号，先到「直播间」页填上再启动"}
    assert env["spawns"] == []


def test_start_uses_patched_status(env, monkeypatch):
    monkeypatch.setattr(panel, "live_bridge_status",
                        lambda: {"running": True})
    assert panel.live_bridge_start() == {"ok": False, "msg": "弹幕桥已经在跑了"}
    assert env["ports"] == []


# ---------------------------------------------------------------- stop

def test_stop_own_proc(env):
    proc = env["set_proc"](111, None)
    out = panel.live_bridge_stop()
    assert out == {"ok": True, "msg": "已停止"}
    assert env["kills"] == [111]
    assert panel.Ctl.bridge_proc is None
    assert env["removes"] == [str(env["pid_path"])]
    assert proc.pid == 111


def test_stop_external_pid(env):
    env["write_pid"]("555\n")
    out = panel.live_bridge_stop()
    assert out == {"ok": True, "msg": "已停止"}
    assert env["kills"] == [555]
    assert ("panel", "live.bridge.stop") in env["logs"]
    assert ("bridge", "停止外部启动的弹幕桥（进程 555）") in env["logs"]
    assert env["removes"] == [str(env["pid_path"])]


def test_stop_when_not_running(env):
    env["write_pid"]("555\n", age=200)
    assert panel.live_bridge_stop() == {"ok": False, "msg": "弹幕桥没在运行"}
    assert env["kills"] == []
    assert env["removes"] == []


def test_stop_ignores_remove_error(env):
    env["set_proc"](111, None)
    env["configure"](remove_exc=OSError("no such file"))
    assert panel.live_bridge_stop() == {"ok": True, "msg": "已停止"}
    assert env["kills"] == [111]
    assert panel.Ctl.bridge_proc is None


def test_stop_logs_and_uses_patched_running(env, monkeypatch):
    monkeypatch.setattr(panel, "live_bridge_running", lambda: False)
    env["write_pid"]("555\n", age=200)
    assert panel.live_bridge_stop() == {"ok": False, "msg": "弹幕桥没在运行"}
    assert env["logs"][0] == ("panel", "live.bridge.stop")


def test_stop_removes_only_injected_pid_file(env):
    env["set_proc"](111, None)
    panel.live_bridge_stop()
    assert env["removes"] == [str(env["pid_path"])]


# ---------------------------------------------------------------- 服务独立测试

SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _service():
    """延迟导入服务，保证迁移前也能先跑 panel 基线用例。"""
    from open_llm_vtuber.console.services import bridge_runtime_service
    return bridge_runtime_service


def test_service_imports_without_panel_or_panel_events():
    code = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "import open_llm_vtuber.console.services.bridge_runtime_service as b\n"
        "assert 'panel' not in sys.modules, 'service 反向导入了 panel'\n"
        "assert 'panel_events' not in sys.modules, 'service 反向导入了 panel_events'\n"
        "assert b.MAIN_PORT == 12393\n"
    ) % str(SRC)
    subprocess.run([sys.executable, "-c", code], cwd=str(ROOT),
                   check=True, capture_output=True, text=True)


def test_service_pid_file_fresh_and_stale(tmp_path):
    svc = _service()
    path = tmp_path / "bridge.pid"
    path.write_text("42\n", encoding="utf-8")
    assert svc.pid_file(str(path), 90, now=lambda: 1000.0,
                        getmtime=lambda _: 1000.0) == (42, True)
    assert svc.pid_file(str(path), 90, now=lambda: 1000.0,
                        getmtime=lambda _: 800.0) == (0, False)


def test_service_pid_file_bad_and_missing(tmp_path):
    svc = _service()
    path = tmp_path / "bridge.pid"
    path.write_text("oops\n", encoding="utf-8")
    assert svc.pid_file(str(path), 90) == (0, False)
    assert svc.pid_file(str(tmp_path / "nope.pid"), 90) == (0, False)


def test_service_pid_file_uses_injected_reader(tmp_path):
    svc = _service()
    assert svc.pid_file(
        str(tmp_path / "any.pid"), 90, now=lambda: 5.0,
        getmtime=lambda _: 5.0, read_pid=lambda _: 7) == (7, True)


def test_service_running_uses_ctl():
    svc = _service()
    ctl = _fresh_ctl()
    assert svc.running(ctl) is False
    ctl.bridge_proc = FakeProc(9, None)
    assert svc.running(ctl) is True
    ctl.bridge_proc = FakeProc(9, 0)
    assert svc.running(ctl) is False


def test_service_status_own_and_external():
    svc = _service()
    ctl = _fresh_ctl()
    ctl.bridge_proc = FakeProc(9, None)
    ctl.bridge_dirty = True
    own = svc.status(running=lambda: True, pid_file=lambda: (0, False), ctl=ctl)
    assert own == {"running": True, "own": True, "external": False,
                   "pid": 9, "dirty": True}
    ctl.bridge_proc = None
    ext = svc.status(running=lambda: False, pid_file=lambda: (55, True), ctl=ctl)
    assert ext == {"running": True, "own": False, "external": True,
                   "pid": 55, "dirty": True}


def test_service_start_spawns_and_resets_dirty():
    svc = _service()
    ctl = _fresh_ctl()
    ctl.bridge_dirty = True
    calls = {"spawn": [], "log": [], "ports": []}

    def spawn(cmd, cwd, tag, detached=False):
        calls["spawn"].append((cmd, cwd, tag, detached))
        return FakeProc(321)

    out = svc.start(
        status=lambda: {"running": False},
        port_open=lambda port: calls["ports"].append(port) or True,
        load_conf=lambda: {"live_config": {"bilibili_live": {"room_ids": [1]}}},
        get_path=lambda conf, path, default=None: conf["live_config"]["bilibili_live"]["room_ids"],
        conf_fields={"live.room_ids": "live_config.bilibili_live.room_ids"},
        spawn=spawn, ctl=ctl, root="R", uv_exe="UV",
        log=lambda text, tag="panel": calls["log"].append((tag, text)))
    assert out == {"ok": True, "msg": "弹幕桥已启动"}
    assert calls["ports"] == [svc.MAIN_PORT]
    assert calls["spawn"] == [(
        ["UV", "run", "python", "scripts/live_bridge.py"], "R", "bridge", False)]
    assert ctl.bridge_proc.pid == 321
    assert ctl.bridge_dirty is False
    assert calls["log"][0] == ("panel", "live.bridge.start")


def test_service_start_refuses_before_spawn():
    svc = _service()
    ctl = _fresh_ctl()
    spawned = []
    common = dict(
        spawn=lambda *a, **k: spawned.append(a), ctl=ctl, root="R",
        uv_exe="UV", log=lambda *a, **k: None,
        load_conf=lambda: {}, get_path=lambda *a, **k: [1],
        conf_fields={"live.room_ids": "x"})
    assert svc.start(status=lambda: {"running": True},
                     port_open=lambda p: True, **common) == {
        "ok": False, "msg": "弹幕桥已经在跑了"}
    assert svc.start(status=lambda: {"running": False},
                     port_open=lambda p: False, **common) == {
        "ok": False, "msg": "主服务没启动，弹幕桥连不上"}
    assert svc.start(status=lambda: {"running": False},
                     port_open=lambda p: True,
                     **{**common, "get_path": lambda *a, **k: []}) == {
        "ok": False, "msg": "还没填直播间号，先到「直播间」页填上再启动"}
    assert spawned == []


def test_service_stop_own_proc_calls_kill_and_remove():
    svc = _service()
    ctl = _fresh_ctl()
    ctl.bridge_proc = FakeProc(77)
    killed, removed, logs = [], [], []
    out = svc.stop(
        running=lambda: True, pid_file=lambda: (0, False),
        kill_tree=killed.append, ctl=ctl,
        log=lambda text, tag="panel": logs.append((tag, text)),
        remove=removed.append, pid_path="P")
    assert out == {"ok": True, "msg": "已停止"}
    assert killed == [77]
    assert removed == ["P"]
    assert ctl.bridge_proc is None
    assert logs[-1] == ("bridge", "已停止弹幕桥")


def test_service_stop_external_and_idle():
    svc = _service()
    ctl = _fresh_ctl()
    killed, removed, logs = [], [], []
    out = svc.stop(
        running=lambda: False, pid_file=lambda: (88, True),
        kill_tree=killed.append, ctl=ctl,
        log=lambda text, tag="panel": logs.append((tag, text)),
        remove=removed.append, pid_path="P")
    assert out == {"ok": True, "msg": "已停止"}
    assert killed == [88]
    assert ("bridge", "停止外部启动的弹幕桥（进程 88）") in logs
    out = svc.stop(
        running=lambda: False, pid_file=lambda: (0, False),
        kill_tree=killed.append, ctl=ctl,
        log=lambda *a, **k: None, remove=removed.append, pid_path="P")
    assert out == {"ok": False, "msg": "弹幕桥没在运行"}
    assert killed == [88]


def test_service_stop_ignores_remove_oserror():
    svc = _service()
    ctl = _fresh_ctl()
    ctl.bridge_proc = FakeProc(77)

    def bad_remove(_):
        raise OSError("gone")

    assert svc.stop(
        running=lambda: True, pid_file=lambda: (0, False),
        kill_tree=lambda pid: None, ctl=ctl,
        log=lambda *a, **k: None, remove=bad_remove,
        pid_path="P") == {"ok": True, "msg": "已停止"}

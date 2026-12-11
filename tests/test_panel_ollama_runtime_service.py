# -*- coding: utf-8 -*-
"""panel Ollama 运行态（状态 / 进程名 / 启停 / 卸载 / 预热）特征测试。

先对旧 panel.ollama_ps / ollama_version / ollama_proc_name / ollama_status /
start_ollama / stop_ollama / ollama_unload / ollama_warm 跑通并记录基线，
再迁移到 console/services/ollama_runtime_service.py；同一批用例保持通过，证明：
- /api/ps、/api/version 的 URL、1.5 秒超时、字段归一化与异常吞掉不变；
- proc_name 的 tasklist 参数、8 秒超时、CSV 首列解析与异常返回 None 不变；
- status 的端口固定 11434、source/mine 归属判定、字段键与调用顺序不变；
- start 的占用 / 缺文件拒绝文案、spawn 参数、60 × 0.5 秒与 20 × 0.5 秒轮询不变；
- stop 的自有 / 外部进程分支、kill→log→sleep 顺序、最多 3 轮与文案不变；
- unload 的 keep_alive=0、30 秒超时、逐个失败即返回与日志文案不变；
- warm 的 state_conf 兜底、keep_alive=-1、180 秒超时、耗时文案不变；
- panel 仍是 OLLAMA_BASE / OLLAMA_EXE / OLLAMA_MODELS、AI_ROOT、no_proxy_open、
  port_open、port_pid、proc_start_time、ollama_models/ps/version/status/proc_name、
  proto_flags、_spawn、kill_tree、log、state_conf、time 的替换点；
- 服务不反向 import panel / panel_events，依赖全部由调用方注入。

所有 HTTP、端口、进程、spawn、kill、sleep、时钟全部假实现；文件落 tmp_path；
不联网、不启动或停止任何真实 Ollama / 进程、不读写真实模型目录或日志。
"""

import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import panel  # noqa: E402

EPOCH = 1_700_000_000.0


class FakeProc:
    def __init__(self, pid, returncode=None):
        self.pid = pid
        self._returncode = returncode

    def poll(self):
        return self._returncode


def _fresh_ctl():
    """每个用例一份新的 Ctl 类，避免类属性在用例之间残留。"""
    return type("FakeCtl", (), {"ollama": None})


class Port:
    """可编排返回值的 port_open：先按喂进去的序列返回，耗尽后返回 default。"""

    def __init__(self, events=None):
        self.calls = []
        self.values = []
        self.default = False
        self._events = events

    def feed(self, *values):
        self.values.extend(values)
        return self

    def __call__(self, port, host="127.0.0.1", timeout=0.5):
        self.calls.append(port)
        if self._events is not None:
            self._events.append(("port", port))
        if self.values:
            return self.values.pop(0)
        return self.default


class Clock:
    def __init__(self, *values):
        self.values = list(values)
        self.default = values[-1] if values else 0.0
        self.calls = 0

    def time(self):
        self.calls += 1
        if self.values:
            return self.values.pop(0)
        return self.default


def _hhmm(ts):
    return time.strftime("%H:%M", time.localtime(ts))


# ---------------------------------------------------------------- ollama_ps

def test_ps_normalizes_loaded_models(monkeypatch):
    calls = []

    def fake_open(url, data=None, timeout=10, method=None):
        calls.append((url, timeout))
        return {"models": [
            {"name": "m1", "size": "100", "size_vram": "25",
             "expires_at": "t1",
             "details": {"parameter_size": "7B",
                         "quantization_level": "Q4_K_M"}},
            {"model": "m2", "size": 0, "size_vram": 0},
        ]}

    monkeypatch.setattr(panel, "OLLAMA_BASE", "http://fake:1")
    monkeypatch.setattr(panel, "no_proxy_open", fake_open)
    assert panel.ollama_ps() == [
        {"name": "m1", "size": 100, "vram": 25, "gpu_pct": 25,
         "until": "t1", "family": "7B", "quant": "Q4_K_M"},
        {"name": "m2", "size": 0, "vram": 0, "gpu_pct": 0,
         "until": "", "family": "", "quant": ""},
    ]
    assert calls == [("http://fake:1/api/ps", 1.5)]


def test_ps_exception_returns_empty(monkeypatch):
    def boom(*a, **k):
        raise OSError("refused")

    monkeypatch.setattr(panel, "no_proxy_open", boom)
    assert panel.ollama_ps() == []


# ---------------------------------------------------------------- ollama_version

def test_version_url_timeout_and_value(monkeypatch):
    calls = []
    monkeypatch.setattr(panel, "OLLAMA_BASE", "http://fake:2")
    monkeypatch.setattr(panel, "no_proxy_open",
                        lambda url, data=None, timeout=10, method=None:
                        calls.append((url, timeout)) or {"version": "0.9.1"})
    assert panel.ollama_version() == "0.9.1"
    assert calls == [("http://fake:2/api/version", 1.5)]


def test_version_empty_and_exception_return_none(monkeypatch):
    monkeypatch.setattr(panel, "no_proxy_open",
                        lambda *a, **k: {})
    assert panel.ollama_version() is None

    def boom(*a, **k):
        raise OSError("refused")

    monkeypatch.setattr(panel, "no_proxy_open", boom)
    assert panel.ollama_version() is None


# ---------------------------------------------------------------- ollama_proc_name

def test_proc_name_parses_tasklist_csv(monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return SimpleNamespace(
            stdout='"ollama.exe","1234","Console","1","10 K"\n')

    monkeypatch.setattr(panel.subprocess, "run", fake_run)
    assert panel.ollama_proc_name("1234") == "ollama.exe"
    assert calls == [(
        ["tasklist", "/FI", "PID eq 1234", "/FO", "CSV", "/NH"],
        {"capture_output": True, "text": True, "timeout": 8,
         "errors": "replace"},
    )]


def test_proc_name_non_csv_and_exception_return_none(monkeypatch):
    monkeypatch.setattr(panel.subprocess, "run",
                        lambda *a, **k: SimpleNamespace(stdout="INFO: none"))
    assert panel.ollama_proc_name(1) is None

    def boom(*a, **k):
        raise OSError("no tasklist")

    monkeypatch.setattr(panel.subprocess, "run", boom)
    assert panel.ollama_proc_name(1) is None


# ---------------------------------------------------------------- ollama_status

def _patch_status_deps(monkeypatch, *, ctl, running, pid=4321,
                       started=EPOCH, models=None, loaded=None, version="0.9",
                       proto=None, proc_name="ollama.exe"):
    events = []
    calls = {"proc_name": [], "proto": []}

    monkeypatch.setattr(panel, "Ctl", ctl)
    monkeypatch.setattr(panel, "OLLAMA_EXE", "EXE")
    monkeypatch.setattr(panel, "OLLAMA_MODELS", "MODELS")
    monkeypatch.setattr(panel, "port_open",
                        lambda p: events.append(("port", p)) or running)
    monkeypatch.setattr(panel, "port_pid",
                        lambda p: events.append(("pid", p)) or pid)
    monkeypatch.setattr(panel, "proc_start_time",
                        lambda p: events.append(("start", p)) or started)
    monkeypatch.setattr(panel, "ollama_models",
                        lambda: events.append(("models",)) or list(models or []))
    monkeypatch.setattr(panel, "ollama_ps",
                        lambda: events.append(("ps",)) or list(loaded or []))
    monkeypatch.setattr(panel, "ollama_version",
                        lambda: events.append(("version",)) or version)

    def fake_proc_name(p):
        calls["proc_name"].append(p)
        events.append(("proc", p))
        return proc_name

    def fake_proto(ms):
        calls["proto"].append(list(ms))
        events.append(("proto", tuple(ms)))
        return dict(proto or {})

    monkeypatch.setattr(panel, "ollama_proc_name", fake_proc_name)
    monkeypatch.setattr(panel, "proto_flags", fake_proto)
    return events, calls


def test_status_not_running_skips_runtime_queries(monkeypatch):
    ctl = _fresh_ctl()
    events, calls = _patch_status_deps(monkeypatch, ctl=ctl, running=False)
    out = panel.ollama_status()
    assert out == {
        "running": False, "pid": None, "port": 11434, "source": "off",
        "managed": False, "proc": None, "started": None, "started_at": None,
        "version": None, "models": [], "protos": {},
        "loaded": [], "exe": "EXE", "models_dir": "MODELS",
    }
    # 只有端口探测与空列表的 proto 判定会跑，其余一律不碰
    assert events == [("port", 11434), ("proto", ())]
    assert calls["proc_name"] == []


def test_status_panel_owned_full_payload(monkeypatch):
    ctl = _fresh_ctl()
    ctl.ollama = FakeProc(4321)
    events, calls = _patch_status_deps(
        monkeypatch, ctl=ctl, running=True, models=["m1", "m2"],
        loaded=[{"name": "m1"}], version="0.9", proto={"m1": False})
    out = panel.ollama_status()
    assert out == {
        "running": True, "pid": 4321, "port": 11434, "source": "panel",
        "managed": True, "proc": "ollama.exe", "started": EPOCH,
        "started_at": _hhmm(EPOCH), "version": "0.9",
        "models": ["m1", "m2"], "protos": {"m1": False},
        "loaded": [{"name": "m1"}], "exe": "EXE", "models_dir": "MODELS",
    }
    assert events == [
        ("port", 11434), ("pid", 11434), ("start", 4321),
        ("models",), ("version",), ("proto", ("m1", "m2")), ("ps",),
    ]
    assert calls["proc_name"] == []      # 归属面板时不查 tasklist
    assert calls["proto"] == [["m1", "m2"]]


def test_status_external_pid_queries_proc_name(monkeypatch):
    ctl = _fresh_ctl()
    events, calls = _patch_status_deps(
        monkeypatch, ctl=ctl, running=True, pid=777,
        proc_name="ollama app.exe")
    out = panel.ollama_status()
    assert out["source"] == "external"
    assert out["managed"] is False
    assert out["proc"] == "ollama app.exe"
    assert calls["proc_name"] == [777]
    assert ("proc", 777) in events


def test_status_managed_but_pid_mismatch_is_external(monkeypatch):
    ctl = _fresh_ctl()
    ctl.ollama = FakeProc(111)
    _patch_status_deps(monkeypatch, ctl=ctl, running=True, pid=777)
    out = panel.ollama_status()
    assert out["managed"] is True
    assert out["source"] == "external"
    assert out["proc"] == "ollama.exe"


def test_status_missing_start_time_keeps_none_fields(monkeypatch):
    ctl = _fresh_ctl()
    ctl.ollama = FakeProc(4321)
    _patch_status_deps(monkeypatch, ctl=ctl, running=True, started=None)
    out = panel.ollama_status()
    assert out["started"] is None
    assert out["started_at"] is None


# ---------------------------------------------------------------- start_ollama

def _patch_start_deps(monkeypatch, *, status_source="panel"):
    events = []
    state = {"spawns": [], "sleeps": [], "logs": []}
    ctl = _fresh_ctl()
    monkeypatch.setattr(panel, "Ctl", ctl)
    monkeypatch.setattr(panel, "AI_ROOT", "AIROOT")
    monkeypatch.setattr(panel, "ollama_status",
                        lambda: events.append(("status",)) or
                        {"source": status_source})

    def fake_spawn(cmd, cwd, tag, detached=False):
        state["spawns"].append((cmd, cwd, tag, detached))
        events.append(("spawn", tag))
        return FakeProc(9001)

    def fake_sleep(seconds):
        state["sleeps"].append(seconds)
        events.append(("sleep", seconds))

    def fake_version():
        events.append(("version",))
        return "0.9"

    def fake_log(text, tag="panel"):
        state["logs"].append((tag, text))
        events.append(("log", tag, text))

    monkeypatch.setattr(panel, "_spawn", fake_spawn)
    monkeypatch.setattr(panel.time, "sleep", fake_sleep)
    monkeypatch.setattr(panel, "ollama_version", fake_version)
    monkeypatch.setattr(panel, "log", fake_log)
    return ctl, events, state


def test_start_refuses_when_port_taken_by_panel(monkeypatch):
    ctl, events, state = _patch_start_deps(monkeypatch)
    monkeypatch.setattr(panel, "port_open", lambda p: True)
    out = panel.start_ollama()
    assert out == {"ok": False,
                   "msg": "11434 已被本面板托管的进程占用，不用重复启动"}
    assert events == [("status",)]
    assert state["spawns"] == []


def test_start_refuses_when_port_taken_externally(monkeypatch):
    _, _, state = _patch_start_deps(monkeypatch, status_source="external")
    monkeypatch.setattr(panel, "port_open", lambda p: True)
    out = panel.start_ollama()
    assert out == {
        "ok": False,
        "msg": "11434 已被已存在的（托盘程序 / 上次会话）进程占用，不用重复启动"}


def test_start_missing_exe(monkeypatch, tmp_path):
    ctl, events, state = _patch_start_deps(monkeypatch)
    exe = tmp_path / "nope" / "ollama.exe"
    monkeypatch.setattr(panel, "OLLAMA_EXE", str(exe))
    monkeypatch.setattr(panel, "port_open",
                        lambda p: events.append(("port", p)) or False)
    out = panel.start_ollama()
    assert out == {"ok": False, "msg": f"找不到 {exe}"}
    assert events == [("port", 11434)]
    assert state["spawns"] == []


def test_start_spawns_detached_and_waits_for_version(monkeypatch, tmp_path):
    ctl, events, state = _patch_start_deps(monkeypatch)
    exe = tmp_path / "bin" / "ollama.exe"
    exe.parent.mkdir()
    exe.write_text("", encoding="utf-8")
    monkeypatch.setattr(panel, "OLLAMA_EXE", str(exe))
    port = Port()
    port.feed(False, True)
    monkeypatch.setattr(panel, "port_open", port)
    out = panel.start_ollama()
    assert out == {"ok": True,
                   "msg": "Ollama 已启动，模型在第一次对话时才加载"}
    assert state["spawns"] == [
        ([str(exe), "serve"], str(exe.parent), "ollama", True)]
    assert state["sleeps"] == [0.5]
    assert state["logs"] == [
        ("ollama", "Ollama 已就绪（模型在第一次请求时才加载）")]
    assert ctl.ollama.pid == 9001
    assert port.calls == [11434, 11434]


def test_start_retries_version_up_to_twenty_times(monkeypatch, tmp_path):
    ctl, events, state = _patch_start_deps(monkeypatch)
    exe = tmp_path / "ollama.exe"
    exe.write_text("", encoding="utf-8")
    monkeypatch.setattr(panel, "OLLAMA_EXE", str(exe))
    port = Port()
    port.feed(False, True)
    monkeypatch.setattr(panel, "port_open", port)

    versions = iter([None, None, "0.9"])
    monkeypatch.setattr(panel, "ollama_version",
                        lambda: events.append(("version",)) or next(versions))
    out = panel.start_ollama()
    assert out["ok"] is True
    assert state["sleeps"] == [0.5, 0.5, 0.5]
    assert [e for e in events if e[0] == "version"] == [
        ("version",), ("version",), ("version",)]


def test_start_port_never_ready_returns_without_ready_log(monkeypatch, tmp_path):
    ctl, events, state = _patch_start_deps(monkeypatch)
    exe = tmp_path / "ollama.exe"
    exe.write_text("", encoding="utf-8")
    monkeypatch.setattr(panel, "OLLAMA_EXE", str(exe))
    port = Port()
    port.default = False
    monkeypatch.setattr(panel, "port_open", port)
    out = panel.start_ollama()
    assert out == {"ok": True, "msg": "已启动，但端口还没就绪，看日志确认"}
    assert port.calls == [11434] + [11434] * 60
    assert state["sleeps"] == [0.5] * 60
    assert state["logs"] == []
    assert [e for e in events if e[0] == "version"] == []


# ---------------------------------------------------------------- stop_ollama

def _patch_stop_deps(monkeypatch, *, port_values, pids, ctl):
    events = []
    state = {"kills": [], "sleeps": [], "logs": []}
    port = Port(events)
    port.feed(*port_values)
    monkeypatch.setattr(panel, "Ctl", ctl)
    monkeypatch.setattr(panel, "port_open", port)

    def fake_port_pid(p):
        events.append(("pid", p))
        return pids.pop(0) if pids else None

    def fake_kill(pid):
        state["kills"].append(pid)
        events.append(("kill", pid))

    def fake_sleep(seconds):
        state["sleeps"].append(seconds)
        events.append(("sleep", seconds))

    def fake_log(text, tag="panel"):
        state["logs"].append((tag, text))
        events.append(("log", tag, text))

    monkeypatch.setattr(panel, "port_pid", fake_port_pid)
    monkeypatch.setattr(panel, "kill_tree", fake_kill)
    monkeypatch.setattr(panel.time, "sleep", fake_sleep)
    monkeypatch.setattr(panel, "log", fake_log)
    return events, state


def test_stop_own_process_then_port_closed(monkeypatch):
    ctl = _fresh_ctl()
    ctl.ollama = FakeProc(111)
    events, state = _patch_stop_deps(
        monkeypatch, port_values=[False, False], pids=[], ctl=ctl)
    out = panel.stop_ollama()
    assert out == {"ok": True, "msg": "Ollama 已停止"}
    assert ctl.ollama is None
    assert state["kills"] == [111]
    assert state["logs"] == [("ollama", "已停止 Ollama（本面板启动的进程）")]
    assert state["sleeps"] == [0.8]
    assert events == [
        ("kill", 111),
        ("log", "ollama", "已停止 Ollama（本面板启动的进程）"),
        ("sleep", 0.8), ("port", 11434), ("port", 11434),
    ]


def test_stop_external_process_by_port(monkeypatch):
    ctl = _fresh_ctl()
    events, state = _patch_stop_deps(
        monkeypatch, port_values=[True, False, False], pids=[777], ctl=ctl)
    out = panel.stop_ollama()
    assert out == {"ok": True, "msg": "Ollama 已停止"}
    assert state["kills"] == [777]
    assert state["logs"] == [("ollama", "已停止占用 11434 的进程 PID=777")]
    assert events == [
        ("sleep", 0.8), ("port", 11434), ("pid", 11434),
        ("kill", 777),
        ("log", "ollama", "已停止占用 11434 的进程 PID=777"),
        ("sleep", 0.8), ("port", 11434), ("port", 11434),
    ]


def test_stop_retries_three_external_pids_then_reports_running(monkeypatch):
    ctl = _fresh_ctl()
    port = Port()
    port.default = True
    monkeypatch.setattr(panel, "Ctl", ctl)
    monkeypatch.setattr(panel, "port_open", port)
    pids = [1, 2, 3]
    events = []
    monkeypatch.setattr(panel, "port_pid", lambda p: pids.pop(0))
    monkeypatch.setattr(panel, "kill_tree",
                        lambda pid: events.append(("kill", pid)))
    monkeypatch.setattr(panel.time, "sleep",
                        lambda s: events.append(("sleep", s)))
    monkeypatch.setattr(panel, "log",
                        lambda text, tag="panel":
                        events.append(("log", tag, text)))
    out = panel.stop_ollama()
    assert out == {"ok": True, "msg": "仍在运行，可能被托盘程序重新拉起"}
    assert events == [
        ("sleep", 0.8), ("kill", 1),
        ("log", "ollama", "已停止占用 11434 的进程 PID=1"), ("sleep", 0.8),
        ("kill", 2),
        ("log", "ollama", "已停止占用 11434 的进程 PID=2"), ("sleep", 0.8),
        ("kill", 3),
        ("log", "ollama", "已停止占用 11434 的进程 PID=3"), ("sleep", 0.8),
    ]


def test_stop_does_not_kill_same_pid_twice(monkeypatch):
    ctl = _fresh_ctl()
    events, state = _patch_stop_deps(
        monkeypatch, port_values=[True, True, True], pids=[7, 7], ctl=ctl)
    out = panel.stop_ollama()
    assert out["msg"] == "仍在运行，可能被托盘程序重新拉起"
    assert state["kills"] == [7]
    assert ("pid", 11434) in events


def test_stop_port_open_without_pid_breaks(monkeypatch):
    ctl = _fresh_ctl()
    events, state = _patch_stop_deps(
        monkeypatch, port_values=[True, True], pids=[None], ctl=ctl)
    out = panel.stop_ollama()
    assert out["msg"] == "仍在运行，可能被托盘程序重新拉起"
    assert state["kills"] == []
    # 一轮检查后即退出，不再重复 sleep / 探测
    assert state["sleeps"] == [0.8]
    assert events == [
        ("sleep", 0.8), ("port", 11434), ("pid", 11434), ("port", 11434)]


def test_stop_exited_own_falls_back_to_port_pid(monkeypatch):
    ctl = _fresh_ctl()
    ctl.ollama = FakeProc(111, returncode=0)
    events, state = _patch_stop_deps(
        monkeypatch, port_values=[True, False, False], pids=[777], ctl=ctl)
    out = panel.stop_ollama()
    assert out["msg"] == "Ollama 已停止"
    assert state["kills"] == [777]
    assert ("kill", 111) not in events


# ---------------------------------------------------------------- unload / warm

def _patch_api(monkeypatch):
    calls = []
    monkeypatch.setattr(panel, "OLLAMA_BASE", "http://fake:3")

    def fake_open(url, data=None, timeout=10, method=None):
        calls.append((url, data, timeout))
        return {}

    monkeypatch.setattr(panel, "no_proxy_open", fake_open)
    return calls


def test_unload_without_loaded_models(monkeypatch):
    calls = _patch_api(monkeypatch)
    monkeypatch.setattr(panel, "ollama_ps", lambda: [])
    logs = []
    monkeypatch.setattr(panel, "log",
                        lambda text, tag="panel": logs.append((tag, text)))
    assert panel.ollama_unload() == {
        "ok": False, "msg": "显存里没有加载中的模型"}
    assert calls == []
    assert logs == []


def test_unload_all_loaded_models(monkeypatch):
    calls = _patch_api(monkeypatch)
    monkeypatch.setattr(panel, "ollama_ps",
                        lambda: [{"name": "m1"}, {"name": "m2"}])
    logs = []
    monkeypatch.setattr(panel, "log",
                        lambda text, tag="panel": logs.append((tag, text)))
    out = panel.ollama_unload()
    assert out == {"ok": True, "msg": "已卸载 m1, m2，显存已释放"}
    assert calls == [
        ("http://fake:3/api/generate", {"model": "m1", "keep_alive": 0}, 30),
        ("http://fake:3/api/generate", {"model": "m2", "keep_alive": 0}, 30),
    ]
    assert logs == [("ollama", "已卸载模型：m1, m2")]


def test_unload_explicit_model_and_failure_stops(monkeypatch):
    calls = _patch_api(monkeypatch)
    monkeypatch.setattr(panel, "ollama_ps", lambda: [{"name": "loaded"}])
    logs = []
    monkeypatch.setattr(panel, "log",
                        lambda text, tag="panel": logs.append((tag, text)))

    def failing_open(url, data=None, timeout=10, method=None):
        calls.append((url, data, timeout))
        raise RuntimeError("boom")

    monkeypatch.setattr(panel, "no_proxy_open", failing_open)
    out = panel.ollama_unload(" explicit ")
    assert out == {"ok": False, "msg": " explicit  卸载失败：boom"}
    assert calls == [
        ("http://fake:3/api/generate",
         {"model": " explicit ", "keep_alive": 0}, 30)]
    assert logs == []


def test_warm_uses_state_conf_and_reports_elapsed(monkeypatch, tmp_path):
    calls = _patch_api(monkeypatch)
    monkeypatch.setattr(panel, "state_conf",
                        lambda: {"llm.model": "fallback:7b"})
    monkeypatch.setattr(panel, "port_open", lambda p: True)
    clock = Clock(100.0, 102.34, 102.34)
    monkeypatch.setattr(panel.time, "time", clock.time)
    logs = []
    monkeypatch.setattr(panel, "log",
                        lambda text, tag="panel": logs.append((tag, text)))
    out = panel.ollama_warm()
    assert out == {"ok": True,
                   "msg": "fallback:7b 已加载进显存，用时 2.3s"}
    assert calls == [
        ("http://fake:3/api/generate",
         {"model": "fallback:7b", "prompt": "", "keep_alive": -1}, 180)]
    assert logs == [("ollama", "已预热 fallback:7b（2.3s）")]
    assert clock.calls == 3


def test_warm_explicit_model_strips_and_skips_conf(monkeypatch):
    calls = _patch_api(monkeypatch)
    monkeypatch.setattr(panel, "state_conf",
                        lambda: pytest.fail("给了模型名不该读 conf"))
    monkeypatch.setattr(panel, "port_open", lambda p: True)
    monkeypatch.setattr(panel.time, "time", Clock(0.0, 0.4, 0.4).time)
    monkeypatch.setattr(panel, "log", lambda *a, **k: None)
    out = panel.ollama_warm("  qwen:7b  ")
    assert out["msg"] == "qwen:7b 已加载进显存，用时 0.4s"
    assert calls[0][1]["model"] == "qwen:7b"


def test_warm_without_model_or_port(monkeypatch):
    calls = _patch_api(monkeypatch)
    monkeypatch.setattr(panel, "state_conf", lambda: {})
    monkeypatch.setattr(panel, "port_open",
                        lambda p: pytest.fail("没模型不该探端口"))
    assert panel.ollama_warm() == {"ok": False, "msg": "没指定模型"}
    assert calls == []

    monkeypatch.setattr(panel, "state_conf", lambda: {"llm.model": "m"})
    monkeypatch.setattr(panel, "port_open", lambda p: False)
    assert panel.ollama_warm() == {"ok": False, "msg": "Ollama 没启动"}
    assert calls == []


def test_warm_api_failure_message(monkeypatch):
    _patch_api(monkeypatch)
    monkeypatch.setattr(panel, "state_conf", lambda: {"llm.model": "m"})
    monkeypatch.setattr(panel, "port_open", lambda p: True)
    monkeypatch.setattr(panel.time, "time", Clock(0.0).time)

    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(panel, "no_proxy_open", boom)
    assert panel.ollama_warm() == {"ok": False, "msg": "预热失败：boom"}


# ---------------------------------------------------------------- 服务直测

def _service():
    """延迟导入服务，保证迁移前也能先跑 panel 基线用例。"""
    from open_llm_vtuber.console.services import ollama_runtime_service
    return ollama_runtime_service


def test_service_imports_without_panel_or_panel_events():
    code = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "import open_llm_vtuber.console.services.ollama_runtime_service as s\n"
        "assert 'panel' not in sys.modules, 'service 反向导入了 panel'\n"
        "assert 'panel_events' not in sys.modules, 'service 反向导入了 panel_events'\n"
        "assert s.OLLAMA_PORT == 11434\n"
        "assert s.START_POLLS == 60\n"
        "assert s.READY_POLLS == 20\n"
        "assert s.STOP_POLLS == 3\n"
    ) % str(SRC)
    subprocess.run([sys.executable, "-c", code], cwd=str(ROOT),
                   check=True, capture_output=True, text=True)


def test_service_ps_and_version_are_self_contained():
    svc = _service()
    seen = []

    def fake_open(url, data=None, timeout=10, method=None):
        seen.append((url, timeout))
        return {"models": [{"name": "m", "size": 4, "size_vram": 2}],
                "version": "1.2"}

    assert svc.ps(base="B", open_url=fake_open) == [
        {"name": "m", "size": 4, "vram": 2, "gpu_pct": 50,
         "until": "", "family": "", "quant": ""}]
    assert svc.version(base="B", open_url=fake_open) == "1.2"
    assert seen == [("B/api/ps", 1.5), ("B/api/version", 1.5)]


def test_service_status_external_call_order():
    svc = _service()
    ctl = _fresh_ctl()
    events = []
    out = svc.status(
        port_open=lambda p: events.append(("port", p)) or True,
        port_pid=lambda p: events.append(("pid", p)) or 77,
        ctl=ctl,
        proc_start_time=lambda p: events.append(("start", p)) or EPOCH,
        proc_name=lambda p: events.append(("proc", p)) or "ollama app.exe",
        models=lambda: events.append(("models",)) or ["m"],
        version=lambda: events.append(("version",)) or "1.0",
        ps=lambda: events.append(("ps",)) or [{"name": "m"}],
        proto_flags=lambda ms: events.append(("proto", tuple(ms))) or {"m": 1},
        exe="EXE", models_dir="MODELS",
        strftime=time.strftime, localtime=time.localtime,
    )
    assert out["source"] == "external"
    assert out["proc"] == "ollama app.exe"
    assert out["started_at"] == _hhmm(EPOCH)
    assert events == [
        ("port", 11434), ("pid", 11434), ("start", 77),
        ("models",), ("proc", 77), ("version",),
        ("proto", ("m",)), ("ps",),
    ]


def test_service_start_refusal_and_success():
    svc = _service()
    ctl = _fresh_ctl()
    out = svc.start(
        port_open=lambda p: True,
        status=lambda: {"source": "external"},
        exists=lambda p: pytest.fail("端口占用不该查文件"),
        exe="EXE", ai_root="ROOT", ctl=ctl,
        spawn=lambda *a, **k: pytest.fail("不该启动"),
        sleep=lambda s: pytest.fail("不该等待"),
        version=lambda: pytest.fail("不该查版本"),
        log=lambda *a, **k: None, dirname=lambda p: "DIR")
    assert out == {
        "ok": False,
        "msg": "11434 已被已存在的（托盘程序 / 上次会话）进程占用，不用重复启动"}

    spawned = []
    sleeps = []
    logs = []

    def fake_spawn(cmd, cwd, tag, detached=False):
        spawned.append((cmd, cwd, tag, detached))
        return FakeProc(55)

    out = svc.start(
        port_open=Port().feed(False, True),
        status=lambda: pytest.fail("端口没占用不该查状态"),
        exists=lambda p: True,
        exe="EXE", ai_root="ROOT", ctl=ctl,
        spawn=fake_spawn, sleep=sleeps.append,
        version=lambda: "0.9",
        log=lambda text, tag="panel": logs.append((tag, text)),
        dirname=lambda p: "DIR")
    assert out == {"ok": True,
                   "msg": "Ollama 已启动，模型在第一次对话时才加载"}
    assert spawned == [(["EXE", "serve"], "DIR", "ollama", True)]
    assert sleeps == [0.5]
    assert logs == [("ollama", "Ollama 已就绪（模型在第一次请求时才加载）")]
    assert ctl.ollama.pid == 55


def test_service_start_uses_ai_root_when_exe_has_no_dir():
    svc = _service()
    ctl = _fresh_ctl()
    spawned = []
    out = svc.start(
        port_open=Port().feed(False, True),
        status=lambda: None, exists=lambda p: True,
        exe="ollama", ai_root="AIROOT", ctl=ctl,
        spawn=lambda cmd, cwd, tag, detached=False:
        spawned.append((cmd, cwd, tag, detached)) or FakeProc(1),
        sleep=lambda s: None, version=lambda: "0.9",
        log=lambda *a, **k: None, dirname=lambda p: "")
    assert out["ok"] is True
    assert spawned[0][1] == "AIROOT"


def test_service_stop_and_unload_and_warm():
    svc = _service()
    ctl = _fresh_ctl()
    ctl.ollama = FakeProc(111)
    events = []
    out = svc.stop(
        port_open=lambda p: events.append(("port", p)) or False,
        port_pid=lambda p: pytest.fail("自有进程后端口已关，不该兜底"),
        kill_tree=lambda pid: events.append(("kill", pid)),
        sleep=lambda s: events.append(("sleep", s)),
        ctl=ctl,
        log=lambda text, tag="panel": events.append(("log", tag, text)))
    assert out == {"ok": True, "msg": "Ollama 已停止"}
    assert ctl.ollama is None
    assert events[:3] == [
        ("kill", 111), ("log", "ollama", "已停止 Ollama（本面板启动的进程）"),
        ("sleep", 0.8)]

    calls = []

    def fake_open(url, data=None, timeout=10, method=None):
        calls.append((url, data, timeout))
        return {}

    out = svc.unload(
        None, ps=lambda: [{"name": "m1"}], base="B",
        open_url=fake_open, log=lambda *a, **k: None)
    assert out["msg"] == "已卸载 m1，显存已释放"
    assert calls == [("B/api/generate", {"model": "m1", "keep_alive": 0}, 30)]

    clock = Clock(1.0, 2.0, 2.0)
    out = svc.warm(
        "m", state_conf=lambda: {}, port_open=lambda p: True, base="B",
        open_url=fake_open, log=lambda *a, **k: None, time_module=clock)
    assert out == {"ok": True, "msg": "m 已加载进显存，用时 1.0s"}
    assert calls[-1] == (
        "B/api/generate",
        {"model": "m", "prompt": "", "keep_alive": -1}, 180)

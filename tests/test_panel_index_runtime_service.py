# -*- coding: utf-8 -*-
"""panel IndexTTS 运行态（健康 / 启动时间 / 时长 / 状态 / 启停）特征测试。

先对旧 panel.index_health / proc_start_time / wav_duration / index_status /
start_index / stop_index 跑通并记录基线，再迁移到
console/services/index_runtime_service.py；同一批用例保持通过，证明：
- 健康探针的 URL、默认/显式超时、异常吞掉返回 None 不变；
- proc_start_time 的 kernel32 调用参数、FILETIME 换算与失败返回 None 不变；
- wav_duration 取整两位、读不了返回 None 不变；
- index_status 的键、取值、调用顺序（含只在 running 时探健康）与文案不变；
- start_index 的三条拒绝分支、spawn 参数与两条文案不变；
- stop_index 的自有 / 外部进程分支、kill→log→sleep 顺序、最多 3 轮与文案不变；
- panel 仍是 INDEX_PORT、no_proxy_open、port_open、port_pid、kill_tree、_spawn、
  time.sleep、log、Ctl、os.path.exists 的替换点；
- 服务不反向 import panel / panel_events，依赖全部由调用方注入。

所有文件落 tmp_path；端口、进程、spawn、kill、sleep、HTTP 全部假实现；
不联网、不启动或停止任何真实进程/服务、不读写真实音频目录或日志。
"""

import subprocess
import sys
import wave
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


def _fresh_ctl():
    """每个用例一份新的 Ctl 类，避免类属性在用例之间残留。"""
    return type("FakeCtl", (), {"index": None})


class Port:
    """可编排返回值的 port_open：先按喂进去的序列返回，耗尽后返回 default。"""

    def __init__(self):
        self.calls = []
        self.values = []
        self.default = False

    def feed(self, *values):
        self.values.extend(values)
        return self

    def __call__(self, port, host="127.0.0.1", timeout=0.5):
        self.calls.append(port)
        if self.values:
            return self.values.pop(0)
        return self.default


# ---------------------------------------------------------------- index_health

def test_health_hits_expected_url_and_default_timeout(monkeypatch):
    calls = []

    def fake_open(url, data=None, timeout=10, method=None):
        calls.append((url, timeout))
        return {"ok": True}

    monkeypatch.setattr(panel, "no_proxy_open", fake_open)
    monkeypatch.setattr(panel, "INDEX_PORT", 9999)
    assert panel.index_health() == {"ok": True}
    assert calls == [("http://127.0.0.1:9999/health", 1.5)]


def test_health_passes_explicit_timeout(monkeypatch):
    calls = []
    monkeypatch.setattr(panel, "no_proxy_open",
                        lambda url, data=None, timeout=10, method=None:
                        calls.append(timeout) or {})
    panel.index_health(1.2)
    assert calls == [1.2]


def test_health_swallows_exception(monkeypatch):
    def boom(*a, **k):
        raise OSError("refused")

    monkeypatch.setattr(panel, "no_proxy_open", boom)
    assert panel.index_health() is None


# ---------------------------------------------------------------- proc_start_time

class FakeWinDLL:
    """假 kernel32：按用例编排 OpenProcess / GetProcessTimes 的成功与否。"""

    def __init__(self, state):
        self.state = state
        self.calls = state["calls"]
        self.handles_closed = state["closed"]

    def OpenProcess(self, access, inherit, pid):
        self.calls.append(("OpenProcess", access, inherit, pid))
        return self.state["handle"]

    def GetProcessTimes(self, h, c, e, k, u):
        self.calls.append(("GetProcessTimes", h))
        if self.state["ok_times"]:
            objs = [getattr(x, "_obj", x) for x in (c, e, k, u)]
            self.state["ticks"][0](*objs)
        return self.state["ok_times"]

    def CloseHandle(self, h):
        self.handles_closed.append(h)
        return True


def _install_fake_ctypes(monkeypatch, state):
    import types

    class FILETIME:
        dwHighDateTime = 0
        dwLowDateTime = 0

    fake = types.ModuleType("ctypes")
    fake.wintypes = types.SimpleNamespace(FILETIME=FILETIME)
    fake.byref = lambda obj: obj
    fake.WinDLL = lambda *a, **k: FakeWinDLL(state)
    monkeypatch.setitem(sys.modules, "ctypes", fake)
    return fake


def test_proc_start_time_no_pid_returns_none():
    assert panel.proc_start_time(None) is None
    assert panel.proc_start_time(0) is None


def test_proc_start_time_open_failure_returns_none(monkeypatch):
    state = {"calls": [], "closed": [], "handle": None, "ok_times": True,
             "ticks": [lambda *a: None]}
    _install_fake_ctypes(monkeypatch, state)
    assert panel.proc_start_time(4321) is None
    assert state["calls"] == [("OpenProcess", 0x1000, False, 4321)]
    assert state["closed"] == []


def test_proc_start_time_times_failure_returns_none(monkeypatch):
    state = {"calls": [], "closed": [], "handle": 7, "ok_times": False,
             "ticks": [lambda *a: None]}
    _install_fake_ctypes(monkeypatch, state)
    assert panel.proc_start_time(4321) is None
    assert state["calls"] == [
        ("OpenProcess", 0x1000, False, 4321),
        ("GetProcessTimes", 7),
    ]
    assert state["closed"] == [7]


def test_proc_start_time_converts_filetime_to_unix(monkeypatch):
    # ticks = high<<32 | low；unix = ticks / 1e7 - 11644473600
    high, low = 30_000_000, 123
    ticks = (high << 32) | low

    def fill(c, e, k, u):
        c.dwHighDateTime, c.dwLowDateTime = high, low

    state = {"calls": [], "closed": [], "handle": 7, "ok_times": True,
             "ticks": [fill]}
    _install_fake_ctypes(monkeypatch, state)
    assert panel.proc_start_time("4321") == pytest.approx(
        ticks / 1e7 - 11644473600)
    assert state["calls"][0] == ("OpenProcess", 0x1000, False, 4321)
    assert state["closed"] == [7]


def test_proc_start_time_loader_exception_returns_none(monkeypatch):
    import types

    fake = types.ModuleType("ctypes")
    fake.wintypes = types.SimpleNamespace(FILETIME=object)
    fake.byref = lambda obj: obj

    def boom(*a, **k):
        raise OSError("no kernel32")

    fake.WinDLL = boom
    monkeypatch.setitem(sys.modules, "ctypes", fake)
    assert panel.proc_start_time(1) is None


# ---------------------------------------------------------------- wav_duration

def _write_wav(path, frames, rate=8000):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * frames)
    return path


def test_wav_duration_rounds_to_two_decimals(tmp_path):
    p = _write_wav(tmp_path / "a.wav", frames=12345, rate=8000)
    assert panel.wav_duration(str(p)) == 1.54


def test_wav_duration_missing_file_returns_none(tmp_path):
    assert panel.wav_duration(str(tmp_path / "nope.wav")) is None


def test_wav_duration_invalid_file_returns_none(tmp_path):
    p = tmp_path / "bad.wav"
    p.write_bytes(b"not a wav")
    assert panel.wav_duration(str(p)) is None


# ---------------------------------------------------------------- index_status

def _status_env(monkeypatch, *, running=False, health=None,
                voices=("v1",), conf=None, speaker=None):
    calls = []
    monkeypatch.setattr(panel, "INDEX_PORT", 9880)
    monkeypatch.setattr(panel, "port_open",
                        lambda port, host="127.0.0.1", timeout=0.5:
                        calls.append(("port", port)) or running)
    monkeypatch.setattr(panel, "index_health",
                        lambda timeout=1.5: calls.append(("health", timeout)) or health)
    monkeypatch.setattr(panel, "list_voices",
                        lambda: calls.append(("voices",)) or list(voices))
    monkeypatch.setattr(panel, "load_conf", lambda: conf)
    monkeypatch.setattr(panel, "get_path",
                        lambda c, k, d=None: calls.append(("get", c, k, d)) or speaker)
    monkeypatch.setattr(panel, "CONF_FIELDS", {"index.speaker": "SPK"})
    return calls


def test_status_not_running_skips_health(monkeypatch):
    calls = _status_env(monkeypatch, running=False, speaker="a.wav")
    out = panel.index_status()
    assert out == {
        "running": False, "ready": False, "loading": False, "port": 9880,
        "device": None, "load_time": None, "warm": {}, "calls": 0,
        "voices": ["v1"], "conf_speaker": "a.wav",
    }
    assert calls == [
        ("port", 9880), ("voices",), ("get", None, "SPK", ""),
    ]


def test_status_running_ready_payload(monkeypatch):
    health = {"ok": True, "device": "cuda:0", "load_time": 12.5,
              "warm": {"done": True}, "calls": 7}
    calls = _status_env(monkeypatch, running=True, health=health,
                        speaker="b.wav")
    out = panel.index_status()
    assert out == {
        "running": True, "ready": True, "loading": False, "port": 9880,
        "device": "cuda:0", "load_time": 12.5, "warm": {"done": True},
        "calls": 7, "voices": ["v1"], "conf_speaker": "b.wav",
    }
    assert calls == [
        ("port", 9880), ("health", 1.5), ("voices",),
        ("get", None, "SPK", ""),
    ]


@pytest.mark.parametrize("health", [None, {}, {"ok": False}])
def test_status_running_not_ready_is_loading(monkeypatch, health):
    _status_env(monkeypatch, running=True, health=health)
    out = panel.index_status()
    assert out["running"] is True
    assert out["ready"] is False
    assert out["loading"] is True
    assert out["warm"] == {}
    assert out["calls"] == 0


def test_status_conf_speaker_none_becomes_empty(monkeypatch):
    _status_env(monkeypatch, running=False, speaker=None)
    assert panel.index_status()["conf_speaker"] == ""


# ---------------------------------------------------------------- start_index

def _start_env(monkeypatch, *, port=False, py=True, server=True,
               index_port=9880):
    state = {"exists": [], "spawns": [], "events": []}
    monkeypatch.setattr(panel, "INDEX_PORT", index_port)
    monkeypatch.setattr(panel, "port_open",
                        lambda p, host="127.0.0.1", timeout=0.5:
                        state["events"].append(("port", p)) or port)
    monkeypatch.setattr(panel, "INDEX_PY", "/fake/py")
    monkeypatch.setattr(panel, "INDEX_SERVER", "/fake/server.py")
    monkeypatch.setattr(panel, "INDEX_TTS_DIR", "/fake/tts")

    def fake_exists(path):
        state["exists"].append(path)
        return {"/fake/py": py, "/fake/server.py": server}.get(path, False)

    def fake_spawn(cmd, cwd, tag, detached=False):
        state["spawns"].append({"cmd": cmd, "cwd": cwd, "tag": tag,
                                "detached": detached})
        state["events"].append(("spawn", tag))
        return FakeProc(555)

    monkeypatch.setattr(panel.os.path, "exists", fake_exists)
    monkeypatch.setattr(panel, "_spawn", fake_spawn)
    monkeypatch.setattr(panel, "Ctl", _fresh_ctl())
    state["ctl"] = panel.Ctl
    return state


def test_start_refuses_when_port_taken(monkeypatch):
    state = _start_env(monkeypatch, port=True)
    assert panel.start_index() == {
        "ok": False, "msg": "9880 端口已被占用，服务可能已经在跑"}
    assert state["exists"] == []
    assert state["spawns"] == []
    assert state["events"] == [("port", 9880)]


def test_start_missing_venv(monkeypatch):
    state = _start_env(monkeypatch, py=False)
    assert panel.start_index() == {
        "ok": False, "msg": "找不到 IndexTTS 的 venv：/fake/py"}
    assert state["exists"] == ["/fake/py"]
    assert state["spawns"] == []


def test_start_missing_server(monkeypatch):
    state = _start_env(monkeypatch, server=False)
    assert panel.start_index() == {
        "ok": False, "msg": "找不到 /fake/server.py"}
    assert state["exists"] == ["/fake/py", "/fake/server.py"]
    assert state["spawns"] == []


def test_start_spawns_with_expected_args(monkeypatch):
    state = _start_env(monkeypatch)
    out = panel.start_index()
    assert out == {
        "ok": True,
        "msg": "正在加载 IndexTTS-2，约 15 秒后端口就绪、再约 20 秒热身完成"}
    assert state["spawns"] == [{
        "cmd": ["/fake/py", "/fake/server.py", "--port", "9880"],
        "cwd": "/fake/tts",
        "tag": "indextts",
        "detached": False,
    }]
    assert state["ctl"].index.pid == 555
    assert state["events"] == [("port", 9880), ("spawn", "indextts")]


def test_start_uses_current_port_in_message(monkeypatch):
    _start_env(monkeypatch, port=True, index_port=7777)
    assert panel.start_index()["msg"].startswith("7777 端口")


# ---------------------------------------------------------------- stop_index

def _stop_env(monkeypatch, port, *, pids=(), own=None):
    state = {"kills": [], "sleeps": [], "logs": [], "pid_calls": [],
             "events": []}
    p = Port().feed(*port)
    state["port"] = p
    pids = list(pids)

    def fake_port_pid(port):
        state["pid_calls"].append(port)
        state["events"].append(("pid", port))
        return pids.pop(0) if pids else None

    def fake_kill(pid):
        state["kills"].append(pid)
        state["events"].append(("kill", pid))

    def fake_sleep(seconds):
        state["sleeps"].append(seconds)
        state["events"].append(("sleep", seconds))

    def fake_log(text, tag="panel"):
        state["logs"].append((tag, text))
        state["events"].append(("log", tag, text))
        return text

    monkeypatch.setattr(panel, "INDEX_PORT", 9880)
    monkeypatch.setattr(panel, "port_open", p)
    monkeypatch.setattr(panel, "port_pid", fake_port_pid)
    monkeypatch.setattr(panel, "kill_tree", fake_kill)
    monkeypatch.setattr(panel.time, "sleep", fake_sleep)
    monkeypatch.setattr(panel, "log", fake_log)
    monkeypatch.setattr(panel, "Ctl", _fresh_ctl())
    if own is not None:
        panel.Ctl.index = own
    state["ctl"] = panel.Ctl
    return state


def test_stop_own_proc_then_port_closed(monkeypatch):
    state = _stop_env(monkeypatch, [False, False], own=FakeProc(111))
    out = panel.stop_index()
    assert out == {"ok": True, "msg": "已停止 IndexTTS-2"}
    assert state["kills"] == [111]
    assert state["ctl"].index is None
    assert state["logs"] == [("indextts", "已停止 IndexTTS-2（本面板启动的进程）")]
    assert state["sleeps"] == [0.8]
    assert state["port"].calls == [9880, 9880]
    assert state["pid_calls"] == []
    assert state["events"] == [
        ("kill", 111),
        ("log", "indextts", "已停止 IndexTTS-2（本面板启动的进程）"),
        ("sleep", 0.8),
    ]


def test_stop_exited_own_falls_back_to_port_pid(monkeypatch):
    state = _stop_env(monkeypatch, [True, False, False],
                      pids=[222, 333], own=FakeProc(111, 0))
    out = panel.stop_index()
    assert out == {"ok": True, "msg": "已停止 IndexTTS-2"}
    assert state["kills"] == [222]
    assert state["pid_calls"] == [9880]
    assert state["logs"] == [("indextts", "已停止占用 9880 的进程 PID=222")]
    assert state["sleeps"] == [0.8, 0.8]


def test_stop_external_proc_without_own(monkeypatch):
    state = _stop_env(monkeypatch, [True, False, False], pids=[333])
    assert panel.stop_index() == {"ok": True, "msg": "已停止 IndexTTS-2"}
    assert state["kills"] == [333]
    assert state["logs"] == [("indextts", "已停止占用 9880 的进程 PID=333")]


def test_stop_port_open_but_no_pid_breaks(monkeypatch):
    state = _stop_env(monkeypatch, [True, True])
    out = panel.stop_index()
    assert out == {"ok": True, "msg": "仍在运行，可能被别的进程拉起"}
    assert state["kills"] == []
    assert state["pid_calls"] == [9880]
    assert state["sleeps"] == [0.8]


def test_stop_does_not_kill_same_pid_twice(monkeypatch):
    state = _stop_env(monkeypatch, [True, True], pids=[111],
                      own=FakeProc(111))
    out = panel.stop_index()
    assert out == {"ok": True, "msg": "仍在运行，可能被别的进程拉起"}
    assert state["kills"] == [111]
    assert state["pid_calls"] == [9880]


def test_stop_retries_three_external_pids(monkeypatch):
    state = _stop_env(monkeypatch, [True, True, True, True],
                      pids=[1, 2, 3])
    out = panel.stop_index()
    assert out == {"ok": True, "msg": "仍在运行，可能被别的进程拉起"}
    assert state["kills"] == [1, 2, 3]
    assert state["sleeps"] == [0.8, 0.8, 0.8, 0.8]
    assert state["port"].calls == [9880] * 4


def test_stop_idle_does_not_kill(monkeypatch):
    state = _stop_env(monkeypatch, [False, False])
    assert panel.stop_index() == {"ok": True, "msg": "已停止 IndexTTS-2"}
    assert state["kills"] == []
    assert state["logs"] == []
    assert state["sleeps"] == [0.8]
    assert state["pid_calls"] == []


# ---------------------------------------------------------------- 服务独立测试

SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _service():
    """延迟导入服务，保证迁移前也能先跑 panel 基线用例。"""
    from open_llm_vtuber.console.services import index_runtime_service
    return index_runtime_service


def test_service_imports_without_panel_or_panel_events():
    code = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "import open_llm_vtuber.console.services.index_runtime_service as s\n"
        "assert 'panel' not in sys.modules, 'service 反向导入了 panel'\n"
        "assert 'panel_events' not in sys.modules, 'service 反向导入了 panel_events'\n"
        "assert s.DEFAULT_HEALTH_TIMEOUT == 1.5\n"
        "assert s.STOP_GRACE == 0.8\n"
        "assert s.STOP_POLLS == 3\n"
    ) % str(SRC)
    subprocess.run([sys.executable, "-c", code], cwd=str(ROOT),
                   check=True, capture_output=True, text=True)


def test_service_health_url_and_timeout():
    svc = _service()
    calls = []
    out = svc.health(port=9880, timeout=2.5,
                     open_url=lambda url, data=None, timeout=10, method=None:
                     calls.append((url, timeout)) or {"ok": True})
    assert out == {"ok": True}
    assert calls == [("http://127.0.0.1:9880/health", 2.5)]


def test_service_health_default_timeout_and_exception():
    svc = _service()

    def boom(url, data=None, timeout=10, method=None):
        raise OSError("x")

    assert svc.health(port=1, open_url=boom) is None
    seen = []
    svc.health(port=1, open_url=lambda url, data=None, timeout=10, method=None:
               seen.append(timeout) or {})
    assert seen == [1.5]


def test_service_proc_start_time_uses_injected_loader():
    svc = _service()
    high, low = 30_000_000, 123
    ticks = (high << 32) | low

    def fill(c, e, k, u):
        c.dwHighDateTime, c.dwLowDateTime = high, low

    state = {"calls": [], "closed": [], "handle": 7, "ok_times": True,
             "ticks": [fill]}
    out = svc.proc_start_time(42, win_dll=lambda *a, **k: FakeWinDLL(state))
    assert state["calls"][0] == ("OpenProcess", 0x1000, False, 42)
    assert state["closed"] == [7]
    assert out == pytest.approx(ticks / 1e7 - 11644473600)
    assert svc.proc_start_time(None) is None


def test_service_wav_duration_uses_injected_wave():
    svc = _service()

    class FakeWave:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def getnframes(self):
            return 16000

        def getframerate(self):
            return 8000

    calls = []

    def open_wave(path, mode):
        calls.append((path, mode))
        return FakeWave()

    assert svc.wav_duration("a.wav", wave_open=open_wave) == 2.0
    assert calls == [("a.wav", "rb")]

    def boom(path, mode):
        raise OSError("bad")

    assert svc.wav_duration("a.wav", wave_open=boom) is None


def test_service_status_full_payload_keeps_call_order():
    svc = _service()
    events = []
    out = svc.status(
        port=9880,
        port_open=lambda p: events.append(("port", p)) or True,
        health=lambda: events.append(("health",)) or {
            "ok": True, "device": "cuda", "load_time": 3,
            "warm": {"w": 1}, "calls": 9},
        list_voices=lambda: events.append(("voices",)) or ["v"],
        get_path=lambda c, k, d: events.append(("get", c, k, d)) or "spk",
        load_conf=lambda: events.append(("conf",)) or "CONF",
        conf_fields={"index.speaker": "SPK"})
    assert out == {
        "running": True, "ready": True, "loading": False, "port": 9880,
        "device": "cuda", "load_time": 3, "warm": {"w": 1}, "calls": 9,
        "voices": ["v"], "conf_speaker": "spk",
    }
    assert events == [
        ("port", 9880), ("health",), ("voices",),
        ("conf",), ("get", "CONF", "SPK", ""),
    ]


def test_service_status_not_running_skips_health():
    svc = _service()
    out = svc.status(
        port=9880, port_open=lambda p: False,
        health=lambda: pytest.fail("没开不该探健康"),
        list_voices=lambda: [], get_path=lambda c, k, d: None,
        load_conf=lambda: None, conf_fields={"index.speaker": "S"})
    assert out["running"] is False
    assert out["ready"] is False
    assert out["loading"] is False
    assert out["warm"] == {}
    assert out["conf_speaker"] == ""


def test_service_status_loading_when_not_ready():
    svc = _service()
    out = svc.status(
        port=1, port_open=lambda p: True,
        health=lambda: {"ok": False}, list_voices=lambda: [],
        get_path=lambda c, k, d: "", load_conf=lambda: None,
        conf_fields={"index.speaker": "S"})
    assert out["ready"] is False
    assert out["loading"] is True


def test_service_start_spawns_with_expected_args():
    svc = _service()
    ctl = _fresh_ctl()
    spawned, seen = [], []

    def spawn(cmd, cwd, tag, detached=False):
        spawned.append((cmd, cwd, tag, detached))
        return FakeProc(42)

    out = svc.start(
        port=9880, port_open=lambda p: seen.append(("port", p)) or False,
        exists=lambda p: seen.append(("exists", p)) or True,
        index_py="PY", index_server="SRV", index_tts_dir="DIR",
        spawn=spawn, ctl=ctl)
    assert out == {
        "ok": True,
        "msg": "正在加载 IndexTTS-2，约 15 秒后端口就绪、再约 20 秒热身完成"}
    assert seen == [("port", 9880), ("exists", "PY"), ("exists", "SRV")]
    assert spawned == [(["PY", "SRV", "--port", "9880"], "DIR", "indextts", False)]
    assert ctl.index.pid == 42


def test_service_start_rejections_do_not_spawn():
    svc = _service()
    ctl = _fresh_ctl()
    spawned = []
    out = svc.start(
        port=9880, port_open=lambda p: True,
        exists=lambda p: pytest.fail("端口占用不该查文件"),
        index_py="PY", index_server="SRV", index_tts_dir="DIR",
        spawn=lambda *a, **k: spawned.append(a), ctl=ctl)
    assert out == {"ok": False, "msg": "9880 端口已被占用，服务可能已经在跑"}
    assert spawned == []

    out = svc.start(
        port=9880, port_open=lambda p: False, exists=lambda p: False,
        index_py="PY", index_server="SRV", index_tts_dir="DIR",
        spawn=lambda *a, **k: spawned.append(a), ctl=ctl)
    assert out == {"ok": False, "msg": "找不到 IndexTTS 的 venv：PY"}
    assert spawned == []


def test_service_stop_own_then_port_closed_in_order():
    svc = _service()
    ctl = _fresh_ctl()
    ctl.index = FakeProc(111)
    events = []

    def log(text, tag="panel"):
        events.append(("log", tag, text))

    out = svc.stop(
        port=9880,
        port_open=lambda p: events.append(("port", p)) or False,
        port_pid=lambda p: pytest.fail("自有进程停掉且端口已关，不该兜底"),
        kill_tree=lambda pid: events.append(("kill", pid)),
        sleep=lambda s: events.append(("sleep", s)),
        ctl=ctl, log=log)
    assert out == {"ok": True, "msg": "已停止 IndexTTS-2"}
    assert ctl.index is None
    assert events == [
        ("kill", 111),
        ("log", "indextts", "已停止 IndexTTS-2（本面板启动的进程）"),
        ("sleep", 0.8),
        ("port", 9880),
        ("port", 9880),
    ]


def test_service_stop_falls_back_to_port_pid_and_retries():
    svc = _service()
    ctl = _fresh_ctl()
    pids = [1, 2, 3]
    events = []
    out = svc.stop(
        port=9880,
        port_open=lambda p: events.append(("port", p)) or True,
        port_pid=lambda p: pids.pop(0),
        kill_tree=lambda pid: events.append(("kill", pid)),
        sleep=lambda s: events.append(("sleep", s)),
        ctl=ctl, log=lambda text, tag="panel": events.append(("log", tag, text)))
    assert out == {"ok": True, "msg": "仍在运行，可能被别的进程拉起"}
    assert events == [
        ("sleep", 0.8),
        ("port", 9880), ("kill", 1),
        ("log", "indextts", "已停止占用 9880 的进程 PID=1"), ("sleep", 0.8),
        ("port", 9880), ("kill", 2),
        ("log", "indextts", "已停止占用 9880 的进程 PID=2"), ("sleep", 0.8),
        ("port", 9880), ("kill", 3),
        ("log", "indextts", "已停止占用 9880 的进程 PID=3"), ("sleep", 0.8),
        ("port", 9880),
    ]


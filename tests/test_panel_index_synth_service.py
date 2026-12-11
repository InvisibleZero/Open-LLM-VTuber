# -*- coding: utf-8 -*-
"""panel IndexTTS 合成（无代理 POST / 参数整理）特征测试。

先对旧 panel.no_proxy_bytes / panel.index_synth 跑通并记录基线，再迁移到
console/services/index_synth_service.py；同一批用例保持通过，证明：
- no_proxy_bytes 的 JSON 编码（ensure_ascii=False）、POST 方法、Content-Type、
  空 ProxyHandler、URL / 超时透传、X-Elapsed / X-Voice 读取与兜底不变；
- index_synth 的端口 → 健康 → 热身 → 文本 → 参数 → 请求 → 时长的判定顺序不变；
- 四条拒绝文案、默认值、emo_vector 截断 / 长度与正值门槛不变；
- 返回值的 base64、elapsed 两位、voice unquote、duration 透传不变；
- panel 仍是 port_open / index_health / no_proxy_bytes / wav_duration_bytes /
  INDEX_PORT / base64 / unquote / urllib / time 的替换点；
- 服务不反向 import panel / panel_events，依赖全部由调用方注入。

HTTP 与音频全部假实现；不联网、不启动服务、不读写真实文件、不实播。
"""

import base64
import json
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import panel  # noqa: E402


# ---------------------------------------------------------------- 假 HTTP

class FakeResponse:
    def __init__(self, raw, headers):
        self._raw = raw
        self.headers = headers

    def read(self):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeRequest:
    def __init__(self, url, data=None, method=None, headers=None):
        self.url = url
        self.data = data
        self.method = method
        self.headers = headers


class FakeOpener:
    def __init__(self, state):
        self.state = state

    def open(self, req, timeout=None):
        self.state["opened"].append((req, timeout))
        if self.state["error"] is not None:
            raise self.state["error"]
        return self.state["response"]


def _fake_urllib(state):
    """最小 urllib.request 替身：Request / ProxyHandler / build_opener。"""

    class Request(FakeRequest):
        pass

    class ProxyHandler:
        def __init__(self, proxies):
            self.proxies = proxies

    def build_opener(*handlers):
        state["handlers"] = handlers
        return FakeOpener(state)

    request = type("request", (), {
        "Request": Request,
        "ProxyHandler": ProxyHandler,
        "build_opener": staticmethod(build_opener),
    })
    return type("urllib", (), {"request": request})


class FakeClock:
    def __init__(self, *values):
        self.values = list(values)
        self.calls = 0

    def time(self):
        self.calls += 1
        if not self.values:
            raise AssertionError("time() 调用次数超出预期")
        return self.values.pop(0)


def _http_env(monkeypatch, *, raw=b"RIFF001", headers=None, error=None,
              times=(100.0, 100.4)):
    state = {"opened": [], "handlers": (), "error": error,
             "response": FakeResponse(raw, dict(headers or {}))}
    monkeypatch.setattr(panel, "urllib", _fake_urllib(state))
    monkeypatch.setattr(panel, "time", FakeClock(*times))
    return state


# ---------------------------------------------------------------- no_proxy_bytes

def test_no_proxy_bytes_posts_json_without_ascii_and_reads_headers(monkeypatch):
    data = {"text": "你好", "n": 1}
    state = _http_env(monkeypatch, headers={"X-Elapsed": "1.25",
                                            "X-Voice": "voice%20a"})
    raw, elapsed, voice = panel.no_proxy_bytes("http://127.0.0.1:9880/tts",
                                               data)

    assert raw == b"RIFF001"
    assert elapsed == 1.25
    assert voice == "voice%20a"
    req, timeout = state["opened"][0]
    assert req.url == "http://127.0.0.1:9880/tts"
    assert req.data == json.dumps(data, ensure_ascii=False).encode("utf-8")
    assert "你好".encode("utf-8") in req.data
    assert req.method == "POST"
    assert req.headers == {"Content-Type": "application/json"}
    assert timeout == 300
    assert state["handlers"][0].proxies == {}
    # 有 X-Elapsed 时不再取第二次 time()
    assert panel.time.calls == 1


def test_no_proxy_bytes_explicit_timeout_passthrough(monkeypatch):
    state = _http_env(monkeypatch, headers={"X-Elapsed": "0"},
                      times=(1.0,))
    raw, elapsed, voice = panel.no_proxy_bytes("u", {}, timeout=7)

    assert elapsed == 0.0
    assert voice == ""
    assert state["opened"][0][1] == 7
    assert raw == b"RIFF001"


def test_no_proxy_bytes_falls_back_to_measured_elapsed(monkeypatch):
    _http_env(monkeypatch, headers={}, times=(10.0, 10.4))
    raw, elapsed, voice = panel.no_proxy_bytes("u", {})

    assert raw == b"RIFF001"
    assert elapsed == pytest.approx(0.4)
    assert voice == ""
    assert panel.time.calls == 2


def test_no_proxy_bytes_propagates_open_error(monkeypatch):
    _http_env(monkeypatch, error=OSError("refused"))
    with pytest.raises(OSError, match="refused"):
        panel.no_proxy_bytes("u", {})


# ---------------------------------------------------------------- index_synth

_DEFAULT = object()


def _synth_env(monkeypatch, *, running=True, health=_DEFAULT, duration=1.25,
               synth_result=(b"RIFFfake", 1.2345, "voice")):
    calls = []
    seen = {"synth": [], "wav": []}
    monkeypatch.setattr(panel, "INDEX_PORT", 9880)
    monkeypatch.setattr(panel, "port_open",
                        lambda p, host="127.0.0.1", timeout=0.5:
                        calls.append(("port", p)) or running)
    monkeypatch.setattr(panel, "index_health",
                        lambda timeout=1.5:
                        calls.append(("health", timeout))
                        or ({"ok": True} if health is _DEFAULT else health))

    def fake_no_proxy(url, data, timeout=300):
        seen["synth"].append((url, data, timeout))
        calls.append(("synth",))
        return synth_result

    def fake_wav(raw):
        seen["wav"].append(raw)
        calls.append(("wav",))
        return duration

    monkeypatch.setattr(panel, "no_proxy_bytes", fake_no_proxy)
    monkeypatch.setattr(panel, "wav_duration_bytes", fake_wav)
    return calls, seen


def test_synth_happy_path_payload_and_result(monkeypatch):
    calls, seen = _synth_env(
        monkeypatch, synth_result=(b"RIFFfake", 1.2345,
                                   "%E4%BD%A0%E5%A5%BD"))
    out = panel.index_synth({
        "text": "  你好  ",
        "speaker": "alice",
        "emo_vector": [-1, 0.5, 0, 0, 0, 0, 0, 2],
    })

    assert out == {
        "ok": True,
        "audio": base64.b64encode(b"RIFFfake").decode("ascii"),
        "elapsed": 1.23,
        "voice": "你好",
        "duration": 1.25,
    }
    assert seen["synth"] == [(
        "http://127.0.0.1:9880/tts",
        {"text": "你好", "speaker": "alice", "emo_alpha": 1.0,
         "interval_silence": 200, "max_tokens": 120,
         "emo_vector": [0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0]},
        300,
    )]
    assert seen["wav"] == [b"RIFFfake"]
    assert calls == [("port", 9880), ("health", 1.2), ("synth",), ("wav",)]


def test_synth_defaults_and_no_emo_vector_key(monkeypatch):
    _, seen = _synth_env(monkeypatch, duration=None,
                         synth_result=(b"x", 0.4, ""))
    out = panel.index_synth({"text": " hi "})

    assert out["elapsed"] == 0.4
    assert out["voice"] == ""
    assert out["duration"] is None
    assert seen["synth"][0][1] == {
        "text": "hi", "speaker": "", "emo_alpha": 1.0,
        "interval_silence": 200, "max_tokens": 120,
    }
    assert seen["synth"][0][2] == 300


def test_synth_explicit_overrides_coerced(monkeypatch):
    _, seen = _synth_env(monkeypatch)
    panel.index_synth({
        "text": "x",
        "speaker": None,
        "emo_alpha": "0.7",
        "interval_silence": "50",
        "max_tokens": "64",
        "timeout": "12",
    })
    payload = seen["synth"][0][1]
    assert payload["speaker"] == ""
    assert payload["emo_alpha"] == 0.7
    assert payload["interval_silence"] == 50
    assert payload["max_tokens"] == 64
    assert seen["synth"][0][2] == 12


@pytest.mark.parametrize("vec", [
    [1, 0, 0, 0, 0, 0, 0],            # 长度不足
    [0, 0, 0, 0, 0, 0, 0, 0],         # 8 个但全零
    [-1, -2, -3, -4, -5, -6, -7, -8], # 截断后全零
])
def test_synth_emo_vector_gate(monkeypatch, vec):
    _, seen = _synth_env(monkeypatch)
    panel.index_synth({"text": "x", "emo_vector": vec})
    assert "emo_vector" not in seen["synth"][0][1]


@pytest.mark.parametrize("health", [None, {}, {"ok": False}])
def test_synth_not_ready_branches(monkeypatch, health):
    calls, seen = _synth_env(monkeypatch, health=health)
    with pytest.raises(RuntimeError,
                       match="模型还在加载，等状态变成「就绪」再试"):
        panel.index_synth({"text": "x"})
    assert calls == [("port", 9880), ("health", 1.2)]
    assert seen["synth"] == []


def test_synth_warm_running_rejected(monkeypatch):
    calls, _ = _synth_env(monkeypatch, health={"ok": True,
                                               "warm": {"state": "running"}})
    with pytest.raises(RuntimeError, match="正在热身"):
        panel.index_synth({"text": "x"})
    assert calls == [("port", 9880), ("health", 1.2)]


def test_synth_port_closed_rejected_before_health(monkeypatch):
    calls, _ = _synth_env(monkeypatch, running=False)
    with pytest.raises(RuntimeError,
                       match="IndexTTS-2 服务没启动，先点「启动服务」"):
        panel.index_synth({"text": "x"})
    assert calls == [("port", 9880)]


@pytest.mark.parametrize("body", [{}, {"text": ""}, {"text": "   "},
                                  {"text": None}])
def test_synth_empty_text_rejected(monkeypatch, body):
    calls, seen = _synth_env(monkeypatch)
    with pytest.raises(RuntimeError, match="文本为空"):
        panel.index_synth(body)
    assert calls == [("port", 9880), ("health", 1.2)]
    assert seen["synth"] == []


# ---------------------------------------------------------------- 服务独立测试

SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _service():
    """延迟导入服务，保证迁移前也能先跑 panel 基线用例。"""
    from open_llm_vtuber.console.services import index_synth_service
    return index_synth_service


def test_service_imports_without_panel_or_panel_events():
    code = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "import open_llm_vtuber.console.services.index_synth_service as s\n"
        "assert 'panel' not in sys.modules, 'service 反向导入了 panel'\n"
        "assert 'panel_events' not in sys.modules, 'service 反向导入了 panel_events'\n"
        "assert s.DEFAULT_TIMEOUT == 300\n"
        "assert s.HEALTH_TIMEOUT == 1.2\n"
    ) % str(SRC)
    subprocess.run([sys.executable, "-c", code], cwd=str(ROOT),
                   check=True, capture_output=True, text=True)


def test_service_no_proxy_bytes_injected_transport():
    svc = _service()
    state = {"opened": [], "handlers": (), "error": None,
             "response": FakeResponse(b"RIFFsvc",
                                      {"X-Elapsed": "1.5",
                                       "X-Voice": "v%20x"})}
    raw, elapsed, voice = svc.no_proxy_bytes(
        "http://127.0.0.1:9880/tts", {"text": "你好"}, timeout=9,
        urllib_module=_fake_urllib(state),
        time_module=FakeClock(100.0))

    assert (raw, elapsed, voice) == (b"RIFFsvc", 1.5, "v%20x")
    req, timeout = state["opened"][0]
    assert req.url == "http://127.0.0.1:9880/tts"
    assert req.data == json.dumps({"text": "你好"},
                                  ensure_ascii=False).encode("utf-8")
    assert req.method == "POST"
    assert req.headers == {"Content-Type": "application/json"}
    assert timeout == 9
    assert state["handlers"][0].proxies == {}


def test_service_no_proxy_bytes_measured_elapsed_and_error():
    svc = _service()
    state = {"opened": [], "handlers": (), "error": None,
             "response": FakeResponse(b"raw", {})}
    raw, elapsed, voice = svc.no_proxy_bytes(
        "u", {}, urllib_module=_fake_urllib(state),
        time_module=FakeClock(3.0, 3.25))
    assert (raw, elapsed, voice) == (b"raw", 0.25, "")

    state["error"] = OSError("refused")
    with pytest.raises(OSError, match="refused"):
        svc.no_proxy_bytes("u", {}, urllib_module=_fake_urllib(state),
                           time_module=FakeClock(1.0))


def _service_synth(*, running=True, health=_DEFAULT, duration=2.5,
                   result=(b"RIFFsvc", 1.236, "%E4%BD%A0%E5%A5%BD")):
    calls = []
    seen = {"synth": [], "wav": []}

    def port_open(port):
        calls.append(("port", port))
        return running

    def probe(timeout):
        calls.append(("health", timeout))
        return {"ok": True} if health is _DEFAULT else health

    def fake_synth(url, data, timeout=300):
        seen["synth"].append((url, data, timeout))
        calls.append(("synth",))
        return result

    def fake_wav(raw):
        seen["wav"].append(raw)
        calls.append(("wav",))
        return duration

    return _service(), calls, seen, {
        "port_open": port_open, "health": probe,
        "no_proxy_bytes": fake_synth, "wav_duration_bytes": fake_wav,
        "port": 9880, "base64_module": base64,
        "unquote": unquote,
    }


def test_service_synth_payload_result_and_order():
    svc, calls, seen, kwargs = _service_synth()
    out = svc.synth({
        "text": "  你好  ",
        "speaker": "alice",
        "emo_vector": [-1, 0.5, 0, 0, 0, 0, 0, 2],
    }, **kwargs)

    assert out == {
        "ok": True,
        "audio": base64.b64encode(b"RIFFsvc").decode("ascii"),
        "elapsed": 1.24,
        "voice": "你好",
        "duration": 2.5,
    }
    assert seen["synth"] == [(
        "http://127.0.0.1:9880/tts",
        {"text": "你好", "speaker": "alice", "emo_alpha": 1.0,
         "interval_silence": 200, "max_tokens": 120,
         "emo_vector": [0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0]},
        300,
    )]
    assert seen["wav"] == [b"RIFFsvc"]
    assert calls == [("port", 9880), ("health", 1.2), ("synth",), ("wav",)]


def test_service_synth_defaults_and_overrides():
    svc, _, seen, kwargs = _service_synth(duration=None,
                                          result=(b"x", 0.4, ""))
    out = svc.synth({"text": " hi "}, **kwargs)
    assert out["duration"] is None
    assert out["voice"] == ""
    assert out["elapsed"] == 0.4
    assert seen["synth"][0][1] == {
        "text": "hi", "speaker": "", "emo_alpha": 1.0,
        "interval_silence": 200, "max_tokens": 120,
    }
    assert seen["synth"][0][2] == 300

    svc, _, seen, kwargs = _service_synth()
    svc.synth({"text": "x", "speaker": None, "emo_alpha": "0.7",
               "interval_silence": "50", "max_tokens": "64",
               "timeout": "12"}, **kwargs)
    payload = seen["synth"][0][1]
    assert payload["speaker"] == ""
    assert payload["emo_alpha"] == 0.7
    assert payload["interval_silence"] == 50
    assert payload["max_tokens"] == 64
    assert seen["synth"][0][2] == 12


@pytest.mark.parametrize("vec", [
    [1, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0],
    [-1, -2, -3, -4, -5, -6, -7, -8],
])
def test_service_synth_emo_vector_gate(vec):
    svc, _, seen, kwargs = _service_synth()
    svc.synth({"text": "x", "emo_vector": vec}, **kwargs)
    assert "emo_vector" not in seen["synth"][0][1]


@pytest.mark.parametrize("health", [None, {}, {"ok": False}])
def test_service_synth_not_ready(health):
    svc, calls, seen, kwargs = _service_synth(health=health)
    with pytest.raises(RuntimeError,
                       match="模型还在加载，等状态变成「就绪」再试"):
        svc.synth({"text": "x"}, **kwargs)
    assert calls == [("port", 9880), ("health", 1.2)]
    assert seen["synth"] == []


def test_service_synth_running_state_rejections():
    svc, calls, seen, kwargs = _service_synth(running=False)
    with pytest.raises(RuntimeError, match="IndexTTS-2 服务没启动"):
        svc.synth({"text": "x"}, **kwargs)
    assert calls == [("port", 9880)]

    svc, calls, seen, kwargs = _service_synth(
        health={"ok": True, "warm": {"state": "running"}})
    with pytest.raises(RuntimeError, match="正在热身"):
        svc.synth({"text": "x"}, **kwargs)
    assert calls == [("port", 9880), ("health", 1.2)]
    assert seen["synth"] == []


@pytest.mark.parametrize("body", [{}, {"text": ""}, {"text": "   "},
                                  {"text": None}])
def test_service_synth_empty_text(body):
    svc, calls, seen, kwargs = _service_synth()
    with pytest.raises(RuntimeError, match="文本为空"):
        svc.synth(body, **kwargs)
    assert calls == [("port", 9880), ("health", 1.2)]
    assert seen["synth"] == []


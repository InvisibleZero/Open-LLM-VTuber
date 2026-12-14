"""panel.Handler 的 HTTP transport 特征测试（假 socket / 假路由表，不开端口）。

Handler 是传输层：路由表、动态分发、404/500、trace_id、body 解析与 socket
异常吞掉都留在 panel；这里不启服务、不绑定真实端口，只用 BytesIO 代替
rfile/wfile，用假 span 记录 fail/set，验证：
- GET 静态页 200 / HTML 缺失 500 / 读取异常 500，且静态路由不进事件流；
- favicon、robots 未记录路由仍是 404 + ok:false，且不建 span；
- GET 普通路由收到 parse_qs 结果并 mark，未知路由 404 且 span.fail("not found")；
- GET 二进制命中按字节 + Content-Type 回包并记 bytes，未命中 404；
- 路由抛异常统一 500，响应体带 trace_id；Content-Type / Cache-Control 不变；
- POST 未知路由读 body 后仍回 200 + ok:false；已知路由把解析后的 dict 传入；
- Content-Length 缺失 / 为 0 / 非法 JSON 都回 {}，不让解析错误变成 500；
- 回包时 BrokenPipeError / ConnectionAbortedError 被吞掉，不影响请求线程。
"""

import asyncio
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from src.open_llm_vtuber.config_manager.utils import read_yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import panel  # noqa: E402 (repository path bootstrap above)


class FakeSpan:
    """只实现 Handler 用到的上下文管理、fail、set 与 trace_id。"""

    def __init__(self, path, method, payload):
        self.path = path
        self.method = method
        self.payload = payload
        self.trace_id = "tr-1"
        self.failures = []
        self.sets = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def fail(self, reason):
        self.failures.append(reason)

    def set(self, key, value):
        self.sets[key] = value


@pytest.fixture
def trace(monkeypatch):
    spans = []
    marks = []

    def route_span(path, method, payload=None):
        sp = FakeSpan(path, method, payload)
        spans.append(sp)
        return sp

    monkeypatch.setattr(panel, "_route_span", route_span)
    monkeypatch.setattr(panel, "_mark_span", lambda sp, result: marks.append((sp, result)))
    return SimpleNamespace(spans=spans, marks=marks)


def _handler(path="/", body=b"", headers=None, wfile=None):
    """不跑 BaseHTTPRequestHandler.__init__，只装好收发所需的属性。"""
    h = object.__new__(panel.Handler)
    h.path = path
    h.command = "GET"
    h.request_version = "HTTP/1.1"
    h.requestline = f"GET {path} HTTP/1.1"
    h.client_address = ("127.0.0.1", 1)
    h.headers = {} if headers is None else headers
    h.rfile = io.BytesIO(body)
    h.wfile = io.BytesIO() if wfile is None else wfile
    h._headers_buffer = []
    return h


def _response(handler):
    raw = handler.wfile.getvalue()
    head, _, body = raw.partition(b"\r\n\r\n")
    lines = head.split(b"\r\n")
    status = int(lines[0].split(b" ")[1])
    headers = {}
    for line in lines[1:]:
        key, _, value = line.partition(b":")
        headers[key.decode().lower()] = value.decode().strip()
    return status, headers, body


def _json_body(body):
    return json.loads(body.decode("utf-8"))


# ---------------------------------------------------------------- GET 静态页

def test_get_quiet_route_serves_html_body(tmp_path, monkeypatch, trace):
    html = tmp_path / "panel.html"
    html.write_text("<h1>控制台</h1>", encoding="utf-8")
    monkeypatch.setattr(panel, "HTML", str(html))
    h = _handler("/")
    h.do_GET()
    status, headers, body = _response(h)
    assert status == 200
    assert headers["content-type"] == "text/html; charset=utf-8"
    assert headers["cache-control"] == "no-store"
    assert body.decode("utf-8") == "<h1>控制台</h1>"
    assert trace.spans == []


@pytest.mark.parametrize("path", ["/", "/index.html"])
def test_get_quiet_route_missing_html_is_500(tmp_path, monkeypatch, trace, path):
    monkeypatch.setattr(panel, "HTML", str(tmp_path / "missing.html"))
    h = _handler(path)
    h.do_GET()
    status, headers, body = _response(h)
    assert status == 500
    assert headers["content-type"] == "text/plain; charset=utf-8"
    assert body.decode("utf-8") == "panel.html 缺失"
    assert trace.spans == []


def test_get_quiet_route_read_error_is_500(tmp_path, monkeypatch, trace):
    html = tmp_path / "panel.html"
    html.write_text("x", encoding="utf-8")
    monkeypatch.setattr(panel, "HTML", str(html))
    logs = []
    monkeypatch.setattr(panel, "log_block", lambda text, tag: logs.append((text, tag)))

    def boom(path):
        raise OSError("读不了")

    monkeypatch.setattr(panel, "read_text", boom)
    h = _handler("/")
    h.do_GET()
    status, headers, body = _response(h)
    assert status == 500
    assert headers["content-type"] == "text/plain; charset=utf-8"
    assert body.decode("utf-8") == "OSError: 读不了"
    assert logs and logs[0][1] == "error"
    assert "OSError: 读不了" in logs[0][0]


# ---------------------------------------------------------------- GET 路由

@pytest.mark.parametrize("path", ["/favicon.ico", "/robots.txt"])
def test_get_unrecorded_route_404_without_span(path, trace):
    h = _handler(path)
    h.do_GET()
    status, headers, body = _response(h)
    assert status == 404
    assert headers["content-type"] == "application/json; charset=utf-8"
    assert _json_body(body) == {"ok": False, "msg": "not found"}
    assert trace.spans == []


def test_get_unknown_route_404_fails_span(trace):
    h = _handler("/api/nope?x=1")
    h.do_GET()
    status, _, body = _response(h)
    assert status == 404
    assert _json_body(body) == {"ok": False, "msg": "not found"}
    assert len(trace.spans) == 1
    assert trace.spans[0].path == "/api/nope"
    assert trace.spans[0].payload == {"x": "1"}
    assert trace.spans[0].failures == ["not found"]


def test_get_route_receives_parsed_query_and_marks(monkeypatch, trace):
    def fn(q):
        return {"ok": True, "q": q}

    monkeypatch.setitem(panel.GET_ROUTES, "/api/x", fn)
    h = _handler("/api/x?a=1&a=2&b=3")
    h.do_GET()
    status, _, body = _response(h)
    assert status == 200
    assert _json_body(body) == {"ok": True, "q": {"a": ["1", "2"], "b": ["3"]}}
    assert trace.spans[0].payload == {"a": "1", "b": "3"}
    assert trace.marks == [(trace.spans[0], {"ok": True, "q": {"a": ["1", "2"], "b": ["3"]}})]


def test_get_binary_hit_returns_bytes_and_records_size(monkeypatch, trace):
    monkeypatch.setitem(panel.GET_BINARY, "/api/ref", lambda q: (b"RIFF", "audio/wav"))
    h = _handler("/api/ref?name=a.wav")
    h.do_GET()
    status, headers, body = _response(h)
    assert status == 200
    assert headers["content-type"] == "audio/wav"
    assert body == b"RIFF"
    assert trace.spans[0].sets == {"bytes": 4}
    assert trace.marks == []


def test_get_binary_miss_404(monkeypatch, trace):
    monkeypatch.setitem(panel.GET_BINARY, "/api/ref", lambda q: None)
    h = _handler("/api/ref?name=gone.wav")
    h.do_GET()
    status, _, body = _response(h)
    assert status == 404
    assert _json_body(body) == {"ok": False, "msg": "音色不存在"}
    assert trace.spans[0].failures == ["音色不存在"]


def test_get_route_exception_500_with_trace_id(monkeypatch, trace):
    def boom(q):
        raise ValueError("炸了")

    monkeypatch.setitem(panel.GET_ROUTES, "/api/boom", boom)
    logs = []
    monkeypatch.setattr(panel, "log_block", lambda text, tag: logs.append((text, tag)))
    h = _handler("/api/boom")
    h.do_GET()
    status, headers, body = _response(h)
    assert status == 500
    assert headers["content-type"] == "application/json; charset=utf-8"
    assert headers["cache-control"] == "no-store"
    assert _json_body(body) == {
        "ok": False, "msg": "ValueError: 炸了", "trace_id": "tr-1"}
    assert logs and logs[0][1] == "error"


# ---------------------------------------------------------------- POST

def test_post_unknown_route_reads_body_and_returns_200(trace):
    headers = {"Content-Length": "9"}
    h = _handler("/api/nope", body=b'{"a": 1}', headers=headers)
    h.do_POST()
    status, _, body = _response(h)
    assert status == 200
    assert _json_body(body) == {"ok": False, "msg": "not found"}
    assert trace.spans[0].payload == {"a": 1}
    assert trace.spans[0].failures == ["not found"]


def test_post_unknown_route_with_bad_json_still_ok_false(trace):
    h = _handler("/api/nope", body=b"bad", headers={"Content-Length": "3"})
    h.do_POST()
    status, _, body = _response(h)
    assert status == 200
    assert _json_body(body) == {"ok": False, "msg": "not found"}
    assert trace.spans[0].payload == {}


def test_post_known_route_gets_parsed_body(monkeypatch, trace):
    seen = []

    def fn(body):
        seen.append(body)
        return {"ok": True, "echo": body}

    monkeypatch.setitem(panel.POST_ROUTES, "/api/echo", fn)
    h = _handler("/api/echo", body=b'{"x": 2}', headers={"Content-Length": "8"})
    h.do_POST()
    status, _, body = _response(h)
    assert status == 200
    assert seen == [{"x": 2}]
    assert _json_body(body) == {"ok": True, "echo": {"x": 2}}
    assert trace.marks == [(trace.spans[0], {"ok": True, "echo": {"x": 2}})]


@pytest.mark.parametrize("headers,raw", [
    ({}, b""),
    ({"Content-Length": "0"}, b""),
    ({"Content-Length": "3"}, b"not-json"),
])
def test_post_body_falls_back_to_empty_dict(monkeypatch, trace, headers, raw):
    seen = []
    monkeypatch.setitem(panel.POST_ROUTES, "/api/echo", lambda b: seen.append(b) or {"ok": True})
    h = _handler("/api/echo", body=raw, headers=headers)
    h.do_POST()
    assert seen == [{}]


def test_post_route_exception_500_with_trace_id(monkeypatch, trace):
    def boom(body):
        raise RuntimeError("写失败")

    monkeypatch.setitem(panel.POST_ROUTES, "/api/boom", boom)
    monkeypatch.setattr(panel, "log_block", lambda text, tag: None)
    h = _handler("/api/boom")
    h.do_POST()
    status, _, body = _response(h)
    assert status == 500
    assert _json_body(body) == {
        "ok": False, "msg": "RuntimeError: 写失败", "trace_id": "tr-1"}


# ---------------------------------------------------------------- socket

@pytest.mark.parametrize("exc", [BrokenPipeError, ConnectionAbortedError])
def test_send_swallows_broken_socket(exc):
    class FailSecondWrite:
        def __init__(self):
            self.writes = 0

        def write(self, data):
            self.writes += 1
            if self.writes > 1:
                raise exc()

    wfile = FailSecondWrite()
    h = _handler(wfile=wfile)
    h._send(200, "ok")
    assert wfile.writes == 2


@pytest.mark.parametrize("clear", [False, True], ids=["preserve", "clear"])
def test_console_credential_is_write_only(tmp_path, monkeypatch, clear):
    from types import ModuleType
    from unittest.mock import Mock

    from scripts.live_bridge import LiveBridge
    from src.open_llm_vtuber.config_manager.live import LiveConfig

    old_key = "SYNTHETIC_OLD_CONSOLE_API_KEY"
    key = "SYNTHETIC_CONSOLE_API_KEY"
    conf = tmp_path / "conf.yaml"
    conf.write_text(
        f'live_config:\n  bilibili_live:\n    room_ids: [1]\n    sessdata: "{old_key}"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(panel, "CONF", str(conf))
    monkeypatch.setattr(panel, "_refresh_event_context", lambda: None)
    monkeypatch.setattr(panel, "POLL_SLOW_MS", 0)
    monkeypatch.setitem(panel.GET_ROUTES, "/api/state", lambda _: {"conf": panel.state_conf()})
    events = []
    monkeypatch.setattr(panel.panel_events, "panel_events_write", events.append)

    def save(values):
        body = json.dumps({"__kind": "live", **values}).encode()
        handler = _handler("/api/save", body=body, headers={"Content-Length": str(len(body))})
        handler.do_POST()
        code, _, body = _response(handler)
        assert code == 200 and _json_body(body)["ok"]
        assert key.encode() not in body and old_key.encode() not in body

    before = panel._config_hash()
    save({"live.sessdata": key})
    assert panel._config_hash() == before  # A credential-only change does not change the fingerprint.
    save({"live.sessdata": ""} if clear else {"live.room_ids": [1]})
    assert panel._config_hash() == before

    handler = _handler("/api/state")
    handler.do_GET()
    code, _, body = _response(handler)
    assert code == 200
    values = _json_body(body)["conf"]
    assert "live.sessdata" not in values
    assert values["live.sessdata_configured"] is (not clear)
    assert key.encode() not in body and old_key.encode() not in body

    output = "".join(panel.panel_events._encode(event) for event in events)
    assert old_key not in output and key not in output
    assert '"changes": {"live.sessdata": true}' in output
    assert '"config_fields": {"live.sessdata": true}' in output
    assert all("payload" not in event["fields"] for event in events if event["name"] == "/api/save")

    # Use the bridge's real config field, but stop at cookie hand-off before
    # constructing an HTTP session or invoking any SDK/live code.
    live = LiveConfig.model_validate(read_yaml(str(conf))["live_config"]).bilibili_live
    assert live.sessdata == ("" if clear else key)
    sdk = ModuleType("blivedm")
    monkeypatch.setitem(sys.modules, "blivedm", sdk)
    monkeypatch.setitem(sys.modules, "blivedm.handlers", SimpleNamespace(BaseHandler=object))
    monkeypatch.setitem(sys.modules, "blivedm.models", SimpleNamespace(web=SimpleNamespace(DanmakuMessage=object)))

    class StopBeforeNetwork(Exception):
        pass

    session = Mock(side_effect=StopBeforeNetwork)
    monkeypatch.setitem(sys.modules, "aiohttp", SimpleNamespace(ClientSession=session))
    bridge = SimpleNamespace(sessdata=live.sessdata, room_ids=live.room_ids)
    with pytest.raises(StopBeforeNetwork):
        asyncio.run(LiveBridge.run_bilibili(bridge))
    session.assert_called_once_with(cookies={} if clear else {"SESSDATA": key})


def test_console_failed_save_does_not_log_or_return_credential(tmp_path, monkeypatch):
    key = "SYNTHETIC_CONSOLE_API_KEY"
    conf = tmp_path / "conf.yaml"
    conf.write_text("live_config:\n  bilibili_live:\n    sessdata: ''\n", encoding="utf-8")
    monkeypatch.setattr(panel, "CONF", str(conf))
    monkeypatch.setattr(panel, "_refresh_event_context", lambda: None)
    events, logs = [], []
    monkeypatch.setattr(panel.panel_events, "panel_events_write", events.append)
    monkeypatch.setattr(panel, "log_block", lambda message, tag: logs.append(message))

    def fail_write(_path, text):
        raise OSError(text)  # Simulate an exception containing the full write buffer.

    monkeypatch.setattr(panel, "atomic_write", fail_write)
    body = json.dumps({"__kind": "live", "live.sessdata": key}).encode()
    handler = _handler("/api/save", body=body, headers={"Content-Length": str(len(body))})
    handler.do_POST()
    code, _, body = _response(handler)
    assert code == 500
    assert _json_body(body)["trace_id"] == events[0]["trace_id"]
    assert events[0]["status"] == "fail" and events[0]["fields"]["error"] == "OSError"
    assert key not in json.dumps([events, logs, _json_body(body)])


def test_console_invalid_config_response_does_not_expose_yaml_snippet(tmp_path, monkeypatch):
    key = "SYNTHETIC_CONSOLE_API_KEY"
    conf = tmp_path / "conf.yaml"
    conf.write_text(f"live_config: [\n  sessdata: {key}, }}\n", encoding="utf-8")
    monkeypatch.setattr(panel, "CONF", str(conf))
    monkeypatch.setattr(panel, "_refresh_event_context", lambda: None)
    monkeypatch.setitem(panel.GET_ROUTES, "/api/state", lambda _: {"conf": panel.state_conf()})
    events, logs = [], []
    monkeypatch.setattr(panel.panel_events, "panel_events_write", events.append)
    monkeypatch.setattr(panel, "log_block", lambda message, tag: logs.append(message))

    handler = _handler("/api/state")
    handler.do_GET()
    code, _, body = _response(handler)
    assert code == 500
    payload = _json_body(body)
    assert "ParserError" in payload["msg"]
    assert key not in json.dumps([events, logs, payload])


def test_send_encodes_text_and_sets_json_headers():
    h = _handler()
    h._send(201, "完成")
    status, headers, body = _response(h)
    assert status == 201
    assert headers["content-type"] == "application/json; charset=utf-8"
    assert headers["content-length"] == "6"
    assert headers["cache-control"] == "no-store"
    assert body == "完成".encode()

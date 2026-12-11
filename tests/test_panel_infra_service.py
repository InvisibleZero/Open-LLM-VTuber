# -*- coding: utf-8 -*-
"""panel 基础设施层（日志 / 埋点上下文 / 进程与端口 / 文件与 HTTP）特征测试。

先对旧 panel.py 里的同名函数跑通并记录基线，再迁移到
console/services/{log_service,event_context_service,process_service,
fs_service,http_service}.py；迁移后 panel 只留同名同签名薄包装，
同一批用例必须继续通过，证明：

- log / log_block：条目结构、序号、时间与 tag，LOG / LOG_LOCK / _log_seq
  仍是调用时的注入源；panel.log 被替换后 log_block 仍走替换后的实现；
- _code_version / _config_hash：git 调用参数、md5 前 12 位、失败回落 unknown；
- _refresh_event_context：代码版本只登记一次，conf 只在 mtime 变化时重读，
  模型名与配置指纹按旧口径登记；_CODE_VERSION / _CTX_MTIME 仍可外部观察；
- _route_span / _mark_span：快照路由不抄 payload、轮询路由只留慢的、
  ok=False 记为失败；
- no_proxy_open / port_open / port_pid / kill_tree：请求与子进程参数不变，
  网络与 socket 全部假实现，不真实联网、不真实杀进程；
- backup / atomic_write / read_text / latest_adapter：只在 tmp_path 落文件，
  backup / atomic_write 的相互替换点仍生效；
- ollama_models：走调用时的 no_proxy_open 与 OLLAMA_BASE；
- _spawn：命令、环境、creationflags、日志与泵线程行为不变，Popen / Thread
  全部假实现，不启动真实进程；
- 服务模块不反向 import panel / panel_events。

所有外部副作用都换成假实现或落 tmp_path；不联网、不启动/停止进程、
不写真实配置、模型、训练、直播或日志文件。
"""

import hashlib
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import panel  # noqa: E402
import panel_events  # noqa: E402


# ---------------------------------------------------------------- log / log_block

def test_log_appends_structured_entry(monkeypatch):
    store, seq = [], [0]
    monkeypatch.setattr(panel, "LOG", store)
    monkeypatch.setattr(panel, "LOG_LOCK", threading.Lock())
    monkeypatch.setattr(panel, "_log_seq", seq)
    monkeypatch.setattr(panel.time, "strftime", lambda fmt: "12:34:56")

    out = panel.log(" hello\n", "tag1")

    assert out == " hello"
    assert store == [{
        "i": 1, "t": "12:34:56", "tag": "tag1", "s": " hello"}]
    assert seq == [1]


def test_log_increments_sequence(monkeypatch):
    store, seq = [], [7]
    monkeypatch.setattr(panel, "LOG", store)
    monkeypatch.setattr(panel, "LOG_LOCK", threading.Lock())
    monkeypatch.setattr(panel, "_log_seq", seq)
    monkeypatch.setattr(panel.time, "strftime", lambda fmt: "00:00:00")

    panel.log("a")
    panel.log(123)

    assert [e["i"] for e in store] == [8, 9]
    assert [e["s"] for e in store] == ["a", "123"]


def test_log_block_splits_lines_and_uses_patched_log(monkeypatch):
    calls = []

    def fake_log(text, tag="panel"):
        calls.append((text, tag))
        return str(text)

    monkeypatch.setattr(panel, "log", fake_log)

    panel.log_block("甲\n乙\n", "rag")

    assert calls == [("甲", "rag"), ("乙", "rag")]


# ---------------------------------------------------------------- 版本与配置指纹

def test_code_version_calls_git_with_expected_args(monkeypatch):
    calls = []

    class Result:
        stdout = "abc1234\n"

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return Result()

    monkeypatch.setattr(panel.subprocess, "run", fake_run)

    assert panel._code_version() == "abc1234"
    assert calls == [(
        ["git", "rev-parse", "--short", "HEAD"],
        {"cwd": panel.ROOT, "capture_output": True,
         "text": True, "timeout": 5},
    )]


@pytest.mark.parametrize("stdout", ["", "\n", None])
def test_code_version_empty_or_none_is_unknown(monkeypatch, stdout):
    class Result:
        pass

    result = Result()
    result.stdout = stdout
    monkeypatch.setattr(panel.subprocess, "run", lambda *a, **k: result)

    assert panel._code_version() == "unknown"


def test_code_version_failure_is_unknown(monkeypatch):
    def boom(*a, **k):
        raise OSError("git missing")

    monkeypatch.setattr(panel.subprocess, "run", boom)

    assert panel._code_version() == "unknown"


def test_config_hash_md5_prefix_of_conf_text(monkeypatch):
    monkeypatch.setattr(panel, "CONF", "C:/fake/conf.yaml")
    monkeypatch.setattr(panel, "read_text", lambda path: "人设: 测试\n")

    expect = hashlib.md5("人设: 测试\n".encode("utf-8")).hexdigest()[:12]
    assert panel._config_hash() == expect


def test_config_hash_failure_is_unknown(monkeypatch):
    def boom(path):
        raise OSError("gone")

    monkeypatch.setattr(panel, "read_text", boom)

    assert panel._config_hash() == "unknown"


def test_refresh_event_context_registers_code_once_and_reloads_on_mtime(
        monkeypatch):
    contexts = []
    reads = []
    clock = {"mtime": 100.0}

    monkeypatch.setattr(panel, "_CODE_VERSION", None)
    monkeypatch.setattr(panel, "_CTX_MTIME", None)
    monkeypatch.setattr(panel, "_code_version", lambda: "v1")
    monkeypatch.setattr(panel, "CONF", "C:/fake/conf.yaml")
    monkeypatch.setattr(panel, "load_conf", lambda: {"llm": {"model": "m1"}})
    monkeypatch.setattr(panel, "get_path",
                        lambda conf, path, default: conf["llm"]["model"])
    monkeypatch.setattr(panel, "read_text",
                        lambda path: reads.append(path) or "cfg")
    monkeypatch.setattr(panel.os.path, "getmtime", lambda path: clock["mtime"])
    monkeypatch.setattr(panel_events, "panel_events_set_context",
                        lambda **kw: contexts.append(kw))

    panel._refresh_event_context()
    assert panel._CODE_VERSION == "v1"
    assert panel._CTX_MTIME == 100.0
    expected_hash = hashlib.md5(b"cfg").hexdigest()[:12]
    assert contexts == [
        {"code": "v1"},
        {"model": "m1", "config": expected_hash},
    ]
    assert reads == ["C:/fake/conf.yaml"]

    # mtime 未变：不重读 conf，也不再登记版本
    panel._refresh_event_context()
    assert contexts == [
        {"code": "v1"},
        {"model": "m1", "config": expected_hash},
    ]
    assert reads == ["C:/fake/conf.yaml"]

    # mtime 变化：重读一次模型与配置
    clock["mtime"] = 200.0
    monkeypatch.setattr(panel, "load_conf", lambda: {"llm": {"model": "m2"}})
    panel._refresh_event_context()
    assert contexts[-1] == {
        "model": "m2", "config": expected_hash}
    assert reads == ["C:/fake/conf.yaml", "C:/fake/conf.yaml"]


def test_refresh_event_context_missing_conf_only_sets_code(monkeypatch):
    contexts = []
    monkeypatch.setattr(panel, "_CODE_VERSION", None)
    monkeypatch.setattr(panel, "_CTX_MTIME", None)
    monkeypatch.setattr(panel, "_code_version", lambda: "v9")
    monkeypatch.setattr(panel, "CONF", "C:/fake/conf.yaml")
    monkeypatch.setattr(panel_events, "panel_events_set_context",
                        lambda **kw: contexts.append(kw))

    def gone(path):
        raise OSError("missing")

    monkeypatch.setattr(panel.os.path, "getmtime", gone)

    panel._refresh_event_context()

    assert contexts == [{"code": "v9"}]
    assert panel._CTX_MTIME is None


def test_refresh_event_context_keeps_state_when_context_emit_raises(monkeypatch):
    monkeypatch.setattr(panel, "_CODE_VERSION", None)
    monkeypatch.setattr(panel, "_CTX_MTIME", None)
    monkeypatch.setattr(panel, "_code_version", lambda: "v2")
    monkeypatch.setattr(panel, "CONF", "C:/fake/conf.yaml")
    monkeypatch.setattr(panel.os.path, "getmtime", lambda path: 77.0)
    monkeypatch.setattr(panel, "load_conf", lambda: {"llm": {"model": "m"}})
    monkeypatch.setattr(panel, "get_path",
                        lambda conf, path, default: conf["llm"]["model"])
    monkeypatch.setattr(panel, "read_text", lambda path: "cfg")

    def emit(**kw):
        if "model" in kw:
            raise RuntimeError("emit failed")

    monkeypatch.setattr(panel_events, "panel_events_set_context", emit)

    with pytest.raises(RuntimeError):
        panel._refresh_event_context()

    # 旧实现的时序：代码版本与 mtime 在第二次登记之前已经写入
    assert panel._CODE_VERSION == "v2"
    assert panel._CTX_MTIME == 77.0


# ---------------------------------------------------------------- 路由埋点

class FakeSpan:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.min_duration_ms = None
        self.sets = []
        self.fail_msg = None

    def set(self, *args):
        self.sets.append(args)

    def fail(self, msg):
        self.fail_msg = msg


def test_route_span_snapshot_route_drops_payload(monkeypatch):
    spans = []
    refreshes = []
    monkeypatch.setattr(panel, "_SNAPSHOT_ROUTES", {"/snap"})
    monkeypatch.setattr(panel, "_POLL_ROUTES", set())
    monkeypatch.setattr(panel, "_refresh_event_context",
                        lambda: refreshes.append(1))
    monkeypatch.setattr(panel_events, "panel_events_span",
                        lambda *a, **k: spans.append(FakeSpan(*a, **k))
                        or spans[-1])

    panel._route_span("/snap", "POST", {"secret": 1})

    assert refreshes == [1]
    assert spans[0].kwargs == {
        "kind": "route", "method": "POST"}
    assert "payload" not in spans[0].kwargs


def test_route_span_passes_payload_and_marks_poll(monkeypatch):
    monkeypatch.setattr(panel, "_SNAPSHOT_ROUTES", set())
    monkeypatch.setattr(panel, "_POLL_ROUTES", {"/api/logs"})
    monkeypatch.setattr(panel, "POLL_SLOW_MS", 123)
    monkeypatch.setattr(panel, "_refresh_event_context", lambda: None)
    monkeypatch.setattr(panel_events, "panel_events_span",
                        lambda *a, **k: FakeSpan(*a, **k))

    sp = panel._route_span("/api/logs", "GET", {"after": ["1"]})

    assert sp.kwargs == {
        "kind": "route", "method": "GET", "payload": {"after": ["1"]}}
    assert sp.min_duration_ms == 123
    assert sp.sets == [("poll", True)]


def test_mark_span_ok_false_is_failure(monkeypatch):
    sp = FakeSpan()
    panel._mark_span(sp, {"ok": False, "msg": "没成功"})
    assert sp.fail_msg == "没成功"


def test_mark_span_ok_false_without_msg_uses_ok_false():
    sp = FakeSpan()
    panel._mark_span(sp, {"ok": False})
    assert sp.fail_msg == "ok=False"


@pytest.mark.parametrize("result", [
    {"ok": True},
    {"ok": None},
    {"no_ok": False},
    ["ok", False],
    None,
    False,
])
def test_mark_span_non_failure_does_nothing(result):
    sp = FakeSpan()
    panel._mark_span(sp, result)
    assert sp.fail_msg is None


# ---------------------------------------------------------------- HTTP / 端口 / 进程

class FakeResponse:
    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self.body


def test_no_proxy_open_builds_json_request(monkeypatch):
    captured = {}

    def fake_request(url, data=None, headers=None, method=None):
        captured["request"] = {
            "url": url, "data": data, "headers": headers,
            "method": method}
        return captured["request"]

    class Opener:
        def open(self, req, timeout=None):
            captured["opened"] = {"req": req, "timeout": timeout}
            return FakeResponse('{"ok": 1}'.encode("utf-8"))

    monkeypatch.setattr(panel.urllib.request, "Request", fake_request)
    monkeypatch.setattr(panel.urllib.request, "build_opener",
                        lambda *handlers: Opener())

    out = panel.no_proxy_open(
        "http://127.0.0.1:11434/api/tags",
        {"model": "m"}, timeout=3, method="POST")

    assert out == {"ok": 1}
    assert captured["request"] == {
        "url": "http://127.0.0.1:11434/api/tags",
        "data": json.dumps({"model": "m"}).encode("utf-8"),
        "headers": {"Content-Type": "application/json"},
        "method": "POST",
    }
    assert captured["opened"]["timeout"] == 3


def test_port_open_uses_socket_connect_ex(monkeypatch):
    seen = {}

    class FakeSocket:
        def __init__(self, family, kind):
            seen["family"] = family
            seen["kind"] = kind

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def settimeout(self, timeout):
            seen["timeout"] = timeout

        def connect_ex(self, addr):
            seen["addr"] = addr
            return 0

    monkeypatch.setattr(panel.socket, "socket", FakeSocket)

    assert panel.port_open(9880, host="127.0.0.2", timeout=0.25) is True
    assert seen == {
        "family": panel.socket.AF_INET,
        "kind": panel.socket.SOCK_STREAM,
        "timeout": 0.25,
        "addr": ("127.0.0.2", 9880),
    }


@pytest.mark.parametrize("code,expected", [(0, True), (1, False), (10061, False)])
def test_port_open_result_is_connect_ex_zero(monkeypatch, code, expected):
    class FakeSocket:
        def __init__(self, *a):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def settimeout(self, timeout):
            pass

        def connect_ex(self, addr):
            return code

    monkeypatch.setattr(panel.socket, "socket", FakeSocket)
    assert panel.port_open(1) is expected


def test_port_pid_parses_listening_line(monkeypatch):
    output = "\n".join([
        "  Proto  Local Address          Foreign Address        State           PID",
        "  TCP    127.0.0.1:12394        0.0.0.0:0              LISTENING       4321",
        "  TCP    127.0.0.1:123940       0.0.0.0:0              LISTENING       9999",
    ])
    calls = []

    class Result:
        stdout = output

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return Result()

    monkeypatch.setattr(panel.subprocess, "run", fake_run)

    assert panel.port_pid(12394) == 4321
    assert calls == [(
        ["netstat", "-ano"],
        {"capture_output": True, "text": True,
         "timeout": 10, "errors": "replace"},
    )]


def test_port_pid_returns_none_on_failure_or_bad_line(monkeypatch):
    monkeypatch.setattr(panel.subprocess, "run",
                        lambda *a, **k: (_ for _ in ()).throw(OSError()))

    assert panel.port_pid(12394) is None


def test_port_pid_none_when_no_match(monkeypatch):
    class Result:
        stdout = "  TCP    127.0.0.1:1   0.0.0.0:0  LISTENING  42"

    monkeypatch.setattr(panel.subprocess, "run", lambda *a, **k: Result())

    assert panel.port_pid(9999) is None


def test_kill_tree_calls_taskkill(monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))

    monkeypatch.setattr(panel.subprocess, "run", fake_run)

    panel.kill_tree(4321)

    assert calls == [(
        ["taskkill", "/F", "/T", "/PID", "4321"],
        {"capture_output": True, "timeout": 20},
    )]


# ---------------------------------------------------------------- 文件工具

def test_backup_copies_and_prunes(monkeypatch, tmp_path):
    target = tmp_path / "conf.yaml"
    target.write_text("new", encoding="utf-8")
    (tmp_path / "conf.yaml.bak.20240101_000000").write_text("old1")
    (tmp_path / "conf.yaml.bak.20250101_000000").write_text("old2")
    monkeypatch.setattr(panel.time, "strftime", lambda fmt: "20260101_000000")

    dst = panel.backup(str(target), keep=2)

    assert dst == str(target) + ".bak.20260101_000000"
    assert Path(dst).read_text(encoding="utf-8") == "new"
    names = sorted(p.name for p in tmp_path.glob("conf.yaml.bak.*"))
    assert names == [
        "conf.yaml.bak.20250101_000000",
        "conf.yaml.bak.20260101_000000",
    ]


def test_backup_missing_file_returns_none(tmp_path):
    assert panel.backup(str(tmp_path / "missing")) is None


def test_atomic_write_replaces_and_uses_patched_backup(monkeypatch, tmp_path):
    target = tmp_path / "out.txt"
    target.write_text("old", encoding="utf-8")
    backups = []
    monkeypatch.setattr(panel, "backup", lambda path: backups.append(path))

    panel.atomic_write(str(target), "甲\n乙\n")

    assert target.read_text(encoding="utf-8") == "甲\n乙\n"
    assert backups == [str(target)]
    assert not (tmp_path / "out.txt.tmp").exists()


def test_read_text_utf8_replaces_invalid_bytes(tmp_path):
    p = tmp_path / "bad.txt"
    p.write_bytes(b"a\xffb")

    assert panel.read_text(str(p)) == "a\ufffdb"


def test_latest_adapter_picks_newest_directory(monkeypatch, tmp_path):
    old = tmp_path / "adapter_old"
    new = tmp_path / "adapter_new"
    old.mkdir()
    new.mkdir()
    (tmp_path / "not_a_dir.txt").write_text("x")
    os.utime(old, (100, 100))
    os.utime(new, (200, 200))
    monkeypatch.setattr(panel, "ADAPTER_DIR", str(tmp_path))

    assert panel.latest_adapter() == "adapter_new"


def test_latest_adapter_missing_or_empty_is_none(monkeypatch, tmp_path):
    monkeypatch.setattr(panel, "ADAPTER_DIR", str(tmp_path / "missing"))
    assert panel.latest_adapter() is None

    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr(panel, "ADAPTER_DIR", str(empty))
    assert panel.latest_adapter() is None


# ---------------------------------------------------------------- Ollama 模型列表

def test_ollama_models_uses_patched_open_and_base(monkeypatch):
    calls = []
    monkeypatch.setattr(panel, "OLLAMA_BASE", "http://fake:11434")
    monkeypatch.setattr(
        panel, "no_proxy_open",
        lambda url, **kw: calls.append((url, kw))
        or {"models": [{"name": "a:latest"}, {"x": 1}]})

    out = panel.ollama_models()

    assert out == ["a:latest", None]
    assert calls == [("http://fake:11434/api/tags", {"timeout": 3})]


def test_ollama_models_failure_returns_empty(monkeypatch):
    def boom(*a, **k):
        raise OSError("offline")

    monkeypatch.setattr(panel, "no_proxy_open", boom)

    assert panel.ollama_models() == []


# ---------------------------------------------------------------- _spawn

class FakePopen:
    def __init__(self, cmd, **kwargs):
        self.cmd = cmd
        self.kwargs = kwargs
        self.stdout = iter(["line1\n", "line2\n"])
        self.returncode = 0

    def wait(self):
        return self.returncode


class FakeThread:
    def __init__(self, target=None, daemon=None):
        self.target = target
        self.daemon = daemon
        self.started = False

    def start(self):
        self.started = True
        self.target()


def test_spawn_logs_env_and_flags(monkeypatch):
    logs = []
    procs = []

    def fake_popen(cmd, **kwargs):
        proc = FakePopen(cmd, **kwargs)
        procs.append(proc)
        return proc

    monkeypatch.setattr(panel.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(panel.threading, "Thread", FakeThread)
    monkeypatch.setattr(panel, "BASE_ENV", {"E": "1"})
    monkeypatch.setattr(panel, "log",
                        lambda text, tag="panel": logs.append((text, tag)))
    monkeypatch.setattr(panel, "CREATE_NEW_PROCESS_GROUP", 0x200)
    monkeypatch.setattr(panel, "DETACHED_PROCESS", 0x8)

    proc = panel._spawn(["uv", "run", "run_server.py"], "C:/r", "server")

    assert proc is procs[0]
    assert procs[0].cmd == ["uv", "run", "run_server.py"]
    assert procs[0].kwargs == {
        "cwd": "C:/r",
        "env": {"E": "1"},
        "stdout": panel.subprocess.PIPE,
        "stderr": panel.subprocess.STDOUT,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "bufsize": 1,
        "creationflags": 0x200,
    }
    assert logs == [
        ("$ uv run run_server.py  (cwd=C:/r)", "server"),
        ("line1\n", "server"),
        ("line2\n", "server"),
        ("[进程退出] returncode=0", "server"),
    ]


def test_spawn_detached_adds_flag(monkeypatch):
    procs = []

    def fake_popen(cmd, **kwargs):
        proc = FakePopen(cmd, **kwargs)
        procs.append(proc)
        return proc

    monkeypatch.setattr(panel.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(panel.threading, "Thread", FakeThread)
    monkeypatch.setattr(panel, "log", lambda *a, **k: None)
    monkeypatch.setattr(panel, "CREATE_NEW_PROCESS_GROUP", 0x200)
    monkeypatch.setattr(panel, "DETACHED_PROCESS", 0x8)

    panel._spawn(["ollama", "serve"], "C:/r", "ollama", detached=True)

    assert procs[0].kwargs["creationflags"] == 0x208


# ---------------------------------------------------------------- 服务独立测试

SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

SERVICE_MODULES = [
    "log_service",
    "event_context_service",
    "process_service",
    "fs_service",
    "http_service",
]


@pytest.mark.parametrize("name", SERVICE_MODULES)
def test_service_imports_without_panel_or_panel_events(name):
    code = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "import open_llm_vtuber.console.services.%s as s\n"
        "assert 'panel' not in sys.modules, 'service 反向导入了 panel'\n"
        "assert 'panel_events' not in sys.modules, "
        "'service 反向导入了 panel_events'\n"
    ) % (str(SRC), name)
    subprocess.run([sys.executable, "-c", code], cwd=str(ROOT),
                   check=True, capture_output=True, text=True)


def _service(name):
    import importlib

    return importlib.import_module(f"open_llm_vtuber.console.services.{name}")


def test_service_log_uses_injected_store_and_clock():
    svc = _service("log_service")
    store, seq = [], [4]

    out = svc.log("x\n", "t", store=store, lock=threading.Lock(), seq=seq,
                  clock=lambda fmt: "01:02:03")

    assert out == "x"
    assert store == [{"i": 5, "t": "01:02:03", "tag": "t", "s": "x"}]


def test_service_event_context_route_and_mark():
    svc = _service("event_context_service")
    context = []
    span = FakeSpan()

    code_state, mtime = svc.refresh_event_context(
        code_state=None, ctx_mtime=None,
        code_version=lambda: "abc", set_context=lambda **kw: context.append(kw),
        conf="C", getmtime=lambda _: 1.0,
        load_model=lambda: "m", config_hash=lambda: "h")
    assert (code_state, mtime) == ("abc", 1.0)
    assert context == [{"code": "abc"}, {"model": "m", "config": "h"}]

    svc.mark_span(span, {"ok": False, "msg": "坏"})
    assert span.fail_msg == "坏"


def test_service_process_port_open_uses_injected_socket():
    svc = _service("process_service")
    seen = {}

    class FakeSocket:
        def __init__(self, family, kind):
            seen["family"] = family

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def settimeout(self, timeout):
            seen["timeout"] = timeout

        def connect_ex(self, addr):
            seen["addr"] = addr
            return 0

    assert svc.port_open(7, socket_cls=FakeSocket) is True
    assert seen["addr"] == ("127.0.0.1", 7)


def test_service_fs_atomic_write_uses_injected_backup(tmp_path):
    svc = _service("fs_service")
    target = tmp_path / "a.txt"
    calls = []

    svc.atomic_write(str(target), "甲", backup=calls.append)

    assert target.read_text(encoding="utf-8") == "甲"
    assert calls == [str(target)]


def test_service_http_ollama_models_uses_injected_open():
    svc = _service("http_service")
    calls = []
    out = svc.ollama_models(
        base="B", open_url=lambda url, **kw: calls.append((url, kw))
        or {"models": [{"name": "m"}]})

    assert out == ["m"]
    assert calls == [("B/api/tags", {"timeout": 3})]


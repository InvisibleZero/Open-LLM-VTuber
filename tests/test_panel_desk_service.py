# -*- coding: utf-8 -*-
"""panel 桌宠客户端（exe 探测 / 进程 / CDP / 状态 / 启动）特征测试。

先对旧 panel.desk_exe / desk_proc_running / desk_cdp / desk_status / desk_start
跑通并记录基线，再迁移到 console/services/desk_service.py；同一批用例保持通过，
证明：
- exe 探测顺序（约定目录 → %LOCALAPPDATA%\\Programs 排序扫描）与空串兜底不变；
- tasklist 全量匹配 "vtuber-electron"、空输出回退 GBK 解码、异常吞掉返回 False；
- CDP 的 /json/list 拉取、页面筛选、Runtime.evaluate 报文、异常/超时文案不变；
- DESK 状态缓存 5 秒、force 绕过、payload 键与取值不变；
- desk_start 的 mode 校验、主服务预拉起、已运行无调试端口拒绝、启动参数与环境、
  60×0.5 等端口、50×0.5 等渲染、1.2/1.0 秒缓冲、失败回退窗口模式与全部文案不变；
- panel 仍是 DESK_CDP、DESK、desk_exe、desk_proc_running、desk_cdp、port_open、
  start_server、BASE_ENV、subprocess、time.sleep、log 的替换点；
- 服务不反向 import panel / panel_events，依赖全部由调用方注入。

所有端口、进程、Popen、urllib、websocket、sleep、日志全部假实现；
不连真实端口、不启动客户端、不启停任何真实服务。
"""

import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import panel  # noqa: E402

FIXED_EXE = r"E:\_AI\z_Tools\open-llm-vtuber\open-llm-vtuber-electron.exe"


# ---------------------------------------------------------------- 通用假件

class FakeProc:
    def __init__(self, pid):
        self.pid = pid


class FakeResponse:
    def __init__(self, data):
        self.data = data

    def read(self):
        return self.data


class FakeOpener:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def open(self, url, timeout=None):
        self.calls.append((url, timeout))
        if isinstance(self.result, Exception):
            raise self.result
        return FakeResponse(self.result)


class FakeWS:
    def __init__(self, messages, close_error=None):
        self.messages = list(messages)
        self.sent = []
        self.closed = 0
        self.close_error = close_error

    def send(self, data):
        self.sent.append(data)

    def recv(self):
        item = self.messages.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def close(self):
        self.closed += 1
        if self.close_error is not None:
            raise self.close_error


def _fresh_desk():
    return {"proc": None, "mode": "", "_at": 0, "_st": None}


# ---------------------------------------------------------------- desk_exe

def test_desk_exe_prefers_fixed_install(monkeypatch):
    monkeypatch.setattr(panel.os.path, "isfile", lambda p: True)
    assert panel.desk_exe() == FIXED_EXE


def test_desk_exe_scans_localappdata_sorted(monkeypatch, tmp_path):
    base = str(tmp_path / "Programs")
    alpha = os.path.join(base, "Alpha-VTuber")
    zeta = os.path.join(base, "Zeta-VTuber")
    other = os.path.join(base, "Notepad")
    tree = {
        os.path.normcase(alpha): ["notes.txt", "alpha-vtuber.exe"],
        os.path.normcase(zeta): ["zeta-vtuber.exe"],
    }
    seen = []

    monkeypatch.setattr(panel.os.path, "isfile", lambda p: False)
    monkeypatch.setattr(panel.os.path, "isdir", lambda p: p == base)
    monkeypatch.setattr(panel.os.path, "expandvars", lambda p: base)
    monkeypatch.setattr(panel.os, "listdir", lambda p: (
        seen.append(p) or (["Zeta-VTuber", "Notepad", "Alpha-VTuber"]
                           if p == base else tree[os.path.normcase(p)])))

    assert panel.desk_exe() == os.path.join(alpha, "alpha-vtuber.exe")
    assert seen[0] == base
    assert os.path.normcase(other) not in {os.path.normcase(p) for p in seen}


def test_desk_exe_skips_non_vtuber_and_non_exe(monkeypatch, tmp_path):
    base = str(tmp_path / "Programs")
    app = os.path.join(base, "Open-LLM-VTuber")
    tree = {
        os.path.normcase(app): ["vtuber.txt", "readme.md",
                                "open-llm-vtuber-electron.EXE"],
    }

    monkeypatch.setattr(panel.os.path, "isfile", lambda p: False)
    monkeypatch.setattr(panel.os.path, "isdir", lambda p: p == base)
    monkeypatch.setattr(panel.os.path, "expandvars", lambda p: base)
    monkeypatch.setattr(panel.os, "listdir", lambda p: (
        ["Notepad", "Open-LLM-VTuber"] if p == base
        else tree[os.path.normcase(p)]))

    assert panel.desk_exe() == os.path.join(
        app, "open-llm-vtuber-electron.EXE")


def test_desk_exe_returns_empty_when_no_candidate(monkeypatch, tmp_path):
    base = str(tmp_path / "Programs")
    monkeypatch.setattr(panel.os.path, "isfile", lambda p: False)
    monkeypatch.setattr(panel.os.path, "isdir", lambda p: p == base)
    monkeypatch.setattr(panel.os.path, "expandvars", lambda p: base)
    monkeypatch.setattr(panel.os, "listdir", lambda p: [])
    assert panel.desk_exe() == ""


def test_desk_exe_returns_empty_when_base_missing(monkeypatch):
    monkeypatch.setattr(panel.os.path, "isfile", lambda p: False)
    monkeypatch.setattr(panel.os.path, "isdir", lambda p: False)
    monkeypatch.setattr(panel.os.path, "expandvars", lambda p: r"C:\nope")
    assert panel.desk_exe() == ""


# ---------------------------------------------------------------- desk_proc_running

def test_desk_proc_running_matches_full_output(monkeypatch):
    calls = []

    def fake_run(args, **kwargs):
        calls.append((args, kwargs))
        return types.SimpleNamespace(
            stdout="open-llm-vtuber-electron.exe    1234 Console\n")

    monkeypatch.setattr(panel.subprocess, "run", fake_run)
    assert panel.desk_proc_running() is True
    assert calls == [(["tasklist"], {
        "capture_output": True, "text": True, "encoding": "utf-8",
        "errors": "replace", "timeout": 8,
        "creationflags": panel.CREATE_NO_WINDOW})]


def test_desk_proc_running_empty_output_falls_back_to_gbk(monkeypatch):
    calls = []
    results = [types.SimpleNamespace(stdout=""),
               types.SimpleNamespace(
                   stdout="VTUBER-ELECTRON.EXE 1".encode("gbk"))]

    def fake_run(args, **kwargs):
        calls.append((args, kwargs))
        return results.pop(0)

    monkeypatch.setattr(panel.subprocess, "run", fake_run)
    assert panel.desk_proc_running() is True
    assert len(calls) == 2
    assert calls[1][1] == {
        "capture_output": True, "timeout": 8,
        "creationflags": panel.CREATE_NO_WINDOW}


def test_desk_proc_running_no_match(monkeypatch):
    monkeypatch.setattr(
        panel.subprocess, "run",
        lambda *a, **k: types.SimpleNamespace(stdout="notepad.exe 1"))
    assert panel.desk_proc_running() is False


def test_desk_proc_running_swallows_errors(monkeypatch):
    def boom(*a, **k):
        raise OSError("tasklist missing")

    monkeypatch.setattr(panel.subprocess, "run", boom)
    assert panel.desk_proc_running() is False


# ---------------------------------------------------------------- desk_cdp

@pytest.fixture
def cdp_env(monkeypatch):
    state = {
        "opener": FakeOpener(b"[]"),
        "tabs": [],
        "ws": None,
        "ws_error": None,
        "ws_calls": [],
    }

    def fake_build_opener(handler):
        state["handler"] = handler
        return state["opener"]

    class FakeWSModule:
        @staticmethod
        def create_connection(url, **kwargs):
            state["ws_calls"].append((url, kwargs))
            if state["ws_error"] is not None:
                raise state["ws_error"]
            return state["ws"]

    monkeypatch.setattr(panel.urllib.request, "build_opener",
                        fake_build_opener)
    monkeypatch.setitem(sys.modules, "websocket", FakeWSModule)
    state["set_tabs"] = lambda tabs: state.update(
        tabs=tabs, opener=FakeOpener(json.dumps(tabs).encode("utf-8")))
    return state


def test_desk_cdp_list_fetch_error(cdp_env):
    cdp_env["opener"] = FakeOpener(ConnectionRefusedError("nope"))
    out = panel.desk_cdp("1")
    assert out == {"ok": False, "msg": "调试端口没开（ConnectionRefusedError）"}
    assert cdp_env["opener"].calls == [
        ("http://127.0.0.1:9222/json/list", 3)]


def test_desk_cdp_bad_json_counts_as_port_closed(cdp_env):
    cdp_env["opener"] = FakeOpener(b"not json")
    out = panel.desk_cdp("1")
    assert out == {"ok": False, "msg": "调试端口没开（JSONDecodeError）"}


def test_desk_cdp_no_page(cdp_env):
    cdp_env["set_tabs"]([
        {"type": "other", "webSocketDebuggerUrl": "ws://x"},
        {"type": "page"},
    ])
    assert panel.desk_cdp("1") == {
        "ok": False, "msg": "客户端里没有可注入的页面"}
    assert cdp_env["ws_calls"] == []


def test_desk_cdp_connect_error(cdp_env):
    cdp_env["set_tabs"]([
        {"type": "page", "webSocketDebuggerUrl": "ws://x"}])
    cdp_env["ws_error"] = OSError("refused")
    out = panel.desk_cdp("1")
    assert out == {"ok": False, "msg": "连不上调试通道：refused"}


def test_desk_cdp_success_skips_other_ids(cdp_env):
    cdp_env["set_tabs"]([
        {"type": "page", "webSocketDebuggerUrl": "ws://page"}])
    ws = FakeWS([
        json.dumps({"id": 2, "result": {}}),
        json.dumps({"id": 1, "result": {"result": {"value": 7}}}),
    ])
    cdp_env["ws"] = ws

    out = panel.desk_cdp("1 + 1", timeout=5)

    assert out == {"ok": True, "value": 7}
    assert json.loads(ws.sent[0]) == {
        "id": 1, "method": "Runtime.evaluate",
        "params": {"expression": "1 + 1", "returnByValue": True}}
    assert ws.closed == 1
    assert cdp_env["ws_calls"] == [("ws://page", {
        "timeout": 5, "http_proxy_host": "",
        "http_no_proxy": ["127.0.0.1", "localhost"]})]


def test_desk_cdp_exception_details(cdp_env):
    cdp_env["set_tabs"]([
        {"type": "page", "webSocketDebuggerUrl": "ws://page"}])
    cdp_env["ws"] = FakeWS([json.dumps({
        "id": 1,
        "result": {"exceptionDetails": {
            "exception": {"description": "TypeError: bad\n  at x"}}},
    })])
    out = panel.desk_cdp("boom")
    assert out == {"ok": False, "msg": "JS 抛错：TypeError: bad   at x"}


def test_desk_cdp_truncates_exception_to_120_chars(cdp_env):
    cdp_env["set_tabs"]([
        {"type": "page", "webSocketDebuggerUrl": "ws://page"}])
    cdp_env["ws"] = FakeWS([json.dumps({
        "id": 1,
        "result": {"exceptionDetails": {
            "exception": {"description": "x" * 200}}},
    })])
    out = panel.desk_cdp("boom")
    assert out["msg"] == "JS 抛错：" + "x" * 120


def test_desk_cdp_no_reply_after_thirty_messages(cdp_env):
    cdp_env["set_tabs"]([
        {"type": "page", "webSocketDebuggerUrl": "ws://page"}])
    cdp_env["ws"] = FakeWS(
        [json.dumps({"id": 2}) for _ in range(30)])
    assert panel.desk_cdp("1") == {"ok": False, "msg": "CDP 没回包"}


def test_desk_cdp_recv_error_closes_socket(cdp_env):
    cdp_env["set_tabs"]([
        {"type": "page", "webSocketDebuggerUrl": "ws://page"}])
    ws = FakeWS([RuntimeError("pipe broken")])
    cdp_env["ws"] = ws
    out = panel.desk_cdp("1")
    assert out == {"ok": False, "msg": "注入失败：pipe broken"}
    assert ws.closed == 1


def test_desk_cdp_close_error_is_swallowed(cdp_env):
    cdp_env["set_tabs"]([
        {"type": "page", "webSocketDebuggerUrl": "ws://page"}])
    cdp_env["ws"] = FakeWS(
        [json.dumps({"id": 1, "result": {"result": {"value": "ok"}}})],
        close_error=RuntimeError("already gone"))
    assert panel.desk_cdp("1") == {"ok": True, "value": "ok"}


# ---------------------------------------------------------------- desk_status

@pytest.fixture
def status_env(monkeypatch):
    state = {
        "now": 1000.0,
        "exe": "C:/Apps/desk.exe",
        "running": True,
        "exe_calls": 0,
        "proc_calls": 0,
        "port_calls": [],
        "port_value": True,
    }
    monkeypatch.setattr(panel, "DESK", _fresh_desk())
    monkeypatch.setattr(panel.time, "time", lambda: state["now"])

    def fake_exe():
        state["exe_calls"] += 1
        return state["exe"]

    def fake_proc():
        state["proc_calls"] += 1
        return state["running"]

    def fake_port(port, host="127.0.0.1", timeout=0.5):
        state["port_calls"].append(port)
        return state["port_value"]

    monkeypatch.setattr(panel, "desk_exe", fake_exe)
    monkeypatch.setattr(panel, "desk_proc_running", fake_proc)
    monkeypatch.setattr(panel, "port_open", fake_port)
    return state


def test_desk_status_payload(status_env):
    out = panel.desk_status()
    assert out == {
        "installed": True, "exe": "C:/Apps/desk.exe", "name": "desk.exe",
        "running": True, "debug": True, "mode": ""}
    assert status_env["port_calls"] == [9222]
    assert status_env["exe_calls"] == 1


def test_desk_status_without_exe(status_env):
    status_env["exe"] = ""
    out = panel.desk_status()
    assert out == {
        "installed": False, "exe": "", "name": "",
        "running": True, "debug": True, "mode": ""}


def test_desk_status_keeps_cached_mode(status_env):
    panel.DESK["mode"] = "pet"
    assert panel.desk_status()["mode"] == "pet"


def test_desk_status_caches_for_five_seconds(status_env):
    first = panel.desk_status()
    status_env["now"] = 1004.9
    assert panel.desk_status() is first
    assert status_env["exe_calls"] == 1
    assert status_env["port_calls"] == [9222]


def test_desk_status_recomputes_at_five_seconds(status_env):
    first = panel.desk_status()
    status_env["now"] = 1005.0
    second = panel.desk_status()
    assert second is not first
    assert status_env["exe_calls"] == 2
    assert status_env["port_calls"] == [9222, 9222]


def test_desk_status_force_bypasses_cache(status_env):
    panel.desk_status()
    status_env["now"] = 1001.0
    panel.desk_status(force=True)
    assert status_env["exe_calls"] == 2


def test_desk_status_first_call_ignores_zero_at(status_env):
    assert panel.DESK["_at"] == 0
    panel.desk_status()
    assert status_env["exe_calls"] == 1
    assert panel.DESK["_at"] == 1000.0


# ---------------------------------------------------------------- desk_start

@pytest.fixture
def start_env(monkeypatch):
    state = {
        "exe": "C:/Apps/desk.exe",
        "ports": {},
        "port_default": {},
        "port_calls": [],
        "proc_running": [False, False],
        "ready": [],
        "ready_default": {"ok": True, "value": True},
        "set_mode": {"ok": True},
        "check": {"ok": True, "value": '{"w":1920,"sw":1920}'},
        "cdp_calls": [],
        "sleeps": [],
        "logs": [],
        "popen": [],
        "start_server_calls": 0,
        "start_server_result": {"ok": True, "msg": "服务已启动"},
        "base_env": {
            "KEEP": "1",
            "ELECTRON_RUN_AS_NODE": "1",
            "NODE_OPTIONS": "--inspect",
        },
    }
    monkeypatch.setattr(panel, "DESK", _fresh_desk())
    monkeypatch.setattr(panel, "BASE_ENV", state["base_env"])
    monkeypatch.setattr(panel, "desk_exe", lambda: state["exe"])
    monkeypatch.setattr(panel.time, "sleep", state["sleeps"].append)

    def fake_proc():
        return state["proc_running"].pop(0)

    def fake_port(port, host="127.0.0.1", timeout=0.5):
        state["port_calls"].append(port)
        queue = state["ports"].get(port)
        if queue:
            return queue.pop(0)
        return state["port_default"].get(port, False)

    def fake_cdp(expr, timeout=8):
        state["cdp_calls"].append(expr)
        if expr.startswith("window.api.setMode"):
            return state["set_mode"]
        if "JSON.stringify" in expr:
            return state["check"]
        if state["ready"]:
            return state["ready"].pop(0)
        return state["ready_default"]

    def fake_log(text, tag="panel"):
        state["logs"].append((tag, text))

    def fake_start_server():
        state["start_server_calls"] += 1
        return state["start_server_result"]

    def fake_popen(args, **kwargs):
        state["popen"].append(dict(kwargs, args=args))
        return FakeProc(555)

    monkeypatch.setattr(panel, "desk_proc_running", fake_proc)
    monkeypatch.setattr(panel, "port_open", fake_port)
    monkeypatch.setattr(panel, "desk_cdp", fake_cdp)
    monkeypatch.setattr(panel, "log", fake_log)
    monkeypatch.setattr(panel, "start_server", fake_start_server)
    monkeypatch.setattr(panel.subprocess, "Popen", fake_popen)
    return state


def test_desk_start_rejects_bad_mode(start_env):
    assert panel.desk_start("full") == {
        "ok": False, "msg": "mode 只能是 pet 或 window"}
    assert start_env["port_calls"] == []
    assert start_env["popen"] == []


def test_desk_start_without_client(start_env):
    start_env["exe"] = ""
    out = panel.desk_start()
    assert out == {
        "ok": False,
        "msg": "没找到桌宠客户端。先装 open-llm-vtuber-1.2.1-setup.exe，"
               "装到 E:\\_AI\\z_Tools\\open-llm-vtuber 最省事"}
    assert start_env["port_calls"] == []
    assert start_env["popen"] == []


def test_desk_start_success_pet(start_env):
    start_env["ports"] = {12393: [True], 9222: [True]}
    out = panel.desk_start("pet")
    assert out == {"ok": True, "msg": "已切到桌宠模式"}
    assert start_env["port_calls"] == [12393, 9222]
    assert start_env["start_server_calls"] == 0

    call = start_env["popen"][0]
    assert call["args"] == [
        "C:/Apps/desk.exe", "--remote-debugging-port=9222",
        "--remote-allow-origins=*", "--no-sandbox",
        "--disable-gpu-sandbox"]
    assert call["cwd"] == os.path.dirname("C:/Apps/desk.exe")
    assert call["creationflags"] == (
        panel.CREATE_NEW_PROCESS_GROUP | panel.DETACHED_PROCESS)
    assert call["stdout"] is subprocess.DEVNULL
    assert call["stderr"] is subprocess.DEVNULL
    env = call["env"]
    assert env["NO_PROXY"] == "localhost,127.0.0.1,::1"
    assert env["no_proxy"] == "localhost,127.0.0.1,::1"
    assert env["KEEP"] == "1"
    assert "ELECTRON_RUN_AS_NODE" not in env
    assert "NODE_OPTIONS" not in env

    assert panel.DESK["proc"].pid == 555
    assert panel.DESK["mode"] == "pet"
    assert panel.DESK["_at"] == 0
    assert start_env["sleeps"] == [0.5, 1.2, 1.0]
    assert start_env["logs"] == [
        ("desk", "已启动桌宠客户端 PID=555（调试端口 9222）"),
        ("desk", "已切到桌宠模式"),
    ]
    assert len(start_env["cdp_calls"]) == 3


def test_desk_start_starts_main_service_first(start_env):
    start_env["ports"] = {12393: [False, True], 9222: [True]}
    out = panel.desk_start("pet")
    assert out == {"ok": True, "msg": "已切到桌宠模式，服务已启动"}
    assert start_env["start_server_calls"] == 1
    assert start_env["logs"][0] == (
        "desk", "桌宠要连主服务，先拉起 12393：服务已启动")
    assert start_env["port_calls"][0] == 12393


def test_desk_start_refuses_running_without_debug_port(start_env):
    start_env["proc_running"] = [True]
    start_env["ports"] = {12393: [True], 9222: [False]}
    out = panel.desk_start("pet")
    assert out == {
        "ok": False,
        "msg": "客户端已经在跑，但不是从面板启动的（没开调试端口），"
               "注入不进去。用右下角托盘 → Pet Mode 切，"
               "或先退出客户端再点这里"}
    assert start_env["popen"] == []
    assert start_env["port_calls"] == [12393, 9222]


def test_desk_start_uses_already_running_client(start_env):
    start_env["proc_running"] = [True, True]
    start_env["ports"] = {12393: [True], 9222: [True]}
    out = panel.desk_start("window")
    assert out == {"ok": True, "msg": "已切到窗口模式"}
    assert start_env["popen"] == []
    assert ("desk", "客户端已在跑，直接切模式") in start_env["logs"]
    assert panel.DESK["mode"] == "window"


def test_desk_start_waits_sixty_polls_for_debug_port(start_env):
    start_env["ports"] = {12393: [True]}
    out = panel.desk_start("pet")
    assert out["ok"] is True
    assert start_env["port_calls"] == [12393] + [9222] * 60
    assert start_env["sleeps"] == [0.5] * 60 + [1.2, 1.0]


def test_desk_start_ready_timeout(start_env):
    start_env["ports"] = {12393: [True], 9222: [True]}
    start_env["ready"] = [{"ok": False, "msg": "没渲染"}] * 50
    out = panel.desk_start("pet")
    assert out == {
        "ok": False,
        "msg": "客户端起来了，但页面没渲染完（没渲染）。"
               "用托盘菜单切，或关掉客户端重试"}
    assert start_env["sleeps"] == [0.5] + [0.5] * 50
    assert len(start_env["cdp_calls"]) == 50
    assert panel.DESK["proc"].pid == 555


def test_desk_start_set_mode_failure(start_env):
    start_env["ports"] = {12393: [True], 9222: [True]}
    start_env["set_mode"] = {"ok": False, "msg": "boom"}
    out = panel.desk_start("pet")
    assert out == {"ok": False, "msg": "切模式失败：boom"}
    assert start_env["sleeps"] == [0.5, 1.2]
    assert panel.DESK["mode"] == ""


def test_desk_start_pet_not_effective_falls_back_to_window(start_env):
    start_env["ports"] = {12393: [True], 9222: [True]}
    start_env["check"] = {"ok": True, "value": '{"w":800,"sw":1920}'}
    out = panel.desk_start("pet")
    assert out == {
        "ok": False,
        "msg": "桌宠模式没生效（窗口没铺满），已退回窗口模式，再点一次试试"}
    assert [e for e in start_env["cdp_calls"]
            if e.startswith("window.api.setMode")] == [
        "window.api.setMode('pet'); 'ok'",
        "window.api.setMode('window'); 'ok'",
    ]
    assert panel.DESK["mode"] == ""
    assert panel.DESK["_at"] == 0


def test_desk_start_window_mode_skips_fullscreen_check(start_env):
    start_env["ports"] = {12393: [True], 9222: [True]}
    start_env["check"] = {"ok": True, "value": '{"w":800,"sw":1920}'}
    out = panel.desk_start("window")
    assert out == {"ok": True, "msg": "已切到窗口模式"}
    assert panel.DESK["mode"] == "window"


def test_desk_start_unparseable_check_is_ignored(start_env):
    start_env["ports"] = {12393: [True], 9222: [True]}
    start_env["check"] = {"ok": True, "value": "not-json"}
    out = panel.desk_start("pet")
    assert out == {"ok": True, "msg": "已切到桌宠模式"}
    assert panel.DESK["mode"] == "pet"


def test_desk_start_missing_check_value_triggers_fallback(start_env):
    start_env["ports"] = {12393: [True], 9222: [True]}
    start_env["check"] = {"ok": False}
    out = panel.desk_start("pet")
    assert out["ok"] is False
    assert out["msg"].startswith("桌宠模式没生效")
    assert "window.api.setMode('window'); 'ok'" in start_env["cdp_calls"]


# ---------------------------------------------------------------- 服务独立测试

SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _service():
    """延迟导入服务，保证迁移前也能先跑 panel 基线用例。"""
    from open_llm_vtuber.console.services import desk_service
    return desk_service


def test_service_imports_without_panel_or_panel_events():
    code = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "import open_llm_vtuber.console.services.desk_service as s\n"
        "assert 'panel' not in sys.modules, 'service 反向导入了 panel'\n"
        "assert 'panel_events' not in sys.modules, "
        "'service 反向导入了 panel_events'\n"
        "assert s.MAIN_PORT == 12393 and s.DESK_CDP == 9222\n"
    ) % str(SRC)
    subprocess.run([sys.executable, "-c", code], cwd=str(ROOT),
                   check=True, capture_output=True, text=True)


def test_service_desk_exe_fixed_hit():
    svc = _service()
    out = svc.desk_exe(
        isfile=lambda p: True, isdir=lambda p: False, listdir=lambda p: [],
        expandvars=lambda p: "", join=os.path.join)
    assert out == svc.FIXED_EXE


def test_service_desk_exe_scans_sorted():
    svc = _service()
    tree = {
        "B/Alpha-VTuber": ["x.txt", "a-vtuber.exe"],
        "B/Zeta-VTuber": ["z-vtuber.exe"],
    }

    def listdir(path):
        return (["Zeta-VTuber", "Alpha-VTuber"] if path == "B"
                else tree[path])

    out = svc.desk_exe(
        isfile=lambda p: False, isdir=lambda p: True, listdir=listdir,
        expandvars=lambda p: "B", join=lambda a, b: f"{a}/{b}")
    assert out == "B/Alpha-VTuber/a-vtuber.exe"


def test_service_desk_proc_running_gbk_fallback():
    svc = _service()
    results = [types.SimpleNamespace(stdout=""),
               types.SimpleNamespace(stdout="VTUBER-ELECTRON".encode("gbk"))]
    calls = []

    def run(args, **kwargs):
        calls.append((args, kwargs))
        return results.pop(0)

    assert svc.desk_proc_running(run=run, creationflags=1) is True
    assert calls[1] == (["tasklist"], {
        "capture_output": True, "timeout": 8, "creationflags": 1})


def test_service_desk_cdp_success_with_injected_transport():
    svc = _service()
    sent = []

    class WS:
        def __init__(self):
            self.closed = 0

        def send(self, data):
            sent.append(json.loads(data))

        def recv(self):
            return json.dumps(
                {"id": 1, "result": {"result": {"value": 42}}})

        def close(self):
            self.closed += 1

    ws = WS()
    out = svc.desk_cdp(
        "1 + 1", port=9999,
        list_url=lambda url, t: json.dumps(
            [{"type": "page", "webSocketDebuggerUrl": "ws://p"}]).encode(),
        ws_connect=lambda url, t: ws)
    assert out == {"ok": True, "value": 42}
    assert sent == [{"id": 1, "method": "Runtime.evaluate",
                     "params": {"expression": "1 + 1",
                                "returnByValue": True}}]
    assert ws.closed == 1


def test_service_desk_cdp_no_reply_returns_timeout_message():
    svc = _service()

    class WS:
        def send(self, data):
            pass

        def recv(self):
            return json.dumps({"id": 2})

        def close(self):
            pass

    out = svc.desk_cdp(
        "1", port=1,
        list_url=lambda url, t: json.dumps(
            [{"type": "page", "webSocketDebuggerUrl": "ws://p"}]).encode(),
        ws_connect=lambda url, t: WS())
    assert out == {"ok": False, "msg": "CDP 没回包"}


def test_service_desk_status_cache_and_payload():
    svc = _service()
    state = {"proc": None, "mode": "pet", "_at": 0, "_st": None}
    ports = []

    def status(now):
        return svc.desk_status(
            False, state=state, now=now, exe=lambda: "E:/d.exe",
            proc_running=lambda: True,
            port_open=lambda p: ports.append(p) or True,
            port=9222, basename=os.path.basename)

    first = status(100)
    assert first == {
        "installed": True, "exe": "E:/d.exe", "name": "d.exe",
        "running": True, "debug": True, "mode": "pet"}
    assert status(104) is first
    assert ports == [9222]
    assert status(105) is not first
    assert ports == [9222, 9222]


def test_service_desk_start_rejects_mode_first():
    svc = _service()
    out = svc.desk_start(
        "full", state={}, exe=None, port_open=None, start_server=None,
        proc_running=None, cdp=None, popen=None, sleep=None, log=None,
        env=None, dirname=None, devnull=None, new_process_group=None,
        detached_process=None, port=None, main_port=None)
    assert out == {"ok": False, "msg": "mode 只能是 pet 或 window"}

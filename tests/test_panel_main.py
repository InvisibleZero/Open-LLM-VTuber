# -*- coding: utf-8 -*-
"""panel.main 启动编排特征测试（假服务器 / 假线程 / 假浏览器，不 bind 端口）。

main 属于入口编排，保留在 panel；这里验证：
- 端口已占用时打印占用文案，可选打开浏览器，然后直接返回，不建服务器；
- --no-browser 同时压掉占用分支和启动后的 1 秒定时打开；
- 正常路径依次 log 启动 / 配置 / Modelfile、跑一次混合目录迁移、按
  ("127.0.0.1", PANEL_PORT) 建 ThreadingHTTPServer(Handler)，打印 URL；
- rag-warmup / llm-warmup 两条 daemon 线程的 target、名字与顺序不变；
- KeyboardInterrupt 只打印 bye，不向外抛；
- --port 覆盖 PANEL_PORT，服务器地址与 URL 都跟着变；
- 没有任何真实 socket、子进程、浏览器窗口或预热任务被启动。
"""

import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import panel  # noqa: E402


class FakeBrowser:
    def __init__(self):
        self.calls = []

    def open(self, url):
        self.calls.append(url)


class FakeServer:
    last = None

    def __init__(self, address, handler):
        self.address = address
        self.handler = handler
        self.served = False
        FakeServer.last = self

    def serve_forever(self):
        self.served = True
        raise KeyboardInterrupt


def _fake_threading():
    class FakeThread:
        all = []

        def __init__(self, target=None, name=None, daemon=None):
            self.target = target
            self.name = name
            self.daemon = daemon
            self.started = False
            FakeThread.all.append(self)

        def start(self):
            self.started = True

    class FakeTimer:
        all = []

        def __init__(self, delay, fn):
            self.delay = delay
            self.fn = fn
            self.started = False
            FakeTimer.all.append(self)

        def start(self):
            self.started = True

    return types.SimpleNamespace(Thread=FakeThread, Timer=FakeTimer), FakeThread, FakeTimer


def _prepare(monkeypatch, argv, *, port_open=False):
    browser = FakeBrowser()
    threading_ns, thread_cls, timer_cls = _fake_threading()
    FakeServer.last = None
    logs = []
    warm = []
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(panel, "PANEL_PORT", 12394)
    monkeypatch.setattr(panel, "port_open", lambda port, host="127.0.0.1", timeout=0.5: port_open)
    monkeypatch.setattr(panel, "ThreadingHTTPServer", FakeServer)
    monkeypatch.setattr(panel, "webbrowser", browser)
    monkeypatch.setattr(panel, "threading", threading_ns)
    monkeypatch.setattr(panel, "log", lambda text, tag="panel": logs.append((text, tag)))
    monkeypatch.setattr(panel, "modelfile_path", lambda: "D:/Models/Modelfile.mili")
    monkeypatch.setattr(panel, "_blend_dir_migrate", lambda: warm.append("migrate"))
    monkeypatch.setattr(panel, "rag_warmup", lambda: warm.append("rag"))
    monkeypatch.setattr(panel, "llm_warmup", lambda: warm.append("llm"))
    return SimpleEnv(browser, thread_cls, timer_cls, logs, warm)


class SimpleEnv:
    def __init__(self, browser, thread_cls, timer_cls, logs, warm):
        self.browser = browser
        self.thread_cls = thread_cls
        self.timer_cls = timer_cls
        self.logs = logs
        self.warm = warm


def test_main_occupied_port_opens_browser_and_returns(monkeypatch, capsys):
    env = _prepare(monkeypatch, ["panel.py"], port_open=True)
    panel.main()
    out = capsys.readouterr().out
    assert "端口 12394 已被占用" in out
    assert env.browser.calls == ["http://localhost:12394"]
    assert FakeServer.last is None
    assert env.logs == []
    assert env.warm == []


def test_main_occupied_port_no_browser(monkeypatch, capsys):
    env = _prepare(monkeypatch, ["panel.py", "--no-browser"], port_open=True)
    panel.main()
    out = capsys.readouterr().out
    assert "端口 12394 已被占用" in out
    assert env.browser.calls == []
    assert FakeServer.last is None


def test_main_normal_path_wires_server_threads_and_bye(monkeypatch, capsys):
    env = _prepare(monkeypatch, ["panel.py", "--no-browser"])
    panel.main()
    out = capsys.readouterr().out
    assert FakeServer.last is not None
    assert FakeServer.last.address == ("127.0.0.1", 12394)
    assert FakeServer.last.handler is panel.Handler
    assert FakeServer.last.served is True
    assert panel.PANEL_PORT == 12394
    assert "Mili 控制台 -> http://localhost:12394" in out
    assert "bye" in out
    assert env.browser.calls == []
    assert env.timer_cls.all == []
    assert env.logs == [
        ("Mili 控制台启动", "panel"),
        (f"配置文件 {panel.CONF}", "panel"),
        ("Modelfile D:/Models/Modelfile.mili", "panel"),
    ]
    assert [t.target for t in env.thread_cls.all] == [panel.rag_warmup, panel.llm_warmup]
    assert [t.name for t in env.thread_cls.all] == ["rag-warmup", "llm-warmup"]
    assert [t.daemon for t in env.thread_cls.all] == [True, True]
    assert [t.started for t in env.thread_cls.all] == [True, True]
    assert env.warm == ["migrate"]


def test_main_port_override_changes_server_and_url(monkeypatch, capsys):
    env = _prepare(monkeypatch, ["panel.py", "--port", "4567", "--no-browser"])
    panel.main()
    out = capsys.readouterr().out
    assert panel.PANEL_PORT == 4567
    assert FakeServer.last.address == ("127.0.0.1", 4567)
    assert "http://localhost:4567" in out
    assert env.browser.calls == []


def test_main_schedules_browser_when_enabled(monkeypatch, capsys):
    env = _prepare(monkeypatch, ["panel.py"])
    panel.main()
    assert len(env.timer_cls.all) == 1
    timer = env.timer_cls.all[0]
    assert timer.delay == 1.0
    assert timer.started is True
    timer.fn()
    assert env.browser.calls == ["http://localhost:12394"]
    assert "bye" in capsys.readouterr().out

# -*- coding: utf-8 -*-
"""panel 模型生命周期（组装 / 重建 / 预热 / 预热接口）特征测试。

先对旧 panel.assemble_modelfile / rebuild_model / llm_warm / llm_warm_view
跑通并记录基线，再迁移到 console/services/model_lifecycle_service.py；
同一批用例保持通过，证明：
- 组装用的 conf 字段、人设拆分、style 拼接、参数合并与写入/日志文案不变；
- 重建的忙 / 未起拒绝文案、stop/Popen 参数、任务容器写入、后台线程逐行转发与
  结束提示不变；
- 预热的模型名回落、keep_alive 缺省、/api/ps 命中 already、/api/chat 耗时与
  异常文案不变；
- 预热接口的取参、成功 / 失败日志与原样返回不变；
- panel 仍是 load_conf / get_path / CONF_FIELDS / split_persona / _active_chara /
  DEFAULT_MF_PARAMS / _num_params / coerce_param / write_modelfile / task_busy /
  TASK / port_open / OLLAMA_EXE / BASE_ENV / modelfile_path /
  CREATE_NEW_PROCESS_GROUP / subprocess / threading / OLLAMA_BASE / no_proxy_open /
  time / log 的替换点；
- 服务不反向 import panel / panel_events，依赖全部由调用方注入。

所有文件落 tmp_path，进程、HTTP、线程、时钟全部假实现；不联网、不启动或停止
任何真实 Ollama / 进程、不训练、不读写真实模型目录或日志。
"""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import panel  # noqa: E402
import prompt_stack.prompt_turn as prompt_turn  # noqa: E402


# ---------------------------------------------------------------- 组装 Modelfile

def _patch_assemble(monkeypatch, *, raw="RAW", persona="人设", style="约束",
                    chara=None, default_params=None):
    calls = {"get_path": [], "split": [], "write": [], "log": []}

    monkeypatch.setattr(panel, "load_conf", lambda: {"conf": 1})
    monkeypatch.setattr(
        panel, "get_path",
        lambda conf, key, default=None:
        calls["get_path"].append((conf, key, default)) or raw)

    def fake_split(text):
        calls["split"].append(text)
        return persona, style

    monkeypatch.setattr(panel, "split_persona", fake_split)
    monkeypatch.setattr(panel, "_active_chara",
                        lambda: chara if chara is not None else {})
    if default_params is not None:
        monkeypatch.setattr(panel, "DEFAULT_MF_PARAMS", default_params)
    monkeypatch.setattr(panel, "write_modelfile",
                        lambda system, params:
                        calls["write"].append((system, dict(params))))
    monkeypatch.setattr(panel, "log",
                        lambda text, tag="panel":
                        calls["log"].append((tag, text)))
    return calls


def test_assemble_persona_and_style_merge(monkeypatch):
    calls = _patch_assemble(
        monkeypatch, persona="我是人格", style="不要出戏",
        chara={"params": {"temperature": "0.5", "num_ctx": "8192"}},
        default_params={"temperature": 0.8, "num_ctx": 4096, "top_p": 0.9})
    out = panel.assemble_modelfile()
    assert out == {
        "system": "我是人格\n\n不要出戏", "style": "不要出戏",
        "params": {"temperature": 0.5, "num_ctx": 8192, "top_p": 0.9},
    }
    assert calls["get_path"] == [
        ({"conf": 1}, panel.CONF_FIELDS["character.persona_prompt"], "")]
    assert calls["split"] == ["RAW"]
    assert calls["write"] == [
        ("我是人格\n\n不要出戏",
         {"temperature": 0.5, "num_ctx": 8192, "top_p": 0.9})]
    assert calls["log"] == [(
        "model",
        "线上 Modelfile 已组装：系统提示词 4 字 + 输出约束 4 字 + 3 个采样参数")]


def test_assemble_style_only_when_persona_empty(monkeypatch):
    calls = _patch_assemble(
        monkeypatch, persona="", style="只有约束",
        default_params={"temperature": 0.8})
    out = panel.assemble_modelfile()
    assert out["system"] == "只有约束"
    assert out["style"] == "只有约束"
    assert calls["write"] == [("只有约束", {"temperature": 0.8})]


def test_assemble_no_style_keeps_persona(monkeypatch):
    calls = _patch_assemble(
        monkeypatch, persona="只有人设", style="",
        chara={"params": {}}, default_params={"temperature": 0.8})
    out = panel.assemble_modelfile()
    assert out == {"system": "只有人设", "style": "",
                   "params": {"temperature": 0.8}}
    assert calls["write"] == [("只有人设", {"temperature": 0.8})]


# ---------------------------------------------------------------- 重建模型

class FakeProc:
    def __init__(self, lines, returncode=0):
        self.stdout = lines
        self.returncode = returncode
        self.waited = False

    def wait(self):
        self.waited = True


class FakeThread:
    last = None

    def __init__(self, target=None, daemon=None):
        self.target = target
        self.daemon = daemon
        FakeThread.last = self

    def start(self):
        self.target()


def _patch_rebuild(monkeypatch, *, busy=False, port=True, returncode=0,
                   model_name="m1"):
    events = {"assemble": 0, "run": [], "popen": [], "log": []}
    mfile = "C:/fake/dir/Modelfile.m1"
    monkeypatch.setattr(panel, "task_busy", lambda: busy)
    monkeypatch.setattr(panel, "TASK", {"name": None, "proc": None})
    monkeypatch.setattr(panel, "port_open",
                        lambda p: events.setdefault("ports", []).append(p) or port)
    monkeypatch.setattr(panel, "assemble_modelfile",
                        lambda: events.__setitem__("assemble",
                                                   events["assemble"] + 1))
    monkeypatch.setattr(panel, "OLLAMA_EXE", "OLLAMA")
    monkeypatch.setattr(panel, "BASE_ENV", {"E": "1"})
    monkeypatch.setattr(panel, "modelfile_path", lambda: mfile)
    monkeypatch.setattr(panel, "CREATE_NEW_PROCESS_GROUP", 0x200)
    monkeypatch.setattr(panel, "log",
                        lambda text, tag="panel":
                        events["log"].append((tag, text)))

    def fake_run(cmd, **kwargs):
        events["run"].append((cmd, kwargs))

    proc = FakeProc(["a\n", "b\n"], returncode)
    monkeypatch.setattr(panel.subprocess, "run", fake_run)
    monkeypatch.setattr(panel.subprocess, "Popen",
                        lambda cmd, **kwargs:
                        events["popen"].append((cmd, kwargs)) or proc)
    monkeypatch.setattr(panel.threading, "Thread", FakeThread)
    return events, proc, mfile


def test_rebuild_refused_when_busy(monkeypatch):
    events, _, _ = _patch_rebuild(monkeypatch, busy=True)
    panel.TASK["name"] = "训练"
    out = panel.rebuild_model("m1")
    assert out == {"ok": False, "msg": "已有任务在跑：训练"}
    assert events["assemble"] == 0
    assert "ports" not in events


def test_rebuild_refused_when_ollama_down(monkeypatch):
    events, _, _ = _patch_rebuild(monkeypatch, busy=False, port=False)
    out = panel.rebuild_model("m1")
    assert out == {"ok": False, "msg": "Ollama 没在运行，先启动它"}
    assert events["ports"] == [11434]
    assert events["assemble"] == 0


def test_rebuild_success_streams_logs(monkeypatch):
    events, proc, mfile = _patch_rebuild(monkeypatch)
    out = panel.rebuild_model("m1")
    assert out == {"ok": True, "msg": "正在重建模型，看日志"}
    assert events["ports"] == [11434]
    assert events["assemble"] == 1
    assert events["run"] == [
        (["OLLAMA", "stop", "m1"], {"env": {"E": "1"},
                                    "capture_output": True, "timeout": 60})]
    cmd, kwargs = events["popen"][0]
    assert cmd == ["OLLAMA", "create", "m1", "-f", mfile]
    assert kwargs == {
        "cwd": "C:/fake/dir", "env": {"E": "1"},
        "stdout": subprocess.PIPE, "stderr": subprocess.STDOUT,
        "text": True, "encoding": "utf-8", "errors": "replace",
        "bufsize": 1, "creationflags": 0x200,
    }
    assert panel.TASK["name"] == "重建模型"
    assert panel.TASK["proc"] is proc
    assert proc.waited is True
    assert events["log"] == [
        ("model", "已卸载 m1，开始重建…"),
        ("model", "a\n"),
        ("model", "b\n"),
        ("model", "重建结束 returncode=0"),
        ("model", "提示：服务里正在跑的对话仍用旧上下文，重启服务后完全生效"),
    ]
    assert FakeThread.last.daemon is True


def test_rebuild_nonzero_returncode_skips_hint(monkeypatch):
    events, proc, _ = _patch_rebuild(monkeypatch, returncode=1)
    panel.rebuild_model("m1")
    assert proc.waited is True
    assert events["log"][-1] == ("model", "重建结束 returncode=1")


# ---------------------------------------------------------------- 预热

class Clock:
    def __init__(self, *values):
        self.values = list(values)

    def time(self):
        return self.values.pop(0)


def _patch_warm(monkeypatch, *, conf=None, open_url=None):
    monkeypatch.setattr(prompt_turn, "prompt_conf_read",
                        lambda: conf if conf is not None else {})
    monkeypatch.setattr(panel, "OLLAMA_BASE", "http://fake")
    calls = []
    monkeypatch.setattr(
        panel, "no_proxy_open",
        open_url or (lambda url, data=None, timeout=10, method=None:
                     calls.append((url, data, timeout)) or {}))
    return calls


def test_warm_without_model(monkeypatch):
    calls = _patch_warm(monkeypatch, conf={})
    monkeypatch.setattr(panel, "no_proxy_open",
                        lambda *a, **k: pytest.fail("没模型不该联网"))
    out = panel.llm_warm()
    assert out == {
        "ok": False,
        "msg": "不知道预热哪个模型（conf 里 ollama_llm.model 是空的）"}
    assert calls == []


def test_warm_already_loaded(monkeypatch):
    def fake_open(url, data=None, timeout=10, method=None):
        calls.append((url, data, timeout))
        return {"models": [{"name": "other"}, {"model": "m"}]}

    calls = []
    _patch_warm(monkeypatch, conf={"model": "m"}, open_url=fake_open)
    out = panel.llm_warm()
    assert out == {"ok": True, "already": True, "model": "m", "ms": 0}
    assert calls == [("http://fake/api/ps", None, 5)]


def test_warm_loads_and_reports_ms(monkeypatch):
    seen = []

    def fake_open(url, data=None, timeout=10, method=None):
        seen.append((url, data, timeout))
        return {"models": []}

    _patch_warm(monkeypatch, conf={"model": "m"}, open_url=fake_open)
    monkeypatch.setattr(panel.time, "time", Clock(10.0, 12.345).time)
    out = panel.llm_warm()
    assert out == {"ok": True, "already": False, "model": "m", "ms": 2345}
    assert seen[0] == ("http://fake/api/ps", None, 5)
    url, body, timeout = seen[1]
    assert url == "http://fake/api/chat"
    assert body == {
        "model": "m", "messages": [{"role": "user", "content": "在吗"}],
        "stream": False, "keep_alive": -1,
        "options": {"num_predict": 1, "temperature": 0},
    }
    assert timeout == 900


def test_warm_explicit_model_and_keep_alive(monkeypatch):
    seen = []

    def fake_open(url, data=None, timeout=10, method=None):
        seen.append((url, data, timeout))
        return {"models": []}

    _patch_warm(monkeypatch, conf={"model": "conf-model"}, open_url=fake_open)
    monkeypatch.setattr(panel.time, "time", Clock(0.0, 0.4).time)
    out = panel.llm_warm("  qwen:7b  ", keep_alive=5)
    assert out["model"] == "qwen:7b"
    assert out["ms"] == 400
    assert seen[1][1]["model"] == "qwen:7b"
    assert seen[1][1]["keep_alive"] == 5


def test_warm_chat_failure_message(monkeypatch):
    def fake_open(url, data=None, timeout=10, method=None):
        if url.endswith("/api/ps"):
            raise OSError("refused")
        raise RuntimeError("boom")

    _patch_warm(monkeypatch, conf={"model": "m"}, open_url=fake_open)
    monkeypatch.setattr(panel.time, "time", Clock(0.0).time)
    out = panel.llm_warm()
    assert out == {"ok": False, "model": "m", "msg": "RuntimeError: boom"}


# ---------------------------------------------------------------- 预热接口

def test_warm_view_ok_logs_ms(monkeypatch):
    logs = []
    monkeypatch.setattr(panel, "llm_warm",
                        lambda model=None, keep_alive=None:
                        {"ok": True, "already": False, "model": "m", "ms": 123})
    monkeypatch.setattr(panel, "log",
                        lambda text, tag="panel": logs.append((tag, text)))
    out = panel.llm_warm_view({"model": "  m  "})
    assert out["ms"] == 123
    assert logs == [("live", "预热模型 m：123ms")]


def test_warm_view_ok_already(monkeypatch):
    logs = []
    monkeypatch.setattr(panel, "llm_warm",
                        lambda model=None, keep_alive=None:
                        {"ok": True, "already": True, "model": "m", "ms": 0})
    monkeypatch.setattr(panel, "log",
                        lambda text, tag="panel": logs.append((tag, text)))
    panel.llm_warm_view(None)
    assert logs == [("live", "预热模型 m：本来就在显存里")]


def test_warm_view_fail_logs_msg(monkeypatch):
    logs = []
    monkeypatch.setattr(panel, "llm_warm",
                        lambda model=None, keep_alive=None:
                        {"ok": False, "msg": "坏了"})
    monkeypatch.setattr(panel, "log",
                        lambda text, tag="panel": logs.append((tag, text)))
    out = panel.llm_warm_view({"model": "m"})
    assert out == {"ok": False, "msg": "坏了"}
    assert logs == [("live", "预热失败：坏了")]


# ---------------------------------------------------------------- 服务直测

def _service():
    from open_llm_vtuber.console.services import model_lifecycle_service
    return model_lifecycle_service


def test_service_imports_without_panel_or_panel_events():
    code = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "import open_llm_vtuber.console.services.model_lifecycle_service as s\n"
        "assert 'panel' not in sys.modules, 'service 反向导入了 panel'\n"
        "assert 'panel_events' not in sys.modules, 'service 反向导入了 panel_events'\n"
        "assert s.OLLAMA_PORT == 11434\n"
        "assert s.REBUILD_STOP_TIMEOUT == 60\n"
        "assert s.WARM_PS_TIMEOUT == 5\n"
        "assert s.WARM_CHAT_TIMEOUT == 900\n"
    ) % str(SRC)
    subprocess.run([sys.executable, "-c", code], cwd=str(ROOT),
                   check=True, capture_output=True, text=True)


def test_service_assemble_standalone():
    svc = _service()
    written = {}
    out = svc.assemble_modelfile(
        load_conf=lambda: {}, get_path=lambda c, k, d=None: "P",
        conf_fields={"character.persona_prompt": "k"},
        split_persona=lambda t: ("P", "S"),
        active_chara=lambda: {"params": {"temperature": "0.3"}},
        default_params={"temperature": 0.8},
        num_params=lambda p: {k: float(v) for k, v in p.items()},
        coerce_param=lambda k, v: v,
        write_modelfile=lambda s, p: written.update(system=s, params=p),
        log=lambda *a, **k: None)
    assert out == {"system": "P\n\nS", "style": "S",
                   "params": {"temperature": 0.3}}
    assert written == {"system": "P\n\nS", "params": {"temperature": 0.3}}


def test_service_rebuild_runs_pump_inline():
    svc = _service()
    task = {}
    logs = []
    proc = FakeProc(["x\n"], 0)

    class InlineThread:
        def __init__(self, target=None, daemon=None):
            self.target = target

        def start(self):
            self.target()

    class FakeSubprocess:
        PIPE = subprocess.PIPE
        STDOUT = subprocess.STDOUT

        @staticmethod
        def run(cmd, **kwargs):
            logs.append(("run", tuple(cmd), kwargs["timeout"]))

        @staticmethod
        def Popen(cmd, **kwargs):
            logs.append(("popen", tuple(cmd)))
            return proc

    out = svc.rebuild_model(
        "m", busy=lambda: False, task=task, port_open=lambda p: True,
        assemble=lambda: None, exe="OLLAMA", env={"E": "1"},
        modelfile_path=lambda: "C:/d/Modelfile.m", log=lambda t, tag="panel":
        logs.append(("log", t)),
        subprocess=FakeSubprocess, create_new_process_group=512,
        thread_factory=InlineThread, dirname=lambda p: "C:/d")
    assert out == {"ok": True, "msg": "正在重建模型，看日志"}
    assert task["name"] == "重建模型"
    assert task["proc"] is proc
    assert ("run", ("OLLAMA", "stop", "m"), 60) in logs
    assert ("popen", ("OLLAMA", "create", "m", "-f", "C:/d/Modelfile.m")) in logs
    assert ("log", "x\n") in logs
    assert ("log", "重建结束 returncode=0") in logs


def test_service_warm_standalone_and_view():
    svc = _service()
    calls = []
    clock = Clock(3.0, 3.5)
    out = svc.llm_warm(
        None, None, read_conf=lambda: {"model": "m"}, base="B",
        open_url=lambda url, data=None, timeout=10, method=None:
        calls.append((url, data, timeout)) or {"models": []},
        time_module=clock)
    assert out == {"ok": True, "already": False, "model": "m", "ms": 500}
    assert calls[0] == ("B/api/ps", None, 5)
    assert calls[1][0] == "B/api/chat"

    logs = []
    r = svc.llm_warm_view(
        {"model": " m "}, warm=lambda model=None: {"ok": True, "already": True,
                                                   "model": model, "ms": 0},
        log=lambda t, tag="panel": logs.append((tag, t)))
    assert r["already"] is True
    assert logs == [("live", "预热模型 m：本来就在显存里")]

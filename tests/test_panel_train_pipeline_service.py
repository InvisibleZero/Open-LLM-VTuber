# -*- coding: utf-8 -*-
"""panel 训练流水线（run_pipeline / unload_ollama_models / train_lora_go）特征测试。

先对旧 panel 入口跑通并记录基线，再迁移到 console/services/train_pipeline_service.py；
同一批用例保持通过，证明：
- run_pipeline 的忙闲拒绝文案、TASK 状态流转、逐步 spawn/wait、失败即停、
  cleanup 只在全部成功时跑、on_success 只在完成后登记、异常文案与线程参数不变；
- unload_ollama_models 的 /api/ps 3 秒超时、逐模型 keep_alive=0、10 秒超时、
  单个失败只记日志不中断、读不到模型时的日志与静默返回不变；
- train_lora_go 的素材挑选、基座/量化/人设/答案/服务/工具校验顺序与文案、
  slug 拼法、产物路径、persona/style/Modelfile 落盘、命令步骤、清理、
  出处登记、显存卸载与语音服务停让不变；
- panel 仍保留同名签名与 TASK / Ctl / 各依赖的调用时替换点；
- 服务不 import panel / panel_events。

所有进程、线程、HTTP、时钟全部假实现；文件落在 tmp_path；
不启动真实训练 / Ollama / 语音服务 / 实播，不读写真实模型目录。
"""

import inspect
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import panel  # noqa: E402

OLLAMA_PORT = 11434
INDEX_PORT = 9880


# ---------------------------------------------------------------- 假件

class FakeProc:
    """只实现 run_pipeline 用到的 wait()。"""

    def __init__(self, rc=0, on_wait=None):
        self.rc = rc
        self.pid = 9000 + rc
        self._on_wait = on_wait

    def wait(self):
        if self._on_wait:
            self._on_wait(self)
        return self.rc


def _install_fake_threads(monkeypatch):
    """把 panel.threading.Thread 换成只记录、不真正起线程的假类。"""
    made = []

    class FakeThread:
        def __init__(self, target=None, daemon=None, **kwargs):
            self.target = target
            self.daemon = daemon
            self.started = False
            made.append(self)

        def start(self):
            self.started = True

    monkeypatch.setattr(panel.threading, "Thread", FakeThread)
    return made


class FakeResponse:
    """urlopen 的假返回：GET 走上下文管理器，POST 直接 .read()。"""

    def __init__(self, payload=b"{}"):
        self.payload = payload

    def read(self):
        return self.payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeRequest:
    def __init__(self, url, data=None, headers=None, method=None):
        self.full_url = url
        self.data = data
        self.headers = headers or {}
        self.method = method


# ---------------------------------------------------------------- run_pipeline

def _task():
    return {"name": None, "proc": None, "running": False, "step": ""}


def test_run_pipeline_refuses_when_task_busy(monkeypatch):
    monkeypatch.setattr(panel, "TASK", _task())
    panel.TASK.update({"name": "正在跑的训练", "running": True})
    threads = _install_fake_threads(monkeypatch)
    logs = []
    monkeypatch.setattr(panel, "log", lambda text, tag="panel": logs.append((tag, text)))
    out = panel.run_pipeline("新的", [("a", ["x"], "d")])
    assert out == {"ok": False, "msg": "已有任务在跑：正在跑的训练"}
    assert logs == []
    assert threads == []


def test_run_pipeline_unnamed_busy_message(monkeypatch):
    monkeypatch.setattr(panel, "TASK", _task())
    panel.TASK.update({"running": True})
    monkeypatch.setattr(panel, "task_busy", lambda: True)
    _install_fake_threads(monkeypatch)
    out = panel.run_pipeline("新的", [])
    assert out == {"ok": False, "msg": "已有任务在跑：（未命名任务）"}


def test_run_pipeline_success_task_state_steps_and_cleanup(monkeypatch):
    task = _task()
    monkeypatch.setattr(panel, "TASK", task)
    calls = []
    snapshots = []

    def on_wait(proc):
        snapshots.append(dict(panel.TASK))

    all_procs = [FakeProc(0, on_wait), FakeProc(0, on_wait)]
    procs = list(all_procs)

    def spawn(cmd, cwd, tag):
        calls.append(("spawn", cmd, cwd, tag))
        return procs.pop(0)

    monkeypatch.setattr(panel, "_spawn", spawn)
    monkeypatch.setattr(panel, "log",
                        lambda text, tag="panel": calls.append(("log", tag, text)))
    threads = _install_fake_threads(monkeypatch)

    out = panel.run_pipeline(
        "T", [("a", ["x"], "d1"), ("b", ["y"], "d2")],
        cleanup=lambda: calls.append(("cleanup",)),
        on_success=lambda: calls.append(("success",)))
    assert out == {"ok": True, "msg": "已开始 T"}
    # 返回时线程已起，TASK 处于运行中，真正的工作还没跑
    assert task == {"name": "T", "proc": None, "running": True, "step": "准备"}
    assert len(threads) == 1 and threads[0].daemon is True
    assert threads[0].started is True

    threads[0].target()
    assert task == {"name": "T", "proc": None, "running": False, "step": ""}
    assert calls == [
        ("log", "train", "===== 开始：T ====="),
        ("log", "train", "--- [a]"),
        ("spawn", ["x"], "d1", "train"),
        ("log", "train", "--- [b]"),
        ("spawn", ["y"], "d2", "train"),
        ("log", "train", "===== 全部完成 ====="),
        ("cleanup",),
        ("success",),
    ]
    # 运行时 TASK 逐步更新，proc 指向当前步骤的进程
    assert snapshots[0]["step"] == "a" and snapshots[0]["running"] is True
    assert snapshots[0]["proc"] is all_procs[0]
    assert snapshots[1]["step"] == "b"
    assert snapshots[1]["proc"] is all_procs[1]


def test_run_pipeline_failure_stops_and_skips_cleanup(monkeypatch):
    task = _task()
    monkeypatch.setattr(panel, "TASK", task)
    calls = []
    procs = [FakeProc(0), FakeProc(3), FakeProc(0)]

    def spawn(cmd, cwd, tag):
        calls.append(("spawn", cmd))
        return procs.pop(0)

    monkeypatch.setattr(panel, "_spawn", spawn)
    monkeypatch.setattr(panel, "log",
                        lambda text, tag="panel": calls.append(("log", text)))
    threads = _install_fake_threads(monkeypatch)
    panel.run_pipeline(
        "T", [("a", ["x"], "d"), ("b", ["y"], "d"), ("c", ["z"], "d")],
        cleanup=lambda: calls.append(("cleanup",)),
        on_success=lambda: calls.append(("success",)))
    threads[0].target()
    assert calls == [
        ("log", "===== 开始：T ====="),
        ("log", "--- [a]"),
        ("spawn", ["x"]),
        ("log", "--- [b]"),
        ("spawn", ["y"]),
        ("log", "[b] 失败（rc=3），后续步骤不执行"),
        ("log", "流水线中断：中间产物保留在 Datasets/build 下，排查完可手动删掉"),
    ]
    assert task["running"] is False and task["proc"] is None and task["step"] == ""


def test_run_pipeline_exception_is_logged_and_interrupted(monkeypatch):
    monkeypatch.setattr(panel, "TASK", _task())
    logs = []
    monkeypatch.setattr(panel, "log", lambda text, tag="panel": logs.append(text))

    def boom(*a, **k):
        raise OSError("spawn failed")

    monkeypatch.setattr(panel, "_spawn", boom)
    threads = _install_fake_threads(monkeypatch)
    panel.run_pipeline("T", [("a", ["x"], "d")], cleanup=lambda: logs.append("cleanup"))
    threads[0].target()
    assert logs == [
        "===== 开始：T =====",
        "--- [a]",
        "[异常] spawn failed",
        "流水线中断：中间产物保留在 Datasets/build 下，排查完可手动删掉",
    ]


def test_run_pipeline_cleanup_failure_still_runs_on_success(monkeypatch):
    monkeypatch.setattr(panel, "TASK", _task())
    logs = []
    monkeypatch.setattr(panel, "log", lambda text, tag="panel": logs.append(text))
    monkeypatch.setattr(panel, "_spawn", lambda *a: FakeProc(0))
    threads = _install_fake_threads(monkeypatch)

    def bad_cleanup():
        raise OSError("disk busy")

    panel.run_pipeline("T", [("a", ["x"], "d")], cleanup=bad_cleanup,
                       on_success=lambda: logs.append("success"))
    threads[0].target()
    assert logs[-2:] == ["[清理失败] disk busy", "success"]


def test_run_pipeline_on_success_failure_is_logged(monkeypatch):
    monkeypatch.setattr(panel, "TASK", _task())
    logs = []
    monkeypatch.setattr(panel, "log", lambda text, tag="panel": logs.append(text))
    monkeypatch.setattr(panel, "_spawn", lambda *a: FakeProc(0))
    threads = _install_fake_threads(monkeypatch)

    def bad_record():
        raise KeyError("meta")

    panel.run_pipeline("T", [("a", ["x"], "d")], on_success=bad_record)
    threads[0].target()
    assert logs[-1] == "[登记模型出处失败] 'meta'"


# ---------------------------------------------------------------- unload_ollama_models

def _patch_urlopen(monkeypatch, *, models=None, fail_get=None, fail_models=(),
                   raw=None):
    calls = []

    def fake_urlopen(url, data=None, timeout=None, **kwargs):
        if isinstance(url, str):
            calls.append(("GET", url, timeout))
            if fail_get:
                raise OSError(fail_get)
            payload = raw if raw is not None else json.dumps(
                {"models": models or []}).encode()
            return FakeResponse(payload)
        calls.append(("POST", url.full_url, url.data,
                      {k.lower(): v for k, v in url.headers.items()}, timeout))
        if url.data is not None:
            name = json.loads(url.data)["model"]
            if name in fail_models:
                raise RuntimeError("boom")
        return FakeResponse(b"{}")

    monkeypatch.setattr(panel.urllib.request, "urlopen", fake_urlopen)
    return calls


def test_unload_models_reads_ps_and_unloads_each(monkeypatch):
    calls = _patch_urlopen(monkeypatch, models=[
        {"name": "m1"}, {"model": "m2"}, {"foo": 1}, {"name": ""}])
    logs = []
    monkeypatch.setattr(panel, "log", lambda text, tag="panel": logs.append((tag, text)))
    assert panel.unload_ollama_models() is None
    assert calls[0] == ("GET", "http://127.0.0.1:11434/api/ps", 3)
    assert calls[1:] == [
        ("POST", "http://127.0.0.1:11434/api/generate",
         b'{"model": "m1", "keep_alive": 0}',
         {"content-type": "application/json"}, 10),
        ("POST", "http://127.0.0.1:11434/api/generate",
         b'{"model": "m2", "keep_alive": 0}',
         {"content-type": "application/json"}, 10),
    ]
    assert logs == [
        ("train", "已卸载显存中的模型 m1"),
        ("train", "已卸载显存中的模型 m2"),
    ]


def test_unload_models_ps_unreadable_logs_and_returns(monkeypatch):
    calls = _patch_urlopen(monkeypatch, fail_get="connection refused")
    logs = []
    monkeypatch.setattr(panel, "log", lambda text, tag="panel": logs.append((tag, text)))
    assert panel.unload_ollama_models() is None
    assert calls == [("GET", "http://127.0.0.1:11434/api/ps", 3)]
    assert logs == [
        ("train", "读不到显存里的模型（Ollama 可能没启动）：connection refused")]


def test_unload_models_individual_failure_does_not_stop_others(monkeypatch):
    calls = _patch_urlopen(
        monkeypatch, models=[{"name": "m1"}, {"name": "m2"}],
        fail_models=("m1",))
    logs = []
    monkeypatch.setattr(panel, "log", lambda text, tag="panel": logs.append((tag, text)))
    panel.unload_ollama_models()
    assert [c[0] for c in calls] == ["GET", "POST", "POST"]
    assert logs == [
        ("train", "卸载 m1 失败：boom"),
        ("train", "已卸载显存中的模型 m2"),
    ]


def test_unload_models_empty_ps_is_noop(monkeypatch):
    calls = _patch_urlopen(monkeypatch, models=[])
    logs = []
    monkeypatch.setattr(panel, "log", lambda text, tag="panel": logs.append(text))
    panel.unload_ollama_models()
    assert [c[0] for c in calls] == ["GET"]
    assert logs == []


# ---------------------------------------------------------------- train_lora_go 夹具

def _train_env(monkeypatch, tmp_path):
    """把 train_lora_go 用到的一切外部依赖换成 tmp_path 上的假件。"""
    base = tmp_path / "hf" / "Qwen2.5-7B-Instruct"
    base.mkdir(parents=True)
    dirs = {
        "build": tmp_path / "build",
        "adapter": tmp_path / "adapter",
        "merged": tmp_path / "merged",
        "gguf": tmp_path / "gguf",
        "train": tmp_path / "train",
        "llamacpp": tmp_path / "llamacpp",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    state = {
        "base": base,
        "dirs": dirs,
        "rows": [{"id": "q1"}, {"id": "q2"}, {"id": "q3"},
                 {"id": "r1", "role": "regression"}],
        "base_items": [{"path": str(base), "name": "Qwen2.5-7B-Instruct",
                        "ready": True, "reason": ""}],
        "coverage": {"hit": 1, "total": 3, "todo": 2, "lack": 2},
        "answer_map": {},
        "busy": False,
        "ports": {OLLAMA_PORT: True, INDEX_PORT: False},
        "name_check": None,
        "hit": {"name": "init-v2", "train_prompt": "P", "style_system": "S"},
        "train_py": ["PY"],
        "logs": [],
        "ensured": [],
        "meta": [],
        "unloads": [],
        "stops": [],
        "pipeline": [],
        "pipeline_result": {"ok": True},
    }

    monkeypatch.setattr(panel, "TASK", _task())
    monkeypatch.setattr(panel, "task_busy", lambda: state["busy"])
    monkeypatch.setattr(panel, "sources_cfg",
                        lambda: {k: {"on": k == "seeds"} for k in panel.SOURCE_KINDS})
    monkeypatch.setattr(
        panel, "source_dir",
        lambda kind, lib="": ("" if kind == "seeds" and not lib
                              else str(tmp_path / "src" / kind / lib)))
    monkeypatch.setattr(panel, "source_questions",
                        lambda kind, lib="": list(state["rows"]))
    monkeypatch.setattr(panel, "train_base_list",
                        lambda: list(state["base_items"]))
    monkeypatch.setattr(panel, "_train_find",
                        lambda name: (None, state["hit"]))
    monkeypatch.setattr(panel, "answer_fingerprint", lambda p, s: ("ph", "sh"))
    monkeypatch.setattr(panel, "answer_teacher_slug", lambda t: "qwen-14b")
    monkeypatch.setattr(panel, "source_best_book",
                        lambda kind, lib="": "best.jsonl")
    monkeypatch.setattr(panel, "source_coverage",
                        lambda kind, lib="", book="": dict(state["coverage"]))
    monkeypatch.setattr(panel, "source_answer_map",
                        lambda kind, lib, book: dict(state["answer_map"]))
    monkeypatch.setattr(
        panel, "answer_book_ensure",
        lambda kind, lib, book, teacher: state["ensured"].append(
            (kind, lib, book, teacher)))
    monkeypatch.setattr(panel, "port_open",
                        lambda p: state["ports"].get(p, False))
    monkeypatch.setattr(panel, "stop_index",
                        lambda: state["stops"].append("stop") or {"msg": "boom"})
    monkeypatch.setattr(panel, "_exe_ok", lambda path: True)
    monkeypatch.setattr(panel, "_name_norm", lambda name: name)
    monkeypatch.setattr(panel, "_name_check",
                        lambda name, what="档案名": state["name_check"])
    monkeypatch.setattr(panel, "BUILD_DIR", str(dirs["build"]))
    monkeypatch.setattr(panel, "ADAPTER_DIR", str(dirs["adapter"]))
    monkeypatch.setattr(panel, "MERGED_DIR", str(dirs["merged"]))
    monkeypatch.setattr(panel, "GGUF_DIR", str(dirs["gguf"]))
    monkeypatch.setattr(panel, "TRAIN_DIR", str(dirs["train"]))
    monkeypatch.setattr(panel, "LLAMACPP_DIR", str(dirs["llamacpp"]))
    monkeypatch.setattr(panel, "train_py", lambda: list(state["train_py"]))
    monkeypatch.setattr(panel, "unload_ollama_models",
                        lambda: state["unloads"].append("unload"))
    monkeypatch.setattr(panel, "model_meta_write",
                        lambda model, info: state["meta"].append((model, info)))
    monkeypatch.setattr(
        panel, "mf_lines",
        lambda params: "\n".join(f"PARAMETER {k} {v}" for k, v in params.items()))
    monkeypatch.setattr(panel, "log",
                        lambda text, tag="panel": state["logs"].append((tag, text)))
    monkeypatch.setattr(panel.time, "strftime",
                        lambda fmt: "2026-01-01 00:00")

    def fake_pipeline(name, steps, cleanup=None, on_success=None):
        state["pipeline"].append({
            "name": name, "steps": steps, "cleanup": cleanup,
            "on_success": on_success})
        return dict(state["pipeline_result"])

    monkeypatch.setattr(panel, "run_pipeline", fake_pipeline)
    return state


def _cfg(state, **overrides):
    cfg = {
        "lib": "libA",
        "teacher": "qwen2.5:14b",
        "quant": "Q4_K_M",
        "persona": "init",
        "base": str(state["base"]),
        "sources": {"seeds": True, "corpus": False, "live": False},
        "lora_r": 16,
        "epochs": 3,
        "lora_alpha": 32,
        "lr": 0.0002,
    }
    cfg.update(overrides)
    return cfg


def _run(state, **overrides):
    return panel.train_lora_go(_cfg(state, **overrides))


SLUG = "lora_init-v2_libA_qwen2.5-7b"


# ---------------------------------------------------------------- train_lora_go 校验

def test_train_requires_at_least_one_source(monkeypatch, tmp_path):
    state = _train_env(monkeypatch, tmp_path)
    out = _run(state, sources={"seeds": False, "corpus": False, "live": False})
    assert out == {"ok": False,
                   "msg": "一个训练素材都没勾 —— 训练库 / 我说的话 / 直播历史至少勾一个"}
    assert state["pipeline"] == []


def test_train_source_without_library(monkeypatch, tmp_path):
    state = _train_env(monkeypatch, tmp_path)
    out = _run(state, lib="", sources={"seeds": True})
    assert out == {"ok": False, "msg": "勾了「训练库」但没指明是哪一本库"}


def test_train_source_without_trainable_rows(monkeypatch, tmp_path):
    state = _train_env(monkeypatch, tmp_path)
    state["rows"] = [{"id": "r1", "role": "regression"}]
    out = _run(state)
    assert out == {
        "ok": False,
        "msg": "「训练库」里没有可训练的问题 —— 一条问题都没有，或者全是回归题"
               "（回归题只存不训）。先去训练页那张卡里导入或整理，或者把它取消勾选",
    }


def test_train_base_not_in_hf_dir(monkeypatch, tmp_path):
    state = _train_env(monkeypatch, tmp_path)
    out = _run(state, base=str(tmp_path / "elsewhere"))
    assert out == {"ok": False, "msg": f"基座不在 hf 目录里：{tmp_path / 'elsewhere'}"}


def test_train_base_not_ready(monkeypatch, tmp_path):
    state = _train_env(monkeypatch, tmp_path)
    state["base_items"] = [{"path": str(state["base"]), "name": "Half",
                            "ready": False, "reason": "还缺 1 个分片（没下完）"}]
    out = _run(state)
    assert out == {"ok": False,
                   "msg": "基座「Half」还不能训：还缺 1 个分片（没下完）"}


def test_train_base_not_ready_without_reason(monkeypatch, tmp_path):
    state = _train_env(monkeypatch, tmp_path)
    state["base_items"] = [{"path": str(state["base"]), "name": "Half",
                            "ready": False, "reason": ""}]
    out = _run(state)
    assert out["msg"] == "基座「Half」还不能训：权重不完整"


def test_train_rejects_unknown_quant(monkeypatch, tmp_path):
    state = _train_env(monkeypatch, tmp_path)
    out = _run(state, quant="Q2_K")
    assert out == {"ok": False, "msg": "量化档位只能是 Q4_K_M, Q5_K_M, Q8_0"}


def test_train_refuses_when_busy(monkeypatch, tmp_path):
    state = _train_env(monkeypatch, tmp_path)
    state["busy"] = True
    panel.TASK.update({"name": "先来的任务"})
    out = _run(state)
    assert out == {"ok": False, "msg": "已有任务在跑：先来的任务"}


def test_train_requires_persona_prompt(monkeypatch, tmp_path):
    state = _train_env(monkeypatch, tmp_path)
    state["hit"] = {"name": "init", "train_prompt": "  ", "style_system": ""}
    out = _run(state)
    assert out == {"ok": False,
                   "msg": "必须先选一份训练档案（每条样本的 system 就是里面的人设）"}


def test_train_requires_teacher_when_answers_lacking(monkeypatch, tmp_path):
    state = _train_env(monkeypatch, tmp_path)
    out = _run(state, teacher="")
    assert out["msg"] == (
        "还差 2 条答案（2 个问题没答够「答几次」），但没选 teacher。三条路选一条："
        "选个 teacher 现答 / 去编辑器里自己补 / 把没答够的那个源取消勾选")


def test_train_requires_ollama_running(monkeypatch, tmp_path):
    state = _train_env(monkeypatch, tmp_path)
    state["ports"][OLLAMA_PORT] = False
    out = _run(state)
    assert out == {
        "ok": False,
        "msg": "Ollama 没在跑：训练最后一步要用它注册模型。"
               "先去「概览」把它启动起来，再点训练",
    }


def test_train_reports_missing_executables(monkeypatch, tmp_path):
    state = _train_env(monkeypatch, tmp_path)
    monkeypatch.setattr(panel, "_exe_ok", lambda path: False)
    out = _run(state)
    assert out == {
        "ok": False,
        "msg": "找不到命令行工具：ollama、llama-quantize"
               "（注册模型要 ollama.exe，量化要 llama-quantize.exe）",
    }


def test_train_name_check_error_is_passed_through(monkeypatch, tmp_path):
    state = _train_env(monkeypatch, tmp_path)
    state["name_check"] = "训练档案名只能用 字母 / 数字"
    out = _run(state)
    assert out == {"ok": False, "msg": "训练档案名只能用 字母 / 数字"}


def test_train_rejects_too_long_slug(monkeypatch, tmp_path):
    state = _train_env(monkeypatch, tmp_path)
    state["hit"] = {"name": "x" * 60, "train_prompt": "P", "style_system": ""}
    out = _run(state)
    slug = "lora_" + "x" * 60 + "_libA_qwen2.5-7b"
    assert out == {"ok": False,
                   "msg": f"模型名拼出来 {len(slug)} 字太长（{slug}），"
                          "档案名或库名缩短一点"}


def test_train_refuses_when_tts_cannot_stop(monkeypatch, tmp_path):
    state = _train_env(monkeypatch, tmp_path)
    state["ports"][INDEX_PORT] = True
    out = _run(state)
    assert out == {
        "ok": False,
        "msg": f"语音服务占着 {INDEX_PORT} 停不下来（boom）。"
               "它常驻吃 13G 显存，teacher 会被挤到 CPU 上跑 —— "
               "先去「语音」页把它停掉，再点训练",
    }
    assert state["unloads"] == []
    assert state["pipeline"] == []


# ---------------------------------------------------------------- train_lora_go 成功路径

def test_train_success_writes_files_steps_and_record(monkeypatch, tmp_path):
    state = _train_env(monkeypatch, tmp_path)
    # 预先造出要清理的中间产物
    mdir = state["dirs"]["merged"] / (SLUG + "-fp16")
    mdir.mkdir()
    (mdir / "w.bin").write_bytes(b"x")
    f16 = state["dirs"]["gguf"] / (SLUG + "-f16.gguf")
    f16.write_bytes(b"x")

    out = _run(state)

    assert out == {"ok": True, "model": SLUG,
                   "msg": f"已开始训练，完成后模型名 {SLUG}"}
    # 训练前先停语音（此处没停）、卸显存
    assert state["unloads"] == ["unload"]

    work = state["dirs"]["build"] / SLUG
    assert (work / "persona.txt").read_text(encoding="utf-8") == "P"
    assert (work / "style.txt").read_text(encoding="utf-8") == "S"
    mf = (work / "Modelfile").read_text(encoding="utf-8")
    assert mf.startswith("FROM " + (state["dirs"]["gguf"] / (
        SLUG + "-q4_k_m.gguf")).as_posix().replace("\\", "/"))
    assert "SYSTEM \"\"\"P\n\nS\"\"\"" in mf
    assert "PARAMETER stop \"<|im_end|>\"" in mf

    assert len(state["pipeline"]) == 1
    pipe = state["pipeline"][0]
    assert pipe["name"] == f"训练 {SLUG}"
    labels = [s[0] for s in pipe["steps"]]
    assert labels == [
        "装配「训练库」", "合并去重", "清洗数据", "训练 LoRA",
        "合并权重", "转 GGUF", "量化", "注册模型",
    ]
    fill = pipe["steps"][0]
    assert fill[1] == [
        "PY", "answer_assemble.py",
        "--src", str(tmp_path / "src" / "seeds" / "libA"),
        "--out", str(work / "filled" / "seeds"),
        "--model", "qwen2.5:14b",
        "--book", "qwen-14b",
        "--system", str(work / "persona.txt"),
        "--style", str(work / "style.txt"),
    ]
    assert fill[2] == str(state["dirs"]["train"])
    train_step = next(s for s in pipe["steps"] if s[0] == "训练 LoRA")
    assert train_step[1] == [
        "PY", "train_lora.py",
        "--model", str(state["base"]),
        "--data", str(work / "clean" / "train.jsonl"),
        "--out", str(state["dirs"]["adapter"] / SLUG),
        "--epochs", "3",
        "--lora-r", "16",
        "--lora-alpha", "32",
        "--lr", "0.0002",
        "--qlora",
    ]
    quant_step = next(s for s in pipe["steps"] if s[0] == "量化")
    assert quant_step[1] == [
        panel.QUANTIZE_EXE,
        str(f16), str(state["dirs"]["gguf"] / (SLUG + "-q4_k_m.gguf")),
        "Q4_K_M",
    ]
    create_step = next(s for s in pipe["steps"] if s[0] == "注册模型")
    assert create_step[1] == [
        panel.OLLAMA_EXE, "create", SLUG, "-f", str(work / "Modelfile")]
    assert create_step[2] == str(work)

    # 清理只删合并体与 fp16 中转，量化后的 gguf 保留
    pipe["cleanup"]()
    assert not mdir.exists() and not f16.exists()
    assert (state["dirs"]["gguf"] / (SLUG + "-q4_k_m.gguf")).parent.exists()
    cleanup_logs = [t for tag, t in state["logs"] if t.startswith("已清理 ")]
    assert cleanup_logs == [
        "已清理 " + SLUG + "-fp16", "已清理 " + SLUG + "-f16.gguf"]

    # 登记出处只在流水线成功后执行
    pipe["on_success"]()
    assert len(state["meta"]) == 1
    model, info = state["meta"][0]
    assert model == f"{SLUG}:latest"
    assert info["model"] == SLUG
    assert info["persona"] == "init-v2"
    assert info["lib"] == "libA"
    assert info["lib_display"] == "libA"
    assert info["sources"] == {"训练库": 3}
    assert info["teacher"] == "qwen2.5:14b"
    assert info["teachers"] == ["qwen2.5:14b"]
    assert info["count"] == 3
    assert info["base"] == "Qwen2.5-7B-Instruct"
    assert info["quant"] == "Q4_K_M"
    assert info["at"] == "2026-01-01 00:00"

    assert state["ensured"] == [
        ("seeds", "libA", "qwen-14b.jsonl", "qwen2.5:14b")]
    assert ("train", "素材「训练库」3 条，答案本 qwen-14b.jsonl 里有 1 个问题已答够") \
        in state["logs"]
    assert ("train", "本次要补 2 条答案（2 个问题没答够），按 2 秒/条约 1 分钟") \
        in state["logs"]
    assert ("train", f"Modelfile 已写入 {work / 'Modelfile'}") in state["logs"]
    assert ("train", f"目标模型：{SLUG}（量化 Q4_K_M）") in state["logs"]
    assert any(t.startswith("已登记出处：") for _, t in state["logs"])


def test_train_stops_tts_and_reports_it(monkeypatch, tmp_path):
    state = _train_env(monkeypatch, tmp_path)
    state["ports"][INDEX_PORT] = True

    def fake_stop():
        state["stops"].append("stop")
        state["ports"][INDEX_PORT] = False
        return {"msg": "stopped"}

    monkeypatch.setattr(panel, "stop_index", fake_stop)
    out = _run(state)
    assert state["stops"] == ["stop"]
    assert out["ok"] is True
    assert out["msg"].endswith(
        "；已停语音服务，把显存让给 teacher；训完要用请去语音页手动启动")


def test_train_reanswer_mode_appends_flag_and_logs(monkeypatch, tmp_path):
    state = _train_env(monkeypatch, tmp_path)
    out = _run(state, reanswer=True)
    assert out["ok"] is True
    pipe = state["pipeline"][0]
    assert pipe["steps"][0][0] == "清空重答「训练库」"
    assert "--reanswer" in pipe["steps"][0][1]
    assert ("train", "重答模式：3 个问题全部交给 teacher（qwen2.5:14b）重写，"
                     "按 2 秒/条约 1 分钟") in state["logs"]
    pipe["on_success"]()
    assert state["meta"][0][1]["sources"] == {"训练库": 3}


def test_train_warns_about_stale_answers(monkeypatch, tmp_path):
    state = _train_env(monkeypatch, tmp_path)
    state["answer_map"] = {"q1": [{"ph": "old", "sh": "sh"}]}
    _run(state)
    assert any(
        t.startswith("[注意] 有 1 个问题的答案还是照旧人设写的")
        for _, t in state["logs"])


def test_train_pipeline_failure_is_passed_through(monkeypatch, tmp_path):
    state = _train_env(monkeypatch, tmp_path)
    state["pipeline_result"] = {"ok": False, "msg": "已有任务在跑：X"}
    out = _run(state)
    assert out == {"ok": False, "msg": "已有任务在跑：X"}
    assert "model" not in out
    assert not any(t.startswith("目标模型：") for _, t in state["logs"])


def test_train_uses_fallback_sources_config_when_not_given(monkeypatch, tmp_path):
    state = _train_env(monkeypatch, tmp_path)
    cfg = _cfg(state)
    cfg.pop("sources")
    out = panel.train_lora_go(cfg)
    assert out["ok"] is True
    assert state["pipeline"][0]["steps"][0][0] == "装配「训练库」"


# ---------------------------------------------------------------- 签名与替换点

def test_panel_entry_signatures_are_unchanged():
    assert list(inspect.signature(panel.run_pipeline).parameters) == [
        "name", "steps", "cleanup", "on_success"]
    assert list(inspect.signature(panel.unload_ollama_models).parameters) == []
    assert list(inspect.signature(panel.train_lora_go).parameters) == ["cfg"]


# ---------------------------------------------------------------- 服务独立测试

SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from open_llm_vtuber.console.services import train_pipeline_service  # noqa: E402


def _service():
    return train_pipeline_service


def test_service_imports_without_panel_or_panel_events():
    code = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "import open_llm_vtuber.console.services.train_pipeline_service as m\n"
        "assert 'panel' not in sys.modules, 'service 反向导入了 panel'\n"
        "assert 'panel_events' not in sys.modules, 'service 反向导入了 panel_events'\n"
        "assert m.OLLAMA_BASE == 'http://127.0.0.1:11434'\n"
    ) % str(SRC)
    subprocess.run([sys.executable, "-c", code], cwd=str(ROOT),
                   check=True, capture_output=True, text=True)


def test_service_run_pipeline_direct_with_injected_state():
    svc = _service()
    task = {"name": None, "proc": None, "running": False, "step": ""}
    logs = []
    made = []

    class Thread:
        def __init__(self, target=None, daemon=None):
            self.target = target
            self.daemon = daemon
            made.append(self)

        def start(self):
            pass

    out = svc.run_pipeline(
        "S", [("a", ["x"], "d")], task=task, task_busy=lambda: False,
        spawn=lambda cmd, cwd, tag: FakeProc(0),
        log=lambda text, tag="panel": logs.append((tag, text)),
        thread_factory=Thread)
    assert out == {"ok": True, "msg": "已开始 S"}
    assert made[0].daemon is True
    made[0].target()
    assert task == {"name": "S", "proc": None, "running": False, "step": ""}
    assert logs == [
        ("train", "===== 开始：S ====="),
        ("train", "--- [a]"),
        ("train", "===== 全部完成 ====="),
    ]


def test_service_unload_direct_with_injected_transport():
    svc = _service()
    calls = []
    logs = []

    def fake_urlopen(url, data=None, timeout=None):
        if isinstance(url, str):
            calls.append(("GET", url, timeout))
            return FakeResponse(b'{"models": [{"name": "m1"}]}')
        calls.append(("POST", url.full_url, timeout))
        return FakeResponse(b"{}")

    svc.unload_ollama_models(
        urlopen=fake_urlopen, request_cls=FakeRequest, dumps=json.dumps,
        loads=json.loads,
        log=lambda text, tag="panel": logs.append((tag, text)))
    assert calls == [
        ("GET", "http://127.0.0.1:11434/api/ps", 3),
        ("POST", "http://127.0.0.1:11434/api/generate", 10),
    ]
    assert logs == [("train", "已卸载显存中的模型 m1")]


def test_service_train_lora_go_requires_injected_dependencies():
    sig = inspect.signature(_service().train_lora_go)
    params = list(sig.parameters.values())
    assert params[0].name == "cfg"
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in params[1:])
    names = {p.name for p in params[1:]}
    assert {"task", "task_busy", "log", "run_pipeline", "unload_models",
            "port_open", "stop_index", "strftime"} <= names

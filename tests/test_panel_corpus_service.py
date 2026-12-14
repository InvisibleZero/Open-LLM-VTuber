"""panel 语料汇总（corpus_status / corpus_collect）特征测试。

先对旧 panel.corpus_status / panel.corpus_collect 跑通并记录基线，再迁移到
console/services/corpus_service.py；同一批用例保持通过，证明：
- CORPUS 缓存 10 秒、force 绕过、首次调用忽略 _at=0、payload 键与取值不变；
- daily.jsonl 逐行统计 text 字数，空行跳过，坏 JSON 行吞掉且中止后续计数；
- collect 先查脚本、再按 [python, script, --quiet] 起子进程，超时 180、UTF-8
  替换解码、隐藏窗口参数不变；失败文案、日志、合并回调与 source_summary 不变；
- panel 仍是 CORPUS_DIR / COLLECT_PY / CORPUS / TRAIN_PROJ / corpus_status /
  corpus_merge_questions / source_summary / log / subprocess.run / sys.executable /
  time / os.path.isfile 的替换点；
- 服务不反向 import panel / panel_events，依赖全部由调用方注入。

所有用例只用 tmp_path 假语料、假子进程与合并回调；不运行真实脚本、不读真实
语料、不启动任何服务或直播。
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

import panel


def _fresh_corpus():
    return {"_at": 0, "_st": None}


# ---------------------------------------------------------------- panel corpus_status


@pytest.fixture
def corpus_env(monkeypatch, tmp_path):
    base = tmp_path / "corpus"
    base.mkdir()
    monkeypatch.setattr(panel, "CORPUS", _fresh_corpus())
    monkeypatch.setattr(panel, "CORPUS_DIR", str(base))
    monkeypatch.setattr(panel, "COLLECT_PY", str(base / "collect_corpus.py"))
    # Replace this adapter's clock only; panel-events runs on a background thread.
    corpus_clock = types.SimpleNamespace(
        time=lambda: 1000.0,
        localtime=lambda timestamp: timestamp,
        strftime=lambda *args: "01-02 03:04",
    )
    monkeypatch.setattr(panel, "time", corpus_clock)
    monkeypatch.setattr(panel.os.path, "getmtime", lambda p: 0)
    return base


def test_panel_corpus_status_empty_dir(corpus_env):
    out = panel.corpus_status()
    assert out == {
        "dir": str(corpus_env),
        "exists": False,
        "count": 0,
        "chars": 0,
        "at": "",
        "script": False,
    }
    assert panel.CORPUS["_at"] == 1000.0
    assert panel.CORPUS["_st"] is out


def test_panel_corpus_status_counts_text_and_skips_blank_lines(corpus_env):
    (corpus_env / "daily.jsonl").write_text(
        '{"text": "abc"}\n\n{"foo": 1}\n{"text": ""}\n', encoding="utf-8"
    )
    out = panel.corpus_status()
    assert out == {
        "dir": str(corpus_env),
        "exists": True,
        "count": 3,
        "chars": 3,
        "at": "01-02 03:04",
        "script": False,
    }


def test_panel_corpus_status_bad_json_line_aborts_counting(corpus_env):
    (corpus_env / "daily.jsonl").write_text(
        '{"text": "abc"}\nnot-json\n{"text": "de"}\n', encoding="utf-8"
    )
    out = panel.corpus_status()
    # 坏行先算进 count、解析时抛错，后续行不再计数；mtime 也停在空串。
    assert out["count"] == 2
    assert out["chars"] == 3
    assert out["at"] == ""


def test_panel_corpus_status_reports_script_presence(corpus_env):
    (corpus_env / "collect_corpus.py").write_text("", encoding="utf-8")
    assert panel.corpus_status()["script"] is True


def test_panel_corpus_status_caches_for_ten_seconds(corpus_env):
    first = panel.corpus_status()
    panel.time.time = lambda: 1009.9
    assert panel.corpus_status() is first
    panel.time.time = lambda: 1010.0
    second = panel.corpus_status()
    assert second is not first
    assert panel.CORPUS["_at"] == 1010.0


def test_panel_corpus_status_force_bypasses_cache(corpus_env):
    first = panel.corpus_status()
    panel.time.time = lambda: 1001.0
    second = panel.corpus_status(force=True)
    assert second is not first
    assert panel.CORPUS["_at"] == 1001.0


# ---------------------------------------------------------------- panel corpus_collect


@pytest.fixture
def collect_env(monkeypatch, tmp_path):
    train = tmp_path / "LLM-Train"
    train.mkdir()
    script = train / "collect_corpus.py"
    script.write_text("", encoding="utf-8")
    env = {
        "train": str(train),
        "script": str(script),
        "runs": [],
        "logs": [],
        "status_calls": [],
        "merge_calls": [],
        "run_result": types.SimpleNamespace(returncode=0, stdout="", stderr=""),
        "status": {"dir": "D:/corpus", "count": 2, "chars": 6},
        "merge": {"ok": True, "msg": "并入 2 条"},
        "summary": {"corpus": {"questions": 2}},
    }
    monkeypatch.setattr(panel, "COLLECT_PY", env["script"])
    monkeypatch.setattr(panel, "TRAIN_PROJ", env["train"])

    def fake_status(force=False):
        env["status_calls"].append(force)
        return env["status"]

    def fake_merge():
        env["merge_calls"].append(True)
        return env["merge"]

    def fake_summary():
        return env["summary"]

    def fake_log(text, tag="panel"):
        env["logs"].append((tag, text))

    def fake_run(args, **kwargs):
        env["runs"].append((args, kwargs))
        result = env["run_result"]
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(panel, "corpus_status", fake_status)
    monkeypatch.setattr(panel, "corpus_merge_questions", fake_merge)
    monkeypatch.setattr(panel, "source_summary", fake_summary)
    monkeypatch.setattr(panel, "log", fake_log)
    monkeypatch.setattr(panel.subprocess, "run", fake_run)
    return env


def test_panel_corpus_collect_missing_script(collect_env):
    os.remove(collect_env["script"])
    out = panel.corpus_collect()
    assert out == {"ok": False, "msg": f"找不到抽取脚本：{collect_env['script']}"}
    assert collect_env["runs"] == []
    assert collect_env["status_calls"] == []


def test_panel_corpus_collect_success(collect_env):
    out = panel.corpus_collect()
    assert out == {
        "ok": True,
        "msg": "共 2 条 / 6 字；并入 2 条",
        "sources": {"corpus": {"questions": 2}},
    }
    assert collect_env["status_calls"] == [True]
    assert collect_env["merge_calls"] == [True]
    assert collect_env["logs"] == [("corpus", "语料已汇总：2 条 / 6 字 → D:/corpus")]
    assert collect_env["runs"] == [
        (
            [panel.sys.executable, collect_env["script"], "--quiet"],
            {
                "cwd": collect_env["train"],
                "capture_output": True,
                "text": True,
                "encoding": "utf-8",
                "errors": "replace",
                "timeout": 180,
                "creationflags": panel.CREATE_NO_WINDOW,
            },
        )
    ]


def test_panel_corpus_collect_without_merge_message(collect_env):
    collect_env["merge"] = {"ok": True, "msg": ""}
    out = panel.corpus_collect()
    assert out["msg"] == "共 2 条 / 6 字；"


def test_panel_corpus_collect_nonzero_exit_logs_stderr_head(collect_env):
    collect_env["run_result"] = types.SimpleNamespace(
        returncode=2, stdout="only-out", stderr="E" * 450
    )
    out = panel.corpus_collect()
    assert out == {"ok": False, "msg": "脚本返回 2，看日志"}
    assert collect_env["logs"] == [("corpus", "E" * 400)]
    assert collect_env["status_calls"] == []
    assert collect_env["merge_calls"] == []


def test_panel_corpus_collect_nonzero_exit_falls_back_to_stdout(collect_env):
    collect_env["run_result"] = types.SimpleNamespace(
        returncode=1, stdout="stdout-message", stderr=""
    )
    out = panel.corpus_collect()
    assert out == {"ok": False, "msg": "脚本返回 1，看日志"}
    assert collect_env["logs"] == [("corpus", "stdout-message")]


def test_panel_corpus_collect_subprocess_error(collect_env):
    collect_env["run_result"] = OSError("boom")
    out = panel.corpus_collect()
    assert out == {"ok": False, "msg": "跑失败了：boom"}
    assert collect_env["status_calls"] == []
    assert collect_env["logs"] == []


# ---------------------------------------------------------------- 服务独立测试

SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _service():
    """延迟导入服务，保证迁移前也能先跑 panel 基线用例。"""
    from open_llm_vtuber.console.services import corpus_service

    return corpus_service


def test_service_imports_without_panel_or_panel_events():
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(SRC)!r})\n"
        "import open_llm_vtuber.console.services.corpus_service as s\n"
        "assert 'panel' not in sys.modules, 'service 反向导入了 panel'\n"
        "assert 'panel_events' not in sys.modules, "
        "'service 反向导入了 panel_events'\n"
        "assert s.CACHE_TTL == 10\n"
    )
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        check=True,
        capture_output=True,
        text=True,
    )


def test_service_status_reads_bad_line_and_aborts(tmp_path):
    svc = _service()
    d = tmp_path / "corpus"
    d.mkdir()
    (d / "daily.jsonl").write_text(
        '{"text": "abc"}\nnot-json\n{"text": "de"}\n', encoding="utf-8"
    )
    state = {"_at": 0, "_st": None}
    out = svc.corpus_status(
        False,
        state=state,
        now=100.0,
        corpus_dir=str(d),
        collect_py=str(d / "collect_corpus.py"),
        isfile=os.path.isfile,
        open_file=open,
        loads=json.loads,
        strftime=lambda fmt, t: "01-02 03:04",
        localtime=lambda t: t,
        getmtime=lambda p: 0,
        join=os.path.join,
    )
    assert out == {
        "dir": str(d),
        "exists": True,
        "count": 2,
        "chars": 3,
        "at": "",
        "script": False,
    }
    assert state == {"_at": 100.0, "_st": out}


def test_service_status_cache_and_force(tmp_path):
    svc = _service()
    d = tmp_path / "corpus"
    d.mkdir()
    (d / "daily.jsonl").write_text('{"text": "abcd"}\n', encoding="utf-8")
    state = {"_at": 0, "_st": None}
    calls = {"isfile": 0}

    def isfile(p):
        calls["isfile"] += 1
        return os.path.isfile(p)

    def status(now, force=False):
        return svc.corpus_status(
            force,
            state=state,
            now=now,
            corpus_dir=str(d),
            collect_py=str(d / "collect_corpus.py"),
            isfile=isfile,
            open_file=open,
            loads=json.loads,
            strftime=lambda fmt, t: "01-02 03:04",
            localtime=lambda t: t,
            getmtime=lambda p: 0,
            join=os.path.join,
        )

    first = status(100)
    assert first == {
        "dir": str(d),
        "exists": True,
        "count": 1,
        "chars": 4,
        "at": "01-02 03:04",
        "script": False,
    }
    assert calls["isfile"] == 3
    assert status(109) is first
    assert calls["isfile"] == 3
    assert status(110) is not first
    assert calls["isfile"] == 6
    assert status(111, force=True) is not first
    assert calls["isfile"] == 9


def test_service_collect_missing_script_short_circuits():
    svc = _service()
    runs = []
    out = svc.corpus_collect(
        collect_py="C:/nope/collect_corpus.py",
        train_proj="C:/nope",
        status=lambda force: pytest.fail("不该查状态"),
        merge_questions=lambda: pytest.fail("不该合并"),
        summary=lambda: pytest.fail("不该汇总"),
        log=lambda text, tag: pytest.fail("不该写日志"),
        run=lambda *a, **k: runs.append((a, k)),
        python="py.exe",
        creationflags=7,
        isfile=lambda p: False,
    )
    assert out == {"ok": False, "msg": "找不到抽取脚本：C:/nope/collect_corpus.py"}
    assert runs == []


def test_service_collect_success_injects_callbacks():
    svc = _service()
    calls = {"status": [], "merge": 0, "logs": [], "runs": []}

    def run(args, **kwargs):
        calls["runs"].append((args, kwargs))
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    out = svc.corpus_collect(
        collect_py="C:/p/collect_corpus.py",
        train_proj="C:/p",
        status=lambda force: calls["status"].append(force)
        or {"dir": "C:/corpus", "count": 3, "chars": 9},
        merge_questions=lambda: calls.__setitem__("merge", calls["merge"] + 1)
        or {"msg": "并入 3 条"},
        summary=lambda: {"corpus": {"questions": 3}},
        log=lambda text, tag: calls["logs"].append((tag, text)),
        run=run,
        python="py.exe",
        creationflags=7,
        isfile=lambda p: True,
    )
    assert out == {
        "ok": True,
        "msg": "共 3 条 / 9 字；并入 3 条",
        "sources": {"corpus": {"questions": 3}},
    }
    assert calls["status"] == [True]
    assert calls["merge"] == 1
    assert calls["logs"] == [("corpus", "语料已汇总：3 条 / 9 字 → C:/corpus")]
    assert calls["runs"] == [
        (
            ["py.exe", "C:/p/collect_corpus.py", "--quiet"],
            {
                "cwd": "C:/p",
                "capture_output": True,
                "text": True,
                "encoding": "utf-8",
                "errors": "replace",
                "timeout": 180,
                "creationflags": 7,
            },
        )
    ]


def test_service_collect_run_error_and_nonzero_exit():
    svc = _service()

    def boom(*a, **k):
        raise OSError("boom")

    out = svc.corpus_collect(
        collect_py="C:/p/collect_corpus.py",
        train_proj="C:/p",
        status=lambda force: pytest.fail("不该查状态"),
        merge_questions=lambda: pytest.fail("不该合并"),
        summary=lambda: pytest.fail("不该汇总"),
        log=lambda text, tag: pytest.fail("不该写日志"),
        run=boom,
        python="py.exe",
        creationflags=7,
        isfile=lambda p: True,
    )
    assert out == {"ok": False, "msg": "跑失败了：boom"}

    logs = []
    out = svc.corpus_collect(
        collect_py="C:/p/collect_corpus.py",
        train_proj="C:/p",
        status=lambda force: pytest.fail("不该查状态"),
        merge_questions=lambda: pytest.fail("不该合并"),
        summary=lambda: pytest.fail("不该汇总"),
        log=lambda text, tag: logs.append((tag, text)),
        run=lambda *a, **k: types.SimpleNamespace(
            returncode=5, stdout="", stderr="F" * 410
        ),
        python="py.exe",
        creationflags=7,
        isfile=lambda p: True,
    )
    assert out == {"ok": False, "msg": "脚本返回 5，看日志"}
    assert logs == [("corpus", "F" * 400)]

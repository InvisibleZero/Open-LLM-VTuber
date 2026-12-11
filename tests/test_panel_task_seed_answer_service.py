# -*- coding: utf-8 -*-
"""panel 长任务状态 / 训练库 / 答案本特征测试。

先对旧 panel 的同名入口跑通并记录基线；随后把这批定义迁到
console/services/task_state_service.py、seed_library_service.py、
answer_book_service.py，panel 只留同名签名兼容包装。同一批用例保持通过，证明：

- task_busy 先看 running，再看 proc.poll() 是否 None；task_status 停下时
  name 一律 None、step 空串兜底；
- train_py 优先训练侧 venv，缺了才回落到 uv run python；
- lib_question_path 只认 questions.jsonl，缺文件返回空串（不再回落 pairs.jsonl）；
- seeds_list 没有库目录返回空；缺 meta.json 的目录跳过；新格式现场数问题与
  答案，半成品库（没有问题本）回落到 meta 的旧计数；字段与 size_mb 不变；
- seeds_create 非法库名 / 有任务在跑 / 重名都返回 ok=False 且不落盘；成功时写
  meta.json + 空的 questions.jsonl，只改 seeds.lib、不碰 seeds.on；
- seeds_delete 非法库名 / 有任务在跑 / 库不存在都拒绝；成功时 rmtree，删的
  正好是当前库才换到剩下第一本，否则不动开关文件；
- answer_teacher_slug 把冒号等非法字符换成短横，空名回落 unknown；
- answer_book_path 落在库自己的 answers 目录；指纹 / 问句哈希都取 12 位 md5，
  且都先 strip；
- answer_entry 的字段名、edited=0、at 时间格式与训练侧一致；
- _answer_read_jsonl 缺文件返回空、空行跳过、坏 JSON 行跳过；
- _answer_question_ids 只收带 id 的行；
- answer_state 空库 / 空老师返回空摘要；有档案时按指纹算 stale、按问题集算
  hit/todo、按非头行算 answered/edited/orphan，written_at 取头行；
- panel 仍是 TASK / SEED_DIR / SOURCE_CFG / source_questions / source_answer_map /
  source_best_book / source_summary / sources_cfg / _train_find /
  _answer_read_jsonl / lib_question_path / answer_teacher_slug / log / time
  等调用时解析的替换点。

所有用例只用 tmp_path 假库、假进程与假回调，不读真实训练库，不启动训练、
模型、网络或直播。
"""

import hashlib
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import panel  # noqa: E402


# ---------------------------------------------------------------- 工具

def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


class FakeProc:
    """只实现 poll() 的最小进程句柄。"""

    def __init__(self, rc=None):
        self.rc = rc
        self.polls = 0

    def poll(self):
        self.polls += 1
        return self.rc


@pytest.fixture
def env(monkeypatch, tmp_path):
    """训练库目录、开关文件、TASK 容器全指向 tmp_path。"""
    seeds = tmp_path / "seeds"
    seeds.mkdir()
    monkeypatch.setattr(panel, "SEED_DIR", str(seeds))
    monkeypatch.setattr(panel, "SOURCE_CFG", str(tmp_path / "train_sources.json"))
    monkeypatch.setattr(panel, "TASK", {
        "name": None, "proc": None, "running": False, "step": ""})
    return types.SimpleNamespace(seeds=seeds, root=tmp_path)


# ---------------------------------------------------------------- 长任务状态

def test_task_busy_running_flag_short_circuits(env):
    panel.TASK.update({"running": True, "proc": FakeProc(rc=0)})
    assert panel.task_busy() is True


def test_task_busy_reads_proc_poll(env):
    assert panel.task_busy() is False
    panel.TASK["proc"] = FakeProc(rc=None)
    assert panel.task_busy() is True
    panel.TASK["proc"] = FakeProc(rc=0)
    assert panel.task_busy() is False


def test_task_status_hides_name_when_idle(env):
    panel.TASK.update({"name": "旧任务", "step": "收尾", "running": False,
                       "proc": FakeProc(rc=0)})
    assert panel.task_status() == {
        "running": False, "name": None, "step": "收尾"}


def test_task_status_reports_name_and_step(env):
    panel.TASK.update({"name": "训练", "step": "第 2 步", "running": True,
                       "proc": None})
    assert panel.task_status() == {
        "running": True, "name": "训练", "step": "第 2 步"}


# ---------------------------------------------------------------- 训练库

def test_train_py_prefers_training_venv(monkeypatch, tmp_path):
    exe = tmp_path / ".venv" / "Scripts" / "python.exe"
    exe.parent.mkdir(parents=True)
    exe.write_text("", encoding="utf-8")
    monkeypatch.setattr(panel, "TRAIN_DIR", str(tmp_path))
    monkeypatch.setattr(panel, "UV_EXE", "uv.exe")
    assert panel.train_py() == [str(exe)]


def test_train_py_falls_back_to_uv(monkeypatch, tmp_path):
    monkeypatch.setattr(panel, "TRAIN_DIR", str(tmp_path / "nope"))
    monkeypatch.setattr(panel, "UV_EXE", "uv.exe")
    assert panel.train_py() == ["uv.exe", "run", "python"]


def test_lib_question_path_requires_questions_file(env):
    lib = env.seeds / "liba"
    lib.mkdir()
    assert panel.lib_question_path(str(lib)) == ""
    q = lib / "questions.jsonl"
    q.write_text("", encoding="utf-8")
    assert panel.lib_question_path(str(lib)) == str(q)


def test_seeds_list_missing_dir_returns_empty(monkeypatch, tmp_path):
    monkeypatch.setattr(panel, "SEED_DIR", str(tmp_path / "nope"))
    assert panel.seeds_list() == []


def test_seeds_list_skips_dirs_without_meta(env):
    (env.seeds / "junk").mkdir()
    assert panel.seeds_list() == []


def test_seeds_list_counts_new_format_live(env, monkeypatch):
    d = env.seeds / "liba"
    d.mkdir()
    (d / "meta.json").write_text(json.dumps({
        "display": "库A", "persona": "p", "count": 99, "single": 1,
        "multi": 2, "seeds": 3, "len_avg": 4.5, "len_max": 10,
        "created_at": "2026-01-01", "sources": {"corpus": True},
    }), encoding="utf-8")
    (d / "questions.jsonl").write_text('{"id": "q1"}\n', encoding="utf-8")

    monkeypatch.setattr(panel, "source_questions",
                        lambda kind, lib: [{"id": "q1"}, {"id": "q2"}])
    monkeypatch.setattr(panel, "source_best_book",
                        lambda kind, lib: "teacher.jsonl")
    monkeypatch.setattr(panel, "source_answer_map",
                        lambda kind, lib, book: {"q1": [{"a": 1}, {"a": 2}]})

    out = panel.seeds_list()
    assert out == [{
        "slug": "liba", "display": "库A", "persona": "p",
        "count": 2, "single": 1, "multi": 2, "seeds": 3,
        "len_avg": 4.5, "len_max": 10, "created_at": "2026-01-01",
        "sources": {"corpus": True}, "size_mb": 0.0,
        "new_fmt": True, "questions": 2, "answers": 2,
    }]


def test_seeds_list_falls_back_to_meta_for_half_built_lib(env):
    d = env.seeds / "old"
    d.mkdir()
    (d / "meta.json").write_text(json.dumps({
        "display": "旧库", "count": 7, "single": 7,
    }), encoding="utf-8")
    out = panel.seeds_list()
    assert out[0]["new_fmt"] is False
    assert out[0]["questions"] == 7
    assert out[0]["answers"] == 0


def test_seeds_create_rejects_bad_slug_and_busy(env, monkeypatch):
    assert panel.seeds_create({"slug": "!!!"})["ok"] is False
    monkeypatch.setattr(panel, "task_busy", lambda: True)
    panel.TASK["name"] = "训练中"
    out = panel.seeds_create({"slug": "libb"})
    assert out == {"ok": False,
                   "msg": "有任务在跑（训练中），等它跑完再建库"}
    assert not (env.seeds / "libb").exists()


def test_seeds_create_rejects_existing_lib(env):
    (env.seeds / "libb").mkdir()
    out = panel.seeds_create({"slug": "libb"})
    assert out["ok"] is False
    assert "已经有一本" in out["msg"]


def test_seeds_create_writes_empty_book_and_switches_lib_only(env, monkeypatch):
    monkeypatch.setattr(panel.time, "strftime", lambda fmt: "2026-02-03 04:05")
    monkeypatch.setattr(panel, "source_summary", lambda: {"seeds": {"questions": 0}})
    monkeypatch.setattr(panel, "seeds_list",
                        lambda: [{"slug": "question-v2"}])
    # 已有开关文件：lib 换成旧库、on 明确关着，建库不能把 on 打开
    Path(panel.SOURCE_CFG).write_text(json.dumps({
        "seeds": {"on": False, "lib": "old-lib"}}), encoding="utf-8")

    out = panel.seeds_create({"slug": "Question V2", "display": "问题本二"})
    assert out["ok"] is True
    assert out["slug"] == "question-v2"
    assert out["sources"] == {"seeds": {"questions": 0}}
    assert out["seeds"] == [{"slug": "question-v2"}]
    assert "已新建问题本「问题本二」" in out["msg"]

    d = env.seeds / "question-v2"
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    assert meta["slug"] == "question-v2"
    assert meta["display"] == "问题本二"
    assert meta["created_at"] == "2026-02-03 04:05"
    assert meta["source"] == "panel"
    assert (d / "questions.jsonl").read_bytes() == b""

    cfg = json.loads(Path(panel.SOURCE_CFG).read_text(encoding="utf-8"))
    assert cfg["seeds"] == {"on": False, "lib": "question-v2"}


def test_seeds_delete_rejects_bad_slug_busy_and_missing(env, monkeypatch):
    assert panel.seeds_delete("!!!")["ok"] is False
    monkeypatch.setattr(panel, "task_busy", lambda: True)
    assert panel.seeds_delete("liba")["ok"] is False
    monkeypatch.setattr(panel, "task_busy", lambda: False)
    out = panel.seeds_delete("liba")
    assert out == {"ok": False, "msg": "没有这个库：liba"}


def test_seeds_delete_moves_current_lib(env, monkeypatch):
    (env.seeds / "liba").mkdir()
    (env.seeds / "libb").mkdir()
    monkeypatch.setattr(panel, "sources_cfg",
                        lambda: {"seeds": {"on": True, "lib": "liba"}})
    monkeypatch.setattr(panel, "seeds_list",
                        lambda: [{"slug": "libb"}])
    monkeypatch.setattr(panel, "source_summary", lambda: {"sources": 1})
    logs = []
    monkeypatch.setattr(panel, "log", lambda text, tag: logs.append((tag, text)))

    out = panel.seeds_delete("liba")
    assert out["ok"] is True
    assert "当前库已换成 libb" in out["msg"]
    assert not (env.seeds / "liba").exists()
    cfg = json.loads(Path(panel.SOURCE_CFG).read_text(encoding="utf-8"))
    assert cfg["seeds"] == {"lib": "libb"}
    assert logs == [("train", "已删除训练库 liba，当前库换成 libb")]


def test_seeds_delete_other_lib_leaves_cfg_alone(env, monkeypatch):
    (env.seeds / "liba").mkdir()
    monkeypatch.setattr(panel, "sources_cfg",
                        lambda: {"seeds": {"on": False, "lib": "libb"}})
    monkeypatch.setattr(panel, "source_summary", lambda: {})
    logs = []
    monkeypatch.setattr(panel, "log", lambda text, tag: logs.append((tag, text)))

    out = panel.seeds_delete("liba")
    assert out["ok"] is True
    assert not Path(panel.SOURCE_CFG).exists()
    assert logs == [("train", "已删除训练库 liba")]


# ---------------------------------------------------------------- 答案本

def test_answer_teacher_slug_sanitizes_and_falls_back():
    assert panel.answer_teacher_slug("qwen2.5:14b") == "qwen2.5-14b"
    assert panel.answer_teacher_slug("  a/b c ") == "a-b-c"
    assert panel.answer_teacher_slug("") == "unknown"
    assert panel.answer_teacher_slug(None) == "unknown"


def test_answer_book_path_lives_in_lib_answers(env):
    assert panel.answer_book_path("liba", "qwen2.5:14b") == str(
        env.seeds / "liba" / "answers" / "qwen2.5-14b.jsonl")


def test_answer_fingerprint_is_12_hex_and_strips():
    ph, sh = panel.answer_fingerprint("  人设  ", " 约束 ")
    assert ph == hashlib.md5("人设".encode("utf-8")).hexdigest()[:12]
    assert sh == hashlib.md5("约束".encode("utf-8")).hexdigest()[:12]
    assert panel.answer_fingerprint("人设", "约束") == (ph, sh)


def test_answer_qhash_is_12_hex_and_strips():
    assert panel.answer_qhash("  问题  ") == (
        hashlib.md5("问题".encode("utf-8")).hexdigest()[:12])


def test_answer_entry_matches_training_fields(env, monkeypatch):
    monkeypatch.setattr(panel.time, "strftime", lambda fmt: "2026-03-04 05:06")
    out = panel.answer_entry("q1", "问题", "答案", "ph1", "sh1")
    assert out == {
        "id": "q1",
        "q_hash": hashlib.md5("问题".encode("utf-8")).hexdigest()[:12],
        "q": "问题", "a": "答案", "ph": "ph1", "sh": "sh1",
        "edited": 0, "at": "2026-03-04 05:06",
    }
    assert panel.answer_entry("q2", None, None, "p", "s")["q"] == ""
    assert panel.answer_entry("q2", None, None, "p", "s")["a"] == ""


def test_answer_read_jsonl_skips_blank_and_bad_lines(tmp_path):
    p = tmp_path / "book.jsonl"
    p.write_text('{"a": 1}\n\nnot-json\n{"a": 2}\n', encoding="utf-8")
    assert panel._answer_read_jsonl(str(p)) == [{"a": 1}, {"a": 2}]
    assert panel._answer_read_jsonl(str(tmp_path / "missing.jsonl")) == []


def test_answer_question_ids_only_collects_non_empty_ids(env):
    assert panel._answer_question_ids(str(env.seeds / "nolib")) == []
    d = env.seeds / "liba"
    d.mkdir()
    (d / "questions.jsonl").write_text(
        '{"id": "q1"}\n{"id": ""}\n{}\n{"id": "q2"}\n', encoding="utf-8")
    assert panel._answer_question_ids(str(d)) == ["q1", "q2"]


def test_answer_state_empty_inputs(env):
    empty = {"book": "", "total": 0, "hit": 0, "todo": 0, "answered": 0,
             "stale": 0, "edited": 0, "orphan": 0, "written_at": "",
             "unknown": False}
    assert panel.answer_state("", "teacher", "persona") == empty
    assert panel.answer_state("liba", "", "persona") == empty


def test_answer_state_counts_and_staleness(env, monkeypatch):
    d = env.seeds / "liba"
    (d / "answers").mkdir(parents=True)
    (d / "questions.jsonl").write_text(
        '{"id": "q1"}\n{"id": "q2"}\n{"id": "q3"}\n', encoding="utf-8")

    ph = hashlib.md5("P".encode("utf-8")).hexdigest()[:12]
    sh = hashlib.md5("S".encode("utf-8")).hexdigest()[:12]
    _write_jsonl(d / "answers" / "qwen2.5-14b.jsonl", [
        {"_head": True, "written_at": "2026-05-06 07:08"},
        {"id": "q1", "a": "A1", "ph": ph, "sh": sh, "edited": 1},
        {"id": "q2", "a": "   ", "ph": ph, "sh": sh},
        {"id": "q3", "a": "A3", "ph": "old", "sh": sh},
        {"id": "q4", "a": "A4", "ph": ph, "sh": sh},
    ])
    monkeypatch.setattr(panel, "_train_find", lambda name: (
        {}, {"train_prompt": " P ", "style_system": " S "}))

    out = panel.answer_state("liba", "qwen2.5:14b", "档案A")
    assert out == {
        "book": "qwen2.5-14b.jsonl",
        "total": 3,
        "hit": 2,
        "todo": 1,
        "answered": 4,
        "stale": 1,
        "edited": 1,
        "orphan": 1,
        "written_at": "2026-05-06 07:08",
        "unknown": False,
    }


def test_answer_state_marks_blank_teacher_unknown(env, monkeypatch):
    monkeypatch.setattr(panel, "_train_find", lambda name: (None, None))
    out = panel.answer_state("liba", "   ", None)
    assert out["unknown"] is True


# ---------------------------------------------------------------- 替换点

def test_panel_keeps_call_time_replacement_points(env, monkeypatch):
    monkeypatch.setattr(panel, "answer_teacher_slug", lambda t: "FAKE")
    assert panel.answer_book_path("liba", "whatever").endswith("FAKE.jsonl")

    monkeypatch.setattr(panel, "lib_question_path", lambda d: "")
    assert panel._answer_question_ids(str(env.seeds / "liba")) == []

    panel.TASK["proc"] = types.SimpleNamespace(poll=lambda: None)
    assert panel.task_busy() is True

    # task_status 仍经 panel.task_busy 判定，替换点保留
    panel.TASK.update({"name": "X", "step": "", "proc": None})
    monkeypatch.setattr(panel, "task_busy", lambda: True)
    assert panel.task_status() == {"running": True, "name": "X", "step": ""}

    # seeds_list 的问题本路径仍经 panel.lib_question_path 解析
    d = env.seeds / "z"
    d.mkdir()
    (d / "meta.json").write_text("{}", encoding="utf-8")
    seen = []
    monkeypatch.setattr(panel, "lib_question_path",
                        lambda p: seen.append(p) or "")
    panel.seeds_list()
    assert str(d) in seen


# ---------------------------------------------------------------- 服务独立测试

SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _svc(name):
    """延迟导入服务，保证迁移前也能先跑 panel 基线用例。"""
    import importlib
    return importlib.import_module(
        "open_llm_vtuber.console.services." + name)


def test_services_import_without_panel_or_panel_events():
    code = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "import open_llm_vtuber.console.services.task_state_service as t\n"
        "import open_llm_vtuber.console.services.seed_library_service as s\n"
        "import open_llm_vtuber.console.services.answer_book_service as a\n"
        "assert 'panel' not in sys.modules, 'service 反向导入了 panel'\n"
        "assert 'panel_events' not in sys.modules, "
        "'service 反向导入了 panel_events'\n"
    ) % str(SRC)
    import subprocess
    subprocess.run([sys.executable, "-c", code], cwd=str(ROOT),
                   check=True, capture_output=True, text=True)


def test_task_service_busy_uses_injected_poll():
    svc = _svc("task_state_service")
    assert svc.busy({"running": True}) is True
    assert svc.busy({"running": False, "proc": None}) is False
    assert svc.busy({"proc": object()}, poll=lambda: None) is True
    assert svc.busy({"proc": object()}, poll=lambda: 0) is False
    assert svc.status({"name": "n", "step": "s", "running": True},
                      poll=lambda: None) == {
        "running": True, "name": "n", "step": "s"}


def test_seed_service_helpers_are_pure():
    svc = _svc("seed_library_service")
    assert svc.train_py(train_dir="T", uv_exe="uv", join=lambda *p: "/".join(p),
                        isfile=lambda p: p.endswith("python.exe")) == [
        "T/.venv\\Scripts\\python.exe"]
    assert svc.train_py(train_dir="T", uv_exe="uv", join=lambda *p: "/".join(p),
                        isfile=lambda p: False) == ["uv", "run", "python"]
    assert svc.lib_question_path(
        "D", qfile="q.jsonl", join=lambda *p: "/".join(p),
        isfile=lambda p: False) == ""


def test_seed_service_list_uses_injected_sources():
    svc = _svc("seed_library_service")
    calls = []

    def read_json(p):
        return {"display": "D", "count": 9}

    out = svc.seeds_list(
        seed_dir="/seeds", qfile="q.jsonl", join=lambda *p: "/".join(p),
        isdir=lambda p: True, listdir=lambda p: ["a"],
        isfile=lambda p: p.endswith(("meta.json", "q.jsonl")),
        getsize=lambda p: 1048576, read_json_loose=read_json,
        question_path=lambda d: d + "/q.jsonl",
        source_questions=lambda kind, lib: calls.append(("q", kind, lib)) or [1, 2],
        source_answer_map=lambda kind, lib, book: calls.append(
            ("m", kind, lib, book)) or {"x": [1, 2, 3]},
        source_best_book=lambda kind, lib: "best.jsonl")
    assert calls == [("q", "seeds", "a"), ("m", "seeds", "a", "best.jsonl")]
    assert out[0]["count"] == 2
    assert out[0]["answers"] == 3
    assert out[0]["size_mb"] == 1.0
    assert out[0]["new_fmt"] is True


def test_seed_service_create_injects_callbacks():
    svc = _svc("seed_library_service")
    written = []
    logs = []
    files = {}

    class _F:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def open_file(path, mode, **kw):
        files[path] = kw
        return _F()

    out = svc.seeds_create(
        {"slug": "Lib A", "display": "库A"}, seed_dir="/seeds",
        source_cfg="/cfg/s.json", qfile="q.jsonl",
        slug_re=panel.SLUG_RE, task_busy=lambda: False,
        task_name=lambda: "x", join=lambda *p: "/".join(p),
        exists=lambda p: False, makedirs=lambda p, **k: None,
        dirname=lambda p: "/cfg", write_json=lambda p, d: written.append((p, d)),
        read_json_loose=lambda p: {"seeds": {"on": True}},
        open_file=open_file, strftime=lambda fmt: "T", tag="train",
        log=lambda text, tag: logs.append((tag, text)),
        source_summary=lambda: {"S": 1}, seeds_list=lambda: [{"slug": "lib-a"}])
    assert out == {
        "ok": True,
        "msg": "已新建问题本「库A」，现在用的就是它 —— 点「新增一条」开始写",
        "slug": "lib-a", "sources": {"S": 1}, "seeds": [{"slug": "lib-a"}]}
    assert logs == [("train", "新建空问题本 lib-a（库A）")]
    assert "/seeds/lib-a/q.jsonl" in files
    assert written[0][1]["created_at"] == "T"
    assert written[1] == ("/cfg/s.json", {"seeds": {"on": True, "lib": "lib-a"}})


def test_seed_service_delete_moves_current_lib(tmp_path):
    svc = _svc("seed_library_service")
    seeds = tmp_path / "seeds"
    (seeds / "liba").mkdir(parents=True)
    cfg = tmp_path / "train_sources.json"
    cfg.write_text(json.dumps({"seeds": {"on": True, "lib": "liba"}}),
                   encoding="utf-8")
    import os
    import shutil
    logs = []
    out = svc.seeds_delete(
        "liba", seed_dir=str(seeds), source_cfg=str(cfg), slug_re=panel.SLUG_RE,
        task_busy=lambda: False, join=os.path.join, isdir=os.path.isdir,
        rmtree=shutil.rmtree,
        sources_cfg=lambda: {"seeds": {"lib": "liba"}},
        seeds_list=lambda: [{"slug": "libb"}],
        read_json_loose=lambda p: json.loads(Path(p).read_text(encoding="utf-8")),
        makedirs=os.makedirs, dirname=os.path.dirname,
        write_json=lambda p, d: Path(p).write_text(
            json.dumps(d), encoding="utf-8"),
        log=lambda text, tag: logs.append((tag, text)),
        source_summary=lambda: {})
    assert out["msg"] == "已删除训练库 liba，当前库已换成 libb"
    assert not (seeds / "liba").exists()
    assert json.loads(cfg.read_text(encoding="utf-8"))["seeds"]["lib"] == "libb"
    assert logs == [("train", "已删除训练库 liba，当前库换成 libb")]


def test_answer_service_hashes_are_injectable():
    svc = _svc("answer_book_service")

    class Fake:
        def __init__(self, tag):
            self.tag = tag

        def __call__(self, b):
            self.data = b
            return self

        def hexdigest(self):
            return self.tag * 12

    assert svc.answer_fingerprint("a", "b", md5=Fake("x")) == (
        "x" * 12, "x" * 12)
    assert svc.answer_qhash("a", md5=Fake("y")) == "y" * 12
    assert svc.answer_teacher_slug("a b:c") == "a-b-c"
    assert svc.answer_book_path(
        "lib", "t", seed_dir="/s", teacher_slug=lambda t: "T",
        join=lambda *p: "/".join(p)) == "/s/lib/answers/T.jsonl"


def test_answer_service_entry_and_jsonl_injection():
    svc = _svc("answer_book_service")
    out = svc.answer_entry("q", "Q", "A", "p", "s",
                           qhash=lambda q: "H", strftime=lambda f: "T")
    assert out == {"id": "q", "q_hash": "H", "q": "Q", "a": "A",
                   "ph": "p", "sh": "s", "edited": 0, "at": "T"}

    class _F:
        def __init__(self, lines):
            self.lines = lines

        def __enter__(self):
            return iter(self.lines)

        def __exit__(self, *a):
            return False

    rows = svc.answer_read_jsonl(
        "/book", isfile=lambda p: True,
        open_file=lambda p, mode, **k: _F(
            ['{"a": 1}\n', "\n", "bad\n", '{"a": 2}\n']),
        loads=json.loads)
    assert rows == [{"a": 1}, {"a": 2}]
    assert svc.answer_read_jsonl(
        "/none", isfile=lambda p: False,
        open_file=lambda *a, **k: pytest.fail("不该打开"),
        loads=json.loads) == []


def test_answer_service_state_is_fully_injected():
    svc = _svc("answer_book_service")
    ph, sh = "P", "S"
    rows = [
        {"_head": True, "written_at": "W"},
        {"id": "q1", "a": "A", "ph": ph, "sh": sh},
        {"id": "q2", "a": ""},
        {"id": "q9", "a": "A", "ph": "old", "sh": sh, "edited": 1},
    ]
    out = svc.answer_state(
        "lib", "teacher", "persona", seed_dir="/s",
        join=lambda *p: "/".join(p),
        question_path=lambda d: d + "/q.jsonl",
        read_jsonl=lambda p: [{"id": "q1"}, {"id": "q2"}]
        if p.endswith("q.jsonl") else rows,
        find_train=lambda n: (None, {"train_prompt": "P", "style_system": "S"}),
        fingerprint=lambda a, b: (ph, sh),
        book_path=lambda lib, t: "/s/lib/answers/t.jsonl",
        teacher_slug=lambda t: t, basename=lambda p: "t.jsonl")
    assert out == {
        "book": "t.jsonl", "total": 2, "hit": 1, "todo": 1, "answered": 3,
        "stale": 0, "edited": 1, "orphan": 1, "written_at": "W",
        "unknown": False}

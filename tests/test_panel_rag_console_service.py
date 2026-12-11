# -*- coding: utf-8 -*-
"""panel RAG 接线 / 记忆管理域（_rag_for_turn / rag_kb_status / rag_rebuild /
rag_retry / _memory_note_local / mem_list / mem_forget / rag_warmup）特征测试。

先用同一批用例对旧 panel 入口跑通并记录基线，再把实现迁到
console/services/rag_console_service.py；迁移后 panel 只留同名薄包装，
同一组用例必须逐条给出同样结果，证明：

- _rag_for_turn 的两路召回拼块、状态（ok/empty/skipped/degraded）、items 来源、
  token 合计、gate/latency、降级标记与「一次降级后不再重试」完全不变；
- 降级只由检索异常 / 检索层 error 触发，空召回每轮照常再试；
- rag_kb_status 不加载模型，只读 db / md / 内存降级标记，坏表给 ok=False；
- rag_rebuild 缺语料直接拒绝，跳过行要单独记 error，ms 从导入后开始算；
- rag_retry 先清降级标记再试一次，恢复与仍失败两条返回不变；
- _memory_note_local 走后台线程、写入成功记 model 日志、失败只记 warn；
- mem_list / mem_forget 的 uid / item_id 校验、异常文案与返回键不变；
- rag_warmup 调 self:warmup 预热，降级时日志带原因；
- panel 仍是 RAG_DB / _RAG_DOWN / _RAG_LOCK / log / log_block / time /
  threading.Thread / os.path / sqlite3 的替换点；
- 服务不反向 import panel / panel_events，prompt_stack / rag 延迟导入由
  panel 侧 loader 回调完成，导入异常仍落在原 try 内。

所有文件落 tmp_path；prompt_stack / rag 用假模块，模型、embedding、线程、
时钟全部假实现；不联网、不加载模型、不读写真实知识库或记忆库、不启动服务或实播。
"""

import sqlite3
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import panel  # noqa: E402


# ---------------------------------------------------------------- 共用假件


class FakeThread:
    """把 threading.Thread 换成同步执行，记录 target / name / daemon。"""

    def __init__(self, target=None, name=None, daemon=None):
        self.target = target
        self.name = name
        self.daemon = daemon
        FakeThread.created.append(self)

    def start(self):
        FakeThread.started.append((self.name, self.daemon))
        self.target()


FakeThread.created = []
FakeThread.started = []


class TrackingLock:
    """可观察的锁：只统计进入次数，不做真实同步。"""

    def __init__(self):
        self.entered = 0

    def __enter__(self):
        self.entered += 1
        return self

    def __exit__(self, *exc):
        return False


def _fake_module(monkeypatch, name, **attrs):
    mod = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


def _fake_prompt_layers(monkeypatch, fn):
    pkg = types.ModuleType("prompt_stack")
    pkg.__path__ = []
    monkeypatch.setitem(sys.modules, "prompt_stack", pkg)
    return _fake_module(monkeypatch, "prompt_stack.prompt_turn", prompt_rag_layers=fn)


def _fake_prompt_without_layers(monkeypatch):
    """只给一个没有 prompt_rag_layers 的假模块，制造导入期 ImportError。"""
    pkg = types.ModuleType("prompt_stack")
    pkg.__path__ = []
    monkeypatch.setitem(sys.modules, "prompt_stack", pkg)
    return _fake_module(monkeypatch, "prompt_stack.prompt_turn")


def _fake_rag(monkeypatch, sub, **attrs):
    pkg = types.ModuleType("rag")
    pkg.__path__ = []
    monkeypatch.setitem(sys.modules, "rag", pkg)
    return _fake_module(monkeypatch, f"rag.{sub}", **attrs)


@pytest.fixture
def rag_env(tmp_path, monkeypatch):
    """RAG_DB / 降级状态 / 锁 / 线程全部指到可观测的假件。"""
    db = tmp_path / "world.db"
    lock = TrackingLock()
    monkeypatch.setattr(panel, "RAG_DB", str(db))
    monkeypatch.setattr(panel, "_RAG_DOWN", {"reason": None})
    monkeypatch.setattr(panel, "_RAG_LOCK", lock)
    monkeypatch.setattr(panel.threading, "Thread", FakeThread)
    FakeThread.created = []
    FakeThread.started = []
    return {"db": db, "lock": lock}


def _fake_clock(monkeypatch, values):
    ticks = iter(values)
    monkeypatch.setattr(panel.time, "perf_counter", lambda: next(ticks))


def _turn(
    memory_text="",
    world_text="",
    *,
    memory_items=None,
    world_items=None,
    memory_tokens=0,
    world_tokens=0,
    memory_error=False,
    world_error=False,
    memory_reason=None,
    world_reason=None,
    gate=None,
    latency=None,
):
    return {
        "memory": {
            "text": memory_text,
            "items": memory_items or [],
            "tokens": memory_tokens,
            "error": memory_error,
            "reason": memory_reason,
        },
        "world": {
            "text": world_text,
            "items": world_items or [],
            "tokens": world_tokens,
            "error": world_error,
            "reason": world_reason,
            "gate": gate,
        },
        "latency": latency or {},
    }


# ---------------------------------------------------------------- _rag_for_turn


def test_rag_for_turn_skipped_without_composite_uid(rag_env, monkeypatch):
    called = []

    def fake(uid, prompt, policy, db_path=None):
        called.append((uid, prompt, policy, db_path))
        return _turn()

    _fake_prompt_layers(monkeypatch, fake)
    for uid in (None, "", "bilibili123"):
        out = panel._rag_for_turn(uid, "q")
        assert out == {
            "block": None,
            "memory": "",
            "world": "",
            "status": "skipped",
            "inject_tokens": 0,
            "items": [],
            "dropped": [],
            "latency": {},
            "error": None,
            "gate": None,
            "sources": {"memory": 0, "world": 0},
        }
    assert called == []


def test_rag_for_turn_normal_memory_and_world(rag_env, monkeypatch):
    calls = []

    def fake(uid, prompt, policy, db_path=None):
        calls.append((uid, prompt, policy, db_path))
        return _turn(
            "MEM",
            "WORLD",
            memory_items=[{"item_id": "m1", "tokens": 3, "source": "memory"}],
            world_items=[{"chunk_id": "w1", "tokens": 5, "source": "world"}],
            memory_tokens=3,
            world_tokens=5,
            gate={"allow": True},
            latency={"world": 12},
        )

    _fake_prompt_layers(monkeypatch, fake)
    out = panel._rag_for_turn("bilibili:1", "问题")

    assert calls == [("bilibili:1", "问题", "on", str(rag_env["db"]))]
    assert out["block"] == "MEM\nWORLD"
    assert out["memory"] == "MEM" and out["world"] == "WORLD"
    assert out["status"] == "ok"
    assert out["inject_tokens"] == 8
    assert out["sources"] == {"memory": 1, "world": 1}
    assert out["items"] == [
        {"id": "m1", "tokens": 3, "source": "memory"},
        {"id": "w1", "tokens": 5, "source": "world"},
    ]
    assert out["gate"] == {"allow": True}
    assert out["latency"] == {"world": 12}
    assert out["error"] is None


def test_rag_for_turn_empty_recall_is_not_degraded(rag_env, monkeypatch):
    calls = []

    def fake(uid, prompt, policy, db_path=None):
        calls.append(uid)
        return _turn()

    _fake_prompt_layers(monkeypatch, fake)
    out = panel._rag_for_turn("bilibili:1", "问题")
    assert out["status"] == "empty"
    assert out["block"] is None
    assert out["sources"] == {"memory": 0, "world": 0}
    # 空召回不写降级，下一轮还要照常再试。
    assert panel._RAG_DOWN["reason"] is None
    panel._rag_for_turn("bilibili:1", "再问")
    assert calls == ["bilibili:1", "bilibili:1"]


def test_rag_for_turn_import_failure_degrades_once(rag_env, monkeypatch):
    calls = []

    def fake(uid, prompt, policy, db_path=None):
        calls.append(uid)
        raise RuntimeError("模型没下")

    _fake_prompt_layers(monkeypatch, fake)
    logs = []
    monkeypatch.setattr(
        panel, "log", lambda text, tag="panel": logs.append((str(text), tag))
    )

    out = panel._rag_for_turn("bilibili:1", "问题")
    assert out["status"] == "degraded"
    assert out["block"] is None
    assert out["error"] == "RuntimeError: 模型没下"
    assert panel._RAG_DOWN["reason"] == "RuntimeError: 模型没下"
    assert rag_env["lock"].entered == 1
    assert any("RuntimeError: 模型没下" in text for text, _ in logs)

    # 已降级后不再调用检索层，也不再重复记日志。
    again = panel._rag_for_turn("bilibili:1", "再问")
    assert again["status"] == "degraded"
    assert again["error"] == "RuntimeError: 模型没下"
    assert calls == ["bilibili:1"]
    assert rag_env["lock"].entered == 1


def test_rag_for_turn_layer_error_sets_degraded(rag_env, monkeypatch):
    _fake_prompt_layers(
        monkeypatch,
        lambda *a, **k: _turn(
            memory_error=True,
            memory_reason="FileNotFoundError: 没库",
            world_error=True,
            world_reason="FileNotFoundError: 没库",
        ),
    )
    out = panel._rag_for_turn("bilibili:1", "问题")
    assert out["status"] == "empty"
    assert panel._RAG_DOWN["reason"] == "FileNotFoundError: 没库"
    assert rag_env["lock"].entered == 1


# ---------------------------------------------------------------- rag_kb_status


def _make_db(path, *, chunks=2, meta=True):
    con = sqlite3.connect(str(path))
    try:
        con.execute("CREATE TABLE world_chunk (chunk_id TEXT)")
        for i in range(chunks):
            con.execute("INSERT INTO world_chunk VALUES (?)", (f"c{i}",))
        if meta:
            con.execute(
                "CREATE TABLE recall_index_meta (chunk_count INTEGER, model TEXT, "
                "dim INTEGER, built_at TEXT, content_hash TEXT, source TEXT, "
                "domain TEXT)"
            )
            con.execute(
                "INSERT INTO recall_index_meta VALUES (?,?,?,?,?,?,?)",
                (chunks, "m1", 1024, "2026-01-01", "abc", "world.md", "world"),
            )
        con.commit()
    finally:
        con.close()


def test_rag_kb_status_missing_db(rag_env, monkeypatch):
    md = Path(panel.RAG_DB).parent / "world.md"
    md.write_text("x", encoding="utf-8")
    out = panel.rag_kb_status()
    assert out == {
        "ok": True,
        "db": str(rag_env["db"]),
        "exists": False,
        "md": str(md),
        "md_exists": True,
        "chunks": 0,
        "meta_chunks": None,
        "model": None,
        "dim": None,
        "built_at": None,
        "hash": None,
        "source": None,
        "degraded": None,
    }


def test_rag_kb_status_reads_meta_and_degraded(rag_env, monkeypatch):
    _make_db(rag_env["db"], chunks=2)
    panel._RAG_DOWN["reason"] = "RuntimeError: 挂了"
    out = panel.rag_kb_status()
    assert out["ok"] is True
    assert out["exists"] is True
    assert out["chunks"] == 2
    assert out["meta_chunks"] == 2
    assert out["model"] == "m1"
    assert out["dim"] == 1024
    assert out["built_at"] == "2026-01-01"
    assert out["hash"] == "abc"
    assert out["source"] == "world.md"
    assert out["degraded"] == "RuntimeError: 挂了"


def test_rag_kb_status_bad_table_reports_error(rag_env):
    con = sqlite3.connect(str(rag_env["db"]))
    try:
        con.execute("CREATE TABLE something_else (x INTEGER)")
        con.commit()
    finally:
        con.close()
    out = panel.rag_kb_status()
    assert out["ok"] is False
    assert "no such table: world_chunk" in out["error"]
    assert out["chunks"] == 0


# ---------------------------------------------------------------- rag_rebuild


def test_rag_rebuild_missing_corpus(rag_env, monkeypatch):
    called = []
    _fake_rag(
        monkeypatch, "rag_world", rag_index_build=lambda *a, **k: called.append(a)
    )
    out = panel.rag_rebuild()
    assert out == {
        "ok": False,
        "msg": f"找不到语料：{Path(panel.RAG_DB).parent / 'world.md'}",
    }
    assert called == []


def test_rag_rebuild_reports_chunks_and_skipped(rag_env, monkeypatch):
    md = Path(panel.RAG_DB).parent / "world.md"
    md.write_text("语料", encoding="utf-8")
    calls = []

    def fake_build(md_path, db_path):
        calls.append((md_path, db_path))
        return {"chunk_count": 3, "content_hash": "h", "skipped": ["坏行"]}

    _fake_rag(monkeypatch, "rag_world", rag_index_build=fake_build)
    _fake_clock(monkeypatch, [10.0, 10.25])
    logs = []
    monkeypatch.setattr(
        panel, "log", lambda text, tag="panel": logs.append((str(text), tag))
    )

    out = panel.rag_rebuild()
    assert calls == [(str(md), str(rag_env["db"]))]
    assert out == {"ok": True, "chunks": 3, "ms": 250, "hash": "h", "skipped": ["坏行"]}
    assert ("重建世界观索引：3 条 / 250ms", "model") in logs
    assert any(tag == "error" and "有 1 行被跳过" in text for text, tag in logs)


def test_rag_rebuild_failure_logs_and_returns_msg(rag_env, monkeypatch):
    md = Path(panel.RAG_DB).parent / "world.md"
    md.write_text("语料", encoding="utf-8")

    def fake_build(md_path, db_path):
        raise RuntimeError("维度不符")

    _fake_rag(monkeypatch, "rag_world", rag_index_build=fake_build)
    _fake_clock(monkeypatch, [10.0])
    logs = []
    monkeypatch.setattr(
        panel, "log_block", lambda text, tag="panel": logs.append((str(text), tag))
    )

    out = panel.rag_rebuild()
    assert out == {"ok": False, "msg": "RuntimeError: 维度不符"}
    assert logs and logs[0][1] == "error"
    assert "RuntimeError: 维度不符" in logs[0][0]


# ---------------------------------------------------------------- rag_retry


def test_rag_retry_clears_down_and_recovers(rag_env, monkeypatch):
    panel._RAG_DOWN["reason"] = "RuntimeError: 挂了"
    seen = {}

    def fake_turn(uid, prompt):
        seen["down"] = panel._RAG_DOWN["reason"]
        return {"status": "ok", "error": None, "items": [1, 2]}

    monkeypatch.setattr(panel, "_rag_for_turn", fake_turn)
    _fake_clock(monkeypatch, [20.0, 20.5])

    out = panel.rag_retry()
    assert seen["down"] is None
    assert out == {"ok": True, "status": "ok", "error": None, "items": 2, "ms": 500}
    assert rag_env["lock"].entered == 1


def test_rag_retry_still_degraded(rag_env, monkeypatch):
    panel._RAG_DOWN["reason"] = "RuntimeError: 挂了"
    monkeypatch.setattr(
        panel,
        "_rag_for_turn",
        lambda uid, prompt: {
            "status": "degraded",
            "error": "RuntimeError: 还挂",
            "items": [],
        },
    )
    _fake_clock(monkeypatch, [20.0, 20.1])

    out = panel.rag_retry()
    assert out == {
        "ok": False,
        "status": "degraded",
        "error": "RuntimeError: 还挂",
        "items": 0,
        "ms": 100,
    }


# ---------------------------------------------------------------- 记忆写 / 查 / 删


def test_memory_note_local_writes_in_background_and_logs(rag_env, monkeypatch):
    calls = []

    def fake_write(uid, text, db_path=None, origin=None):
        calls.append((uid, text, db_path, origin))
        return {"written": [{"text": "喜欢猫"}]}

    _fake_rag(monkeypatch, "rag_memory", rag_memory_write=fake_write)
    logs = []
    monkeypatch.setattr(
        panel, "log", lambda text, tag="panel": logs.append((str(text), tag))
    )

    panel._memory_note_local("bilibili:1", "我喜欢猫")

    assert calls == [("bilibili:1", "我喜欢猫", str(rag_env["db"]), "console")]
    assert FakeThread.started == [("memory-note", True)]
    assert ("记住 bilibili:1：['喜欢猫']", "model") in logs


def test_memory_note_local_swallows_write_failure(rag_env, monkeypatch):
    def fake_write(*a, **k):
        raise RuntimeError("写不进去")

    _fake_rag(monkeypatch, "rag_memory", rag_memory_write=fake_write)
    logs = []
    monkeypatch.setattr(
        panel, "log", lambda text, tag="panel": logs.append((str(text), tag))
    )

    panel._memory_note_local("bilibili:1", "我喜欢猫")

    assert ("记忆写入跳过：RuntimeError: 写不进去", "warn") in logs


def test_memory_note_local_no_written_no_log(rag_env, monkeypatch):
    _fake_rag(
        monkeypatch, "rag_memory", rag_memory_write=lambda *a, **k: {"written": []}
    )
    logs = []
    monkeypatch.setattr(
        panel, "log", lambda text, tag="panel": logs.append((str(text), tag))
    )
    panel._memory_note_local("bilibili:1", "普通寒暄")
    assert logs == []


def test_mem_list_validation_and_success(rag_env, monkeypatch):
    assert panel.mem_list({"uid": [""]}) == {
        "ok": False,
        "msg": "要给 uid，例如 bilibili:12345",
    }
    assert panel.mem_list({}) == {"ok": False, "msg": "要给 uid，例如 bilibili:12345"}

    calls = []

    def fake_list(uid, db_path=None):
        calls.append((uid, db_path))
        return [{"item_id": "m1", "text": "喜欢猫"}]

    _fake_rag(monkeypatch, "rag_memory", rag_memory_list=fake_list)
    out = panel.mem_list({"uid": [" bilibili:1 "]})
    assert out == {
        "ok": True,
        "uid": "bilibili:1",
        "items": [{"item_id": "m1", "text": "喜欢猫"}],
    }
    assert calls == [("bilibili:1", str(rag_env["db"]))]


def test_mem_list_failure_reports_msg(rag_env, monkeypatch):
    def fake_list(*a, **k):
        raise FileNotFoundError("索引文件不存在")

    _fake_rag(monkeypatch, "rag_memory", rag_memory_list=fake_list)
    out = panel.mem_list({"uid": ["bilibili:1"]})
    assert out == {"ok": False, "msg": "FileNotFoundError: 索引文件不存在"}


def test_mem_forget_validation_and_success(rag_env, monkeypatch):
    assert panel.mem_forget({}) == {"ok": False, "msg": "要给 item_id"}
    assert panel.mem_forget({"item_id": "  "}) == {"ok": False, "msg": "要给 item_id"}

    calls = []

    def fake_forget(item_id, db_path=None):
        calls.append((item_id, db_path))
        return {"ok": True, "item_id": item_id}

    _fake_rag(monkeypatch, "rag_memory", rag_memory_forget=fake_forget)
    out = panel.mem_forget({"item_id": " m1 "})
    assert out == {"ok": True, "item_id": "m1"}
    assert calls == [("m1", str(rag_env["db"]))]


def test_mem_forget_failure_reports_msg(rag_env, monkeypatch):
    def fake_forget(*a, **k):
        raise RuntimeError("库锁了")

    _fake_rag(monkeypatch, "rag_memory", rag_memory_forget=fake_forget)
    out = panel.mem_forget({"item_id": "m1"})
    assert out == {"ok": False, "msg": "RuntimeError: 库锁了"}


# ---------------------------------------------------------------- rag_warmup


def test_rag_warmup_logs_elapsed(rag_env, monkeypatch):
    calls = []
    monkeypatch.setattr(
        panel, "_rag_for_turn", lambda uid, prompt: calls.append((uid, prompt))
    )
    _fake_clock(monkeypatch, [30.0, 30.25])
    logs = []
    monkeypatch.setattr(
        panel, "log", lambda text, tag="panel": logs.append((str(text), tag))
    )

    panel.rag_warmup()
    assert calls == [("self:warmup", "预热")]
    assert ("RAG 预热完成 250ms", "model") in logs


def test_rag_warmup_logs_degraded_reason(rag_env, monkeypatch):
    panel._RAG_DOWN["reason"] = "RuntimeError: 没模型"
    monkeypatch.setattr(panel, "_rag_for_turn", lambda uid, prompt: None)
    _fake_clock(monkeypatch, [30.0, 30.1])
    logs = []
    monkeypatch.setattr(
        panel, "log", lambda text, tag="panel": logs.append((str(text), tag))
    )

    panel.rag_warmup()
    assert ("RAG 预热完成 100ms（降级：RuntimeError: 没模型）", "model") in logs


# ---------------------------------------------------------------- 服务边界


def test_service_imports_without_panel_or_panel_events():
    code = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "import open_llm_vtuber.console.services.rag_console_service as s\n"
        "assert 'panel' not in sys.modules, 'service 反向导入了 panel'\n"
        "assert 'panel_events' not in sys.modules, 'service 反向导入了 panel_events'\n"
        "assert 'prompt_stack' not in sys.modules, 'service 提前导入了 prompt_stack'\n"
        "assert 'rag' not in sys.modules, 'service 提前导入了 rag'\n"
        "assert callable(s.rag_for_turn)\n"
        "assert callable(s.rag_kb_status)\n"
        "assert callable(s.rag_rebuild)\n"
        "assert callable(s.rag_retry)\n"
        "assert callable(s.memory_note_local)\n"
        "assert callable(s.mem_list)\n"
        "assert callable(s.mem_forget)\n"
        "assert callable(s.rag_warmup)\n"
    ) % str(SRC)
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        check=True,
        capture_output=True,
        text=True,
    )

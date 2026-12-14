"""panel HTTP 业务 / 查询域特征测试。

先对旧 panel 跑通，再迁移到 console 服务；同一批用例保持通过，
证明路由契约、返回结构、错误文字和动态替换点没有变化。

所有副作用都落到 tmp_path / 假对象，不启动服务、不触真实日志、不碰真实存档。
"""

import sys
import subprocess
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import panel
import panel_events

# ---------------------------------------------------------------- 业务域


def test_save_conf_requires_kind():
    with pytest.raises(ValueError, match="缺少 __kind"):
        panel.save_conf({"llm.provider": "ollama"})


def test_save_conf_checks_scope_then_applies(monkeypatch):
    seen = {}

    def check(kind, payload):
        seen["check"] = (kind, dict(payload))

    def apply(payload):
        seen["apply"] = dict(payload)
        return 2

    monkeypatch.setattr(panel, "check_scope", check)
    monkeypatch.setattr(panel, "apply_conf", apply)
    body = {"__kind": "llm", "llm.provider": "ollama"}
    out = panel.save_conf(body)
    assert seen["check"] == ("llm", {"llm.provider": "ollama"})
    assert seen["apply"] == {"llm.provider": "ollama"}
    assert out == {"ok": True, "msg": "已保存 2 项到 conf.yaml，重启服务后生效"}
    # __kind 是内部标记，不能跟着配置键写进 conf.yaml
    assert "__kind" not in body


def test_save_conf_stops_when_scope_rejected(monkeypatch):
    called = []

    def check(kind, payload):
        raise ValueError("「llm」页无权修改：live.room_ids")

    monkeypatch.setattr(panel, "check_scope", check)
    monkeypatch.setattr(panel, "apply_conf", lambda p: called.append(p) or 0)
    with pytest.raises(ValueError, match="无权修改"):
        panel.save_conf({"__kind": "llm", "live.room_ids": [1]})
    assert called == []


def test_save_chara_requires_selected_target():
    out = panel.save_chara({"persona": "  "})
    assert out == {
        "ok": False,
        "msg": "先在「角色存档」下拉里选中要覆盖的那份；想新建请填名字点「存为角色存档」",
    }


def test_save_chara_forwards_only_runtime_fields(monkeypatch):
    captured = {}

    def fake_save(payload):
        captured.update(payload)
        return {"ok": True, "name": "Mili"}

    monkeypatch.setattr(panel, "persona_save", fake_save)
    out = panel.save_chara(
        {
            "persona": "Mili",
            "system_prompt": "hi",
            "style_system": "style",
            "params": [1, 2],
            "character_name": "M",
            "human_name": "H",
            "live2d": "L",
            "model": "应被忽略",
        }
    )
    assert captured == {
        "name": "Mili",
        "overwrite": True,
        "system_prompt": "hi",
        "style_system": "style",
        "params": {},
        "character_name": "M",
        "human_name": "H",
        "live2d": "L",
    }
    assert out == {
        "ok": True,
        "name": "Mili",
        "msg": "已保存到角色存档「Mili」（只写存档库，conf 未动；要上线回直播间页点「上播」）",
    }


def test_save_chara_passes_failure_through(monkeypatch):
    monkeypatch.setattr(
        panel, "persona_save", lambda p: {"ok": False, "msg": "名字重复"}
    )
    assert panel.save_chara({"persona": "Mili"}) == {"ok": False, "msg": "名字重复"}


def test_train_overwrite_uses_legacy_system_key_and_sync(monkeypatch):
    captured = {}

    def sync(name, body):
        captured["args"] = (name, dict(body))
        return {"sync": True, "sync_msg": "已更新"}

    monkeypatch.setattr(panel, "train_sync", sync)
    out = panel.train_overwrite({"persona": " Mili ", "system": "旧页面键"})
    assert captured["args"] == (
        "Mili",
        {"train_prompt": "", "style_system": "旧页面键"},
    )
    assert out["ok"] is True
    assert out["sync"] is True
    assert out["msg"].startswith("训练档案已存")


def test_train_overwrite_fails_when_nothing_written(monkeypatch):
    monkeypatch.setattr(panel, "train_sync", lambda n, b: {"sync": False})
    out = panel.train_overwrite(
        {"persona": "", "train_prompt": "x", "style_system": "y"}
    )
    assert out["ok"] is False
    assert "没落库" in out["msg"]


def test_train_overwrite_prefers_sync_message(monkeypatch):
    monkeypatch.setattr(
        panel, "train_sync", lambda n, b: {"sync": False, "sync_msg": "没有这份档案"}
    )
    out = panel.train_overwrite({"persona": "Mili"})
    assert out == {
        "ok": False,
        "sync": False,
        "sync_msg": "没有这份档案",
        "msg": "没有这份档案",
    }


def test_save_bridge_conf_flags_dirty_when_bridge_running(monkeypatch):
    called = {}

    def write(values, sensitive):
        called["args"] = (values, sensitive)

    monkeypatch.setattr(panel, "live_bridge_write", write)
    monkeypatch.setattr(panel, "live_bridge_status", lambda: {"running": True})
    monkeypatch.setattr(panel.Ctl, "bridge_dirty", False)
    out = panel.save_bridge_conf({"values": {"room": 1}, "sensitive": {"sess": "x"}})
    assert called["args"] == ({"room": 1}, {"sess": "x"})
    assert panel.Ctl.bridge_dirty is True
    assert out == {
        "ok": True,
        "msg": "已保存。线上那条桥还在用旧值，点「重启弹幕桥」才生效",
    }


def test_save_bridge_conf_clears_dirty_when_bridge_stopped(monkeypatch):
    monkeypatch.setattr(panel, "live_bridge_write", lambda *a: None)
    monkeypatch.setattr(panel, "live_bridge_status", lambda: {"running": False})
    monkeypatch.setattr(panel.Ctl, "bridge_dirty", True)
    out = panel.save_bridge_conf({})
    assert panel.Ctl.bridge_dirty is False
    assert out == {"ok": True, "msg": "已保存，下次启动弹幕桥时生效"}


def test_save_bridge_conf_validation_error_is_user_error(monkeypatch):
    def write(*a):
        raise ValueError("直播号必须是数字")

    monkeypatch.setattr(panel, "live_bridge_write", write)
    monkeypatch.setattr(panel, "live_bridge_status", lambda: {"running": False})
    out = panel.save_bridge_conf({"values": {}})
    assert out == {"ok": False, "msg": "直播号必须是数字"}


class _Proc:
    def __init__(self, pid, alive):
        self.pid = pid
        self._alive = alive

    def poll(self):
        return None if self._alive else 0


def test_task_route_stop_kills_live_process(monkeypatch):
    killed = []
    monkeypatch.setattr(
        panel,
        "TASK",
        {"name": "train", "proc": _Proc(123, True), "running": True, "step": "x"},
    )
    monkeypatch.setattr(panel, "task_busy", lambda: True)
    monkeypatch.setattr(panel, "kill_tree", lambda pid: killed.append(pid))
    out = panel.task_route({"name": "stop"})
    assert killed == [123]
    assert panel.TASK["running"] is False
    assert out == {"ok": True, "msg": "已终止当前任务（流水线会在这一步停下）"}


def test_task_route_stop_without_live_process_just_marks_idle(monkeypatch):
    killed = []
    monkeypatch.setattr(
        panel,
        "TASK",
        {"name": "train", "proc": _Proc(123, False), "running": True, "step": ""},
    )
    monkeypatch.setattr(panel, "task_busy", lambda: True)
    monkeypatch.setattr(panel, "kill_tree", lambda pid: killed.append(pid))
    assert panel.task_route({"name": "stop"})["ok"] is True
    assert killed == []
    assert panel.TASK["running"] is False


def test_task_route_idle_and_unknown(monkeypatch):
    monkeypatch.setattr(
        panel, "TASK", {"name": None, "proc": None, "running": False, "step": ""}
    )
    monkeypatch.setattr(panel, "task_busy", lambda: False)
    assert panel.task_route({"name": "stop"}) == {"ok": False, "msg": "没有在跑的任务"}
    assert panel.task_route({"name": "nope"}) == {"ok": False, "msg": "未知任务 nope"}


def test_state_all_assembles_contract(tmp_path, monkeypatch):
    gguf = tmp_path / "gguf"
    gguf.mkdir()
    (gguf / "m.gguf").write_text("", encoding="utf-8")
    live2d = tmp_path / "live2d"
    live2d.mkdir()
    (live2d / "Mili").mkdir()
    (live2d / "note.txt").write_text("", encoding="utf-8")
    train = tmp_path / "train"
    train.mkdir()
    (train / "llamacpp").mkdir()
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "train.jsonl").write_text("a\nb\n", encoding="utf-8")
    (dataset / "val.jsonl").write_text("c\n", encoding="utf-8")
    modelfile = tmp_path / "Modelfile"
    modelfile.write_text("", encoding="utf-8")
    hf = tmp_path / "hf"
    hf.mkdir()

    monkeypatch.setattr(panel, "GGUF_DIR", str(gguf))
    monkeypatch.setattr(panel, "LIVE2D_DIR", str(live2d))
    monkeypatch.setattr(panel, "TRAIN_DIR", str(train))
    monkeypatch.setattr(panel, "DATASET_CLEAN", str(dataset))
    monkeypatch.setattr(panel, "HF_BASE", str(hf))
    monkeypatch.setattr(panel, "CONF", str(tmp_path / "conf.yaml"))
    monkeypatch.setattr(panel, "BRIDGE_PY", str(tmp_path / "live_bridge.py"))
    monkeypatch.setattr(panel, "ADAPTER_DIR", str(tmp_path / "adapters"))
    monkeypatch.setattr(panel, "modelfile_path", lambda: str(modelfile))
    monkeypatch.setattr(panel, "state_conf", lambda: {"llm.model": "m"})
    monkeypatch.setattr(panel, "parse_modelfile", lambda: {"params": {}})
    monkeypatch.setattr(panel, "live_bridge_parse", lambda: {"room": []})
    monkeypatch.setattr(panel, "ollama_status", lambda: {"models": ["a"]})
    monkeypatch.setattr(panel, "train_base_list", list)
    monkeypatch.setattr(panel, "base_tag", lambda p: "tag")
    monkeypatch.setattr(panel, "latest_adapter", lambda: "adapter1")
    monkeypatch.setattr(panel, "persona_list", lambda: [{"name": "p"}])
    monkeypatch.setattr(panel, "train_list", lambda: [{"name": "t"}])
    monkeypatch.setattr(panel, "train_default", lambda: {"name": "t"})
    monkeypatch.setattr(panel, "model_meta_read", lambda: {"m": {}})
    monkeypatch.setattr(panel, "seeds_list", list)
    monkeypatch.setattr(panel, "proto_flags", lambda models: ["a"])
    monkeypatch.setattr(panel, "server_status", lambda: {"running": True})
    monkeypatch.setattr(panel, "live_bridge_status", lambda: {"running": False})
    monkeypatch.setattr(panel, "desk_status", lambda: {"running": False})
    monkeypatch.setattr(panel, "task_status", lambda: {"running": False})
    monkeypatch.setattr(panel, "index_status", lambda: {"running": False})
    monkeypatch.setattr(panel, "corpus_status", lambda: {"dir": "c"})
    monkeypatch.setattr(panel, "source_summary", lambda: [{"kind": "k"}])

    out = panel.state_all()

    assert out["conf"] == {"llm.model": "m"}
    assert out["conf_scopes"]["llm"] == sorted(panel.CONF_SCOPES["llm"])
    assert out["personas"] == [{"name": "p"}]
    assert out["train_libs"] == [{"name": "t"}]
    assert out["train_default"] == {"name": "t"}
    assert out["live2d_models"] == ["Mili"]
    assert out["modelfile"] == {"params": {}}
    assert out["bridge"] == {"room": []}
    assert out["bridge_meta"] is panel.BRIDGE_FIELDS
    assert out["param_meta"] is panel.PARAM_META
    assert out["num_params"] is panel.NUM_PARAMS
    assert out["models"] == ["a"]
    assert out["protos"] == ["a"]
    assert out["train_base"] == {
        "path": str(hf),
        "name": "hf",
        "tag": "tag",
        "ready": True,
        "reason": "",
        "size_gb": 0.0,
        "default": True,
    }
    assert out["train_bases"] == []
    assert out["quants"] is panel.QUANT_TAGS
    assert out["status"] == {
        "server": {"running": True},
        "bridge": {"running": False},
        "ollama": {"models": ["a"]},
        "desk": {"running": False},
        "task": {"running": False},
    }
    assert out["index"] == {"running": False}
    assert out["corpus"] == {"dir": "c"}
    assert out["sources"] == [{"kind": "k"}]
    assert out["source_kinds"] == [
        {"kind": k, "label": panel.SOURCE_LABEL[k], "hint": panel.SOURCE_HINT[k]}
        for k in panel.SOURCE_KINDS
    ]
    assert out["emo_names"] is panel.EMO_NAMES
    assert out["files"] == {
        "modelfile": True,
        "gguf": ["m.gguf"],
        "adapter": True,
        "dataset": {"train.jsonl": 2, "val.jsonl": 1},
        "llamacpp": True,
    }
    assert out["paths"] == {
        "conf": str(tmp_path / "conf.yaml"),
        "modelfile": str(modelfile),
        "bridge": str(tmp_path / "live_bridge.py"),
        "train": str(train),
        "gguf": str(gguf),
        "adapter": str(tmp_path / "adapters"),
    }


def test_state_all_uses_first_default_base(tmp_path, monkeypatch):
    monkeypatch.setattr(
        panel,
        "train_base_list",
        lambda: [
            {"path": "a", "default": False},
            {"path": "b", "default": True},
        ],
    )
    monkeypatch.setattr(panel, "state_conf", dict)
    monkeypatch.setattr(panel, "parse_modelfile", dict)
    monkeypatch.setattr(panel, "live_bridge_parse", dict)
    monkeypatch.setattr(panel, "ollama_status", lambda: {"models": []})
    monkeypatch.setattr(panel, "persona_list", list)
    monkeypatch.setattr(panel, "train_list", list)
    monkeypatch.setattr(panel, "train_default", dict)
    monkeypatch.setattr(panel, "model_meta_read", dict)
    monkeypatch.setattr(panel, "seeds_list", list)
    monkeypatch.setattr(panel, "proto_flags", lambda models: [])
    monkeypatch.setattr(panel, "server_status", dict)
    monkeypatch.setattr(panel, "live_bridge_status", dict)
    monkeypatch.setattr(panel, "desk_status", dict)
    monkeypatch.setattr(panel, "task_status", dict)
    monkeypatch.setattr(panel, "index_status", dict)
    monkeypatch.setattr(panel, "corpus_status", dict)
    monkeypatch.setattr(panel, "source_summary", list)
    monkeypatch.setattr(panel, "latest_adapter", lambda: None)
    monkeypatch.setattr(panel, "modelfile_path", lambda: str(tmp_path / "none"))
    monkeypatch.setattr(panel, "GGUF_DIR", str(tmp_path / "none"))
    monkeypatch.setattr(panel, "LIVE2D_DIR", str(tmp_path / "none"))
    monkeypatch.setattr(panel, "TRAIN_DIR", str(tmp_path / "none"))
    monkeypatch.setattr(panel, "DATASET_CLEAN", str(tmp_path / "none"))
    assert panel.state_all()["train_base"] == {"path": "b", "default": True}


def test_selftest_all_reports_ok_and_failures(monkeypatch):
    def boom():
        raise RuntimeError("坏文件")

    monkeypatch.setattr(panel, "parse_modelfile", dict)
    monkeypatch.setattr(panel, "live_bridge_parse", dict)
    monkeypatch.setattr(panel, "port_open", lambda port: port == 11434)
    assert panel.selftest_all() == {
        "conf_parse": True,
        "modelfile_parse": True,
        "bridge_parse": True,
        "ollama": True,
        "server": False,
    }

    monkeypatch.setattr(panel, "parse_modelfile", boom)
    monkeypatch.setattr(panel, "live_bridge_parse", boom)
    out = panel.selftest_all()
    assert out["modelfile_parse"] == "坏文件"
    assert out["bridge_parse"] == "坏文件"


# ---------------------------------------------------------------- 查询域


def test_logs_since_filters_and_reports_last(monkeypatch):
    monkeypatch.setattr(panel, "LOG", [{"i": 1}, {"i": 3}, {"i": 5}])
    monkeypatch.setattr(panel, "LOG_LOCK", threading.Lock())
    assert panel.logs_since({"after": ["2"]}) == {
        "items": [{"i": 3}, {"i": 5}],
        "last": 5,
    }
    assert panel.logs_since({}) == {"items": [{"i": 1}, {"i": 3}, {"i": 5}], "last": 5}


def test_logs_since_empty(monkeypatch):
    monkeypatch.setattr(panel, "LOG", [])
    monkeypatch.setattr(panel, "LOG_LOCK", threading.Lock())
    assert panel.logs_since({"after": ["9"]}) == {"items": [], "last": 0}


@pytest.mark.parametrize(
    "q,expect",
    [
        ({}, 50),
        ({"limit": ["0"]}, 1),
        ({"limit": ["999"]}, 200),
        ({"limit": ["bad"]}, 50),
        ({"limit": ["7"]}, 7),
    ],
)
def test_turns_recent_limit_contract(monkeypatch, q, expect):
    calls = []

    def recent(limit):
        calls.append(limit)
        return [{"trace_id": "t"}]

    monkeypatch.setattr(panel_events, "panel_events_turn_recent", recent)
    out = panel.turns_recent(q)
    assert calls == [expect]
    assert out["ok"] is True
    assert out["items"] == [{"trace_id": "t"}]
    assert out["symptoms"] is panel_events.TURN_SYMPTOMS


def test_turn_detail_hit_and_miss(monkeypatch):
    monkeypatch.setattr(
        panel_events,
        "panel_events_turn_get",
        lambda tid: {"trace_id": tid} if tid == "t1" else None,
    )
    assert panel.turn_detail({"trace_id": ["t1"]}) == {
        "ok": True,
        "turn": {"trace_id": "t1"},
    }
    assert panel.turn_detail({}) == {
        "ok": False,
        "msg": "没有这一轮，可能已过 7 天保留期",
    }


def test_turn_mark_defaults_and_forwards(monkeypatch):
    seen = []

    def mark(trace_id, symptom, note):
        seen.append((trace_id, symptom, note))
        return {"ok": True}

    monkeypatch.setattr(panel_events, "panel_events_turn_mark", mark)
    assert panel.turn_mark(None) == {"ok": True}
    assert panel.turn_mark({"trace_id": "t", "symptom": "dirty", "note": "n"}) == {
        "ok": True
    }
    assert seen == [("", "", ""), ("t", "dirty", "n")]


def test_voice_ref_bytes_missing_and_hit(monkeypatch):
    monkeypatch.setattr(panel, "voice_file", lambda ref: None)
    assert panel.voice_ref_bytes({"name": ["x.wav"]}) is None

    seen = {}

    def voice_file(ref):
        seen["ref"] = ref
        return "a.wav"

    monkeypatch.setattr(panel, "voice_file", voice_file)
    monkeypatch.setattr(panel, "_audio_bytes", lambda p: (b"RIFF", "audio/wav"))
    assert panel.voice_ref_bytes({"name": ["a.wav"]}) == (b"RIFF", "audio/wav")
    assert seen["ref"] == "a.wav"


# ---------------------------------------------------------------- 服务层独立测试

SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from open_llm_vtuber.console.services import http_business_service as biz
from open_llm_vtuber.console.services import http_query_service as query


def test_services_import_without_panel_or_panel_events():
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(SRC)!r})\n"
        "import open_llm_vtuber.console.services.http_business_service as b\n"
        "import open_llm_vtuber.console.services.http_query_service as q\n"
        "assert 'panel' not in sys.modules, 'business service 反向导入了 panel'\n"
        "assert 'panel_events' not in sys.modules, 'query service 反向导入了 panel_events'\n"
        "assert callable(b.state_all) and callable(q.turns_recent)\n"
    )
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        check=True,
        capture_output=True,
        text=True,
    )


def test_service_save_conf_injected_contract():
    seen = {}

    def check(kind, payload):
        seen["check"] = (kind, dict(payload))

    def apply(payload):
        seen["apply"] = dict(payload)
        return 3

    body = {"__kind": "llm", "llm.provider": "ollama"}
    assert biz.save_conf(body, check_scope=check, apply_conf=apply) == {
        "ok": True,
        "msg": "已保存 3 项到 conf.yaml，重启服务后生效",
    }
    assert seen == {
        "check": ("llm", {"llm.provider": "ollama"}),
        "apply": {"llm.provider": "ollama"},
    }
    assert body == {"llm.provider": "ollama"}


def test_service_save_chara_injected_contract():
    captured = {}

    def save(payload):
        captured.update(payload)
        return {"ok": True, "name": "Mili"}

    out = biz.save_chara(
        {"persona": "Mili", "system_prompt": "sys", "params": {"temperature": 0.5}},
        persona_save=save,
    )
    assert captured["params"] == {"temperature": 0.5}
    assert captured["overwrite"] is True
    assert out["msg"].startswith("已保存到角色存档「Mili」")


def test_service_train_overwrite_injected_contract():
    seen = {}

    def sync(name, body):
        seen["args"] = (name, dict(body))
        return {"sync": True}

    out = biz.train_overwrite(
        {"persona": "Mili", "train_prompt": "TP", "style_system": "ST"}, train_sync=sync
    )
    assert seen["args"] == ("Mili", {"train_prompt": "TP", "style_system": "ST"})
    assert out["ok"] is True


class _Ctl:
    bridge_dirty = False


def test_service_save_bridge_conf_injected_contract():
    ctl = _Ctl()
    ctl.bridge_dirty = True
    out = biz.save_bridge_conf(
        {"values": {"a": 1}, "sensitive": {"b": "c"}},
        live_bridge_write=lambda values, sensitive: None,
        live_bridge_status=lambda: {"running": False},
        ctl=ctl,
    )
    assert ctl.bridge_dirty is False
    assert out == {"ok": True, "msg": "已保存，下次启动弹幕桥时生效"}


def test_service_task_route_injected_contract():
    state = {"name": "train", "running": True, "proc": _Proc(9, True), "step": ""}
    killed = []
    out = biz.task_route(
        {"name": "stop"},
        task_busy=lambda: True,
        task_state=state,
        kill_tree=killed.append,
    )
    assert killed == [9]
    assert state["running"] is False
    assert out["ok"] is True


def _state_deps(tmp_path):
    gguf = tmp_path / "gguf"
    gguf.mkdir()
    (gguf / "m.gguf").write_text("", encoding="utf-8")
    live2d = tmp_path / "live2d"
    live2d.mkdir()
    (live2d / "Mili").mkdir()
    train = tmp_path / "train"
    train.mkdir()
    (train / "llamacpp").mkdir()
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "train.jsonl").write_text("a\nb\n", encoding="utf-8")
    (dataset / "val.jsonl").write_text("c\n", encoding="utf-8")
    hf = tmp_path / "hf"
    hf.mkdir()
    modelfile = tmp_path / "Modelfile"
    modelfile.write_text("", encoding="utf-8")
    return {
        "state_conf": lambda: {"llm.model": "m"},
        "parse_modelfile": lambda: {"params": {}},
        "live_bridge_parse": lambda: {"room": []},
        "ollama_status": lambda: {"models": ["a"]},
        "train_base_list": list,
        "hf_base": str(hf),
        "base_tag": lambda p: "tag",
        "modelfile_path": lambda: str(modelfile),
        "gguf_dir": str(gguf),
        "latest_adapter": lambda: "adapter1",
        "train_dir": str(train),
        "dataset_clean": str(dataset),
        "conf_scopes": {"llm": {"b", "a"}},
        "persona_list": lambda: [{"name": "p"}],
        "train_list": lambda: [{"name": "t"}],
        "train_default": lambda: {"name": "t"},
        "live2d_dir": str(live2d),
        "bridge_fields": {"room": {}},
        "param_meta": {"temperature": {}},
        "num_params": {"temperature": 1},
        "proto_flags": lambda models: ["a"],
        "model_meta_read": lambda: {"m": {}},
        "seeds_list": list,
        "quant_tags": ["q4"],
        "server_status": lambda: {"running": True},
        "live_bridge_status": lambda: {"running": False},
        "desk_status": lambda: {"running": False},
        "task_status": lambda: {"running": False},
        "index_status": lambda: {"running": False},
        "corpus_status": lambda: {"dir": "c"},
        "source_summary": lambda: [{"kind": "k"}],
        "source_label": {"k": "训练库"},
        "source_hint": {"k": "hint"},
        "source_kinds": ["k"],
        "emo_names": ["neutral"],
        "conf_path": str(tmp_path / "conf.yaml"),
        "bridge_py": str(tmp_path / "live_bridge.py"),
        "adapter_dir": str(tmp_path / "adapters"),
    }


def test_service_state_all_with_injected_deps(tmp_path):
    out = biz.state_all(**_state_deps(tmp_path))
    assert out["conf"] == {"llm.model": "m"}
    assert out["conf_scopes"] == {"llm": ["a", "b"]}
    assert out["train_base"]["name"] == "hf"
    assert out["train_base"]["tag"] == "tag"
    assert out["files"] == {
        "modelfile": True,
        "gguf": ["m.gguf"],
        "adapter": True,
        "dataset": {"train.jsonl": 2, "val.jsonl": 1},
        "llamacpp": True,
    }
    assert out["source_kinds"] == [{"kind": "k", "label": "训练库", "hint": "hint"}]
    assert out["status"]["server"] == {"running": True}


def test_service_selftest_all_with_injected_deps():
    assert biz.selftest_all(
        parse_modelfile=dict,
        live_bridge_parse=dict,
        port_open=lambda port: port == 12393,
    ) == {
        "conf_parse": True,
        "modelfile_parse": True,
        "bridge_parse": True,
        "ollama": False,
        "server": True,
    }

    def boom():
        raise ValueError("坏")

    out = biz.selftest_all(
        parse_modelfile=boom, live_bridge_parse=boom, port_open=lambda p: False
    )
    assert out["modelfile_parse"] == "坏"
    assert out["bridge_parse"] == "坏"


def test_service_query_functions_with_injected_deps():
    assert query.logs_since(
        {"after": ["2"]}, log=[{"i": 1}, {"i": 3}], lock=threading.Lock()
    ) == {"items": [{"i": 3}], "last": 3}
    assert query.turns_recent(
        {"limit": ["0"]},
        turn_recent=lambda limit: [{"limit": limit}],
        symptoms={"dirty": "脏话"},
    ) == {"ok": True, "items": [{"limit": 1}], "symptoms": {"dirty": "脏话"}}
    assert query.turn_detail(
        {"trace_id": ["t"]}, turn_get=lambda tid: {"trace_id": tid}
    ) == {"ok": True, "turn": {"trace_id": "t"}}
    assert query.turn_detail({}, turn_get=lambda tid: None) == {
        "ok": False,
        "msg": "没有这一轮，可能已过 7 天保留期",
    }

    seen = []
    assert query.turn_mark(
        None, turn_mark_fn=lambda *a: seen.append(a) or {"ok": True}
    ) == {"ok": True}
    assert seen == [("", "", "")]

    assert query.voice_ref_bytes(
        {"name": ["a.wav"]},
        voice_file=lambda ref: "a.wav",
        audio_bytes=lambda p: (b"RIFF", "audio/wav"),
    ) == (b"RIFF", "audio/wav")
    assert (
        query.voice_ref_bytes(
            {}, voice_file=lambda ref: None, audio_bytes=lambda p: b""
        )
        is None
    )

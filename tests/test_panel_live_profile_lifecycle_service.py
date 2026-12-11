# -*- coding: utf-8 -*-
"""panel 直播档案生命周期（本批）特征测试。

先把旧 panel 这组入口的行为钉住并跑基线，再迁到
console/services/live_profile_lifecycle_service.py；迁移后同一批 panel 用例
必须逐条给出同样结果，证明：

- build 仍是唯一拼档案记录的地方，label 空回退 id、created_at 格式与
  forked_from 空串不变；
- create/fork 的 body 非 dict、id 规范化、错误文案、字段沿用与日志不变；
- delete 仍是「归档不是真删」，确认文字、上播拒绝、聊天历史搬迁、
  OSError 文案与日志不变；
- payload 只算不落盘，人设正文取自包，权重 / 参数 / 音色 / 身份层的
  拦截与放行 warning 文案不变；
- go_on_air 仍是退役拒绝入口，只回一句话，不做任何写操作；
- off_air 只停主服务、不动 conf，ever 原样保留，运行 / 未运行文案不变；
- models 直接扫清单目录、不询问 Ollama，目录缺失 / 重名去重不变；
- bind_bundle 只绑当前已验包，缺档案 / 缺包 / 模型对不上 / 成功文案不变；
- view 只汇总读取结果，archive_dir / chat_dir / bundles / active_bundle 键不变；
- 新服务不 import panel / panel_events / prompt_stack，panel 仍可正常导入。

所有读写都落到 tmp_path；档案库、状态、日志、端口探测、主服务启停、模型
清单、音色池、包状态与 prompt_stack 读函数都是假件。不启动面板、不改真实
conf、不上播、不启停真实服务、不触发真实直播。
"""

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import panel  # noqa: E402
import prompt_stack.prompt_bundle as pb  # noqa: E402

SERVICE = (ROOT / "src" / "open_llm_vtuber" / "console" / "services"
           / "live_profile_lifecycle_service.py")
SERVICE_SKIP = pytest.mark.skipif(
    not SERVICE.exists(), reason="lifecycle service not migrated yet")


@pytest.fixture
def logs(monkeypatch):
    """把 panel.log 换成记录器，避免写真实面板日志。"""
    out = []
    monkeypatch.setattr(panel, "log", lambda text, tag="panel": out.append((text, tag)))
    return out


# ---------------------------------------------------------------- build / create / fork


def test_live_profile_build_fields(monkeypatch):
    monkeypatch.setattr(panel, "live_profile_persona_snapshot", lambda p: {"from": p})
    monkeypatch.setattr(panel, "live_profile_voice_snapshot", lambda v: {"name": v})
    monkeypatch.setattr(panel, "live_profile_model_snapshot", lambda m: {"name": m})
    monkeypatch.setattr(panel, "live_profile_bundle_snapshot", lambda: {"bundle_id": "b1"})
    rec = panel.live_profile_build("p01", " 标题 ", " 备注 ", "Mili", "m:1", "v1")
    assert rec["id"] == "p01"
    assert rec["label"] == "标题"
    assert rec["note"] == "备注"
    assert rec["persona"] == {"from": "Mili"}
    assert rec["voice"] == {"name": "v1"}
    assert rec["model"] == {"name": "m:1"}
    assert rec["prompt_bundle"] == {"bundle_id": "b1"}
    assert rec["forked_from"] == ""
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", rec["created_at"])


def test_live_profile_build_blank_label_falls_back_to_id(monkeypatch):
    monkeypatch.setattr(panel, "live_profile_persona_snapshot", lambda p: {})
    monkeypatch.setattr(panel, "live_profile_voice_snapshot", lambda v: {})
    monkeypatch.setattr(panel, "live_profile_model_snapshot", lambda m: {})
    monkeypatch.setattr(panel, "live_profile_bundle_snapshot", lambda: None)
    rec = panel.live_profile_build("p01", "   ", None, "M", "m", "v")
    assert rec["label"] == "p01" and rec["note"] == ""
    assert rec["prompt_bundle"] is None


def test_live_profile_create_success(monkeypatch, logs):
    lib = {"version": 1, "items": []}
    written = []
    built = {}

    def fake_build(pid, label, note, persona, model, voice):
        built.update(pid=pid, label=label, note=note,
                     persona=persona, model=model, voice=voice)
        return {"id": pid, "label": "一", "persona": {"from": "M"},
                "model": {"name": "m:1"}, "voice": {"name": "v1"}}

    monkeypatch.setattr(panel, "live_profile_lib", lambda: lib)
    monkeypatch.setattr(panel, "live_profile_check_id", lambda pid, _lib: "")
    monkeypatch.setattr(panel, "live_profile_build", fake_build)
    monkeypatch.setattr(panel, "live_profile_write", lambda data: written.append(data))

    r = panel.live_profile_create({"id": " P01 ", "label": "  一 ",
                                   "persona": "M", "model": "m:1", "voice": "v1"})
    assert r == {"ok": True, "msg": "已建档案「一」", "id": "p01"}
    assert built["pid"] == "p01" and built["label"] == "  一 "
    assert lib["items"] and lib["items"][0]["id"] == "p01"
    assert written == [lib]
    assert logs[-1] == ("新建直播档案 p01：一（人设 M / 模型 m:1 / 音色 v1）", "live")


def test_live_profile_create_bad_id_refused(monkeypatch):
    called = []
    monkeypatch.setattr(panel, "live_profile_lib", lambda: {"version": 1, "items": []})
    monkeypatch.setattr(panel, "live_profile_check_id", lambda pid, _lib: "id 不行")
    monkeypatch.setattr(panel, "live_profile_build", lambda *a: called.append(a) or {})
    assert panel.live_profile_create({"id": "p01"}) == {"ok": False, "msg": "id 不行"}
    assert called == []


def test_live_profile_create_build_error_passthrough(monkeypatch):
    monkeypatch.setattr(panel, "live_profile_lib", lambda: {"version": 1, "items": []})
    monkeypatch.setattr(panel, "live_profile_check_id", lambda pid, _lib: "")

    def boom(*_a):
        raise ValueError("先选一个模型")

    monkeypatch.setattr(panel, "live_profile_build", boom)
    assert panel.live_profile_create({"id": "p01"}) == {"ok": False, "msg": "先选一个模型"}


@pytest.mark.parametrize("body", [None, [], "x"])
def test_live_profile_create_non_dict_body_uses_empty(monkeypatch, body):
    seen = []
    monkeypatch.setattr(panel, "live_profile_lib", lambda: {"version": 1, "items": []})

    def fake_check(pid, _lib):
        seen.append(pid)
        return "bad"

    monkeypatch.setattr(panel, "live_profile_check_id", fake_check)
    assert panel.live_profile_create(body) == {"ok": False, "msg": "bad"}
    assert seen == [""]


def test_live_profile_fork_uses_source_defaults(monkeypatch, logs):
    src = {"id": "src", "label": "源档",
           "persona": {"from": "Mili", "character_name": "米莉"},
           "model": {"name": "m:1"}, "voice": {"speaker": "spk1"}}
    lib = {"version": 1, "items": [src]}
    built = {}

    def fake_build(pid, label, note, persona, model, voice):
        built.update(pid=pid, label=label, note=note,
                     persona=persona, model=model, voice=voice)
        return {"id": pid, "label": label or pid,
                "persona": {"from": persona}, "model": {"name": model},
                "voice": {"name": voice}}

    monkeypatch.setattr(panel, "live_profile_lib", lambda: lib)
    monkeypatch.setattr(panel, "live_profile_check_id", lambda pid, _lib: "")
    monkeypatch.setattr(panel, "live_profile_build", fake_build)
    monkeypatch.setattr(panel, "live_profile_write", lambda data: None)

    r = panel.live_profile_fork({"from": "src", "id": " NEW "})
    assert built == {"pid": "new", "label": None, "note": None,
                     "persona": "Mili", "model": "m:1", "voice": "spk1"}
    assert lib["items"][-1]["forked_from"] == "src"
    assert r == {"ok": True, "msg": "已从「源档」复制出「new」", "id": "new"}
    assert logs[-1][1] == "live" and logs[-1][0].startswith("复制直播档案 src → new")


def test_live_profile_fork_explicit_fields_override(monkeypatch):
    src = {"id": "src", "persona": {"from": "Mili"}, "model": {"name": "m:1"},
           "voice": {"speaker": "spk1"}}
    lib = {"version": 1, "items": [src]}
    built = {}

    def fake_build(pid, label, note, persona, model, voice):
        built.update(persona=persona, model=model, voice=voice)
        return {"id": pid, "label": pid, "persona": {"from": persona},
                "model": {"name": model}, "voice": {"name": voice}}

    monkeypatch.setattr(panel, "live_profile_lib", lambda: lib)
    monkeypatch.setattr(panel, "live_profile_check_id", lambda pid, _lib: "")
    monkeypatch.setattr(panel, "live_profile_build", fake_build)
    monkeypatch.setattr(panel, "live_profile_write", lambda data: None)

    panel.live_profile_fork({"from": "src", "id": "new",
                             "persona": "Other", "model": "m:2", "voice": "spk2"})
    assert built == {"persona": "Other", "model": "m:2", "voice": "spk2"}


def test_live_profile_fork_missing_source(monkeypatch):
    monkeypatch.setattr(panel, "live_profile_lib", lambda: {"version": 1, "items": []})
    assert panel.live_profile_fork({"from": "nope", "id": "new"}) == {
        "ok": False, "msg": "没有「nope」这份档案"}


def test_live_profile_fork_bad_id(monkeypatch):
    src = {"id": "src"}
    monkeypatch.setattr(panel, "live_profile_lib", lambda: {"version": 1, "items": [src]})
    monkeypatch.setattr(panel, "live_profile_check_id", lambda pid, _lib: "id 不行")
    assert panel.live_profile_fork({"from": "src", "id": "x"}) == {
        "ok": False, "msg": "id 不行"}


def test_live_profile_fork_build_error(monkeypatch):
    src = {"id": "src"}
    monkeypatch.setattr(panel, "live_profile_lib", lambda: {"version": 1, "items": [src]})
    monkeypatch.setattr(panel, "live_profile_check_id", lambda pid, _lib: "")

    def boom(*_a):
        raise ValueError("音色池里没有「x」")

    monkeypatch.setattr(panel, "live_profile_build", boom)
    assert panel.live_profile_fork({"from": "src", "id": "new"}) == {
        "ok": False, "msg": "音色池里没有「x」"}


# ---------------------------------------------------------------- delete（归档）


def _delete_env(tmp_path, monkeypatch, item=None, onair=""):
    lib = {"version": 1, "items": [item] if item else []}
    written = []
    archive = tmp_path / "archive"
    chat = tmp_path / "chat"
    chat.mkdir(exist_ok=True)
    monkeypatch.setattr(panel, "LIVE_PROFILE_ARCHIVE", str(archive))
    monkeypatch.setattr(panel, "CHAT_HISTORY", str(chat))
    monkeypatch.setattr(panel, "live_profile_lib", lambda: lib)
    monkeypatch.setattr(panel, "live_profile_onair", lambda: onair)
    monkeypatch.setattr(panel, "live_profile_write", lambda data: written.append(data))
    return lib, written, archive, chat


def test_live_profile_delete_archives_record_and_history(tmp_path, monkeypatch, logs):
    item = {"id": "p01", "label": "一", "persona": {"from": "M"}}
    lib, written, archive, chat = _delete_env(tmp_path, monkeypatch, item)
    (chat / "p01").mkdir()
    (chat / "p01" / "history.jsonl").write_text("x", encoding="utf-8")

    r = panel.live_profile_delete({"id": "p01", "confirm": "p01"})

    assert r["ok"] is True
    assert r["msg"] == "已归档「一」，聊天历史一起封存。要彻底删除得自己去归档目录"
    assert lib["items"] == [] and written == [lib]
    dests = list(archive.iterdir())
    assert len(dests) == 1
    snap = json.loads((dests[0] / "snapshot.json").read_text(encoding="utf-8"))
    assert snap["id"] == "p01" and snap["label"] == "一"
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", snap["deleted_at"])
    assert (dests[0] / "chat_history" / "history.jsonl").is_file()
    assert logs[-1][1] == "live"
    assert "删除直播档案 p01：已归档到 " in logs[-1][0]
    assert "聊天历史一起归档" in logs[-1][0]


def test_live_profile_delete_without_history(tmp_path, monkeypatch, logs):
    item = {"id": "p01", "label": "一"}
    lib, written, archive, _chat = _delete_env(tmp_path, monkeypatch, item)

    r = panel.live_profile_delete({"id": "p01", "confirm": "p01"})

    assert r["msg"] == "已归档「一」。要彻底删除得自己去归档目录"
    assert (list(archive.iterdir())[0] / "chat_history").exists() is False
    assert "聊天历史不存在，没搬" in logs[-1][0]


def test_live_profile_delete_missing_profile(tmp_path, monkeypatch):
    _delete_env(tmp_path, monkeypatch)
    assert panel.live_profile_delete({"id": "p01", "confirm": "p01"}) == {
        "ok": False, "msg": "没有这份档案"}


def test_live_profile_delete_on_air_refused(tmp_path, monkeypatch):
    _delete_env(tmp_path, monkeypatch, {"id": "p01"}, onair="p01")
    assert panel.live_profile_delete({"id": "p01", "confirm": "p01"}) == {
        "ok": False, "msg": "这份正在上播，先下线再删"}


def test_live_profile_delete_wrong_confirm(tmp_path, monkeypatch):
    _delete_env(tmp_path, monkeypatch, {"id": "p01"})
    assert panel.live_profile_delete({"id": "p01", "confirm": "p02"}) == {
        "ok": False, "msg": "确认文字不对：要一字不差地敲 p01"}


def test_live_profile_delete_archive_oserror_keeps_record(tmp_path, monkeypatch):
    lib, written, _archive, _chat = _delete_env(
        tmp_path, monkeypatch, {"id": "p01", "label": "一"})

    def boom(_path, _data):
        raise OSError("disk full")

    monkeypatch.setattr(panel, "_write_json", boom)

    r = panel.live_profile_delete({"id": "p01", "confirm": "p01"})
    assert r == {"ok": False, "msg": "归档失败（disk full），档案没删"}
    assert lib["items"] and written == []


# ---------------------------------------------------------------- payload（上播键值）


@pytest.fixture
def payload_env(tmp_path, monkeypatch):
    blend = tmp_path / "voices" / "blend"
    blend.mkdir(parents=True)
    monkeypatch.setattr(panel, "INDEX_BLEND", str(blend))
    monkeypatch.setattr(panel, "model_layer_digests",
                        lambda name: {"weight": "w1", "params": "p1"})
    monkeypatch.setattr(panel, "emo_conf",
                        lambda emo: {"tts.emo_alpha": emo.get("emo_alpha")})
    return blend


def _payload_profile(blend, **kw):
    speaker = blend / "v1.wav"
    speaker.write_bytes(b"")
    it = {"id": "p01",
          "model": {"name": "m:1", "weight": "w1", "params": "p1"},
          "voice": {"speaker": str(speaker), "name": "v1",
                    "emo": {"emo_alpha": 0.5}},
          "persona": {"from": "Mili", "character_name": "米莉", "human_name": "你",
                      "live2d": "mili", "params": {"temperature": "0.7"}}}
    it.update(kw)
    return it


def test_live_profile_payload_full(payload_env):
    bundle = {"static": {"persona": "包里的人设正文。", "persona_from": "Mili"}}
    it = _payload_profile(payload_env)
    payload, warnings = panel.live_profile_payload(it, bundle)

    assert payload["character.conf_uid"] == "p01"
    assert payload["character.persona_prompt"] == "包里的人设正文。"
    assert payload["llm.model"] == "m:1"
    assert payload["index.speaker"] == os.path.abspath(str(payload_env / "v1.wav"))
    assert payload["character.character_name"] == "米莉"
    assert payload["character.human_name"] == "你"
    assert payload["character.live2d_model_name"] == "mili"
    assert payload["llm.temperature"] == 0.7
    assert payload["tts.emo_alpha"] == 0.5
    assert warnings == ["线上身份来自包（Mili），不是档案里的那份"]


def test_live_profile_payload_weight_gone(payload_env):
    it = _payload_profile(payload_env)
    panel.model_layer_digests = lambda name: {}
    with pytest.raises(ValueError, match="「m:1」的模型清单已经不在了"):
        panel.live_profile_payload(it, {"static": {"persona": "x"}})


def test_live_profile_payload_weight_replaced(payload_env):
    it = _payload_profile(payload_env)
    it["model"]["weight"] = "old"
    with pytest.raises(ValueError,
                       match="这份档案要的权重已经被替换过"):
        panel.live_profile_payload(it, {"static": {"persona": "x"}})


def test_live_profile_payload_params_changed_warns(payload_env):
    it = _payload_profile(payload_env)
    panel.model_layer_digests = lambda name: {"weight": "w1", "params": "p2"}
    _payload, warnings = panel.live_profile_payload(
        it, {"static": {"persona": "x"}})
    assert warnings == ["建档案之后这个模型的参数包被改过（手感变了，权重没动）"]


def test_live_profile_payload_voice_missing(payload_env):
    it = _payload_profile(payload_env)
    it["voice"]["speaker"] = str(payload_env / "gone.wav")
    with pytest.raises(ValueError, match="档案用的音色文件不见了"):
        panel.live_profile_payload(it, {"static": {"persona": "x"}})


def test_live_profile_payload_voice_empty(payload_env):
    it = _payload_profile(payload_env)
    it["voice"]["speaker"] = ""
    with pytest.raises(ValueError, match="档案用的音色文件不见了：（空路径）"):
        panel.live_profile_payload(it, {"static": {"persona": "x"}})


def test_live_profile_payload_voice_outside_blend(tmp_path, payload_env):
    (tmp_path / "voices" / "raw").mkdir(parents=True, exist_ok=True)
    raw = tmp_path / "voices" / "raw" / "v.wav"
    raw.write_bytes(b"")
    it = _payload_profile(payload_env)
    it["voice"]["speaker"] = str(raw)
    with pytest.raises(ValueError, match="音色不在"):
        panel.live_profile_payload(it, {"static": {"persona": "x"}})


def test_live_profile_payload_empty_persona(payload_env):
    it = _payload_profile(payload_env)
    with pytest.raises(ValueError, match="包里的身份层是空的"):
        panel.live_profile_payload(it, {"static": {"persona": "   "}})


# ---------------------------------------------------------------- go_on_air（退役入口）


def test_live_profile_go_on_air_retired_does_no_writes(monkeypatch):
    calls = []
    monkeypatch.setattr(panel, "live_profile_lib",
                        lambda: calls.append("lib") or {"items": []})
    monkeypatch.setattr(panel, "apply_conf",
                        lambda payload: calls.append(("apply", payload)))
    r = panel.live_profile_go_on_air({"id": "p01"})
    assert r["ok"] is False
    assert "退役" in r["msg"] and "线上 Pack" in r["msg"]
    assert calls == []


# ---------------------------------------------------------------- off_air（下线）


def test_live_profile_off_air_no_profile(monkeypatch, logs):
    calls = []
    monkeypatch.setattr(panel, "live_profile_onair", lambda: "")
    monkeypatch.setattr(panel, "port_open", lambda port: calls.append(port) or True)
    monkeypatch.setattr(panel, "stop_server", lambda: calls.append("stop"))
    assert panel.live_profile_off_air() == {"ok": False, "msg": "现在没有在播的档案"}
    assert calls == []


def test_live_profile_off_air_running(monkeypatch, logs):
    stops = []
    sets = []
    monkeypatch.setattr(panel, "live_profile_onair", lambda: "p01")
    monkeypatch.setattr(panel, "port_open", lambda port: True)
    monkeypatch.setattr(panel, "stop_server", lambda: stops.append(True))
    monkeypatch.setattr(panel, "live_profile_state",
                        lambda: {"on_air": "p01", "ever": ["p01", "old"]})
    monkeypatch.setattr(panel, "live_profile_set_state",
                        lambda onair, ever=None: sets.append((onair, ever)))

    r = panel.live_profile_off_air()
    assert r["ok"] is True
    assert r["msg"] == ("「p01」已下线，主服务已停止；"
                        "配置没动，重新上播同一份或换一份都可以")
    assert stops == [True]
    assert sets == [("", ["p01", "old"])]
    assert logs[-1] == ("下线 p01：主服务已停止，conf 未改", "live")


def test_live_profile_off_air_not_running(monkeypatch, logs):
    monkeypatch.setattr(panel, "live_profile_onair", lambda: "p01")
    monkeypatch.setattr(panel, "port_open", lambda port: False)
    monkeypatch.setattr(panel, "stop_server", lambda: pytest.fail("不该停服务"))
    monkeypatch.setattr(panel, "live_profile_state",
                        lambda: {"on_air": "p01", "ever": ["p01"]})
    monkeypatch.setattr(panel, "live_profile_set_state", lambda *a, **k: None)

    r = panel.live_profile_off_air()
    assert r["ok"] is True
    assert "（主服务本来没在跑）" in r["msg"]
    assert logs[-1] == ("下线 p01：主服务本来没在跑，conf 未改", "live")


# ---------------------------------------------------------------- models（目录扫描）


def test_live_profile_models_scans_and_dedupes(tmp_path, monkeypatch):
    a = tmp_path / "a"
    b = tmp_path / "b"
    (a / "llama3").mkdir(parents=True)
    (a / "llama3" / "7b").write_text("{}", encoding="utf-8")
    (a / "qwen").mkdir()
    (a / "qwen" / "14b").write_text("{}", encoding="utf-8")
    (a / "qwen" / "nested").mkdir()
    (b / "llama3").mkdir(parents=True)
    (b / "llama3" / "7b").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(panel, "OLLAMA_MANIFEST_DIRS",
                        (str(a), str(tmp_path / "missing"), str(b)))
    assert panel.live_profile_models() == ["llama3:7b", "qwen:14b"]


def test_live_profile_models_empty_when_no_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(panel, "OLLAMA_MANIFEST_DIRS", (str(tmp_path / "none"),))
    assert panel.live_profile_models() == []


# ---------------------------------------------------------------- bind_bundle（包绑定）


def _snapshot(**kw):
    snap = {"bundle_id": "pb_1", "fingerprint": "fp1",
            "persona_hash": "ph1", "model": "m:1"}
    snap.update(kw)
    return snap


def test_live_profile_bind_bundle_success(monkeypatch, logs):
    item = {"id": "p01", "model": {"name": "m:1"}}
    lib = {"version": 1, "items": [item]}
    written = []
    monkeypatch.setattr(panel, "live_profile_lib", lambda: lib)
    monkeypatch.setattr(panel, "live_profile_bundle_snapshot", _snapshot)
    monkeypatch.setattr(panel, "live_profile_write", lambda data: written.append(data))

    r = panel.live_profile_bind_bundle({"id": "p01"})
    assert r == {"ok": True, "msg": "已绑 pb_1（身份层指纹 ph1）"}
    assert item["prompt_bundle"] == _snapshot()
    assert written == [lib]
    assert logs[-1] == ("档案 p01 绑提示词包 pb_1（指纹 fp1）", "live")


def test_live_profile_bind_bundle_missing_profile(monkeypatch):
    monkeypatch.setattr(panel, "live_profile_lib", lambda: {"version": 1, "items": []})
    assert panel.live_profile_bind_bundle({"id": "nope"}) == {
        "ok": False, "msg": "没有「nope」这份档案"}


def test_live_profile_bind_bundle_no_verified_bundle(monkeypatch):
    monkeypatch.setattr(panel, "live_profile_lib",
                        lambda: {"version": 1, "items": [{"id": "p01"}]})
    monkeypatch.setattr(panel, "live_profile_bundle_snapshot", lambda: None)
    assert panel.live_profile_bind_bundle({"id": "p01"}) == {
        "ok": False, "msg": "现在没有验过的提示词包 —— 先出包并跑门槛，再来绑"}


def test_live_profile_bind_bundle_model_mismatch(monkeypatch):
    monkeypatch.setattr(panel, "live_profile_lib", lambda: {
        "version": 1, "items": [{"id": "p01", "model": {"name": "live:1"}}]})
    monkeypatch.setattr(panel, "live_profile_bundle_snapshot",
                        lambda: _snapshot(model="tested:1"))
    assert panel.live_profile_bind_bundle({"id": "p01"}) == {
        "ok": False,
        "msg": "包是用「tested:1」验的，这份档案用「live:1」，绑了也上不了播。"
               "要么换模型，要么用这个模型重出包"}


def test_live_profile_bind_bundle_snapshot_without_model_binds(monkeypatch):
    item = {"id": "p01", "model": {"name": "live:1"}}
    lib = {"version": 1, "items": [item]}
    monkeypatch.setattr(panel, "live_profile_lib", lambda: lib)
    monkeypatch.setattr(panel, "live_profile_bundle_snapshot",
                        lambda: _snapshot(model=""))
    monkeypatch.setattr(panel, "live_profile_write", lambda data: None)
    assert panel.live_profile_bind_bundle({"id": "p01"})["ok"] is True
    assert item["prompt_bundle"]["bundle_id"] == "pb_1"


# ---------------------------------------------------------------- view（视图）


def test_live_profile_view_aggregates_read_only(monkeypatch):
    monkeypatch.setattr(panel, "live_profile_list", lambda: [{"id": "a"}])
    monkeypatch.setattr(panel, "live_profile_onair", lambda: "a")
    monkeypatch.setattr(panel, "live_profile_models", lambda: ["m:1"])
    monkeypatch.setattr(panel, "LIVE_PROFILE_ARCHIVE", "arc")
    monkeypatch.setattr(panel, "CHAT_HISTORY", "chat")
    monkeypatch.setattr(pb, "prompt_bundle_list", lambda: [{"bundle_id": "b"}])
    monkeypatch.setattr(pb, "prompt_bundle_state", lambda: {"active": "b"})

    assert panel.live_profile_view() == {
        "ok": True,
        "items": [{"id": "a"}],
        "on_air": "a",
        "models": ["m:1"],
        "archive_dir": "arc",
        "chat_dir": "chat",
        "bundles": [{"bundle_id": "b"}],
        "active_bundle": "b",
    }


# ---------------------------------------------------------------- 服务边界


@SERVICE_SKIP
def test_lifecycle_service_does_not_import_panel_or_prompt_stack():
    tree = ast.parse(SERVICE.read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
    assert not [m for m in imported if m == "panel" or m.startswith("panel_events")]
    assert not [m for m in imported if m.startswith("prompt_stack")]


@SERVICE_SKIP
def test_panel_imports_lifecycle_service_without_side_effects():
    code = ("import sys; import panel; "
            "assert 'open_llm_vtuber.console.services.live_profile_lifecycle_service' "
            "in sys.modules")
    r = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT),
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr

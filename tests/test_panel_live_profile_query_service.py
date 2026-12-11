# -*- coding: utf-8 -*-
"""panel 直播档案「快照 / 存储查询」层（本批）特征测试。

先把旧 panel 这组入口的行为钉住并跑基线，再迁到
console/services/live_profile_query_service.py 与 live_profile_store_service.py；
迁移后同一批 panel 用例必须逐条给出同样结果，证明：

- model_weight_bytes / model_vram_info / model_layer_digests 的层类型映射、
  库前缀处理、读不到时的 0 / None / {} 与错误日志不变；
- live_profile_persona_snapshot 只取「谁」与采样参数，缺人设时的报错文字不变；
- persona_for_bundle 的优先顺序（显式 → 上播档案 → 唯一存档）与四种报错不变；
- live_profile_voice_snapshot 只收 blend 目录、emo 字段裁剪不变；
- live_profile_model_snapshot 的模型存在性 / 权重指纹校验与返回键不变；
- live_profile_bundle_snapshot / bundle_check 的 None、门槛、指纹、模型核对不变；
- live_profile_lib / write / state / set_state / onair / list / check_id 的
  默认值、ever 只增不减、状态判定、排序与报错文字不变；
- panel 仍是上述函数以及 ollama_models、model_meta_read、_persona_find、
  persona_lib、voice_file、voice_emo、model_layer_digests、log 的替换点；
- 两个新服务不 import panel / panel_events，也不顶层 import prompt_stack。

所有读写都落到 tmp_path；模型清单、blob、包状态与 prompt_stack 读函数都是假件。
不启动面板、不改真实 conf、不上播、不启停服务、不触发真实直播。
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import panel  # noqa: E402
import prompt_stack.prompt_bundle as pb  # noqa: E402
import prompt_stack.prompt_compose as pc  # noqa: E402

MODEL_MEDIA = "application/vnd.ollama.image."


# ---------------------------------------------------------------- 假件工具


@pytest.fixture
def logs(monkeypatch):
    """把 panel.log 换成记录器，避免写真实面板日志。"""
    out = []
    monkeypatch.setattr(panel, "log", lambda text, tag="panel": out.append((text, tag)))
    return out


def _write_manifest(base, repo, tag, layers):
    p = Path(base) / repo / tag
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"layers": layers}), encoding="utf-8")
    return p


@pytest.fixture
def model_env(tmp_path, monkeypatch, logs):
    """把 Ollama 清单目录与 blob 目录都指到 tmp_path。"""
    mdir = tmp_path / "manifests"
    bdir = tmp_path / "blobs"
    mdir.mkdir()
    bdir.mkdir()
    monkeypatch.setattr(panel, "OLLAMA_MANIFEST_DIRS", (str(mdir),))
    monkeypatch.setattr(panel, "OLLAMA_BLOB_DIRS", (str(bdir),))
    return mdir, bdir


# ---------------------------------------------------------------- 模型指纹 / 体积


def test_model_layer_digests_maps_known_layer_kinds(model_env):
    mdir, _ = model_env
    _write_manifest(mdir, "llama3", "7b", [
        {"mediaType": MODEL_MEDIA + "model", "digest": "sha256:w"},
        {"mediaType": MODEL_MEDIA + "params", "digest": "sha256:p"},
        {"mediaType": MODEL_MEDIA + "template", "digest": "sha256:t"},
        {"mediaType": MODEL_MEDIA + "system", "digest": "sha256:s"},
        {"mediaType": MODEL_MEDIA + "unknown", "digest": "sha256:u"},
        {"mediaType": MODEL_MEDIA + "model"},
    ])
    assert panel.model_layer_digests("llama3:7b") == {
        "weight": "sha256:w", "params": "sha256:p",
        "template": "sha256:t", "system": "sha256:s"}


@pytest.mark.parametrize("name", ["", "   ", None])
def test_model_layer_digests_empty_name_returns_empty(model_env, name):
    assert panel.model_layer_digests(name) == {}


def test_model_layer_digests_default_tag_and_strips_library_prefix(model_env):
    mdir, _ = model_env
    # 清单目录本身已带 library/ 前缀；模型名再带一个就要剥掉，否则会拼成 library/library/
    _write_manifest(mdir, "foo", "latest",
                    [{"mediaType": MODEL_MEDIA + "model", "digest": "sha256:w"}])
    assert panel.model_layer_digests("library/foo") == {"weight": "sha256:w"}
    assert panel.model_layer_digests("library/foo:latest") == {"weight": "sha256:w"}


def test_model_layer_digests_missing_manifest_returns_empty(model_env):
    assert panel.model_layer_digests("nope:latest") == {}


def test_model_layer_digests_bad_json_logs_and_returns_empty(model_env, logs):
    mdir, _ = model_env
    p = Path(mdir) / "bad" / "tag"
    p.parent.mkdir(parents=True)
    p.write_text("{not json", encoding="utf-8")
    assert panel.model_layer_digests("bad:tag") == {}
    assert len(logs) == 1
    text, tag = logs[0]
    assert text.startswith("模型清单读不了（bad:tag）：") and tag == "error"


def test_model_weight_bytes_reads_blob_size(model_env):
    mdir, bdir = model_env
    _write_manifest(mdir, "llama3", "7b",
                    [{"mediaType": MODEL_MEDIA + "model", "digest": "sha256:abc"}])
    (Path(bdir) / "sha256-abc").write_bytes(b"x" * 1234)
    assert panel.model_weight_bytes("llama3:7b") == 1234


def test_model_weight_bytes_without_weight_digest_returns_zero(model_env):
    mdir, _ = model_env
    _write_manifest(mdir, "llama3", "7b", [])
    assert panel.model_weight_bytes("llama3:7b") == 0


def test_model_weight_bytes_missing_blob_returns_zero(model_env):
    mdir, _ = model_env
    _write_manifest(mdir, "llama3", "7b",
                    [{"mediaType": MODEL_MEDIA + "model", "digest": "sha256:abc"}])
    assert panel.model_weight_bytes("llama3:7b") == 0


def test_model_weight_bytes_oserror_returns_zero(model_env, monkeypatch):
    mdir, bdir = model_env
    _write_manifest(mdir, "llama3", "7b",
                    [{"mediaType": MODEL_MEDIA + "model", "digest": "sha256:abc"}])
    (Path(bdir) / "sha256-abc").write_bytes(b"x")

    def boom(_path):
        raise OSError("stat failed")

    monkeypatch.setattr(os.path, "getsize", boom)
    assert panel.model_weight_bytes("llama3:7b") == 0


def test_model_vram_info_fits(monkeypatch):
    monkeypatch.setattr(panel, "model_weight_bytes", lambda name: 5_000_000_000)
    assert panel.model_vram_info("m") == {
        "name": "m", "weight_gb": 5.0, "fits": True,
        "note": "权重 5.0G + TTS 常驻 13G = 18.0G，卡上 24.5G，装得下"}


def test_model_vram_info_does_not_fit(monkeypatch):
    monkeypatch.setattr(panel, "model_weight_bytes", lambda name: 20_000_000_000)
    assert panel.model_vram_info("m") == {
        "name": "m", "weight_gb": 20.0, "fits": False,
        "note": "权重 20.0G + TTS 常驻 13G = 33.0G，卡上 24.5G，装不下"}


def test_model_vram_info_unreadable_weight(monkeypatch):
    monkeypatch.setattr(panel, "model_weight_bytes", lambda name: 0)
    assert panel.model_vram_info("m") == {
        "name": "m", "weight_gb": None, "fits": None,
        "note": "读不到权重体积，无法判断显存"}


# ---------------------------------------------------------------- 人设快照 / 出包人设


def _persona_rec(**kw):
    rec = {"name": "Mili", "character_name": "米莉", "human_name": "你",
           "live2d": "mili", "system_prompt": "你是一名主播。\n",
           "style_system": "只说中文。", "conf_uid": "mili",
           "params": {"temperature": "0.7000000", "num_predict": "128"}}
    rec.update(kw)
    return rec


def test_live_profile_persona_snapshot_only_who_and_params(monkeypatch):
    monkeypatch.setattr(panel, "_persona_find",
                        lambda name: ({}, _persona_rec(params={"temperature": "0.7", "x": "abc"})))
    assert panel.live_profile_persona_snapshot("Mili") == {
        "from": "Mili", "character_name": "米莉", "human_name": "你",
        "live2d": "mili", "params": {"temperature": 0.7, "x": "abc"}}


def test_live_profile_persona_snapshot_missing_raises(monkeypatch):
    monkeypatch.setattr(panel, "_persona_find", lambda name: ({}, None))
    with pytest.raises(ValueError, match="角色存档里没有「nope」"):
        panel.live_profile_persona_snapshot("nope")


def test_persona_for_bundle_preferred(monkeypatch):
    monkeypatch.setattr(panel, "persona_lib", lambda: {"items": [_persona_rec()]})
    monkeypatch.setattr(panel, "live_profile_onair", lambda: "")
    monkeypatch.setattr(panel, "live_profile_lib", lambda: {"items": []})
    monkeypatch.setattr(panel, "_persona_find", lambda name: ({}, _persona_rec(name=name)))
    got = panel.persona_for_bundle("Mili")
    assert got["name"] == "Mili" and got["conf_uid"] == "mili"
    assert got["params"] == {"temperature": 0.7, "num_predict": 128.0}
    assert panel.split_persona(got["text"]) == ("你是一名主播。", "只说中文。")


def test_persona_for_bundle_uses_on_air_archive(monkeypatch):
    monkeypatch.setattr(panel, "persona_lib",
                        lambda: {"items": [_persona_rec(name="A"), _persona_rec(name="B")]})
    monkeypatch.setattr(panel, "live_profile_onair", lambda: "p01")
    monkeypatch.setattr(panel, "live_profile_lib", lambda: {"items": [
        {"id": "p01", "persona": {"from": "B"}}]})
    monkeypatch.setattr(panel, "_persona_find", lambda name: ({}, _persona_rec(name=name)))
    assert panel.persona_for_bundle()["name"] == "B"


def test_persona_for_bundle_falls_back_to_single_persona(monkeypatch):
    monkeypatch.setattr(panel, "persona_lib", lambda: {"items": [_persona_rec(name="Only")]})
    monkeypatch.setattr(panel, "live_profile_onair", lambda: "")
    monkeypatch.setattr(panel, "live_profile_lib", lambda: {"items": []})
    monkeypatch.setattr(panel, "_persona_find", lambda name: ({}, _persona_rec(name=name)))
    assert panel.persona_for_bundle()["name"] == "Only"


def test_persona_for_bundle_ambiguous_raises(monkeypatch):
    monkeypatch.setattr(panel, "persona_lib",
                        lambda: {"items": [_persona_rec(name="A"), _persona_rec(name="B")]})
    monkeypatch.setattr(panel, "live_profile_onair", lambda: "")
    monkeypatch.setattr(panel, "live_profile_lib", lambda: {"items": []})
    with pytest.raises(ValueError, match="不知道该用哪份角色存档出包"):
        panel.persona_for_bundle()


def test_persona_for_bundle_missing_record_raises(monkeypatch):
    monkeypatch.setattr(panel, "persona_lib", lambda: {"items": [_persona_rec()]})
    monkeypatch.setattr(panel, "_persona_find", lambda name: ({}, None))
    with pytest.raises(ValueError, match="角色存档里没有「Nope」"):
        panel.persona_for_bundle("Nope")


def test_persona_for_bundle_empty_text_raises(monkeypatch):
    monkeypatch.setattr(panel, "persona_lib", lambda: {"items": [_persona_rec()]})
    monkeypatch.setattr(panel, "_persona_find",
                        lambda name: ({}, _persona_rec(name="A", system_prompt=" ",
                                                       style_system="")))
    with pytest.raises(ValueError, match="角色存档「A」的正文是空的"):
        panel.persona_for_bundle("A")


# ---------------------------------------------------------------- 音色 / 模型 / 包快照


@pytest.fixture
def voice_env(tmp_path, monkeypatch):
    blend = tmp_path / "voices" / "blend"
    blend.mkdir(parents=True)
    other = tmp_path / "voices" / "raw"
    other.mkdir(parents=True)
    monkeypatch.setattr(panel, "INDEX_BLEND", str(blend))
    return blend, other


def test_live_profile_voice_snapshot_keeps_selected_emo(voice_env, monkeypatch):
    blend, _ = voice_env
    p = blend / "mix1.wav"
    p.write_bytes(b"")
    monkeypatch.setattr(panel, "voice_file", lambda ref: str(p))
    monkeypatch.setattr(panel, "voice_emo", lambda stem: {
        "emo_vector": [1, 2], "emo_alpha": 0.5, "interval_silence": 0,
        "max_tokens": None, "timeout": 3, "other": "drop"})
    assert panel.live_profile_voice_snapshot("mix1") == {
        "speaker": str(p), "name": "mix1",
        "emo": {"emo_vector": [1, 2], "emo_alpha": 0.5,
                "interval_silence": 0, "timeout": 3}}


def test_live_profile_voice_snapshot_missing_raises(voice_env, monkeypatch):
    monkeypatch.setattr(panel, "voice_file", lambda ref: "")
    with pytest.raises(ValueError, match="音色池里没有「x」"):
        panel.live_profile_voice_snapshot("x")


def test_live_profile_voice_snapshot_outside_blend_raises(voice_env, monkeypatch):
    _, other = voice_env
    p = other / "raw.wav"
    p.write_bytes(b"")
    monkeypatch.setattr(panel, "voice_file", lambda ref: str(p))
    with pytest.raises(ValueError, match="只有 voices\\\\blend\\\\ 里的混合音色能进档案"):
        panel.live_profile_voice_snapshot("raw")


def test_live_profile_model_snapshot_full(monkeypatch):
    monkeypatch.setattr(panel, "ollama_models", lambda: ["m:1"])
    monkeypatch.setattr(panel, "model_layer_digests", lambda name: {
        "weight": "sha256:w", "params": "sha256:p",
        "template": "sha256:t", "system": "sha256:s"})
    monkeypatch.setattr(panel, "model_meta_read", lambda: {"m:1": {
        "persona": "Mili", "lib": "L", "base": "qwen", "quant": "Q4"}})
    assert panel.live_profile_model_snapshot(" m:1 ") == {
        "name": "m:1", "weight": "sha256:w", "params": "sha256:p",
        "template": "sha256:t", "system": "sha256:s",
        "train_profile": "Mili", "lib": "L", "base": "qwen", "quant": "Q4"}


def test_live_profile_model_snapshot_empty_name(monkeypatch):
    with pytest.raises(ValueError, match="先选一个模型"):
        panel.live_profile_model_snapshot("  ")


def test_live_profile_model_snapshot_not_in_ollama(monkeypatch):
    monkeypatch.setattr(panel, "ollama_models", lambda: ["other:1"])
    with pytest.raises(ValueError, match="Ollama 里没有「gone:1」"):
        panel.live_profile_model_snapshot("gone:1")


def test_live_profile_model_snapshot_without_weight(monkeypatch):
    monkeypatch.setattr(panel, "ollama_models", lambda: [])
    monkeypatch.setattr(panel, "model_layer_digests", lambda name: {"params": "sha256:p"})
    with pytest.raises(ValueError, match="读不到「m:1」的模型清单，记不了权重指纹"):
        panel.live_profile_model_snapshot("m:1")


def _bundle(passed=True, fingerprint="fp1", model="m:1"):
    return {"bundle_id": "pb_1", "fingerprint": fingerprint,
            "static": {"persona": "人设", "constraints": "约束",
                       "persona_from": "Mili"},
            "params": {"model": model},
            "regression": {"passed": passed, "passed_at": "2026-12-01 10:00"}}


def test_live_profile_bundle_snapshot_none_when_no_active(monkeypatch):
    monkeypatch.setattr(pb, "prompt_bundle_active", lambda: None)
    assert panel.live_profile_bundle_snapshot() is None


def test_live_profile_bundle_snapshot_none_when_unpassed(monkeypatch):
    monkeypatch.setattr(pb, "prompt_bundle_active", lambda: _bundle(passed=False))
    assert panel.live_profile_bundle_snapshot() is None


def test_live_profile_bundle_snapshot_fields(monkeypatch):
    monkeypatch.setattr(pb, "prompt_bundle_active", lambda: _bundle())
    got = panel.live_profile_bundle_snapshot()
    assert got == {
        "bundle_id": "pb_1", "fingerprint": "fp1", "persona_from": "Mili",
        "persona_hash": pc.prompt_short_hash("人设"),
        "constraints_hash": pc.prompt_short_hash("约束"),
        "passed_at": "2026-12-01 10:00", "model": "m:1"}


def test_live_profile_bundle_check_no_bundle():
    bundle, error, warnings = panel.live_profile_bundle_check({"model": {"name": "m:1"}})
    assert bundle is None and warnings == []
    assert error.startswith("这份档案没绑提示词包（建包之前建的）。")


def test_live_profile_bundle_check_load_error(monkeypatch):
    def boom(_bid):
        raise pb.PromptBundleError("坏了")

    monkeypatch.setattr(pb, "prompt_bundle_load", boom)
    _, error, warnings = panel.live_profile_bundle_check(
        {"prompt_bundle": {"bundle_id": "pb_1"}, "model": {"name": "m:1"}})
    assert error == "档案绑的包用不了：坏了" and warnings == []


def test_live_profile_bundle_check_unpassed(monkeypatch):
    monkeypatch.setattr(pb, "prompt_bundle_load", lambda bid: _bundle(passed=False))
    _, error, _ = panel.live_profile_bundle_check(
        {"prompt_bundle": {"bundle_id": "pb_1"}, "model": {"name": "m:1"}})
    assert error == "包 pb_1 没通过回归门槛，不能上播"


def test_live_profile_bundle_check_fingerprint_mismatch(monkeypatch):
    monkeypatch.setattr(pb, "prompt_bundle_load", lambda bid: _bundle())
    _, error, _ = panel.live_profile_bundle_check(
        {"prompt_bundle": {"bundle_id": "pb_1", "fingerprint": "old"},
         "model": {"name": "m:1"}})
    assert error.startswith("档案绑的包内容变了（指纹对不上）")


def test_live_profile_bundle_check_model_mismatch(monkeypatch):
    monkeypatch.setattr(pb, "prompt_bundle_load", lambda bid: _bundle(model="tested:1"))
    _, error, _ = panel.live_profile_bundle_check(
        {"prompt_bundle": {"bundle_id": "pb_1"}, "model": {"name": "live:1"}})
    assert error.startswith("包是用「tested:1」验的，这份档案用「live:1」")


def test_live_profile_bundle_check_ok(monkeypatch):
    monkeypatch.setattr(pb, "prompt_bundle_load", lambda bid: _bundle())
    bundle, error, warnings = panel.live_profile_bundle_check(
        {"prompt_bundle": {"bundle_id": "pb_1", "fingerprint": "fp1"},
         "model": {"name": "m:1"}})
    assert error is None and warnings == [] and bundle["bundle_id"] == "pb_1"


# ---------------------------------------------------------------- 档案库 / 状态


@pytest.fixture
def store_env(tmp_path, monkeypatch):
    lib = tmp_path / "live_profile_lib.json"
    state = tmp_path / "live_profile_state.json"
    chat = tmp_path / "chat_history"
    chat.mkdir()
    monkeypatch.setattr(panel, "LIVE_PROFILE_LIB", str(lib))
    monkeypatch.setattr(panel, "LIVE_PROFILE_STATE", str(state))
    monkeypatch.setattr(panel, "CHAT_HISTORY", str(chat))
    return lib, state, chat


def test_live_profile_lib_missing_returns_default(store_env):
    assert panel.live_profile_lib() == {"version": 1, "items": []}


def test_live_profile_write_then_read_roundtrip(store_env):
    lib, _, _ = store_env
    data = {"version": 1, "items": [{"id": "p01", "label": "一"}]}
    panel.live_profile_write(data)
    assert panel.live_profile_lib() == data
    assert json.loads(Path(lib).read_text(encoding="utf-8"))["items"][0]["id"] == "p01"


def test_live_profile_state_missing_returns_default(store_env):
    assert panel.live_profile_state() == {"on_air": "", "ever": []}


def test_live_profile_state_normalizes_ever(store_env):
    _, state, _ = store_env
    Path(state).write_text(json.dumps({"on_air": " p01 ", "ever": ["a", "", 0, "b"]}),
                           encoding="utf-8")
    assert panel.live_profile_state() == {"on_air": "p01", "ever": ["a", "b"]}


def test_live_profile_state_bad_json_returns_default(store_env, logs):
    _, state, _ = store_env
    Path(state).write_text("{bad", encoding="utf-8")
    assert panel.live_profile_state() == {"on_air": "", "ever": []}
    assert logs == []


def test_live_profile_set_state_unions_ever(store_env, monkeypatch):
    _, state, _ = store_env
    monkeypatch.setattr(panel, "live_profile_state",
                        lambda: {"on_air": "a", "ever": ["a", "b"]})
    panel.live_profile_set_state("c")
    assert json.loads(Path(state).read_text(encoding="utf-8")) == {
        "on_air": "c", "ever": ["a", "b", "c"]}


def test_live_profile_set_state_explicit_ever_replaces(store_env, monkeypatch):
    _, state, _ = store_env
    monkeypatch.setattr(panel, "live_profile_state", lambda: {"on_air": "a", "ever": ["a"]})
    panel.live_profile_set_state("", ["z"])
    assert json.loads(Path(state).read_text(encoding="utf-8")) == {
        "on_air": "", "ever": ["z"]}


def test_live_profile_onair_returns_id(store_env, monkeypatch):
    monkeypatch.setattr(panel, "live_profile_state", lambda: {"on_air": "p01", "ever": []})
    assert panel.live_profile_onair() == "p01"


def test_live_profile_list_status_and_order(store_env, monkeypatch):
    items = [
        {"id": "a", "label": "A", "created_at": "2026-01-01 10:00",
         "persona": {"from": "pa"}, "voice": {"name": "va"},
         "model": {"name": "ma"}},
        {"id": "b", "created_at": "2026-01-02 10:00"},
        {"id": "c", "created_at": "2026-01-03 10:00", "has_been_on_air": True},
        {"id": "d", "created_at": "2026-01-03 10:00", "prompt_bundle": {"bundle_id": "pb_1"}},
    ]
    monkeypatch.setattr(panel, "live_profile_lib", lambda: {"version": 1, "items": items})
    monkeypatch.setattr(panel, "live_profile_state",
                        lambda: {"on_air": "a", "ever": ["b"]})
    got = panel.live_profile_list()
    assert [x["id"] for x in got] == ["d", "c", "b", "a"]
    by_id = {x["id"]: x for x in got}
    assert by_id["a"]["status"] == "on_air" and by_id["a"]["on_air"] is True
    assert by_id["b"]["status"] == "retired" and by_id["c"]["status"] == "retired"
    assert by_id["d"]["status"] == "draft"
    assert by_id["a"]["label"] == "A" and by_id["a"]["persona"] == {"from": "pa"}
    assert by_id["b"]["label"] == "b" and by_id["b"]["note"] == ""
    assert by_id["d"]["prompt_bundle"] == {"bundle_id": "pb_1"}
    assert by_id["b"]["prompt_bundle"] is None


def test_live_profile_check_id_rejects_bad_format(store_env):
    lib = {"items": []}
    for pid in ("", "A1", "ab", "a" * 25, "-abc", "有中文"):
        assert panel.live_profile_check_id(pid, lib).startswith("id 只能用 3~24 位")


def test_live_profile_check_id_rejects_duplicate(store_env):
    lib = {"items": [{"id": "p01"}]}
    assert panel.live_profile_check_id("p01", lib) == "已经有叫「p01」的档案了，换一个 id"


def test_live_profile_check_id_rejects_existing_history(store_env):
    _, _, chat = store_env
    (chat / "p01").mkdir()
    err = panel.live_profile_check_id("p01", {"items": []})
    assert err.startswith("聊天历史里已经有个 p01 目录")


def test_live_profile_check_id_accepts_new(store_env):
    assert panel.live_profile_check_id("p01", {"items": []}) == ""


# ---------------------------------------------------------------- 替换点与边界


def test_panel_model_layer_digests_is_replacement_point(monkeypatch):
    monkeypatch.setattr(panel, "model_layer_digests",
                        lambda name: {"weight": "sha256:fake"})
    monkeypatch.setattr(panel, "OLLAMA_BLOB_DIRS", ())
    assert panel.model_weight_bytes("m") == 0


def test_services_do_not_import_panel_or_prompt_stack():
    import ast

    services = ROOT / "src" / "open_llm_vtuber" / "console" / "services"
    for name in ("live_profile_query_service.py", "live_profile_store_service.py"):
        tree = ast.parse((services / name).read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module or "")
        assert not [m for m in imported if m == "panel" or m.startswith("panel_events")]
        assert not [m for m in imported if m.startswith("prompt_stack")]


def test_panel_imports_services_without_side_effects():
    code = ("import sys; import panel; "
            "assert 'open_llm_vtuber.console.services.live_profile_query_service' in sys.modules; "
            "assert 'open_llm_vtuber.console.services.live_profile_store_service' in sys.modules")
    r = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT),
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr

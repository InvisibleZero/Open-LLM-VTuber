# -*- coding: utf-8 -*-
"""panel 线上 Pack 与播出控制（本批）特征测试。

先把旧 panel.pack_view / pack_build_view / pack_go_on_air / pack_delete /
pack_off_air / broadcast_start / _llm_warm_and_log / broadcast_stop 的行为钉住并
跑基线，再迁到 console/services/pack_broadcast_service.py；迁移后同一批 panel
用例必须逐条给出同样结果，证明：

- pack_view 的 temperature_off 判定、active 字段裁剪、候选过滤与返回键不变；
- pack_build_view 的校验顺序、错误文案、出包参数与响应键不变；
- pack_go_on_air 的门槛 / 权重指纹 / conf_uid 拦截、激活与写 conf 的顺序、
  写 conf 失败时回滚生效包、以及停启主服务与最终文案不变；
- pack_delete / pack_off_air 的拒绝分支、日志与返回键不变；
- broadcast_start 的「配置 → 主服务 → 桥」分阶段报错、显式 id 优先、
  已运行不重启、预热线程只调度一次；
- _llm_warm_and_log 的成功 / already / 失败 / 异常四类日志文案不变；
- broadcast_stop 只停桥，失败带 stage=bridge；
- panel 仍是 pack_*、broadcast_*、_llm_warm_and_log 以及 apply_conf、port_open、
  start_server、stop_server、live_bridge_start/stop、llm_warm、model_layer_digests、
  persona_for_bundle、voice_file、model_vram_info、list_voices、log 的替换点；
- 服务不反向 import panel / panel_events，也不顶层 import prompt_stack。

所有依赖都是内存假件：不读写真实配置、不启停任何服务、不构建 / 上线包、
不启动 / 停止弹幕桥、不触发真实直播，也不启动后台预热线程。
"""

import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import panel  # noqa: E402
import prompt_stack.prompt_bundle as pb  # noqa: E402
import prompt_stack.prompt_compose as pc  # noqa: E402
import prompt_stack.prompt_turn as pt  # noqa: E402


# ---------------------------------------------------------------- 假件工具


def _rec(calls, key, result=None):
    """记录调用参数、返回固定值的假实现。"""

    def fn(*args, **kwargs):
        calls.append((key, args, kwargs))
        return result

    return fn


def _boom(*_a, **_k):
    raise AssertionError("这个依赖不该被调用")


def _raises(exc_type, text):
    def fn(*_a, **_k):
        raise exc_type(text)

    return fn


class _Clock:
    """按顺序返回预设值的假实现，耗尽后返回 default。"""

    def __init__(self, values, default=True):
        self.values = list(values)
        self.default = default
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if self.values:
            return self.values.pop(0)
        return self.default


# ---------------------------------------------------------------- pack_view


@pytest.fixture
def view_env(monkeypatch):
    items = [
        {"bundle_id": "pb_old", "params": {"temperature": 0.75, "model": "lora_ok"}},
        {"bundle_id": "pb_new", "params": {"temperature": 0.3, "model": "lora_ok"}},
        {"bundle_id": "pb_none", "params": {"model": "lora_ok"}},
    ]
    active = {
        "bundle_id": "pb_new",
        "fingerprint": "fp" * 8,
        "regression": {"passed_at": "2026-12-10 20:05"},
        "deploy": {"conf_uid": "uid1"},
    }
    vram = {"name": "lora_ok", "weight_gb": 9.0, "fits": True, "note": ""}
    calls = []
    monkeypatch.setattr(pb, "prompt_bundle_active", _rec(calls, "active", active))
    monkeypatch.setattr(pb, "prompt_bundle_state", _rec(calls, "state", {"active": "pb_new"}))
    monkeypatch.setattr(pb, "prompt_bundle_list", _rec(calls, "list", items))
    monkeypatch.setattr(pb, "prompt_bundle_drift", _rec(calls, "drift", {"drifted": False}))
    monkeypatch.setattr(pt, "prompt_conf_read", _rec(calls, "conf", {"temperature": 0.3}))
    monkeypatch.setattr(panel, "persona_lib", _rec(calls, "persona_lib", {"items": [{"name": "P1"}]}))
    monkeypatch.setattr(panel, "live_profile_models",
                        _rec(calls, "models", ["lora_ok", "deepseek-r1:32b"]))
    monkeypatch.setattr(panel, "model_vram_info", _rec(calls, "vram", vram))
    blend_voice = {"name": "v1", "path": os.path.join(panel.INDEX_BLEND, "v1.wav")}
    other_voice = {"name": "v2", "path": os.path.join(panel.INDEX_VOICES, "v2.wav")}
    monkeypatch.setattr(panel, "list_voices", _rec(calls, "voices", [blend_voice, other_voice]))
    # is_proto 只把原型判真
    monkeypatch.setattr(panel, "is_proto", lambda name: name == "deepseek-r1:32b")
    return {"calls": calls, "items": items, "active": active, "vram": vram,
            "blend_voice": blend_voice}


def test_pack_view_contract(view_env):
    out = panel.pack_view()
    assert out["ok"] is True
    assert out["items"] is view_env["items"]
    assert out["temperature_now"] == 0.3
    assert out["on_air"] == "pb_new"
    assert out["active"] == {
        "bundle_id": "pb_new",
        "fingerprint": "fp" * 8,
        "passed_at": "2026-12-10 20:05",
        "conf_uid": "uid1",
    }
    assert out["drift"] == {"drifted": False}
    assert out["personas"] == ["P1"]
    assert out["models"] == [view_env["vram"]]
    assert out["vram"] == {"total_gb": panel.VRAM_TOTAL_GB,
                           "tts_reserve_gb": panel.TTS_RESERVE_GB}
    assert out["voices"] == [view_env["blend_voice"]]


def test_pack_view_flags_stale_temperature(view_env):
    out = panel.pack_view()
    flags = {x["bundle_id"]: x["temperature_off"] for x in out["items"]}
    assert flags == {"pb_old": True, "pb_new": False, "pb_none": False}


def test_pack_view_without_active_or_live_temperature(monkeypatch):
    monkeypatch.setattr(pb, "prompt_bundle_active", lambda: None)
    monkeypatch.setattr(pb, "prompt_bundle_state", lambda: {"active": ""})
    monkeypatch.setattr(pb, "prompt_bundle_list",
                        lambda: [{"bundle_id": "b", "params": {"temperature": 0.9}}])
    monkeypatch.setattr(pb, "prompt_bundle_drift", lambda: [])
    monkeypatch.setattr(pt, "prompt_conf_read", lambda: {})
    monkeypatch.setattr(panel, "persona_lib", lambda: {"items": []})
    monkeypatch.setattr(panel, "live_profile_models", lambda: [])
    monkeypatch.setattr(panel, "is_proto", lambda _: False)
    monkeypatch.setattr(panel, "model_vram_info", _boom)
    monkeypatch.setattr(panel, "list_voices", lambda: [])
    out = panel.pack_view()
    assert out["on_air"] == ""
    assert out["active"] is None
    assert out["temperature_now"] is None
    assert out["items"][0]["temperature_off"] is False
    assert out["models"] == []


# ---------------------------------------------------------------- pack_build_view


@pytest.fixture
def build_env(monkeypatch):
    calls = []
    persona = {
        "name": "P1", "text": "你是 P1。", "conf_uid": "uid1",
        "character_name": "C", "human_name": "H", "live2d": "L",
        "params": {"temperature": 0.3, "num_predict": 120},
    }
    voice = os.path.join(panel.INDEX_BLEND, "v1.wav")
    built = {"bundle_id": "pb_1", "fingerprint": "f" * 16,
             "params": {"temperature": 0.3, "num_predict": 120}}
    vram = {"name": "lora_ok", "weight_gb": 9.0, "fits": True, "note": ""}
    monkeypatch.setattr(panel, "persona_for_bundle", _rec(calls, "persona", persona))
    monkeypatch.setattr(panel, "voice_file", _rec(calls, "voice_file", voice))
    monkeypatch.setattr(panel, "model_layer_digests",
                        _rec(calls, "digests", {"weight": "w" * 16}))
    monkeypatch.setattr(panel, "model_vram_info", _rec(calls, "vram", vram))
    monkeypatch.setattr(pb, "prompt_bundle_build", _rec(calls, "build", built))
    monkeypatch.setattr(pc, "prompt_short_hash", _rec(calls, "short_hash", "ph1"))
    monkeypatch.setattr(panel, "is_proto", lambda name: not str(name).startswith("lora_"))
    logs = []
    monkeypatch.setattr(panel, "log", lambda text, tag="panel": logs.append((tag, text)))
    return {"calls": calls, "persona": persona, "voice": voice,
            "built": built, "vram": vram, "logs": logs,
            "body": {"persona": "P1", "model": "lora_ok", "voice": voice,
                     "note": "  测试出包  ", "conf_uid": "should-be-ignored"}}


def test_pack_build_success_contract(build_env):
    out = panel.pack_build_view(build_env["body"])
    assert out == {
        "ok": True,
        "pack_id": "pb_1",
        "fingerprint": "f" * 16,
        "persona_hash": "ph1",
        "temperature": 0.3,
        "num_predict": 120,
        "vram": build_env["vram"],
        "next": "python scripts/prompt_bundle_regression.py --bundle pb_1",
    }
    (_, _, kwargs) = [c for c in build_env["calls"] if c[0] == "build"][0]
    assert kwargs == {
        "note": "测试出包",
        "persona_text": "你是 P1。",
        "persona_from": "P1",
        "model": "lora_ok",
        "temperature": 0.3,
        "num_predict": 120,
        "deploy": {
            "conf_uid": "uid1",
            "character_name": "C",
            "human_name": "H",
            "live2d": "L",
            "voice_speaker": build_env["voice"],
            "model_digest": "w" * 16,
        },
    }
    assert len(build_env["logs"]) == 1
    assert build_env["logs"][0][0] == "live"
    assert build_env["logs"][0][1].startswith("出 Pack pb_1：人设 P1 / 模型 lora_ok / ")


def test_pack_build_logs_pack_and_vram_warning(build_env):
    build_env["vram"].update({"weight_gb": 20.0, "fits": False, "note": "装不下"})
    build_env["logs"].clear()
    panel.pack_build_view(build_env["body"])
    assert len(build_env["logs"]) == 2
    tag, first = build_env["logs"][0]
    assert tag == "live"
    assert first.startswith("出 Pack pb_1：人设 P1 / 模型 lora_ok / 温度 0.3 / 长度 120 / ")
    assert "（未验，不能上播）" in first
    assert build_env["logs"][1] == ("live", "出 Pack 显存提醒：lora_ok 装不下（允许出包，开播大概率 OOM）")


@pytest.mark.parametrize("mutate, fragment", [
    (lambda b, p: b.update({"persona": "missing"}), "没有这份"),
    (lambda b, p: p.update({"conf_uid": "A"}), "没配会话标识（conf_uid）"),
    (lambda b, p: b.update({"voice": "nope"}), "音色池里没有「nope」"),
    (lambda b, p: b.pop("voice"), "音色池里没有「（空）」"),
])
def test_pack_build_rejects_before_build(build_env, monkeypatch, mutate, fragment):
    if fragment == "没有这份":
        monkeypatch.setattr(panel, "persona_for_bundle",
                            lambda _n: (_ for _ in ()).throw(ValueError("没有这份")))
    elif fragment == "音色池里没有「nope」":
        monkeypatch.setattr(panel, "voice_file", lambda _r: "")
    mutate(build_env["body"], build_env["persona"])
    out = panel.pack_build_view(build_env["body"])
    assert out["ok"] is False and fragment in out["msg"]
    assert "build" not in [c[0] for c in build_env["calls"]]


def test_pack_build_rejects_voice_outside_blend(build_env, monkeypatch):
    monkeypatch.setattr(panel, "voice_file",
                        lambda _r: os.path.join(panel.INDEX_VOICES, "raw.wav"))
    out = panel.pack_build_view(build_env["body"])
    assert out == {"ok": False,
                   "msg": "只有 voices\\blend\\ 里的混合音色能进 Pack（原件是素材，不是成品）"}
    assert "build" not in [c[0] for c in build_env["calls"]]


def test_pack_build_rejects_proto_model(build_env):
    build_env["body"]["model"] = "deepseek-r1:32b"
    out = panel.pack_build_view(build_env["body"])
    assert out == {"ok": False,
                   "msg": "只能上播自己训练出来的模型（lora_ 前缀），"
                          "「deepseek-r1:32b」是原型，不在可选范围"}


def test_pack_build_rejects_unreadable_model_digest(build_env, monkeypatch):
    monkeypatch.setattr(panel, "model_layer_digests", lambda _m: {})
    out = panel.pack_build_view(build_env["body"])
    assert out == {"ok": False, "msg": "读不到模型「lora_ok」的清单，记不了权重指纹"}


@pytest.mark.parametrize("params, fragment", [
    ({"num_predict": 120}, "角色存档没配温度"),
    ({"temperature": "热"}, "角色存档的温度不是数字：热"),
    ({"temperature": 2.5}, "温度要在 0~2 之间，存档里是 2.5"),
    ({"temperature": 0.3, "num_predict": "长"}, "角色存档的回答长度不是数字：长"),
    ({"temperature": 0.3, "num_predict": 8}, "回答长度要在 16~512 token 之间，存档里是 8"),
])
def test_pack_build_rejects_bad_params(build_env, params, fragment):
    build_env["persona"]["params"] = params
    out = panel.pack_build_view(build_env["body"])
    assert out["ok"] is False and fragment in out["msg"]
    assert "build" not in [c[0] for c in build_env["calls"]]


def test_pack_build_defaults_num_predict(build_env):
    build_env["persona"]["params"] = {"temperature": 0.0}
    panel.pack_build_view(build_env["body"])
    (_, _, kwargs) = [c for c in build_env["calls"] if c[0] == "build"][0]
    assert kwargs["num_predict"] == pt.NUM_PREDICT
    assert kwargs["temperature"] == 0.0


# ---------------------------------------------------------------- pack_go_on_air


@pytest.fixture
def onair_env(monkeypatch):
    calls = []
    pack = {
        "fingerprint": "fp1",
        "regression": {"passed": True, "fingerprint": "fp1"},
        "params": {"model": "lora_ok"},
        "deploy": {"model_digest": "w" * 16},
    }
    payload = {"character.conf_uid": "uid1",
               "character.persona_prompt": "你是 P1。",
               "index.speaker": "voice.wav"}
    state = {"active": "prev"}
    monkeypatch.setattr(pb, "prompt_bundle_load", _rec(calls, "load", pack))
    monkeypatch.setattr(pb, "pack_conf_payload", _rec(calls, "payload", payload))
    monkeypatch.setattr(pb, "prompt_bundle_activate", _rec(calls, "activate", None))
    monkeypatch.setattr(pb, "prompt_bundle_state", lambda: state)
    monkeypatch.setattr(panel, "model_layer_digests",
                        _rec(calls, "digests", {"weight": "w" * 16}))
    monkeypatch.setattr(panel, "apply_conf", _rec(calls, "apply", 3))
    port = _Clock([True])
    monkeypatch.setattr(panel, "port_open", port)
    monkeypatch.setattr(panel, "stop_server", _rec(calls, "stop_server", None))
    monkeypatch.setattr(panel, "start_server", _rec(calls, "start_server", {"ok": True}))
    logs = []
    monkeypatch.setattr(panel, "log", lambda text, tag="panel": logs.append((tag, text)))
    return {"calls": calls, "pack": pack, "payload": payload, "state": state,
            "port": port, "logs": logs}


def test_go_on_air_success_restarts_running_server(onair_env):
    out = panel.pack_go_on_air({"id": "pb_1"})
    assert out == {"ok": True,
                   "msg": "已上播 pb_1（写 conf 3 项），主服务已重启",
                   "pack_id": "pb_1", "conf_keys": 3}
    kinds = [c[0] for c in onair_env["calls"]]
    assert kinds == ["load", "digests", "payload", "activate", "apply",
                     "stop_server", "start_server"]
    assert onair_env["calls"][3][1] == ("pb_1",)
    assert onair_env["calls"][4][1][0]["character.conf_uid"] == "uid1"
    assert onair_env["logs"] == [
        ("panel", "live.pack.on_air"),
        ("live", "上播 Pack pb_1：写 conf 3 项，会话 uid1，主服务已重启"),
    ]


def test_go_on_air_success_without_running_server(onair_env):
    onair_env["port"].values = [False]
    out = panel.pack_go_on_air({"id": "pb_1"})
    assert out["msg"] == "已上播 pb_1（写 conf 3 项）"
    assert "stop_server" not in [c[0] for c in onair_env["calls"]]
    assert onair_env["logs"][-1] == (
        "live", "上播 Pack pb_1：写 conf 3 项，会话 uid1，主服务本来没在跑")


def test_go_on_air_load_error(onair_env, monkeypatch):
    monkeypatch.setattr(pb, "prompt_bundle_load",
                        _raises(pb.PromptBundleError, "坏了"))
    assert panel.pack_go_on_air({"id": "pb_1"}) == {
        "ok": False, "msg": "包用不了：坏了"}


def test_go_on_air_requires_passed_regression(onair_env):
    onair_env["pack"]["regression"]["passed"] = False
    assert panel.pack_go_on_air({"id": "pb_1"}) == {
        "ok": False, "msg": "包 pb_1 没通过回归门槛，不能上播"}
    assert "activate" not in [c[0] for c in onair_env["calls"]]


def test_go_on_air_rejects_fingerprint_mismatch(onair_env):
    onair_env["pack"]["regression"]["fingerprint"] = "other"
    assert panel.pack_go_on_air({"id": "pb_1"}) == {
        "ok": False, "msg": "包内容与通行证不符（指纹不同），不能上播"}


def test_go_on_air_rejects_missing_model_weight(onair_env, monkeypatch):
    monkeypatch.setattr(panel, "model_layer_digests", lambda _m: {})
    assert panel.pack_go_on_air({"id": "pb_1"}) == {
        "ok": False, "msg": "包 pb_1 要的模型「lora_ok」不在了（被删或改了名）"}


def test_go_on_air_rejects_weight_digest_mismatch(onair_env):
    onair_env["pack"]["deploy"]["model_digest"] = "x" * 16
    assert panel.pack_go_on_air({"id": "pb_1"}) == {
        "ok": False,
        "msg": "包 pb_1 出包之后「lora_ok」的权重被换过（同名重训？），得重新出包并跑门槛"}


def test_go_on_air_requires_conf_uid(onair_env):
    onair_env["payload"].pop("character.conf_uid")
    assert panel.pack_go_on_air({"id": "pb_1"}) == {
        "ok": False, "msg": "包里没有会话标识（conf_uid），不能上播"}
    assert "activate" not in [c[0] for c in onair_env["calls"]]


def test_go_on_air_activate_failure_does_not_write_conf(onair_env, monkeypatch):
    monkeypatch.setattr(pb, "prompt_bundle_activate", _raises(RuntimeError, "锁住了"))
    assert panel.pack_go_on_air({"id": "pb_1"}) == {
        "ok": False, "msg": "切换生效包失败，线上没变：锁住了"}
    assert "apply" not in [c[0] for c in onair_env["calls"]]


def test_go_on_air_conf_failure_rolls_back_previous_pack(onair_env, monkeypatch):
    monkeypatch.setattr(panel, "apply_conf", _raises(OSError, "磁盘满"))
    out = panel.pack_go_on_air({"id": "pb_1"})
    assert out == {"ok": False, "msg": "写配置失败，线上没变：磁盘满"}
    activates = [c for c in onair_env["calls"] if c[0] == "activate"]
    assert activates == [("activate", ("pb_1",), {}), ("activate", ("prev",), {})]
    assert "stop_server" not in [c[0] for c in onair_env["calls"]]
    assert "start_server" not in [c[0] for c in onair_env["calls"]]


def test_go_on_air_conf_failure_without_previous_pack_does_not_rollback(
        onair_env, monkeypatch):
    onair_env["state"]["active"] = ""
    monkeypatch.setattr(panel, "apply_conf", _raises(OSError, "磁盘满"))
    panel.pack_go_on_air({"id": "pb_1"})
    activates = [c for c in onair_env["calls"] if c[0] == "activate"]
    assert activates == [("activate", ("pb_1",), {})]


# ---------------------------------------------------------------- pack_delete


def test_pack_delete_requires_id(monkeypatch):
    monkeypatch.setattr(pb, "prompt_bundle_delete", _boom)
    assert panel.pack_delete({}) == {"ok": False, "msg": "没选包（id 为空）"}


def test_pack_delete_propagates_bundle_error(monkeypatch):
    monkeypatch.setattr(pb, "prompt_bundle_delete",
                        _raises(pb.PromptBundleError, "生效包不能删"))
    assert panel.pack_delete({"id": "pb_1"}) == {"ok": False, "msg": "生效包不能删"}


def test_pack_delete_success_with_orphan_voices(monkeypatch):
    logs = []
    monkeypatch.setattr(pb, "prompt_bundle_delete",
                        lambda _pid: {"note": "旧包", "orphan_voices": ["a", "b"]})
    monkeypatch.setattr(panel, "log", lambda text, tag="panel": logs.append((tag, text)))
    out = panel.pack_delete({"id": "pb_1"})
    assert out == {"ok": True, "msg": "已删除 pb_1，清掉音色副本 2 个",
                   "bundle_id": "pb_1", "orphan_voices": ["a", "b"]}
    assert logs == [("live", "删包 pb_1（备注：旧包），清掉没人引用的音色 2 个")]


def test_pack_delete_success_without_orphans(monkeypatch):
    logs = []
    monkeypatch.setattr(pb, "prompt_bundle_delete", lambda _pid: {})
    monkeypatch.setattr(panel, "log", lambda text, tag="panel": logs.append((tag, text)))
    out = panel.pack_delete({"id": "pb_1"})
    assert out == {"ok": True, "msg": "已删除 pb_1",
                   "bundle_id": "pb_1", "orphan_voices": []}
    assert logs == [("live", "删包 pb_1（备注：—）")]


# ---------------------------------------------------------------- pack_off_air


def test_pack_off_air_without_active_pack(monkeypatch):
    monkeypatch.setattr(pb, "prompt_bundle_state", lambda: {"active": ""})
    monkeypatch.setattr(panel, "port_open", _boom)
    assert panel.pack_off_air() == {"ok": False, "msg": "现在没有生效的 Pack"}


def test_pack_off_air_stops_running_server(monkeypatch):
    calls, logs = [], []
    monkeypatch.setattr(pb, "prompt_bundle_state", lambda: {"active": "pb_1"})
    monkeypatch.setattr(panel, "port_open", lambda _p: True)
    monkeypatch.setattr(panel, "stop_server", _rec(calls, "stop", None))
    monkeypatch.setattr(panel, "log", lambda text, tag="panel": logs.append((tag, text)))
    out = panel.pack_off_air()
    assert out == {"ok": True, "msg": "pb_1 已下线（配置没动，生效包还指着它）"}
    assert calls == [("stop", (), {})]
    assert logs == [("live", "下线 Pack pb_1：主服务已停止，配置未改")]


def test_pack_off_air_when_server_idle(monkeypatch):
    logs = []
    monkeypatch.setattr(pb, "prompt_bundle_state", lambda: {"active": "pb_1"})
    monkeypatch.setattr(panel, "port_open", lambda _p: False)
    monkeypatch.setattr(panel, "stop_server", _boom)
    monkeypatch.setattr(panel, "log", lambda text, tag="panel": logs.append((tag, text)))
    panel.pack_off_air()
    assert logs == [("live", "下线 Pack pb_1：主服务本来没在跑，配置未改")]


# ---------------------------------------------------------------- broadcast_start


class FakeThread:
    started = []

    def __init__(self, target=None, daemon=False, **_kw):
        self.target = target
        self.daemon = daemon

    def start(self):
        FakeThread.started.append(self)


@pytest.fixture
def broadcast_env(monkeypatch):
    calls = []
    monkeypatch.setattr(pb, "prompt_bundle_state", lambda: {"active": "pb_active"})
    monkeypatch.setattr(panel, "pack_go_on_air",
                        _rec(calls, "pack", {"ok": True, "msg": "已上播"}))
    port = _Clock([False], default=False)
    monkeypatch.setattr(panel, "port_open", port)
    monkeypatch.setattr(panel, "start_server", _rec(calls, "server", {"ok": True}))
    monkeypatch.setattr(panel, "live_bridge_start", _rec(calls, "bridge", {"ok": True}))
    monkeypatch.setattr(panel, "live_bridge_stop", _rec(calls, "bridge_stop", {"ok": True, "msg": "已停"}))
    warm = _rec(calls, "warm", None)
    monkeypatch.setattr(panel, "_llm_warm_and_log", warm)
    FakeThread.started = []
    monkeypatch.setattr(threading, "Thread", FakeThread)
    logs = []
    monkeypatch.setattr(panel, "log", lambda text, tag="panel": logs.append((tag, text)))
    return {"calls": calls, "port": port, "logs": logs, "warm": warm}


def test_broadcast_start_requires_active_pack(broadcast_env, monkeypatch):
    monkeypatch.setattr(pb, "prompt_bundle_state", lambda: {"active": ""})
    out = panel.broadcast_start({})
    assert out == {"ok": False, "stage": "pack",
                   "msg": "还没有生效的 Pack：先出包、跑门槛，再开播"}
    assert broadcast_env["calls"] == []
    assert FakeThread.started == []


def test_broadcast_start_pack_rejected_stops_early(broadcast_env, monkeypatch):
    monkeypatch.setattr(panel, "pack_go_on_air",
                        lambda _b: {"ok": False, "msg": "包没过门槛"})
    out = panel.broadcast_start({})
    assert out == {"ok": False, "stage": "pack", "msg": "没能开播：包没过门槛"}
    assert [c[0] for c in broadcast_env["calls"]] == []
    assert FakeThread.started == []


def test_broadcast_start_happy_path_starts_server_and_bridge(broadcast_env):
    out = panel.broadcast_start({})
    assert out == {"ok": True, "pack_id": "pb_active", "warm": "started",
                   "msg": "已开播：pb_active（配置已写、主服务在跑、桥已启动，模型正在预热）"}
    assert [c[0] for c in broadcast_env["calls"]] == ["pack", "server", "bridge"]
    assert broadcast_env["calls"][0][1] == ({"id": "pb_active"},)
    assert len(FakeThread.started) == 1
    assert FakeThread.started[0].daemon is True
    assert FakeThread.started[0].target is broadcast_env["warm"]
    assert broadcast_env["logs"] == [
        ("panel", "live.on_air.start"),
        ("live", "开播 pb_active：配置已写、主服务在跑、桥已启动"),
    ]


def test_broadcast_start_skips_server_when_already_running(broadcast_env):
    broadcast_env["port"].values = [True]
    out = panel.broadcast_start({})
    assert out["ok"] is True
    assert [c[0] for c in broadcast_env["calls"]] == ["pack", "bridge"]


def test_broadcast_start_server_failure_reports_stage(broadcast_env, monkeypatch):
    monkeypatch.setattr(panel, "start_server",
                        lambda: {"ok": False, "msg": "端口没起来"})
    out = panel.broadcast_start({})
    assert out == {"ok": False, "stage": "server",
                   "msg": "配置已上播（pb_active），但主服务没起来：端口没起来"}
    assert [c[0] for c in broadcast_env["calls"]] == ["pack"]
    assert FakeThread.started == []


def test_broadcast_start_bridge_failure_reports_half_state(broadcast_env, monkeypatch):
    monkeypatch.setattr(panel, "live_bridge_start",
                        lambda: {"ok": False, "msg": "还没填直播间号"})
    out = panel.broadcast_start({})
    assert out == {"ok": False, "stage": "bridge",
                   "msg": "配置已上播（pb_active），主服务在跑，但桥没起来：还没填直播间号"}
    assert FakeThread.started == []


def test_broadcast_start_explicit_pack_id_wins(broadcast_env):
    panel.broadcast_start({"id": "pb_chosen"})
    assert broadcast_env["calls"][0][1] == ({"id": "pb_chosen"},)


# ---------------------------------------------------------------- _llm_warm_and_log


def _capture_logs(monkeypatch):
    logs = []
    monkeypatch.setattr(panel, "log", lambda text, tag="panel": logs.append((tag, text)))
    return logs


def test_warm_log_already_loaded(monkeypatch):
    logs = _capture_logs(monkeypatch)
    monkeypatch.setattr(panel, "llm_warm",
                        lambda **kw: {"ok": True, "model": "m", "already": True})
    panel._llm_warm_and_log()
    assert logs == [("live", "预热完成 m：本来就在显存里")]


def test_warm_log_reports_ms(monkeypatch):
    logs = _capture_logs(monkeypatch)
    monkeypatch.setattr(panel, "llm_warm",
                        lambda **kw: {"ok": True, "model": "m", "already": False, "ms": 1234})
    panel._llm_warm_and_log()
    assert logs == [("live", "预热完成 m：1234ms")]


def test_warm_log_failure_result(monkeypatch):
    logs = _capture_logs(monkeypatch)
    monkeypatch.setattr(panel, "llm_warm", lambda **kw: {"ok": False, "msg": "模型没了"})
    panel._llm_warm_and_log()
    assert logs == [("live", "预热失败（不影响开播）：模型没了")]


def test_warm_log_exception(monkeypatch):
    logs = _capture_logs(monkeypatch)
    monkeypatch.setattr(panel, "llm_warm", _raises(ValueError, "炸了"))
    panel._llm_warm_and_log()
    assert logs == [("live", "预热异常（不影响开播）：ValueError: 炸了")]


# ---------------------------------------------------------------- broadcast_stop


def test_broadcast_stop_only_touches_bridge(monkeypatch):
    logs = []
    monkeypatch.setattr(panel, "live_bridge_stop",
                        lambda: {"ok": True, "msg": "已停"})
    monkeypatch.setattr(panel, "log", lambda text, tag="panel": logs.append((tag, text)))
    out = panel.broadcast_stop({})
    assert out == {"ok": True, "msg": "已停播（只停了弹幕桥；主服务和配置都没动）"}
    assert logs == [
        ("panel", "live.on_air.stop"),
        ("live", "停播：只停桥，主服务与配置未动"),
    ]


def test_broadcast_stop_when_bridge_down(monkeypatch):
    monkeypatch.setattr(panel, "live_bridge_stop", lambda: {"ok": False, "msg": ""})
    assert panel.broadcast_stop({}) == {
        "ok": False, "stage": "bridge", "msg": "桥没在运行"}


def test_broadcast_stop_reports_bridge_message(monkeypatch):
    monkeypatch.setattr(panel, "live_bridge_stop",
                        lambda: {"ok": False, "msg": "弹幕桥没在运行"})
    assert panel.broadcast_stop({}) == {
        "ok": False, "stage": "bridge", "msg": "弹幕桥没在运行"}


# ---------------------------------------------------------------- 服务独立测试


def _service():
    """延迟导入服务，保证迁移前也能先跑 panel 基线用例。"""
    from open_llm_vtuber.console.services import pack_broadcast_service

    return pack_broadcast_service


def test_service_imports_without_panel_or_panel_events():
    code = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "import open_llm_vtuber.console.services.pack_broadcast_service as s\n"
        "assert 'panel' not in sys.modules, 'service 反向导入了 panel'\n"
        "assert 'panel_events' not in sys.modules, 'service 反向导入了 panel_events'\n"
        "assert 'prompt_stack' not in sys.modules, 'service 顶层导入了 prompt_stack'\n"
        "assert s.MAIN_PORT == 12393\n"
    ) % str(SRC)
    subprocess.run([sys.executable, "-c", code], cwd=str(ROOT),
                   check=True, capture_output=True, text=True)


def test_service_pack_view_contract():
    svc = _service()
    items = [{"bundle_id": "b", "params": {"temperature": 0.75}}]
    out = svc.pack_view(
        active_fn=lambda: None,
        drift_fn=lambda: [],
        list_fn=lambda: items,
        state_fn=lambda: {"active": ""},
        conf_read_fn=lambda: {"temperature": 0.3},
        persona_lib_fn=lambda: {"items": [{"name": "P"}]},
        model_vram_info_fn=lambda n: {"name": n},
        live_profile_models_fn=lambda: ["lora_ok", "proto"],
        is_proto_fn=lambda n: n == "proto",
        list_voices_fn=lambda: [],
        index_blend="BLEND",
        vram_total_gb=24.5,
        tts_reserve_gb=13.0,
    )
    assert out == {
        "ok": True, "items": items, "temperature_now": 0.3,
        "on_air": "", "active": None, "drift": [],
        "personas": ["P"], "models": [{"name": "lora_ok"}],
        "vram": {"total_gb": 24.5, "tts_reserve_gb": 13.0}, "voices": [],
    }
    assert items[0]["temperature_off"] is True


def test_service_pack_build_view_contract():
    svc = _service()
    logs, built = [], []
    persona = {"name": "P", "text": "正文", "conf_uid": "uid1", "params": {"temperature": 0.3}}
    out = svc.pack_build_view(
        {"persona": "P", "model": "lora_ok", "voice": "v.wav", "note": " n "},
        persona_for_bundle_fn=lambda _p: persona,
        voice_file_fn=lambda _v: os.path.join("BLEND", "v.wav"),
        index_blend=os.path.abspath("BLEND"),
        is_proto_fn=lambda _m: False,
        model_layer_digests_fn=lambda _m: {"weight": "w"},
        bundle_build_fn=lambda **kw: built.append(kw) or {
            "bundle_id": "pb", "fingerprint": "fp",
            "params": {"temperature": 0.3, "num_predict": 120}},
        prompt_short_hash_fn=lambda _t: "ph",
        num_predict_default=120,
        model_vram_info_fn=lambda _m: {"fits": True},
        log=lambda text, tag="panel": logs.append((tag, text)),
    )
    assert out["ok"] is True and out["pack_id"] == "pb" and out["persona_hash"] == "ph"
    assert built[0]["note"] == "n"
    assert built[0]["deploy"]["voice_speaker"] == os.path.join("BLEND", "v.wav")


def test_service_pack_go_on_air_rolls_back_activation():
    svc = _service()
    activated, applied = [], []

    def apply_conf(_payload):
        raise OSError("磁盘满")

    out = svc.pack_go_on_air(
        {"id": "pb"},
        bundle_error=ValueError,
        bundle_load=lambda _p: {
            "fingerprint": "fp", "regression": {"passed": True, "fingerprint": "fp"},
            "params": {"model": "m"}, "deploy": {"model_digest": "w"}},
        pack_conf_payload=lambda _p: {"character.conf_uid": "u"},
        bundle_activate=activated.append,
        bundle_state=lambda: {"active": "prev"},
        model_layer_digests=lambda _m: {"weight": "w"},
        apply_conf=apply_conf,
        port_open=lambda _p: True,
        stop_server=_boom,
        start_server=_boom,
        log=lambda *_a, **_k: None,
    )
    assert out == {"ok": False, "msg": "写配置失败，线上没变：磁盘满"}
    assert activated == ["pb", "prev"]
    assert applied == []


def test_service_pack_delete_contract():
    svc = _service()
    out = svc.pack_delete(
        {"id": "pb"},
        bundle_error=ValueError,
        bundle_delete=lambda _p: {"orphan_voices": ["v"]},
        log=lambda *_a, **_k: None,
    )
    assert out == {"ok": True, "msg": "已删除 pb，清掉音色副本 1 个",
                   "bundle_id": "pb", "orphan_voices": ["v"]}


def test_service_pack_off_air_contract():
    svc = _service()
    stopped = []
    out = svc.pack_off_air(
        bundle_state=lambda: {"active": "pb"},
        port_open=lambda _p: True,
        stop_server=lambda: stopped.append(1),
        log=lambda *_a, **_k: None,
    )
    assert out["ok"] is True and stopped == [1]


def test_service_broadcast_start_stages_and_threads():
    svc = _service()
    calls, threaded = [], []

    class T:
        def __init__(self, target=None, daemon=False, **kw):
            threaded.append((target, daemon))

        def start(self):
            calls.append("thread")

    out = svc.broadcast_start(
        {},
        bundle_state=lambda: {"active": "pb"},
        go_on_air=lambda _b: {"ok": True},
        port_open=lambda _p: False,
        start_server=lambda: {"ok": True},
        bridge_start=lambda: {"ok": True},
        warm_fn=lambda: None,
        thread_factory=T,
        log=lambda *_a, **_k: None,
    )
    assert out["ok"] is True and out["warm"] == "started"
    assert calls == ["thread"]
    assert threaded[0][1] is True


def test_service_warm_log_branches():
    svc = _service()
    logs = []
    svc.llm_warm_and_log(
        warm=lambda: {"ok": True, "model": "m", "already": False, "ms": 7},
        log=lambda text, tag="panel": logs.append((tag, text)))
    svc.llm_warm_and_log(
        warm=lambda: {"ok": False, "msg": "x"},
        log=lambda text, tag="panel": logs.append((tag, text)))

    def boom():
        raise ValueError("y")

    svc.llm_warm_and_log(warm=boom,
                         log=lambda text, tag="panel": logs.append((tag, text)))
    assert logs == [
        ("live", "预热完成 m：7ms"),
        ("live", "预热失败（不影响开播）：x"),
        ("live", "预热异常（不影响开播）：ValueError: y"),
    ]


def test_service_broadcast_stop_contract():
    svc = _service()
    logs = []
    out = svc.broadcast_stop(
        bridge_stop=lambda: {"ok": True},
        log=lambda text, tag="panel": logs.append((tag, text)))
    assert out == {"ok": True, "msg": "已停播（只停了弹幕桥；主服务和配置都没动）"}
    assert logs == [("panel", "live.on_air.stop"), ("live", "停播：只停桥，主服务与配置未动")]

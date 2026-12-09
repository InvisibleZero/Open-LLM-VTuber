# -*- coding: utf-8 -*-
"""出包时温度跟谁走：conf 是源，角色存档只做对照。

背景：角色存档 `ShenQIngHan-BiaoBai` 里冻着 `temperature: 0.75`，那是 2026-11-09
调温**之前**的值；conf 已是 0.3（30 条题 ×4 档 ×2 遍实测，稳定答全 63.3%→76.7%）。
以前出包读存档 → 包里的 `params.temperature` 是 0.75 → 开播把它写回 conf，
线上温度静默回退，而且界面上看不出任何异常。

两个用例：
1. `pack_build_view` 传给出包的 temperature 必须是 conf 的 0.3，不是存档的 0.75；
2. `pack_view` 必须给老包打 `temperature_off`（包 0.75 ≠ 线上 0.3）。

    python tests/test_pack_temperature.py
"""

import os
import sys
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import panel                                              # noqa: E402

# 出包只收自己训的模型（lora_ 前缀），原型会被 is_proto 过滤掉
LORA_TEST = "lora_test_qa_qwen2.5-14b:latest"
import prompt_stack.prompt_bundle as pb                   # noqa: E402
import prompt_stack.prompt_turn as pt                     # noqa: E402


def test_build_takes_temperature_from_conf():
    persona = {"name": "ShenQIngHan-BiaoBai", "text": "你是沈清寒。",
               "params": {"temperature": 0.75},             # 存档里的旧值
               "character_name": "沈清寒", "human_name": "观众朋友",
               "live2d": "mao_pro",
               # 出包要求存档自带会话标识（conf_uid），否则拒绝出包
               "conf_uid": "shengqinghan"}
    voice = os.path.join(panel.INDEX_BLEND, "fake.wav")
    built = {"bundle_id": "pb_test_0001", "fingerprint": "f" * 16,
             "params": {"temperature": 0.3, "num_predict": 120}}

    with _env(persona, voice, built) as build:
        j = panel.pack_build_view({"conf_uid": "shengqinghan",
                                   "persona": "ShenQIngHan-BiaoBai",
                                   "model": "lora_test_qa_qwen2.5-14b:latest",
                                   "voice": voice})

    assert j["ok"] is True, j
    kwargs = build.call_args.kwargs
    assert kwargs["temperature"] == 0.3, f"出包温度应取 conf 0.3，实际 {kwargs['temperature']}"
    assert kwargs["num_predict"] == 120, "没填长度就按常量 120"
    assert j["temperature"] == 0.3
    assert j["archive_temperature"] == 0.75, "存档值要如实带出来做对照"
    assert "conf" in j["temperature_from"]


def test_explicit_zero_temperature_survives():
    """0 是合法温度：别用 `parseFloat(v) || 默认值` 把它吃掉。"""
    persona = {"name": "A", "text": "你是 A。", "params": {"temperature": 0.75},
               "conf_uid": "shengqinghan"}
    voice = os.path.join(panel.INDEX_BLEND, "fake.wav")
    built = {"bundle_id": "pb_test_0002", "fingerprint": "f" * 16,
             "params": {"temperature": 0.0, "num_predict": 200}}

    with _env(persona, voice, built) as build:
        j = panel.pack_build_view({"conf_uid": "shengqinghan", "persona": "A",
                                   "model": "lora_test_qa_qwen2.5-14b:latest", "voice": voice,
                                   "temperature": 0, "num_predict": 200})

    assert j["ok"] is True, j
    assert build.call_args.kwargs["temperature"] == 0.0
    assert build.call_args.kwargs["num_predict"] == 200
    assert j["temperature_from"] == "出包时手填"


def test_out_of_range_rejected():
    persona = {"name": "A", "text": "你是 A。", "params": {}}
    voice = os.path.join(panel.INDEX_BLEND, "fake.wav")
    built = {"bundle_id": "pb", "fingerprint": "f" * 16, "params": {}}

    with _env(persona, voice, built) as build:
        for bad in ({"temperature": 3}, {"temperature": "热"},
                    {"num_predict": 8}, {"num_predict": 999}, {"num_predict": "长"}):
            j = panel.pack_build_view({"conf_uid": "shengqinghan", "persona": "A",
                                       "model": "lora_test_qa_qwen2.5-14b:latest", "voice": voice, **bad})
            assert j["ok"] is False, f"{bad} 应该被拒"
    assert build.call_count == 0, "被拒的请求不该真的出包"


def test_view_flags_stale_temperature():
    items = [{"bundle_id": "pb_old", "params": {"temperature": 0.75, "model": LORA_TEST}},
             {"bundle_id": "pb_new", "params": {"temperature": 0.3, "model": LORA_TEST}},
             {"bundle_id": "pb_none", "params": {"model": LORA_TEST}}]
    vram = {"name": LORA_TEST, "weight_gb": 9.0, "fits": True,
            "note": "9.0G + 13G = 22.0G"}
    with mock.patch.object(pb, "prompt_bundle_list", return_value=items), \
            mock.patch.object(pb, "prompt_bundle_drift", return_value=[]), \
            mock.patch.object(pb, "prompt_bundle_state", return_value={"active": ""}), \
            mock.patch.object(pb, "prompt_bundle_active", return_value=None), \
            mock.patch.object(panel, "live_profile_models", return_value=[LORA_TEST]), \
            mock.patch.object(panel, "model_vram_info", return_value=vram), \
            mock.patch.object(pt, "prompt_conf_read",
                              return_value={"temperature": 0.3, "persona": "",
                                            "model": LORA_TEST}):
        j = panel.pack_view()

    flags = {x["bundle_id"]: x["temperature_off"] for x in j["items"]}
    assert j["temperature_now"] == 0.3
    assert flags == {"pb_old": True, "pb_new": False, "pb_none": False}, flags
    assert j["models"] == [vram], "下拉候选要带体积，界面才判得了显存"
    assert j["vram"]["total_gb"] == panel.VRAM_TOTAL_GB


def test_vram_arithmetic():
    with mock.patch.object(panel, "model_weight_bytes", return_value=19.9e9):
        bad = panel.model_vram_info("deepseek-r1:32b")
    assert bad["weight_gb"] == 19.9 and bad["fits"] is False
    with mock.patch.object(panel, "model_weight_bytes", return_value=9.0e9):
        ok = panel.model_vram_info("qwen2.5:14b")
    assert ok["weight_gb"] == 9.0 and ok["fits"] is True
    with mock.patch.object(panel, "model_weight_bytes", return_value=0):
        unk = panel.model_vram_info("missing:1b")
    assert unk["fits"] is None and unk["weight_gb"] is None


class _env:
    """把出包要读的四个外部来源全换掉，只留被测的取值逻辑。"""

    def __init__(self, persona, voice, built):
        self.persona, self.voice, self.built = persona, voice, built

    def __enter__(self):
        self._patches = [
            mock.patch.object(panel, "persona_for_bundle", return_value=self.persona),
            mock.patch.object(panel, "voice_file", return_value=self.voice),
            mock.patch.object(panel, "model_layer_digests",
                              return_value={"weight": "w" * 16}),
            mock.patch.object(panel, "model_vram_info",
                              return_value={"name": "lora_test_qa_qwen2.5-14b:latest", "weight_gb": 9.0,
                                            "fits": True, "note": ""}),
            mock.patch.object(pt, "prompt_conf_read",
                              return_value={"temperature": 0.3, "persona": "",
                                            "model": "qwen2.5:14b"}),
            mock.patch.object(pb, "prompt_bundle_build", return_value=self.built),
        ]
        for p in self._patches:
            p.start()
        return pb.prompt_bundle_build

    def __exit__(self, *exc):
        for p in self._patches:
            p.stop()
        return False


if __name__ == "__main__":
    for fn in (test_build_takes_temperature_from_conf,
               test_explicit_zero_temperature_survives,
               test_out_of_range_rejected,
               test_view_flags_stale_temperature,
               test_vram_arithmetic):
        fn()
        print(f"PASS {fn.__name__}")
    print("5/5 全过")

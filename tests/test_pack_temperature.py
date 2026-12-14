"""出包时温度跟谁走：**角色存档是源**，conf 是上播时从包同步过去的影子。

## 2026-12-09 改过一次口径（这个文件也跟着改了，记在这里免得下次又踩）

旧口径是「conf 是源，存档只做对照」，因为当时存档 `ShenQIngHan-BiaoBai` 里冻着
`temperature: 0.75`（11-09 调温之前的值），出包读存档会把 0.75 冻进包、开播再写回
conf，线上温度静默回退。

新口径（现行）：**存档的采样参数是唯一真源**，出包不再手填温度，conf 的
`llm.temperature` 只是 `pack_conf_payload` 写过去的影子值。存档已清回 0.3，
旧的回退链路前提消失，所以这个文件改为断言新契约。

## 守的契约

1. 出包温度取**存档**的 `params.temperature`；
2. 存档没配温度 → 拒绝出包并给出可操作提示（不许悄悄用默认值）；
3. `0.0` 是合法温度，不许被 `or 默认值` 吃掉；
4. 超范围（<0 / >2 / 非数字）拒绝；
5. `pack_view` 给老包打 `temperature_off`（包 ≠ 线上）。

    python tests/test_pack_temperature.py
"""

import os
import sys
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import panel
import prompt_stack.prompt_bundle as pb
import prompt_stack.prompt_turn as pt

# 出包只收自己训的模型（lora_ 前缀），原型会被 is_proto 过滤掉
LORA_TEST = "lora_test_qa_qwen2.5-14b:latest"


def test_build_takes_temperature_from_archive():
    """出包温度取存档，且**不读**请求里手填的值（手填通道已废弃）。"""
    persona = {
        "name": "ShenQIngHan-BiaoBai",
        "text": "你是沈清寒。",
        "params": {"temperature": 0.3},
        "character_name": "沈清寒",
        "human_name": "观众朋友",
        "live2d": "mao_pro",
        # 出包要求存档自带会话标识（conf_uid），否则拒绝出包
        "conf_uid": "shengqinghan",
    }
    voice = os.path.join(panel.INDEX_BLEND, "fake.wav")
    built = {
        "bundle_id": "pb_test_0001",
        "fingerprint": "f" * 16,
        "params": {"temperature": 0.3, "num_predict": 120},
    }

    with _env(persona, voice, built) as build:
        j = panel.pack_build_view(
            {
                "conf_uid": "shengqinghan",
                "persona": "ShenQIngHan-BiaoBai",
                "model": "lora_test_qa_qwen2.5-14b:latest",
                "voice": voice,
                "temperature": 1.2,
            }
        )  # 手填值应被忽略

    assert j["ok"] is True, j
    kwargs = build.call_args.kwargs
    assert kwargs["temperature"] == 0.3, (
        f"出包温度应取存档 0.3，实际 {kwargs['temperature']}"
    )
    assert kwargs["num_predict"] == 120, "没填长度就按常量 120"


def test_missing_temperature_rejected():
    """存档没配温度 → 拒绝出包，不许悄悄用默认值。"""
    persona = {
        "name": "A",
        "text": "你是 A。",
        "params": {},
        "conf_uid": "shengqinghan",
    }
    voice = os.path.join(panel.INDEX_BLEND, "fake.wav")
    built = {"bundle_id": "pb", "fingerprint": "f" * 16, "params": {}}

    with _env(persona, voice, built) as build:
        j = panel.pack_build_view(
            {
                "conf_uid": "shengqinghan",
                "persona": "A",
                "model": "lora_test_qa_qwen2.5-14b:latest",
                "voice": voice,
            }
        )
    assert j["ok"] is False
    assert "温度" in j["msg"], j["msg"]
    assert build.call_count == 0, "被拒的请求不该真的出包"


def test_zero_temperature_survives():
    """0 是合法温度：存档里写 0 不能被 `or 默认值` 吃掉。"""
    persona = {
        "name": "A",
        "text": "你是 A。",
        "params": {"temperature": 0.0},
        "conf_uid": "shengqinghan",
    }
    voice = os.path.join(panel.INDEX_BLEND, "fake.wav")
    built = {
        "bundle_id": "pb_test_0002",
        "fingerprint": "f" * 16,
        "params": {"temperature": 0.0, "num_predict": 200},
    }

    with _env(persona, voice, built) as build:
        j = panel.pack_build_view(
            {
                "conf_uid": "shengqinghan",
                "persona": "A",
                "model": "lora_test_qa_qwen2.5-14b:latest",
                "voice": voice,
            }
        )

    assert j["ok"] is True, j
    assert build.call_args.kwargs["temperature"] == 0.0


def test_out_of_range_rejected():
    persona = {"name": "A", "text": "你是 A。", "params": {}}
    voice = os.path.join(panel.INDEX_BLEND, "fake.wav")
    built = {"bundle_id": "pb", "fingerprint": "f" * 16, "params": {}}

    with _env(persona, voice, built) as build:
        for bad in (
            {"temperature": 3},
            {"temperature": "热"},
            {"num_predict": 8},
            {"num_predict": 999},
            {"num_predict": "长"},
        ):
            j = panel.pack_build_view(
                {
                    "conf_uid": "shengqinghan",
                    "persona": "A",
                    "model": "lora_test_qa_qwen2.5-14b:latest",
                    "voice": voice,
                    **bad,
                }
            )
            assert j["ok"] is False, f"{bad} 应该被拒"
    assert build.call_count == 0, "被拒的请求不该真的出包"


def test_view_flags_stale_temperature():
    items = [
        {"bundle_id": "pb_old", "params": {"temperature": 0.75, "model": LORA_TEST}},
        {"bundle_id": "pb_new", "params": {"temperature": 0.3, "model": LORA_TEST}},
        {"bundle_id": "pb_none", "params": {"model": LORA_TEST}},
    ]
    vram = {
        "name": LORA_TEST,
        "weight_gb": 9.0,
        "fits": True,
        "note": "9.0G + 13G = 22.0G",
    }
    with (
        mock.patch.object(pb, "prompt_bundle_list", return_value=items),
        mock.patch.object(pb, "prompt_bundle_drift", return_value=[]),
        mock.patch.object(pb, "prompt_bundle_state", return_value={"active": ""}),
        mock.patch.object(pb, "prompt_bundle_active", return_value=None),
        mock.patch.object(panel, "live_profile_models", return_value=[LORA_TEST]),
        mock.patch.object(panel, "model_vram_info", return_value=vram),
        mock.patch.object(
            pt,
            "prompt_conf_read",
            return_value={"temperature": 0.3, "persona": "", "model": LORA_TEST},
        ),
    ):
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
            mock.patch.object(
                panel, "model_layer_digests", return_value={"weight": "w" * 16}
            ),
            mock.patch.object(
                panel,
                "model_vram_info",
                return_value={
                    "name": "lora_test_qa_qwen2.5-14b:latest",
                    "weight_gb": 9.0,
                    "fits": True,
                    "note": "",
                },
            ),
            mock.patch.object(
                pt,
                "prompt_conf_read",
                return_value={
                    "temperature": 0.3,
                    "persona": "",
                    "model": "qwen2.5:14b",
                },
            ),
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
    for fn in (
        test_build_takes_temperature_from_archive,
        test_missing_temperature_rejected,
        test_zero_temperature_survives,
        test_out_of_range_rejected,
        test_view_flags_stale_temperature,
        test_vram_arithmetic,
    ):
        fn()
        print(f"PASS {fn.__name__}")
    print("6/6 全过")

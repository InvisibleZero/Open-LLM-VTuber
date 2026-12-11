# -*- coding: utf-8 -*-
"""panel 模型域纯工具（训练产物前缀识别 / 原型过滤）特征测试。

先对迁移前的 panel 入口跑通这一组，再把实现搬到
console/services/model_service.py；迁移后同一个 panel 入口必须给出相同结果，
证明常量、边界行为和返回类型没有变化。

这里只处理模型名字符串，创建的文件都落在 tmp_path，
不读取真实模型目录、不联网、不启动服务。
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import panel  # noqa: E402


# ---------------------------------------------------------------- panel 入口特征测试
# 迁移前后跑同一组，作为兼容契约。

def test_trained_prefix_constant():
    assert panel.TRAINED_PREFIX == ("lora_",)


@pytest.mark.parametrize(
    "name",
    [
        "lora_",
        "lora_mili_lib_qwen",
        "LORA_ABC",          # 大小写不敏感
        "LoRa_X",           # 混合大小写
    ],
)
def test_is_proto_trained_names(name):
    assert panel.is_proto(name) is False


@pytest.mark.parametrize(
    "name",
    [
        None,               # 缺失模型名按原型处理
        "",                 # 空串按原型处理
        "qwen2.5:7b",
        "deepseek-r1:32b",
        "llama3",
        "xlora_x",          # 前缀不在开头
        " lora_leadspace",  # 前导空格不做 strip，按原型
        "mili_lora_x",      # lora_ 不在开头
    ],
)
def test_is_proto_proto_names(name):
    assert panel.is_proto(name) is True


def test_is_proto_returns_real_bool():
    assert isinstance(panel.is_proto("lora_a"), bool)
    assert isinstance(panel.is_proto(None), bool)


def test_proto_flags_empty_list():
    assert panel.proto_flags([]) == []


def test_proto_flags_mixed_preserves_order_and_values():
    models = ["lora_a", "qwen2.5:7b", "lora_b", "deepseek-r1:32b", None, ""]
    assert panel.proto_flags(models) == ["qwen2.5:7b", "deepseek-r1:32b", None, ""]


def test_proto_flags_all_proto():
    models = ["qwen2.5:7b", "deepseek-r1:32b", "llama3"]
    assert panel.proto_flags(models) == models


def test_proto_flags_all_trained():
    models = ["lora_a", "LORA_B", "lora_c"]
    assert panel.proto_flags(models) == []


def test_proto_flags_does_not_mutate_input():
    models = ["lora_a", "qwen2.5:7b"]
    original = list(models)
    panel.proto_flags(models)
    assert models == original


def test_pure_functions_ignore_filesystem(tmp_path):
    """判定只看传入名字，tmp_path 下同名目录不参与计算。"""
    (tmp_path / "lora_on_disk").mkdir()
    (tmp_path / "qwen_on_disk").mkdir()
    models = ["qwen_on_disk", "lora_on_disk"]
    assert panel.proto_flags(models) == ["qwen_on_disk"]
    assert panel.is_proto("lora_on_disk") is False
    assert panel.is_proto("qwen_on_disk") is True


# ---------------------------------------------------------------- 服务层独立测试
# 迁移前模块不存在则跳过；迁移后这些用例转为通过。

def test_service_module_matches_panel_entry():
    pytest.importorskip("open_llm_vtuber.console.services.model_service")
    from open_llm_vtuber.console.services import model_service

    assert model_service.TRAINED_PREFIX == panel.TRAINED_PREFIX
    for name in ("", None, "lora_a", "LORA_B", "qwen2.5:7b", "xlora_x",
                 " lora_leadspace"):
        assert model_service.is_proto(name) == panel.is_proto(name)
    sample = ["lora_a", "qwen2.5:7b", "lora_b", None, ""]
    assert model_service.proto_flags(sample) == panel.proto_flags(sample)


# ---------------------------------------------------------------- 薄包装兼容回归
# 拆分前 panel.is_proto 每次读取 panel.TRAINED_PREFIX，panel.proto_flags 每次调用
# panel.is_proto；这两个替换点必须继续生效，不能被服务层内部符号绕过。

def test_panel_is_proto_reads_current_trained_prefix(monkeypatch):
    monkeypatch.setattr(panel, "TRAINED_PREFIX", ("trained_",))
    assert panel.is_proto("trained_x") is False
    assert panel.is_proto("lora_x") is True


def test_panel_proto_flags_uses_patched_is_proto(monkeypatch):
    seen = []

    def fake_is_proto(name):
        seen.append(name)
        return name == "keep"

    monkeypatch.setattr(panel, "is_proto", fake_is_proto)
    models = ["keep", "drop", None]
    assert panel.proto_flags(models) == ["keep"]
    assert seen == models

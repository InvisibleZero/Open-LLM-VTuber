# -*- coding: utf-8 -*-
"""panel 训练前置纯逻辑（基座标签 / 权重体检 / 候选列表 / 档案段 / 参数行 / 可执行文件）特征测试。

先对旧 panel 入口跑通，再迁移到 console 训练前置服务；同一批用例保持通过，
证明返回值、错误文字、排序与缓存行为没有变化。

所有模型目录都落在 tmp_path 的假结构上，不读真实权重，不启动训练、服务或实播。
"""

import inspect
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import panel  # noqa: E402


@pytest.fixture(autouse=True)
def fresh_base_cache(monkeypatch):
    """每个用例一份空缓存，避免用例之间互相命中。"""
    monkeypatch.setattr(panel, "_TRAIN_BASE_CACHE",
                        {"sig": None, "at": 0.0, "items": []})


@pytest.fixture
def hf(tmp_path, monkeypatch):
    """把 HF_DIR / HF_BASE 指到临时目录。"""
    d = tmp_path / "hf"
    d.mkdir()
    monkeypatch.setattr(panel, "HF_DIR", str(d))
    monkeypatch.setattr(panel, "HF_BASE", str(d / "Qwen2.5-7B-Instruct"))
    return d


def _write(path, data=b"x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _model_dir(root, name, *, weights=True):
    d = root / name
    d.mkdir()
    (d / "config.json").write_bytes(b"{}")
    if weights:
        (d / "model.safetensors").write_bytes(b"0")
    return d


# ---------------------------------------------------------------- base_tag

@pytest.mark.parametrize("path,expect", [
    (r"E:\_AI\Models\LLM\hf\Qwen2.5-7B-Instruct", "qwen2.5-7b"),
    (r"E:\x\Qwen2.5-7B-Instruct-abliterated-v2", "qwen2.5-7b-abliterated-v2"),
    ("Qwen2.5-7B-Instruct/", "qwen2.5-7b"),
    ("Qwen2.5-7B-Instruct\\", "qwen2.5-7b"),
    ("chat", "base"),
    ("", "base"),
    ("Mili Base Model", "mili-model"),
    ("Some_Chat-Model v2", "some-model-v2"),
])
def test_base_tag_contract(path, expect):
    assert panel.base_tag(path) == expect


# ---------------------------------------------------------------- train_base_check

def test_train_base_check_missing_config(tmp_path):
    assert panel.train_base_check(str(tmp_path / "nope")) == (False, "没有 config.json", 0)


def test_train_base_check_config_without_weights(tmp_path):
    d = tmp_path / "m"
    _write(d / "config.json", b"{}")
    assert panel.train_base_check(str(d)) == (False, "没有权重文件", 0)


def test_train_base_check_safetensors_without_index(tmp_path):
    d = tmp_path / "m"
    _write(d / "config.json", b"0123456789")
    _write(d / "model-00001-of-00002.safetensors", b"01234567890123456789")
    _write(d / "nested" / "notes.txt", b"abcde")
    ready, reason, size = panel.train_base_check(str(d))
    assert ready is True
    assert reason == ""
    assert size == 10 + 20 + 5


def test_train_base_check_pytorch_bin_fallback(tmp_path):
    d = tmp_path / "m"
    _write(d / "config.json", b"{}")
    _write(d / "pytorch_model-00001-of-00002.bin", b"0")
    assert panel.train_base_check(str(d)) == (True, "", 3)


def test_train_base_check_index_all_shards_present(tmp_path):
    d = tmp_path / "m"
    _write(d / "config.json", b"0123456789")
    idx = _write(d / "model.safetensors.index.json", json.dumps(
        {"weight_map": {"a": "s1.safetensors", "b": "s2.safetensors"}}).encode())
    _write(d / "s1.safetensors", b"12345")
    _write(d / "s2.safetensors", b"12345")
    ready, reason, size = panel.train_base_check(str(d))
    assert ready is True and reason == ""
    assert size == 10 + len(idx.read_bytes()) + 10


def test_train_base_check_index_reports_missing_shards(tmp_path):
    d = tmp_path / "m"
    _write(d / "config.json", b"{}")
    _write(d / "model.safetensors.index.json", json.dumps(
        {"weight_map": {"a": "s1.safetensors", "b": "s2.safetensors"}}).encode())
    _write(d / "s1.safetensors", b"1")
    assert panel.train_base_check(str(d)) == (False, "还缺 1 个分片（没下完）", 0)


def test_train_base_check_broken_index(tmp_path):
    d = tmp_path / "m"
    _write(d / "config.json", b"{}")
    _write(d / "model.safetensors.index.json", b"{not json")
    assert panel.train_base_check(str(d)) == (False, "分片清单读不出来", 0)


def test_train_base_check_empty_index_falls_through_to_listdir(tmp_path):
    d = tmp_path / "m"
    _write(d / "config.json", b"{}")
    _write(d / "model.safetensors.index.json", b"{}")
    assert panel.train_base_check(str(d)) == (False, "没有权重文件", 0)


# ---------------------------------------------------------------- train_base_list

def test_train_base_list_missing_hf_dir(hf, monkeypatch):
    monkeypatch.setattr(panel, "HF_DIR", str(hf / "missing"))
    assert panel.train_base_list() == []


def test_train_base_list_non_directory_hf_dir(hf, monkeypatch):
    f = hf / "hf-is-a-file"
    f.write_bytes(b"x")
    monkeypatch.setattr(panel, "HF_DIR", str(f))
    assert panel.train_base_list() == []


def test_train_base_list_filters_sorts_and_defaults(hf):
    _model_dir(hf, "Qwen2.5-7B-Instruct")
    _model_dir(hf, "A-ready")
    _model_dir(hf, "Z-half", weights=False)
    (hf / "not-a-model").mkdir()

    items = panel.train_base_list()
    assert [x["name"] for x in items] == ["Qwen2.5-7B-Instruct", "A-ready", "Z-half"]
    assert [x["ready"] for x in items] == [True, True, False]
    assert [x["default"] for x in items] == [True, False, False]
    assert items[0]["tag"] == "qwen2.5-7b"
    assert items[2]["reason"] == "没有权重文件"
    assert set(items[0]) == {"name", "path", "tag", "ready", "reason", "size_gb", "default"}
    assert items[0]["size_gb"] == 0.0


def test_train_base_list_cache_hit_returns_same_object(hf):
    _model_dir(hf, "Qwen2.5-7B-Instruct")
    first = panel.train_base_list()
    second = panel.train_base_list()
    assert second is first


def test_train_base_list_cache_invalidated_by_new_candidate(hf):
    _model_dir(hf, "Qwen2.5-7B-Instruct")
    first = panel.train_base_list()
    _model_dir(hf, "B-ready")
    second = panel.train_base_list()
    assert second is not first
    assert [x["name"] for x in second] == ["Qwen2.5-7B-Instruct", "B-ready"]


def test_train_base_list_uses_panel_replacement_points(hf, monkeypatch):
    (hf / "whatever").mkdir()
    monkeypatch.setattr(panel, "train_base_check", lambda p: (True, "", 1536 * 1024 ** 2))
    monkeypatch.setattr(panel, "base_tag", lambda p: "tag-x")
    items = panel.train_base_list()
    assert items[0]["tag"] == "tag-x"
    assert items[0]["size_gb"] == 1.5
    assert items[0]["ready"] is True


# ---------------------------------------------------------------- slug_parts / online_persona

@pytest.mark.parametrize("model,expect", [
    ("lora_init_base-v2_qwen2.5-7b:latest", ("qwen2.5-7b", "init", "base-v2")),
    ("lora_init_base-v2_mili_lib_qwen2.5-7b", ("qwen2.5-7b", "init", "base-v2_mili_lib")),
    ("lora_a_b_c_d", ("d", "a", "b_c")),
    ("mili_qwen2.5-7b", None),
    ("lora_x_y", None),
    ("", None),
    (None, None),
])
def test_slug_parts_contract(model, expect):
    assert panel.slug_parts(model) == expect


def _conf_with_model(model):
    return {"character_config": {"agent_config": {"llm_configs": {
        "ollama_llm": {"model": model}}}}}


def test_online_persona_reads_profile_segment(monkeypatch):
    monkeypatch.setattr(panel, "load_conf",
                        lambda: _conf_with_model("lora_init_base-v2_qwen2.5-7b:latest"))
    assert panel.online_persona() == "init"


def test_online_persona_empty_for_prototype_model(monkeypatch):
    monkeypatch.setattr(panel, "load_conf", lambda: _conf_with_model("qwen2.5:7b"))
    assert panel.online_persona() == ""


def test_online_persona_empty_without_model(monkeypatch):
    monkeypatch.setattr(panel, "load_conf", lambda: {})
    assert panel.online_persona() == ""


def test_online_persona_uses_panel_slug_parts_replacement(monkeypatch):
    monkeypatch.setattr(panel, "load_conf", lambda: {})
    monkeypatch.setattr(panel, "slug_parts",
                        lambda m: ("base-tag", "persona-x", "lib-y"))
    assert panel.online_persona() == "persona-x"


# ---------------------------------------------------------------- mf_lines

def test_mf_lines_orders_num_params_then_extras():
    got = panel.mf_lines({
        "temperature": 0.8, "top_p": 0.9, "repeat_penalty": 1.2,
        "x": 0, "y": "", "z": None, "w": 5,
    })
    assert got.splitlines() == [
        "PARAMETER temperature 0.8",
        "PARAMETER top_p 0.9",
        "PARAMETER repeat_penalty 1.2",
        "PARAMETER x 0",
        "PARAMETER w 5",
    ]


@pytest.mark.parametrize("params", [None, {}, {"y": "", "z": None}])
def test_mf_lines_empty_result(params):
    assert panel.mf_lines(params) == ""


def test_mf_lines_uses_panel_num_params_order(monkeypatch):
    monkeypatch.setattr(panel, "NUM_PARAMS", ["top_p", "temperature"])
    assert panel.mf_lines({"temperature": 1, "top_p": 2}) == (
        "PARAMETER top_p 2\nPARAMETER temperature 1")


# ---------------------------------------------------------------- _exe_ok

def test_exe_ok_absolute_file(tmp_path):
    exe = tmp_path / "ollama.exe"
    exe.write_bytes(b"x")
    assert panel._exe_ok(str(exe)) is True


def test_exe_ok_absolute_directory_is_not_a_file(tmp_path):
    assert panel._exe_ok(str(tmp_path)) is False


def test_exe_ok_absolute_missing(tmp_path):
    assert panel._exe_ok(str(tmp_path / "missing.exe")) is False


def test_exe_ok_relative_name_not_on_path():
    assert panel._exe_ok("definitely-not-a-real-exe-xyz") is False


# ---------------------------------------------------------------- 签名与替换点

def test_panel_entry_signatures_are_unchanged():
    assert list(inspect.signature(panel.base_tag).parameters) == ["path"]
    assert list(inspect.signature(panel.train_base_check).parameters) == ["path"]
    assert list(inspect.signature(panel.train_base_list).parameters) == []
    assert list(inspect.signature(panel.online_persona).parameters) == []
    assert list(inspect.signature(panel.slug_parts).parameters) == ["model"]
    assert list(inspect.signature(panel.mf_lines).parameters) == ["params"]
    assert list(inspect.signature(panel._exe_ok).parameters) == ["path"]


# ---------------------------------------------------------------- 训练前置服务独立测试

SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from open_llm_vtuber.console.services import train_preflight_service  # noqa: E402


def test_service_imports_without_panel_or_panel_events():
    code = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "import open_llm_vtuber.console.services.train_preflight_service as m\n"
        "assert 'panel' not in sys.modules, 'service 反向导入了 panel'\n"
        "assert 'panel_events' not in sys.modules, 'service 反向导入了 panel_events'\n"
        "assert m.base_tag('Qwen2.5-7B-Instruct') == 'qwen2.5-7b'\n"
    ) % str(SRC)
    subprocess.run([sys.executable, "-c", code], cwd=str(ROOT),
                   check=True, capture_output=True, text=True)


def test_service_base_tag_and_slug_parts():
    assert train_preflight_service.base_tag("Qwen2.5-7B-Instruct") == "qwen2.5-7b"
    assert train_preflight_service.slug_parts(
        "lora_init_base-v2_qwen2.5-7b:latest") == ("qwen2.5-7b", "init", "base-v2")


def test_service_slug_parts_accepts_injected_prefix():
    assert train_preflight_service.slug_parts(
        "adapter_x_y_z", trained_prefix=("adapter_",)) == ("z", "x", "y")


def test_service_online_persona_accepts_injected_parser():
    assert train_preflight_service.online_persona(
        "anything", parse=lambda m: ("b", "p", "l")) == "p"
    assert train_preflight_service.online_persona(
        "lora_init_base-v2_qwen2.5-7b") == "init"


def test_service_train_base_check_on_fake_model_dir(tmp_path):
    d = tmp_path / "m"
    _write(d / "config.json", b"{}")
    _write(d / "model.safetensors.index.json", json.dumps(
        {"weight_map": {"a": "s1.safetensors"}}).encode())
    _write(d / "s1.safetensors", b"1")
    assert train_preflight_service.train_base_check(str(d))[0] is True
    assert train_preflight_service.train_base_check(str(tmp_path / "nope")) == (
        False, "没有 config.json", 0)


def test_service_train_base_list_with_injected_state(tmp_path):
    hf = tmp_path / "hf"
    hf.mkdir()
    _model_dir(hf, "Qwen2.5-7B-Instruct")
    _model_dir(hf, "A-ready")
    cache = {"sig": None, "at": 0.0, "items": []}
    base = str(hf / "Qwen2.5-7B-Instruct")

    first = train_preflight_service.train_base_list(
        str(hf), base, check=train_preflight_service.train_base_check,
        cache=cache, now=lambda: 1000.0)
    assert [x["name"] for x in first] == ["Qwen2.5-7B-Instruct", "A-ready"]
    assert first[0]["default"] is True

    assert train_preflight_service.train_base_list(
        str(hf), base, check=lambda p: (True, "", 0),
        cache=cache, now=lambda: 1001.0) is first

    # 61 秒后同签名也过期，必须重算
    again = train_preflight_service.train_base_list(
        str(hf), base, check=train_preflight_service.train_base_check,
        cache=cache, now=lambda: 1061.0)
    assert again is not first


def test_service_mf_lines_and_exe_ok(tmp_path):
    assert train_preflight_service.mf_lines(
        {"temperature": 0.8, "x": 1}) == (
            "PARAMETER temperature 0.8\nPARAMETER x 1")
    exe = tmp_path / "tool.exe"
    exe.write_bytes(b"x")
    assert train_preflight_service.exe_ok(str(exe)) is True
    assert train_preflight_service.exe_ok("definitely-not-a-real-exe-xyz") is False

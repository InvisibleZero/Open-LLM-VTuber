# -*- coding: utf-8 -*-
"""panel 人设域（提示词拆分/拼接 + 两套 JSON 存档库）特征测试。

先对旧 panel 跑通，再迁移到 console 人设服务；同一批用例保持通过，
证明纯函数、默认值、迁移行为与错误文字没有变化。

所有读写都落到 tmp_path，真实 persona_lib.json / train_lib.json 一律不碰。
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import panel  # noqa: E402


@pytest.fixture
def libs(tmp_path, monkeypatch):
    """把两套存档库指到临时目录。"""
    persona = tmp_path / "persona_lib.json"
    train = tmp_path / "train_lib.json"
    monkeypatch.setattr(panel, "PERSONA_LIB", str(persona))
    monkeypatch.setattr(panel, "TRAIN_LIB", str(train))
    return persona, train


# ---------------------------------------------------------------- 纯文本函数

def test_split_persona_plain_text():
    assert panel.split_persona("你是一名 VTuber。") == ("你是一名 VTuber。", None)


def test_split_persona_with_online_style_block():
    text = "人设正文\n\n### >>> ONLINE-STYLE >>>\n只说中文。\n### <<< ONLINE-STYLE <<<\n"
    assert panel.split_persona(text) == ("人设正文", "只说中文。")


def test_split_persona_legacy_mili_style_block():
    text = "人设正文\n\n### >>> MILI-STYLE >>>\n老格式约束。\n### <<< MILI-STYLE <<<\n"
    assert panel.split_persona(text) == ("人设正文", "老格式约束。")


@pytest.mark.parametrize("empty", ["", None])
def test_split_persona_empty_input(empty):
    assert panel.split_persona(empty) == ("", None)


def test_join_persona_adds_sentinel_block():
    got = panel.join_persona("人设正文", "只说中文。")
    assert got.startswith("人设正文\n\n") and "ONLINE-STYLE" in got
    assert panel.split_persona(got) == ("人设正文", "只说中文。")


@pytest.mark.parametrize("style", ["", None])
def test_join_persona_without_style_returns_persona(style):
    assert panel.join_persona("人设正文", style) == "人设正文"


def test_join_persona_is_idempotent_when_persona_has_block():
    once = panel.join_persona("人设正文", "只说中文。")
    twice = panel.join_persona(once, "只说中文。")
    assert twice.count("ONLINE-STYLE") == 2  # 一对哨兵，不嵌套
    assert panel.split_persona(twice) == ("人设正文", "只说中文。")


def test_merge_prompt_joins_two_parts_without_sentinel():
    got = panel.merge_prompt("人设正文", "只说中文。")
    assert got == "人设正文\n\n只说中文。"
    assert "ONLINE-STYLE" not in got


@pytest.mark.parametrize("persona,style,expect", [
    ("人设正文", "", "人设正文"),
    ("", "只说中文。", "只说中文。"),
    ("", None, ""),
    (None, None, ""),
])
def test_merge_prompt_skips_empty_parts(persona, style, expect):
    assert panel.merge_prompt(persona, style) == expect


# ---------------------------------------------------------------- JSON 库读写

def test_persona_lib_missing_file_returns_migrated_empty_lib(libs):
    persona, _ = libs
    data = panel.persona_lib()
    assert data == {"version": 8, "items": []}
    # 旧行为：读到缺省 v7 时会走 v8 迁移并把库落盘
    assert json.loads(persona.read_text(encoding="utf-8")) == data


def test_train_lib_missing_file_returns_default(libs):
    train, _ = libs
    assert panel.train_lib() == {"version": 1, "items": []}
    assert not train.exists()


def test_persona_write_then_read_roundtrip(libs):
    persona, _ = libs
    data = {"version": 8, "items": [{"name": "A", "system_prompt": "你好"}]}
    panel.persona_write(data)
    assert panel.persona_lib() == data
    assert json.loads(persona.read_text(encoding="utf-8"))["items"][0]["name"] == "A"


def test_train_write_then_read_roundtrip(libs):
    _, train = libs
    data = {"version": 1, "items": [{"name": "T", "train_prompt": "训练"}]}
    panel.train_write(data)
    assert panel.train_lib() == data
    assert json.loads(train.read_text(encoding="utf-8"))["items"][0]["name"] == "T"


def test_persona_write_is_not_plain_overwrite(libs):
    """写库走 tmp + os.replace，不留 .tmp 残片。"""
    persona, _ = libs
    panel.persona_write({"version": 8, "items": []})
    assert not Path(str(persona) + ".tmp").exists()


# ---------------------------------------------------------------- 版本迁移

def test_migrate_v7_merges_style_into_prompt(libs):
    persona, _ = libs
    old = {"version": 7, "items": [
        {"name": "A", "system_prompt": "人设", "style_system": "约束"},
        {"name": "B", "system_prompt": "没有人设", "style_system": ""},
    ]}
    persona.write_text(json.dumps(old, ensure_ascii=False), encoding="utf-8")
    data = panel.persona_lib()
    assert data["version"] == 8
    assert "style_system" not in data["items"][0]
    assert data["items"][0]["system_prompt"] == "人设\n\n约束\n"
    assert data["items"][1] == {"name": "B", "system_prompt": "没有人设"}
    # 迁移结果已落盘
    assert json.loads(persona.read_text(encoding="utf-8"))["version"] == 8


def test_migrate_v6_drops_model_and_merges_style(libs):
    persona, _ = libs
    old = {"version": 6, "items": [
        {"name": "A", "system_prompt": "人设", "style_system": "约束",
         "llm_model": "qwen:7b", "params": {"temperature": 0.5}},
    ]}
    persona.write_text(json.dumps(old, ensure_ascii=False), encoding="utf-8")
    data = panel.persona_lib()
    assert data["version"] == 8
    assert "llm_model" not in data["items"][0]
    assert data["items"][0]["system_prompt"] == "人设\n\n约束\n"
    # params 是运行层，v6 起归角色存档，迁移不删
    assert data["items"][0]["params"] == {"temperature": 0.5}


def test_migrate_v5_copies_style_and_params_from_train(libs):
    persona, train = libs
    persona.write_text(json.dumps({"version": 5, "items": [
        {"name": "A", "system_prompt": "人设"}]}, ensure_ascii=False), encoding="utf-8")
    train.write_text(json.dumps({"version": 1, "items": [
        {"name": "a", "train_prompt": "训练", "style_system": "老约束",
         "params": {"temperature": 0.7}}]}, ensure_ascii=False), encoding="utf-8")
    # v5 只走到 v7：从同名训练档案抄来 style/params，训练档案里的 params 被摘走
    data = panel.persona_lib()
    item = data["items"][0]
    assert data["version"] == 7
    assert item["style_system"] == "老约束"
    assert item["params"] == {"temperature": 0.7}
    tdata = json.loads(train.read_text(encoding="utf-8"))
    assert "params" not in tdata["items"][0]
    # 再读一次由 v7 升到 v8，约束并进提示词
    data = panel.persona_lib()
    assert data["version"] == 8
    assert "style_system" not in data["items"][0]
    assert data["items"][0]["system_prompt"] == "人设\n\n老约束\n"


def test_migrate_v4_splits_train_layer_and_keeps_existing(libs, monkeypatch):
    persona, train = libs
    persona.write_text(json.dumps({"version": 4, "items": [
        {"name": "A", "prompt": "旧人设", "train_prompt": "训练A",
         "style_system": "约束A", "params": {"top_p": 0.9}},
        {"name": "B", "system_prompt": "人设B"},
    ]}, ensure_ascii=False), encoding="utf-8")
    # 同名训练档案已存在：不能覆盖
    train.write_text(json.dumps({"version": 1, "items": [
        {"name": "a", "train_prompt": "用户改过的训练A"}]}, ensure_ascii=False),
        encoding="utf-8")
    monkeypatch.setattr(panel, "load_conf", lambda: {})
    data = panel.persona_lib()
    names = {x["name"]: x for x in data["items"]}
    assert data["version"] == 8
    # 同名训练档案已存在时，它的约束没有回填，提示词保持原样
    assert names["A"]["system_prompt"] == "旧人设"
    assert "prompt" not in names["A"]
    tdata = json.loads(train.read_text(encoding="utf-8"))
    by_name = {x["name"]: x for x in tdata["items"]}
    assert by_name["a"]["train_prompt"] == "用户改过的训练A"  # 同名不覆盖
    assert by_name["B"]["train_prompt"] == "人设B"             # 缺的补进去


# ---------------------------------------------------------------- 兼容替换点

def test_panel_persona_lib_patch_point_still_used(libs, monkeypatch):
    """外部 monkeypatch panel.persona_lib 后，panel 内部调用仍走补丁。"""
    persona, _ = libs
    persona.write_text(json.dumps({"version": 8, "items": []}), encoding="utf-8")
    sentinel = {"version": 8, "items": [{"name": "patched"}]}
    monkeypatch.setattr(panel, "persona_lib", lambda: sentinel)
    assert panel.persona_ensure() is sentinel


def test_panel_migration_uses_patched_train_accessors(libs, monkeypatch):
    """迁移里的跨库读写按调用时取 panel.train_lib / panel.train_write。"""
    persona, _ = libs
    persona.write_text(json.dumps({"version": 5, "items": [
        {"name": "A", "system_prompt": "人设"}]}, ensure_ascii=False), encoding="utf-8")
    written = {}
    monkeypatch.setattr(panel, "train_lib", lambda: {"version": 1, "items": [
        {"name": "A", "style_system": "约束", "params": {"t": 0.5}}]})
    monkeypatch.setattr(panel, "train_write", lambda data: written.setdefault("data", data))
    data = panel.persona_lib()
    assert data["version"] == 7
    assert data["items"][0]["style_system"] == "约束"
    assert "params" not in written["data"]["items"][0]


# ---------------------------------------------------------------- 人设服务独立测试

SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from open_llm_vtuber.console.services import persona_service  # noqa: E402


def test_service_imports_without_panel_or_panel_events():
    code = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "import open_llm_vtuber.console.services.persona_service as m\n"
        "assert 'panel' not in sys.modules, 'service 反向导入了 panel'\n"
        "assert 'panel_events' not in sys.modules, 'service 反向导入了 panel_events'\n"
        "assert m.STYLE_RE and m.split_persona('x') == ('x', None)\n"
    ) % str(SRC)
    subprocess.run([sys.executable, "-c", code], cwd=str(ROOT),
                   check=True, capture_output=True, text=True)


def test_service_text_helpers_are_self_contained():
    assert persona_service.split_persona("") == ("", None)
    assert persona_service.merge_prompt("A", "") == "A"
    joined = persona_service.join_persona("A", "B")
    assert persona_service.split_persona(joined) == ("A", "B")


def test_service_persona_lib_missing_uses_v7_then_writes_v8(tmp_path):
    p = tmp_path / "persona_lib.json"
    t = tmp_path / "train_lib.json"
    data = persona_service.persona_lib(str(p), train_path=str(t))
    assert data == {"version": 8, "items": []}
    assert json.loads(p.read_text(encoding="utf-8")) == data
    assert not t.exists()


def test_service_train_lib_missing_and_roundtrip(tmp_path):
    t = tmp_path / "train_lib.json"
    assert persona_service.train_lib(str(t)) == {"version": 1, "items": []}
    assert not t.exists()
    payload = {"version": 1, "items": [{"name": "T"}]}
    persona_service.train_write(str(t), payload)
    assert persona_service.train_lib(str(t)) == payload


def test_service_migrates_v7_and_v8_without_panel(tmp_path):
    p = tmp_path / "persona_lib.json"
    t = tmp_path / "train_lib.json"
    p.write_text(json.dumps({"version": 7, "items": [
        {"name": "A", "system_prompt": "人设", "style_system": "约束"}]},
        ensure_ascii=False), encoding="utf-8")
    data = persona_service.persona_lib(str(p), train_path=str(t))
    assert data["version"] == 8
    assert data["items"][0]["system_prompt"] == "人设\n\n约束\n"
    assert "style_system" not in data["items"][0]


def test_service_v5_uses_injected_train_accessors(tmp_path):
    p = tmp_path / "persona_lib.json"
    p.write_text(json.dumps({"version": 5, "items": [
        {"name": "A", "system_prompt": "人设"}]}, ensure_ascii=False), encoding="utf-8")
    written = {}
    data = persona_service.persona_lib(
        str(p), train_path=str(tmp_path / "unused.json"),
        read_train=lambda: {"version": 1, "items": [
            {"name": "A", "style_system": "约束", "params": {"t": 0.5}}]},
        write_train=lambda d: written.setdefault("data", d))
    assert data["version"] == 7
    assert data["items"][0]["style_system"] == "约束"
    assert "params" not in written["data"]["items"][0]


def test_service_v1_migration_uses_injected_snapshot(tmp_path):
    p = tmp_path / "persona_lib.json"
    t = tmp_path / "train_lib.json"
    p.write_text(json.dumps({"version": 1, "items": [
        {"name": "A", "prompt": "老人设"}]}, ensure_ascii=False), encoding="utf-8")
    data = persona_service.persona_lib(
        str(p), train_path=str(t),
        snapshot=lambda: {"live2d": "mili", "system_prompt": "",
                          "character_name": "", "human_name": ""})
    assert data["version"] == 8
    assert data["items"][0]["live2d"] == "mili"
    assert data["items"][0]["system_prompt"] == "老人设"
    assert json.loads(t.read_text(encoding="utf-8"))["items"][0]["name"] == "A"


def test_service_malformed_lib_falls_back_and_logs(tmp_path):
    p = tmp_path / "persona_lib.json"
    p.write_text("{bad json", encoding="utf-8")
    logs = []
    data = persona_service.persona_lib(
        str(p), train_path=str(tmp_path / "train_lib.json"),
        log=lambda text, tag: logs.append((text, tag)))
    assert data == {"version": 8, "items": []}
    assert logs and logs[0][1] == "error"
    assert "persona_lib.json 读取失败，按空库处理" in logs[0][0]


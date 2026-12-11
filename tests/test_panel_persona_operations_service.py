# -*- coding: utf-8 -*-
"""panel 人设域业务层（列表 / 保存 / 读取 / 删除 / 同步）特征测试。

先把旧 panel 这组入口的行为钉住并跑基线，再迁到
console/services/persona_operations_service.py；迁移后同一批 panel 用例
必须逐条给出同样结果，证明：

- 名字整形 / 校验的错误文字与边界不变；
- 角色快照只看运行层，输出约束并回提示词，模型不参与；
- persona_ensure 仍是「库文件已存在就原样返回」，初始化只写角色库；
- persona_list / train_list 的字段、排序、active 去重、online 判定不变；
- persona_save 只收运行层：同名字段缺省保留原值，params 传 dict 才整体替换，
  旧前端 style_system 仍并进提示词，conf_uid 校验与保留不变；
- train_save 只收训练层，覆盖时保留原名，空值判断不变；
- train_sync 只写实际变化的字段，未变时不落盘；
- persona_delete 只在 active 且未 force 时拒绝，错误 / 成功文案不变；
- 新服务不 import panel / panel_events，panel 仍可正常导入。

所有读写都落到 tmp_path；两套存档库、conf 快照、在线档案、参数规范化、
日志与写库都是假件。不启动面板、不读真实 conf、不碰真实存档、不训练、不实播。
"""

import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import panel  # noqa: E402

SERVICE_PATH = (ROOT / "src" / "open_llm_vtuber" / "console" / "services"
                / "persona_operations_service.py")
SERVICE_SKIP = pytest.mark.skipif(
    not SERVICE_PATH.exists(), reason="persona operations service not migrated yet")

try:
    from open_llm_vtuber.console.services import persona_operations_service
except Exception:  # pragma: no cover - 迁移前基线跑
    persona_operations_service = None


@pytest.fixture
def libs(tmp_path, monkeypatch):
    """把两套存档库指到临时目录，真实存档一律不碰。"""
    persona = tmp_path / "persona_lib.json"
    train = tmp_path / "train_lib.json"
    monkeypatch.setattr(panel, "PERSONA_LIB", str(persona))
    monkeypatch.setattr(panel, "TRAIN_LIB", str(train))
    return persona, train


@pytest.fixture
def logs(monkeypatch):
    out = []
    monkeypatch.setattr(panel, "log", lambda text, tag="panel": out.append((text, tag)))
    return out


def _rec_write(monkeypatch, name="persona_write"):
    written = []
    monkeypatch.setattr(panel, name, lambda data: written.append(data))
    return written


# ---------------------------------------------------------------- 名字整形 / 校验


def test_lib_name_clean_collapses_whitespace_and_trims():
    assert panel.lib_name_clean("  Mili \n v2  ") == "Mili v2"
    assert panel.lib_name_clean(None) == ""
    assert panel.lib_name_clean("") == ""


def test_name_norm_turns_spaces_into_one_hyphen_and_strips():
    assert panel._name_norm("init v2") == "init-v2"
    assert panel._name_norm("  --a__  ") == "a"
    assert panel._name_norm(None) == ""


def test_name_check_accepts_ascii_name():
    assert panel._name_check("Mili_v2") is None
    assert panel._name_check("1abc") is None
    assert panel._name_check("x" * 32) is None


@pytest.mark.parametrize("bad", ["", "中文", "-abc", ".abc", "x" * 33])
def test_name_check_rejects_bad_names_with_exact_message(bad):
    assert panel._name_check(bad, "角色存档名") == (
        "角色存档名只能用 字母 / 数字 / . _ -，32 字以内，且不能以符号开头。"
        "模型名会原样用它，Ollama 不接受中文；中文说明请写「备注」。")


def test_name_check_default_label_is_archive_name():
    assert panel._name_check("中文") == (
        "档案名只能用 字母 / 数字 / . _ -，32 字以内，且不能以符号开头。"
        "模型名会原样用它，Ollama 不接受中文；中文说明请写「备注」。")


# ---------------------------------------------------------------- 快照 / 参数


def _conf(persona_prompt="人设", character_name="米莉", human_name="我", live2d="mili"):
    return {"character_config": {
        "persona_prompt": persona_prompt,
        "character_name": character_name,
        "human_name": human_name,
        "live2d_model_name": live2d,
    }}


def test_chara_snapshot_merges_online_style_into_prompt():
    conf = _conf("人设正文\n\n### >>> ONLINE-STYLE >>>\n只说中文。\n"
                 "### <<< ONLINE-STYLE <<<\n")
    assert panel._chara_snapshot(conf) == {
        "system_prompt": "人设正文\n\n只说中文。",
        "character_name": "米莉",
        "human_name": "我",
        "live2d": "mili",
    }


def test_chara_snapshot_handles_missing_fields():
    assert panel._chara_snapshot({}) == {
        "system_prompt": "", "character_name": "", "human_name": "", "live2d": ""}


def test_num_params_normalizes_numbers_and_keeps_bad_values():
    got = panel._num_params({
        "temperature": "0.7000001", "top_p": 1, "bad": "x", "none": None})
    assert got == {"temperature": 0.7, "top_p": 1.0, "bad": "x", "none": "None"}
    assert panel._num_params(None) == {}


# ---------------------------------------------------------------- persona_ensure


def test_persona_ensure_returns_existing_lib_without_writing(libs, monkeypatch):
    persona, _ = libs
    persona.write_text("{}", encoding="utf-8")
    sentinel = {"version": 8, "items": []}
    monkeypatch.setattr(panel, "persona_lib", lambda: sentinel)
    written = _rec_write(monkeypatch)
    assert panel.persona_ensure() is sentinel
    assert written == []


def test_persona_ensure_initializes_from_conf_when_lib_missing(libs, monkeypatch, logs):
    persona, _ = libs
    data = {"version": 8, "items": []}
    monkeypatch.setattr(panel, "persona_lib", lambda: data)
    monkeypatch.setattr(panel, "load_conf", lambda: {"conf": 1})
    monkeypatch.setattr(panel, "_chara_snapshot", lambda conf: {
        "system_prompt": "线上人设", "character_name": "米莉",
        "human_name": "我", "live2d": "mili"})
    monkeypatch.setattr(panel, "parse_modelfile",
                        lambda: {"params": {"temperature": "0.5"}})
    written = _rec_write(monkeypatch)

    out = panel.persona_ensure()
    assert out is data
    assert not persona.exists()  # 假 persona_lib 不落盘，初始化分支才会走到
    assert len(data["items"]) == 1
    entry = data["items"][0]
    assert entry["name"] == "初始人设"
    assert entry["note"] == "首次打开时从 conf.yaml 自动备份"
    assert entry["system_prompt"] == "线上人设"
    assert entry["character_name"] == "米莉"
    assert entry["live2d"] == "mili"
    assert entry["params"] == {"temperature": 0.5}
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", entry["saved_at"])
    assert isinstance(entry["ts"], float)
    assert written == [data]
    assert logs[-1] == ("存档已初始化：当前配置存成「初始人设」"
                        "（只写角色存档，训练档案库不碰）", "persona")


def test_persona_ensure_does_not_initialize_without_prompt(libs, monkeypatch, logs):
    monkeypatch.setattr(panel, "persona_lib", lambda: {"version": 8, "items": []})
    monkeypatch.setattr(panel, "load_conf", lambda: {})
    monkeypatch.setattr(panel, "_chara_snapshot", lambda conf: {
        "system_prompt": "", "character_name": "", "human_name": "", "live2d": ""})
    written = _rec_write(monkeypatch)
    assert panel.persona_ensure() == {"version": 8, "items": []}
    assert written == []
    assert logs == []


# ---------------------------------------------------------------- persona_list


def test_persona_list_fields_sort_active_and_online(libs, monkeypatch):
    data = {"version": 8, "items": [
        {"name": "A", "system_prompt": "same\n", "live2d": "m", "ts": 1,
         "saved_at": "old", "params": {"temperature": "0.5"},
         "character_name": "甲", "human_name": "我", "conf_uid": "uid_a",
         "note": "n"},
        {"name": "B", "system_prompt": "same", "live2d": "m", "ts": 3},
        {"name": "C", "system_prompt": "other", "live2d": "m", "ts": 2},
        {"name": "D", "system_prompt": "same", "live2d": "other", "ts": 4},
    ]}
    monkeypatch.setattr(panel, "persona_ensure", lambda: data)
    monkeypatch.setattr(panel, "load_conf", lambda: {"ignored": True})
    monkeypatch.setattr(panel, "_chara_snapshot", lambda conf: {
        "system_prompt": "same", "character_name": "", "human_name": "",
        "live2d": "m"})
    monkeypatch.setattr(panel, "online_persona", lambda: "c")

    out = panel.persona_list()
    assert [x["name"] for x in out] == ["D", "B", "C", "A"]
    by_name = {x["name"]: x for x in out}
    assert by_name["D"]["active"] is False         # live2d 不一致
    assert by_name["B"]["active"] is True          # 同样的运行层，只认最新
    assert by_name["A"]["active"] is False
    assert by_name["C"]["online"] is True          # 模型名里的档案段命中
    assert by_name["A"]["online"] is False
    assert by_name["A"]["system_chars"] == 4
    assert by_name["A"]["style_chars"] == 0
    assert by_name["A"]["params"] == {"temperature": 0.5}
    assert by_name["A"]["character_name"] == "甲"
    assert by_name["A"]["human_name"] == "我"
    assert by_name["A"]["conf_uid"] == "uid_a"
    assert by_name["A"]["note"] == "n"


def test_persona_list_uses_passed_conf_without_loading(libs, monkeypatch):
    monkeypatch.setattr(panel, "persona_ensure", lambda: {"version": 8, "items": []})
    monkeypatch.setattr(panel, "load_conf", lambda: (_ for _ in ()).throw(
        AssertionError("不该再读 conf")))
    seen = {}
    monkeypatch.setattr(panel, "_chara_snapshot",
                        lambda conf: seen.setdefault("conf", conf) or {
                            "system_prompt": "", "character_name": "",
                            "human_name": "", "live2d": ""})
    monkeypatch.setattr(panel, "online_persona", lambda: "")
    conf = _conf()
    assert panel.persona_list(conf) == []
    assert seen["conf"] is conf


def test_persona_list_active_false_when_current_prompt_empty(libs, monkeypatch):
    monkeypatch.setattr(panel, "persona_ensure", lambda: {
        "version": 8, "items": [{"name": "A", "system_prompt": "", "live2d": ""}]})
    monkeypatch.setattr(panel, "load_conf", lambda: {})
    monkeypatch.setattr(panel, "_chara_snapshot", lambda conf: {
        "system_prompt": "", "character_name": "", "human_name": "", "live2d": ""})
    monkeypatch.setattr(panel, "online_persona", lambda: "")
    assert panel.persona_list()[0]["active"] is False


# ---------------------------------------------------------------- train_list


def test_train_list_fields_sort_and_online(libs, monkeypatch):
    data = {"version": 1, "items": [
        {"name": "A", "train_prompt": "  人设 \n", "style_system": "约束\n",
         "ts": 1, "saved_at": "old", "note": "n"},
        {"name": "B", "train_prompt": "b", "ts": 2},
    ]}
    monkeypatch.setattr(panel, "train_lib", lambda: data)
    monkeypatch.setattr(panel, "online_persona", lambda: "a")
    out = panel.train_list()
    assert [x["name"] for x in out] == ["B", "A"]
    a = out[1]
    assert a["train_chars"] == 2
    assert a["style_chars"] == 2
    assert a["online"] is True
    assert "active" not in a
    assert out[0]["train_chars"] == 1
    assert out[0]["online"] is False


# ---------------------------------------------------------------- persona_save


def _save_env(monkeypatch, items=None):
    data = {"version": 8, "items": list(items or [])}
    monkeypatch.setattr(panel, "persona_ensure", lambda: data)
    monkeypatch.setattr(panel, "persona_list", lambda: [{"name": "listed"}])
    written = _rec_write(monkeypatch)
    logs = []
    monkeypatch.setattr(panel, "log", lambda text, tag="panel": logs.append((text, tag)))
    return data, written, logs


def test_persona_save_rejects_empty_name(monkeypatch, logs):
    called = []
    monkeypatch.setattr(panel, "persona_ensure", lambda: called.append(1))
    assert panel.persona_save({}) == {
        "ok": False, "msg": "先给这个存档起个名字，方便以后回溯"}
    assert called == []


def test_persona_save_rejects_invalid_name(monkeypatch, logs):
    data, written, _ = _save_env(monkeypatch)
    out = panel.persona_save({"name": "中文", "system_prompt": "x"})
    assert out["ok"] is False
    assert out["msg"].startswith("角色存档名只能用")
    assert written == []


def test_persona_save_rejects_name_over_32_via_name_check(monkeypatch):
    """名字长度先被 NAME_RE 的 32 字上限拦下；PERSONA_MAX=60 的提示实际走不到。"""
    _save_env(monkeypatch)
    out = panel.persona_save({"name": "x" * 61, "system_prompt": "x"})
    assert out["ok"] is False
    assert out["msg"].startswith("角色存档名只能用")


def test_persona_save_rejects_empty_prompt(monkeypatch, logs):
    _save_env(monkeypatch)
    assert panel.persona_save({"name": "A", "system_prompt": "   "}) == {
        "ok": False, "msg": "系统提示词是空的，没什么可存的"}


def test_persona_save_duplicate_without_overwrite(monkeypatch, logs):
    data, written, _ = _save_env(monkeypatch, [
        {"name": "A", "saved_at": "2026-01-01 00:00"}])
    out = panel.persona_save({"name": "a", "system_prompt": "新"})
    assert out == {
        "ok": False, "exists": True, "name": "A",
        "msg": "角色存档里已经有个叫「A」的（2026-01-01 00:00），换个名字，或者确认覆盖"}
    assert written == []
    assert data["items"][0] == {"name": "A", "saved_at": "2026-01-01 00:00"}


def test_persona_save_overwrite_keeps_missing_fields_and_old_params(monkeypatch):
    same = {"name": "A", "system_prompt": "旧", "character_name": "米莉",
            "human_name": "我", "live2d": "mili", "conf_uid": "uid_a",
            "params": {"temperature": 0.5}}
    data, written, logs = _save_env(monkeypatch, [same])
    out = panel.persona_save({"name": "a", "overwrite": True, "system_prompt": "新"})
    assert out["ok"] is True
    assert out["name"] == "A"
    assert out["items"] == [{"name": "listed"}]
    assert out["msg"] == "已覆盖角色存档「A」"
    assert same["system_prompt"] == "新\n"
    assert same["character_name"] == "米莉"
    assert same["human_name"] == "我"
    assert same["live2d"] == "mili"
    assert same["conf_uid"] == "uid_a"
    assert same["params"] == {"temperature": 0.5}
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", same["saved_at"])
    assert isinstance(same["ts"], float)
    assert written == [data]
    assert logs[-1] == ("已覆盖角色存档「A」", "persona")


def test_persona_save_empty_params_dict_clears_values(monkeypatch, logs):
    same = {"name": "A", "params": {"temperature": 0.5}}
    _save_env(monkeypatch, [same])
    panel.persona_save({"name": "A", "overwrite": True,
                        "system_prompt": "新", "params": {}})
    assert same["params"] == {}


def test_persona_save_merges_legacy_style_system(monkeypatch, logs):
    data, _, _ = _save_env(monkeypatch)
    out = panel.persona_save({"name": "A", "system_prompt": "人设",
                              "style_system": "只说中文。"})
    assert out["ok"] is True
    assert data["items"][0]["system_prompt"] == "人设\n\n只说中文。\n"
    assert "style_system" not in data["items"][0]


def test_persona_save_accepts_legacy_prompt_field(monkeypatch, logs):
    data, _, _ = _save_env(monkeypatch)
    assert panel.persona_save({"name": "A", "prompt": "旧前端"})["ok"] is True
    assert data["items"][0]["system_prompt"] == "旧前端\n"


def test_persona_save_rejects_bad_conf_uid(monkeypatch, logs):
    _save_env(monkeypatch)
    out = panel.persona_save({"name": "A", "system_prompt": "x", "conf_uid": "Bad ID"})
    assert out == {
        "ok": False,
        "msg": "会话标识（conf_uid）只能是 3~24 位小写字母/数字/连字符"
               "（它同时是聊天历史目录名）"}


def test_persona_save_new_entry_message_and_fields(monkeypatch):
    data, written, logs = _save_env(monkeypatch)
    out = panel.persona_save({"name": " A  v2 ", "system_prompt": " 人设 ",
                              "character_name": " 米莉 ", "human_name": " 我 ",
                              "live2d": " mili ", "conf_uid": " uid_a "})
    assert out["msg"] == "已保存角色存档「A-v2」，库里共 1 条"
    assert out["name"] == "A-v2"
    entry = data["items"][0]
    assert entry["name"] == "A-v2"
    assert entry["system_prompt"] == "人设\n"
    assert entry["character_name"] == "米莉"
    assert entry["human_name"] == "我"
    assert entry["live2d"] == "mili"
    assert entry["conf_uid"] == "uid_a"
    assert written == [data]
    assert logs[-1] == ("已保存角色存档「A-v2」，库里共 1 条", "persona")


# ---------------------------------------------------------------- train_save


def _train_save_env(monkeypatch, items=None):
    data = {"version": 1, "items": list(items or [])}
    monkeypatch.setattr(panel, "train_lib", lambda: data)
    monkeypatch.setattr(panel, "train_list", lambda: [{"name": "listed"}])
    written = _rec_write(monkeypatch, "train_write")
    logs = []
    monkeypatch.setattr(panel, "log", lambda text, tag="panel": logs.append((text, tag)))
    return data, written, logs


def test_train_save_rejects_empty_name(monkeypatch, logs):
    called = []
    monkeypatch.setattr(panel, "train_lib", lambda: called.append(1))
    assert panel.train_save({}) == {
        "ok": False, "msg": "先给这份训练档案起个名字（建议和角色存档同名）"}
    assert called == []


def test_train_save_rejects_invalid_name(monkeypatch, logs):
    _train_save_env(monkeypatch)
    out = panel.train_save({"name": "中文", "train_prompt": "x"})
    assert out["msg"].startswith("训练档案名只能用")
    assert out["ok"] is False


def test_train_save_rejects_both_empty(monkeypatch, logs):
    _train_save_env(monkeypatch)
    assert panel.train_save({"name": "A"}) == {
        "ok": False, "msg": "人设和 teacher输出约束都是空的，没什么可存的"}


def test_train_save_duplicate_without_overwrite(monkeypatch, logs):
    _train_save_env(monkeypatch, [{"name": "A", "saved_at": "2026-01-01 00:00"}])
    assert panel.train_save({"name": "a", "train_prompt": "x"}) == {
        "ok": False, "exists": True, "name": "A",
        "msg": "训练档案里已经有个叫「A」的（2026-01-01 00:00），换个名字，或者确认覆盖"}


def test_train_save_new_and_overwrite(monkeypatch, logs):
    data, written, _ = _train_save_env(monkeypatch)
    out = panel.train_save({"name": "A", "train_prompt": " 人设 ",
                            "style_system": " 约束 "})
    assert out["msg"] == "已保存训练档案「A」，库里共 1 份"
    assert out["items"] == [{"name": "listed"}]
    entry = data["items"][0]
    assert entry["train_prompt"] == "人设\n"
    assert entry["style_system"] == "约束\n"
    assert written == [data]

    out2 = panel.train_save({"name": "a", "overwrite": True,
                             "train_prompt": "新人设"})
    assert out2["msg"] == "已覆盖训练档案「A」"
    assert entry["name"] == "A"
    assert entry["train_prompt"] == "新人设\n"
    # 训练档案的覆盖是整条重建：没带 style_system 就写成空串
    assert entry["style_system"] == ""
    assert len(written) == 2


# ---------------------------------------------------------------- 查找 / 同步


def test_persona_find_empty_name_returns_none_without_reading(monkeypatch):
    monkeypatch.setattr(panel, "persona_ensure", lambda: (_ for _ in ()).throw(
        AssertionError("空名字不该读库")))
    assert panel._persona_find("   ") == (None, None)
    assert panel._train_find("") == (None, None)


def test_persona_find_normalizes_name(monkeypatch):
    data = {"items": [{"name": "Mili v2"}]}
    monkeypatch.setattr(panel, "persona_ensure", lambda: data)
    assert panel._persona_find("mili  V2") == (data, {"name": "Mili v2"})
    assert panel._persona_find("nope") == (data, None)


def test_train_find_normalizes_name(monkeypatch):
    data = {"items": [{"name": "Mili v2"}]}
    monkeypatch.setattr(panel, "train_lib", lambda: data)
    assert panel._train_find("miliV2") == (data, {"name": "Mili v2"})
    assert panel._train_find("nope") == (data, None)


def test_train_touch_unchanged_does_not_write(monkeypatch, logs):
    written = _rec_write(monkeypatch, "train_write")
    it = {"name": "A", "saved_at": "old", "ts": 1}
    assert panel._train_touch({"items": []}, it, [], "训练档案") == {
        "sync": True, "changed": False, "sync_name": "A",
        "sync_msg": "训练档案「A」没变"}
    assert it == {"name": "A", "saved_at": "old", "ts": 1}
    assert written == []
    assert logs == []


def test_train_touch_changed_updates_and_writes(monkeypatch, logs):
    written = _rec_write(monkeypatch, "train_write")
    data = {"items": []}
    it = {"name": "A", "saved_at": "old", "ts": 1}
    out = panel._train_touch(data, it, ["train_prompt", "style_system"], "训练档案")
    assert out == {"sync": True, "changed": True, "sync_name": "A",
                   "sync_msg": "已更新训练档案「A」"}
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", it["saved_at"])
    assert isinstance(it["ts"], float)
    assert written == [data]
    assert logs[-1] == ("已把训练档案同步回训练档案「A」"
                        "（train_prompt, style_system）", "persona")


def test_train_sync_missing_item(monkeypatch, logs):
    touched = []
    monkeypatch.setattr(panel, "_train_find", lambda name: (None, None))
    monkeypatch.setattr(panel, "_train_touch",
                        lambda *a: touched.append(a) or {"touched": True})
    assert panel.train_sync("A", {"train_prompt": "x"}) == {
        "sync": False, "sync_msg": "训练档案里没有「A」，这次改动没有落库"}
    assert touched == []


def test_train_sync_empty_name_missing_item_has_empty_message(monkeypatch, logs):
    monkeypatch.setattr(panel, "_train_find", lambda name: (None, None))
    assert panel.train_sync("", {}) == {"sync": False, "sync_msg": ""}


def test_train_sync_only_changed_fields(monkeypatch, logs):
    data = {"items": []}
    it = {"name": "A", "train_prompt": "旧\n", "style_system": "约束\n"}
    touched = []
    monkeypatch.setattr(panel, "_train_find", lambda name: (data, it))
    monkeypatch.setattr(panel, "_train_touch",
                        lambda d, i, changed, label: touched.append(
                            (d, i, changed, label)) or {"sync": True})

    out = panel.train_sync("A", {"train_prompt": "  新  ", "style_system": "约束",
                                 "ignored": "x"})
    assert out == {"sync": True}
    assert it["train_prompt"] == "新\n"
    assert it["style_system"] == "约束\n"
    assert touched == [(data, it, ["train_prompt"], "训练档案")]


# ---------------------------------------------------------------- 默认档案


def test_active_chara_returns_first_active(monkeypatch):
    seen = []
    monkeypatch.setattr(panel, "persona_list", lambda: [
        {"name": "x", "active": False},
        {"name": "y", "active": True},
        {"name": "z", "active": True},
    ])
    monkeypatch.setattr(panel, "_persona_find",
                        lambda name: seen.append(name) or (None, {"name": name}))
    assert panel._active_chara() == {"name": "y"}
    assert seen == ["y"]


def test_active_chara_none_when_no_active(monkeypatch):
    monkeypatch.setattr(panel, "persona_list", lambda: [{"name": "x", "active": False}])
    monkeypatch.setattr(panel, "_persona_find",
                        lambda name: (_ for _ in ()).throw(AssertionError("不该查")))
    assert panel._active_chara() is None


def test_train_default_prefers_online_name(monkeypatch):
    monkeypatch.setattr(panel, "train_lib", lambda: {"items": [
        {"name": "A", "train_prompt": " 甲 ", "style_system": " 约束 ", "ts": 1},
        {"name": "B", "train_prompt": "乙", "ts": 9},
    ]})
    monkeypatch.setattr(panel, "online_persona", lambda: "a")
    assert panel.train_default() == {
        "name": "A", "train_prompt": "甲", "style_system": "约束"}


def test_train_default_falls_back_to_latest(monkeypatch):
    monkeypatch.setattr(panel, "train_lib", lambda: {"items": [
        {"name": "A", "train_prompt": "甲", "ts": 1},
        {"name": "B", "train_prompt": "乙", "ts": 9},
    ]})
    monkeypatch.setattr(panel, "online_persona", lambda: "")
    assert panel.train_default()["name"] == "B"


def test_train_default_empty_lib_returns_blank(monkeypatch):
    monkeypatch.setattr(panel, "train_lib", lambda: {"items": []})
    monkeypatch.setattr(panel, "online_persona", lambda: "a")
    assert panel.train_default() == {
        "name": "", "train_prompt": "", "style_system": ""}


# ---------------------------------------------------------------- 读取


def test_persona_load_found_and_missing(monkeypatch):
    data = {"items": [{"name": "A", "system_prompt": "人设"}]}
    monkeypatch.setattr(panel, "persona_ensure", lambda: data)
    assert panel.persona_load("a") == {"ok": True, "item": data["items"][0]}
    assert panel.persona_load("nope") == {
        "ok": False, "msg": "角色存档里没有「nope」"}


def test_train_load_found_and_missing(monkeypatch):
    data = {"items": [{"name": "A", "train_prompt": "人设"}]}
    monkeypatch.setattr(panel, "train_lib", lambda: data)
    assert panel.train_load("a") == {"ok": True, "item": data["items"][0]}
    assert panel.train_load("nope") == {
        "ok": False, "msg": "训练档案里没有「nope」"}


# ---------------------------------------------------------------- 删除


def test_persona_delete_active_without_force_is_refused(monkeypatch, logs):
    data = {"items": [{"name": "A"}]}
    monkeypatch.setattr(panel, "persona_ensure", lambda: data)
    monkeypatch.setattr(panel, "persona_list",
                        lambda: [{"name": "A", "active": True}])
    written = _rec_write(monkeypatch)
    out = panel.persona_delete("a")
    assert out == {
        "ok": False, "need_force": True,
        "msg": "「A」的内容就是线上现在用的那段提示词。"
               "删掉它线上照跑（文本还在 conf 里），但以后没法再用这份存档切回来了，"
               "存档里的采样参数也会跟着没。"}
    assert written == []


def test_persona_delete_force_deletes_and_writes(monkeypatch, logs):
    data = {"items": [{"name": "A"}, {"name": "B"}]}
    monkeypatch.setattr(panel, "persona_ensure", lambda: data)
    monkeypatch.setattr(panel, "persona_list",
                        lambda: [{"name": "A", "active": True}, {"name": "listed"}])
    written = _rec_write(monkeypatch)
    out = panel.persona_delete("a", force=True)
    assert out == {"ok": True, "msg": "已删除角色存档「a」",
                   "items": [{"name": "A", "active": True}, {"name": "listed"}]}
    assert data["items"] == [{"name": "B"}]
    assert written == [data]
    assert logs[-1] == ("已删除角色存档「a」（配置和训练档案都没动）", "persona")


def test_persona_delete_missing(monkeypatch, logs):
    monkeypatch.setattr(panel, "persona_ensure", lambda: {"items": []})
    monkeypatch.setattr(panel, "persona_list", lambda: [])
    written = _rec_write(monkeypatch)
    assert panel.persona_delete("nope") == {
        "ok": False, "msg": "角色存档里没有「nope」"}
    assert written == []


def test_train_delete_missing_and_success(monkeypatch, logs):
    written = _rec_write(monkeypatch, "train_write")
    monkeypatch.setattr(panel, "train_lib", lambda: {"items": [{"name": "A"}]})
    assert panel.train_delete("nope") == {
        "ok": False, "msg": "训练档案里没有「nope」"}
    assert written == []

    monkeypatch.setattr(panel, "train_list", lambda: [{"name": "listed"}])
    out = panel.train_delete("a")
    assert out == {"ok": True, "msg": "已删除训练档案「a」",
                   "items": [{"name": "listed"}]}
    assert written[-1] == {"items": []}
    assert logs[-1] == ("已删除训练档案「a」（配置和角色存档都没动）", "persona")


# ---------------------------------------------------------------- 服务边界


@SERVICE_SKIP
def test_operations_service_does_not_import_panel_or_panel_events():
    tree = ast.parse(SERVICE_PATH.read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
    assert not [m for m in imported if m == "panel" or m.startswith("panel_events")]


@SERVICE_SKIP
def test_operations_service_imports_without_panel():
    code = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "import open_llm_vtuber.console.services.persona_operations_service as m\n"
        "assert 'panel' not in sys.modules, 'service 反向导入了 panel'\n"
        "assert 'panel_events' not in sys.modules, 'service 反向导入了 panel_events'\n"
        "assert m.lib_name_clean('  A  B ') == 'A B'\n"
    ) % str(ROOT / "src")
    subprocess.run([sys.executable, "-c", code], cwd=str(ROOT),
                   check=True, capture_output=True, text=True)


@SERVICE_SKIP
def test_panel_imports_operations_service():
    assert "persona_operations_service" in {
        name for name in dir(panel) if not name.startswith("__")}
    assert panel.persona_operations_service is not None


@SERVICE_SKIP
def test_service_train_list_standalone_uses_injected_dependencies():
    out = persona_operations_service.train_list(
        lib=lambda: {"items": [{"name": "A", "train_prompt": " 人设 ",
                                "style_system": "约束", "ts": 1}]},
        online_persona=lambda: "a",
        lib_name_key=lambda n: str(n or "").strip().casefold())
    assert out == [{
        "name": "A", "train_chars": 2, "style_chars": 2, "saved_at": "",
        "ts": 1, "note": "", "online": True}]

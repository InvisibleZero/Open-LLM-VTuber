# -*- coding: utf-8 -*-
"""panel 三个 JSON 辅助函数（_read_json / _read_json_loose / _write_json）特征测试。

这组测试是「迁移前后跑同一遍」的兼容契约：
- 迁移前对 panel.py 里的旧实现跑通，记录基线；
- 实现搬到 console/services/json_io.py 后，panel 只留同名同签名薄包装，
  再跑同一组，必须逐条给出同样结果。

覆盖的行为：
- 严格读取：缺文件 / 合法 items 字典 / 损坏 JSON 且写 error 日志 /
  非 dict 或没有 items / items 不是 list 时回退；
- 宽松读取：任意 JSON 结构、缺文件、坏文件、显式 default（含 None 与假值）；
- 原子写：UTF-8 中文不转义、indent=1、覆盖原文件、写后不留 .tmp；
- 旧替换点：panel.log 与 panel._read_json 的 monkeypatch 仍然可观察。

所有路径都落在 tmp_path，不读写真实配置、模型、训练或直播文件。
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import panel  # noqa: E402


@pytest.fixture
def log_calls(monkeypatch):
    """替换 panel.log（旧实现里严格读取在异常时调用它），返回收集列表。"""
    calls = []

    def fake_log(text, tag="panel"):
        calls.append((text, tag))
        return str(text).rstrip("\n")

    monkeypatch.setattr(panel, "log", fake_log)
    return calls


# ---------------------------------------------------------------- 严格读取

def test_strict_missing_file_returns_fallback(tmp_path, log_calls):
    fallback = {"version": 1, "items": []}
    out = panel._read_json(str(tmp_path / "missing.json"), fallback)
    assert out is fallback
    assert log_calls == [], "缺文件是正常情况，不应记错误日志"


def test_strict_valid_items_dict_ok(tmp_path):
    data = {"version": 1, "items": [{"id": "a"}, {"id": "b"}]}
    p = tmp_path / "lib.json"
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    fallback = {"version": 1, "items": []}
    out = panel._read_json(str(p), fallback)

    assert out == data
    assert out is not fallback


def test_strict_broken_json_returns_fallback_and_logs(tmp_path, log_calls):
    p = tmp_path / "broken.json"
    p.write_text("{not valid json", encoding="utf-8")

    fallback = {"version": 1, "items": []}
    out = panel._read_json(str(p), fallback)

    assert out is fallback
    assert len(log_calls) == 1
    text, tag = log_calls[0]
    assert tag == "error"
    assert "broken.json" in text
    assert "读取失败" in text


@pytest.mark.parametrize("payload", [
    '["a", "b"]',          # 顶层不是 dict
    '"text"',              # 顶层不是 dict
    '123',                 # 顶层不是 dict
    'null',                # 顶层不是 dict
    '{"version": 1}',      # dict 但没有 items
    '{"items": "nope"}',   # items 不是 list
])
def test_strict_shape_mismatch_returns_fallback(tmp_path, log_calls, payload):
    p = tmp_path / "lib.json"
    p.write_text(payload, encoding="utf-8")

    fallback = {"version": 1, "items": []}
    out = panel._read_json(str(p), fallback)

    assert out is fallback
    assert log_calls == [], "结构不对属于正常回退，不应记错误日志"


def test_strict_fallback_returned_as_is_even_none(tmp_path):
    assert panel._read_json(str(tmp_path / "missing.json"), None) is None


# ---------------------------------------------------------------- 宽松读取

@pytest.mark.parametrize("data", [
    {"model:latest": {"teacher": "t1", "rows": 12}},
    ["a", 1, True],
    "text",
    123,
    None,
])
def test_loose_any_json_structure(tmp_path, data):
    p = tmp_path / "any.json"
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    out = panel._read_json_loose(str(p))

    assert out == data


def test_loose_missing_file_returns_empty_dict(tmp_path):
    assert panel._read_json_loose(str(tmp_path / "missing.json")) == {}


def test_loose_broken_file_returns_empty_dict(tmp_path):
    p = tmp_path / "broken.json"
    p.write_text("{not json", encoding="utf-8")
    assert panel._read_json_loose(str(p)) == {}


@pytest.mark.parametrize("default", [
    {"seeded": True},
    [],
    0,
    "",
    None,
])
def test_loose_explicit_default_returned_on_failure(tmp_path, default):
    out = panel._read_json_loose(str(tmp_path / "missing.json"), default)
    if default is None:
        assert out == {}
    else:
        assert out is default


def test_loose_default_none_still_returns_empty_dict(tmp_path):
    p = tmp_path / "broken.json"
    p.write_text("[", encoding="utf-8")
    assert panel._read_json_loose(str(p), None) == {}


# ---------------------------------------------------------------- 原子写

def test_write_utf8_chinese_not_escaped(tmp_path):
    p = tmp_path / "out.json"
    data = {"名称": "测试中文", "列表": ["甲", "乙"]}

    panel._write_json(str(p), data)

    raw = p.read_text(encoding="utf-8")
    assert "测试中文" in raw
    assert "\\u" not in raw
    assert json.loads(raw) == data


def test_write_uses_indent_one(tmp_path):
    p = tmp_path / "out.json"
    data = {"a": 1, "nested": {"b": [1, 2]}}

    panel._write_json(str(p), data)

    raw = p.read_text(encoding="utf-8")
    assert raw == json.dumps(data, ensure_ascii=False, indent=1)


def test_write_replaces_existing_file(tmp_path):
    p = tmp_path / "out.json"
    p.write_text('{"old": true}', encoding="utf-8")

    panel._write_json(str(p), {"new": "值"})

    assert json.loads(p.read_text(encoding="utf-8")) == {"new": "值"}


def test_write_leaves_no_tmp_file(tmp_path):
    p = tmp_path / "out.json"

    panel._write_json(str(p), {"a": 1})

    assert p.is_file()
    assert not (tmp_path / "out.json.tmp").exists()
    assert list(tmp_path.glob("*.tmp")) == []


# ---------------------------------------------------------------- 旧替换点兼容

def test_strict_read_uses_patched_panel_log(tmp_path, log_calls):
    """严格读取的错误日志必须走调用时的 panel.log，替换后仍可观察。"""
    p = tmp_path / "bad.json"
    p.write_text("not json", encoding="utf-8")

    panel._read_json(str(p), {})

    assert [tag for _, tag in log_calls] == ["error"]


def test_live_profile_lib_uses_patched_strict_read(monkeypatch):
    """panel.live_profile_lib 走的是运行时查找的 _read_json 入口。"""
    calls = []

    def fake_strict(path, fallback):
        calls.append((path, fallback))
        return {"version": 1, "items": [{"id": "patched"}]}

    monkeypatch.setattr(panel, "_read_json", fake_strict)

    out = panel.live_profile_lib()

    assert out == {"version": 1, "items": [{"id": "patched"}]}
    assert len(calls) == 1
    assert calls[0][0] == panel.LIVE_PROFILE_LIB

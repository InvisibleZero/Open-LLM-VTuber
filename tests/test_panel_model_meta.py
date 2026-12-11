# -*- coding: utf-8 -*-
"""panel 模型元数据读写（panel.model_meta_read / model_meta_write）特征测试。

这份文件是一组「迁移前后跑同一遍」的兼容契约：
- 迁移前先对 panel.py 里的旧实现跑通；
- 把核心逻辑搬到 console/services/model_service.py 之后，panel 只留同名薄包装，
  再跑同一组，必须逐条给出同样结果。

覆盖的关键行为：
- 文件缺失 / JSON 损坏 / 顶层不是 dict → 空字典；
- 这份文件顶层是「模型名 → 出处」的扁平映射（没有 items 字段），必须能正常读出，
  不能走那个要求 items 的严格读取；
- 写单条保留旧条目、返回写入后的映射、目录自动创建、原子写不留 .tmp；
- panel._read_json_loose / panel._write_json / panel.model_meta_read 的
  monkeypatch 必须仍然可观察（旧写函数是动态查找同名函数的）。

所有路径都落在 tmp_path，不碰真实 model_meta.json、不写模型/凭证/日志。
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import panel  # noqa: E402


def _point_meta_at(monkeypatch, path):
    """把元数据路径指到 tmp_path 下，避免碰到真实文件。"""
    monkeypatch.setattr(panel, "MODEL_META", str(path))
    return str(path)


# ---------------------------------------------------------------- 读

def test_read_missing_file_returns_empty_dict(tmp_path, monkeypatch):
    _point_meta_at(monkeypatch, tmp_path / "model_meta.json")
    assert panel.model_meta_read() == {}


def test_read_broken_json_returns_empty_dict(tmp_path, monkeypatch):
    p = tmp_path / "model_meta.json"
    p.write_text("{not json at all", encoding="utf-8")
    _point_meta_at(monkeypatch, p)
    assert panel.model_meta_read() == {}


@pytest.mark.parametrize("payload", ['["a", "b"]', '"text"', "123", "null"])
def test_read_top_level_not_dict_returns_empty_dict(tmp_path, monkeypatch, payload):
    p = tmp_path / "model_meta.json"
    p.write_text(payload, encoding="utf-8")
    _point_meta_at(monkeypatch, p)
    assert panel.model_meta_read() == {}


def test_read_flat_mapping_ok(tmp_path, monkeypatch):
    """扁平映射没有 items 字段 —— 严格的 _read_json 会判空，这里必须读得出来。"""
    data = {
        "lora_a_x_qwen:latest": {"teacher": "t1", "rows": 120, "trained_at": "2026-12-01"},
        "lora_b_y_qwen:latest": {"teacher": "t2", "rows": 30, "trained_at": "2026-12-02"},
    }
    p = tmp_path / "model_meta.json"
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    _point_meta_at(monkeypatch, p)

    assert panel.model_meta_read() == data


# ---------------------------------------------------------------- 写

def test_write_keeps_existing_entries(tmp_path, monkeypatch):
    p = tmp_path / "model_meta.json"
    p.write_text(json.dumps({"old:latest": {"rows": 1}}), encoding="utf-8")
    _point_meta_at(monkeypatch, p)

    panel.model_meta_write("new:latest", {"rows": 2})

    on_disk = json.loads(p.read_text(encoding="utf-8"))
    assert on_disk == {"old:latest": {"rows": 1}, "new:latest": {"rows": 2}}


def test_write_creates_missing_directory(tmp_path, monkeypatch):
    p = tmp_path / "deep" / "nested" / "model_meta.json"
    _point_meta_at(monkeypatch, p)
    assert not p.parent.exists()

    panel.model_meta_write("m:latest", {"rows": 3})

    assert p.parent.is_dir()
    assert json.loads(p.read_text(encoding="utf-8")) == {"m:latest": {"rows": 3}}


def test_write_is_atomic_no_tmp_left(tmp_path, monkeypatch):
    p = tmp_path / "model_meta.json"
    _point_meta_at(monkeypatch, p)

    panel.model_meta_write("m:latest", {"rows": 4})

    assert not list(tmp_path.glob("*.tmp"))


def test_write_returns_mapping(tmp_path, monkeypatch):
    p = tmp_path / "model_meta.json"
    p.write_text(json.dumps({"old:latest": {"rows": 1}}), encoding="utf-8")
    _point_meta_at(monkeypatch, p)

    ret = panel.model_meta_write("new:latest", {"rows": 5})

    assert isinstance(ret, dict)
    assert ret == {"old:latest": {"rows": 1}, "new:latest": {"rows": 5}}


# ---------------------------------------------------------------- monkeypatch 可观察性

def test_read_uses_patched_read_json_loose(tmp_path, monkeypatch):
    """读走 panel._read_json_loose，且传进去的是当前 panel.MODEL_META。"""
    target = _point_meta_at(monkeypatch, tmp_path / "model_meta.json")
    calls = []

    def fake_read_loose(path, default=None):
        calls.append((path, default))
        return {"p:latest": {"rows": 9}}

    monkeypatch.setattr(panel, "_read_json_loose", fake_read_loose)

    assert panel.model_meta_read() == {"p:latest": {"rows": 9}}
    assert calls and calls[0][0] == target


def test_read_does_not_use_strict_read_json(tmp_path, monkeypatch):
    """保证没被换成要求 items 的严格读取：严格读会返回空字典。"""
    p = tmp_path / "model_meta.json"
    p.write_text(json.dumps({"m:latest": {"rows": 1}}), encoding="utf-8")
    _point_meta_at(monkeypatch, p)

    def strict_read(path, fallback):
        return fallback          # 与 _read_json 对无 items 文件的处理一致

    monkeypatch.setattr(panel, "_read_json", strict_read)

    assert panel.model_meta_read() == {"m:latest": {"rows": 1}}


def test_write_uses_patched_write_json(tmp_path, monkeypatch):
    p = tmp_path / "model_meta.json"
    _point_meta_at(monkeypatch, p)
    calls = []

    def fake_write(path, data):
        calls.append((path, data))

    monkeypatch.setattr(panel, "_write_json", fake_write)

    ret = panel.model_meta_write("m:latest", {"rows": 6})

    assert calls == [(str(p), {"m:latest": {"rows": 6}})]
    assert ret == {"m:latest": {"rows": 6}}
    assert not p.exists(), "替换 _write_json 后不应真的落盘"


def test_write_uses_patched_model_meta_read(tmp_path, monkeypatch):
    """旧写函数在调用时动态查找 panel.model_meta_read，替换后必须生效。"""
    p = tmp_path / "model_meta.json"
    _point_meta_at(monkeypatch, p)
    written = []

    monkeypatch.setattr(panel, "model_meta_read", lambda: {"seeded:latest": {"rows": 7}})
    monkeypatch.setattr(panel, "_write_json", lambda path, data: written.append(data))

    panel.model_meta_write("new:latest", {"rows": 8})

    assert written == [{"seeded:latest": {"rows": 7}, "new:latest": {"rows": 8}}]

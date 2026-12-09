# -*- coding: utf-8 -*-
"""垫话池单测：轮换、文件缺失、元数据坏。

核心约定（和 tool_entity 一样）：**读不到就返回空，绝不抛**。
垫话是体验增强，读失败不能拖挂对话。
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from open_llm_vtuber.mcpp import tool_filler as tf   # noqa: E402


def _reset_cache():
    tf._CACHE.update({"mtime": None, "items": None})
    tf.tool_filler_reset()


# ------------------------------------------------------------------ 正常池子

def test_pool_has_items_with_existing_files():
    """真实池子：项目里 6 条都得存在，路径可播放。"""
    items = tf.tool_filler_items()
    assert len(items) >= 1
    for it in items:
        assert os.path.isfile(it["path"]), it["path"]
        assert it["text"]


def test_pick_returns_a_real_file():
    _reset_cache()
    it = tf.tool_filler_pick()
    assert it is not None
    assert os.path.isfile(it["path"])
    assert it["text"]


def test_pick_rotates():
    """连播两条不该是同一句。"""
    _reset_cache()
    a = tf.tool_filler_pick()
    b = tf.tool_filler_pick()
    assert a["path"] != b["path"]


def test_reset_restarts_rotation():
    _reset_cache()
    first = tf.tool_filler_pick()
    tf.tool_filler_pick()
    tf.tool_filler_reset()
    assert tf.tool_filler_pick()["path"] == first["path"]


# ------------------------------------------------------------------ 失败兜底

def test_missing_meta_returns_empty(tmp_path, monkeypatch):
    _reset_cache()
    monkeypatch.setattr(tf, "_META_PATH", str(tmp_path / "nope.json"))
    monkeypatch.setattr(tf, "_FILLER_DIR", str(tmp_path))
    assert tf.tool_filler_items() == []
    assert tf.tool_filler_pick() is None


def test_broken_meta_returns_empty(tmp_path, monkeypatch):
    _reset_cache()
    p = tmp_path / "bad.json"
    p.write_text("{ 这不是合法 json", encoding="utf-8")
    monkeypatch.setattr(tf, "_META_PATH", str(p))
    monkeypatch.setattr(tf, "_FILLER_DIR", str(tmp_path))
    assert tf.tool_filler_items() == []


def test_skips_meta_entry_with_missing_file(tmp_path, monkeypatch):
    """元数据登记了两条，只有一条真存在 → 只返回存在的那条，不抛。"""
    _reset_cache()
    (tmp_path / "real.wav").write_bytes(b"RIFF....WAVE")   # 内容不重要，判存在
    meta = {"items": [
        {"file": "real.wav", "text": "我看看啊", "seconds": 1.3},
        {"file": "gone.wav", "text": "丢了", "seconds": 1.0},
    ]}
    (tmp_path / "_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(tf, "_META_PATH", str(tmp_path / "_meta.json"))
    monkeypatch.setattr(tf, "_FILLER_DIR", str(tmp_path))
    items = tf.tool_filler_items()
    assert len(items) == 1
    assert items[0]["text"] == "我看看啊"

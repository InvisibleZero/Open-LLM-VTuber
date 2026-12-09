# -*- coding: utf-8 -*-
"""萌娘百科 server 的单测：缓存行为可离线验，真实检索部分网络不可用就 skip。

为什么网络用例允许 skip 而不是硬失败：萌娘百科在 Cloudflare 后面，且这台机器
对部分站点有网络波动（维基就完全不可达）。测试要能区分「代码坏了」和「网没通」，
否则一次断网就让整套测试红，掩盖真正的 bug。
"""

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import moegirl_server as ms  # noqa: E402


@pytest.fixture
def tmp_cache(tmp_path, monkeypatch):
    """把缓存库指到临时目录，避免测试污染真实 .cache。"""
    monkeypatch.setattr(ms, "_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(ms, "_CACHE_DB", str(tmp_path / "c.db"))
    return tmp_path


# ---------------------------------------------------------------- 缓存

def test_cache_roundtrip(tmp_cache):
    assert ms._cache_get("k") is None
    assert ms._cache_set("k", {"a": 1}, ttl=60) is True
    assert ms._cache_get("k") == {"a": 1}


def test_cache_expires(tmp_cache):
    # ttl 用负数确保立即过期
    ms._cache_set("k", "v", ttl=-1)
    assert ms._cache_get("k") is None


def test_cache_overwrite(tmp_cache):
    ms._cache_set("k", "v1", ttl=60)
    ms._cache_set("k", "v2", ttl=60)
    assert ms._cache_get("k") == "v2"


# ---------------------------------------------------------------- 输入边界

def test_search_empty(tmp_cache):
    assert "没有给搜索词" in ms.moegirl_search("")
    assert "没有给搜索词" in ms.moegirl_search("   ")


def test_page_empty(tmp_cache):
    assert "没有给词条名" in ms.moegirl_page("")


# ---------------------------------------------------------------- 真实检索（网络不可用则 skip）

def test_search_live(tmp_cache):
    out = ms.moegirl_search("明日方舟", 3)
    if out.startswith("萌娘百科搜索失败"):
        pytest.skip(f"网络不可用：{out}")
    assert "明日方舟" in out


def test_page_live(tmp_cache):
    out = ms.moegirl_page("明日方舟")
    if out.startswith("萌娘百科"):
        pytest.skip(f"网络不可用：{out}")
    assert len(out) > 10
    assert "明日方舟" in out


def test_page_missing_falls_back(tmp_cache):
    out = ms.moegirl_page("这个词条名一定不存在xyzzy123")
    if out.startswith("萌娘百科取词条失败"):
        pytest.skip("网络不可用")
    # 词条不存在时要么给「没有词条」提示，要么给空；不应抛异常
    assert isinstance(out, str)

# -*- coding: utf-8 -*-
"""0.5B 小模型两个任务的单测（不联网，_chat 全 mock）。

重点验三件：
    1. 抽词要过类司词表——0.5B 分不清「专名」和「电影」这种类别词
    2. 改写要过原文依据校验——实测它会编「巨人与人类的战争」
    3. 任何失败都返回 None，不能抛
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from open_llm_vtuber.mcpp import tool_small_llm as ml   # noqa: E402


SRC_ATTACK = (
    "《进击的巨人》（日语：進撃の巨人；英语：Attack on Titan）是由谏山创创作的"
    "一部漫画，于讲谈社《别册少年Magazine》2009年10月号上开始连载。"
    "并有动画、电影、游戏等衍生作品。"
)
SRC_AK = ("《明日方舟》（英语：Arknights）是由鹰角网络开发的策略塔防及收集养成类游戏。")


@pytest.fixture
def fake_chat(monkeypatch):
    """把 _chat 替换成可编程的假实现。"""
    box = {"reply": None, "calls": []}

    def _fake(system, user, num_predict=64, timeout=8.0, force_json=False):
        box["calls"].append({"system": system, "user": user,
                             "force_json": force_json})
        return box["reply"]

    monkeypatch.setattr(ml, "_chat", _fake)
    return box


# ------------------------------------------------------------------ 抽词

def test_extract_ok(fake_chat):
    fake_chat["reply"] = '{"lookup": true, "entity": "明日方舟"}'
    assert ml.tool_small_llm_extract("明日方舟新出的那个角色有点难以评价") == "明日方舟"
    assert fake_chat["calls"][0]["force_json"] is True   # 必须强制 JSON


def test_extract_lookup_false(fake_chat):
    fake_chat["reply"] = '{"lookup": false, "entity": ""}'
    assert ml.tool_small_llm_extract("今天好累啊") is None


def test_extract_category_word_rejected(fake_chat):
    """抽到「电影」这种类别词必须丢弃——它分不清专名和类别。"""
    fake_chat["reply"] = '{"lookup": true, "entity": "电影"}'
    assert ml.tool_small_llm_extract("推荐一部电影") is None


def test_extract_bad_json(fake_chat):
    fake_chat["reply"] = "这不是 JSON"
    assert ml.tool_small_llm_extract("随便") is None


def test_extract_model_down(fake_chat):
    fake_chat["reply"] = None
    assert ml.tool_small_llm_extract("明日方舟是什么") is None


# ------------------------------------------------------------------ 原文依据校验

@pytest.mark.parametrize("output,expect", [
    ("进击的巨人讲的是：巨人与人类的战争。", False),   # 实测编造，覆盖率 0.25
    ("塞尔达传说是一个关于勇者拯救公主的故事。", False),
    ("明日方舟是一款策略塔防及收集养成类游戏。", True),  # 覆盖率 0.79
    ("", False),
])
def test_grounded(output, expect):
    src = SRC_ATTACK if "巨人" in output else SRC_AK
    assert ml.tool_small_llm_grounded(output, src) is expect


# ------------------------------------------------------------------ 改写

def test_rewrite_ok(fake_chat):
    fake_chat["reply"] = "明日方舟是一款策略塔防及收集养成类游戏。"
    got = ml.tool_small_llm_rewrite("明日方舟是什么", SRC_AK)
    assert got == "明日方舟是一款策略塔防及收集养成类游戏。"


def test_rewrite_hallucination_rejected(fake_chat):
    fake_chat["reply"] = "进击的巨人讲的是：巨人与人类的战争。"
    assert ml.tool_small_llm_rewrite("进击的巨人讲什么", SRC_ATTACK) is None


def test_rewrite_too_long_rejected(fake_chat):
    fake_chat["reply"] = "这是" + "很长" * 40
    assert ml.tool_small_llm_rewrite("问", SRC_AK, max_chars=40) is None


def test_rewrite_strips_quotes(fake_chat):
    fake_chat["reply"] = "「明日方舟是一款策略塔防及收集养成类游戏。」"
    got = ml.tool_small_llm_rewrite("问", SRC_AK)
    assert got is not None and not got.startswith("「")


def test_rewrite_empty_source(fake_chat):
    fake_chat["reply"] = "随便说点什么"
    assert ml.tool_small_llm_rewrite("问", "") is None
    assert fake_chat["calls"] == []      # 没原文就不该白调一次模型

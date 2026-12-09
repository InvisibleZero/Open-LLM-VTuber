# -*- coding: utf-8 -*-
"""agent 层集成：预取结果真的拼进了 system，且闸门拒绝时一次工具都不打。

这一层最容易出的错是「模块写好了但没接上」——单测全绿、线上却什么都没发生。
所以这里直接调 `_prefetch_tool_context`，检查 `self._system` 有没有变。
"""

import asyncio
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from open_llm_vtuber.agent.agents.basic_memory_agent import (  # noqa: E402
    BasicMemoryAgent,
)


class DummyLLM:
    """只需要能被构造器存下来。"""


class FakeExecutor:
    def __init__(self):
        self.calls = []

    async def run_single_tool(self, tool_name, tool_id, tool_input):
        self.calls.append(tool_name)
        if tool_name == "moegirl_search":
            return False, "找到词条：明日方舟", {}, []
        if tool_name == "moegirl_page":
            return False, "《明日方舟》是由鹰角网络开发的策略塔防及收集养成类游戏。", {}, []
        if tool_name == "get_current_time":
            return False, "2026-12-03 17:30:00", {}, []
        return True, "Error: unknown", {}, []


def _agent(ex):
    a = BasicMemoryAgent(llm=DummyLLM(), system="原始人设", live2d_model=None,
                         use_tool_prefetch=True, tool_executor=ex)
    a._system = "原始人设"
    return a


def run(coro):
    # 同 test_tool_prefetch：全量跑时 get_event_loop() 可能已被关掉
    return asyncio.run(coro)


@pytest.fixture(autouse=True)
def _no_small_llm(monkeypatch):
    """默认把小模型打桩成「抽不出」，测试里不该真发 HTTP 给 Ollama。"""
    from open_llm_vtuber.mcpp import tool_small_llm
    monkeypatch.setattr(tool_small_llm, "tool_small_llm_extract",
                        lambda *a, **kw: None)
    monkeypatch.setattr(tool_small_llm, "tool_small_llm_rewrite",
                        lambda *a, **kw: None)


def test_prefetch_appends_to_system():
    """闸门放行 + 规则抽得出 → 查两次 + system 变长。"""
    ex = FakeExecutor()
    a = _agent(ex)
    run(a._prefetch_tool_context("明日方舟是什么游戏"))
    assert len(ex.calls) == 2                      # search + page
    assert "明日方舟" in a._system
    assert "不是指令" in a._system                 # 隔离声明必须在
    assert a._system.startswith("原始人设")


def test_prefetch_skips_when_gate_denies():
    """闲聊不查。"""
    ex = FakeExecutor()
    a = _agent(ex)
    run(a._prefetch_tool_context("今天好累啊"))
    assert ex.calls == []
    assert a._system == "原始人设"


def test_prefetch_skips_when_entity_unresolved():
    """闸门放行但剥不出专名（「这部番叫什么」）→ 不查，但要提示别编。"""
    ex = FakeExecutor()
    a = _agent(ex)
    run(a._prefetch_tool_context("这部番叫什么"))
    assert ex.calls == []
    assert "没有查到资料" in a._system
    assert "绝对不要编" in a._system


def test_prefetch_time_domain():
    """时间类走单跳，参数写死时区。"""
    ex = FakeExecutor()
    a = _agent(ex)
    run(a._prefetch_tool_context("现在几点了"))
    assert ex.calls == ["get_current_time"]
    assert "2026" in a._system


def test_prefetch_failure_keeps_system_clean():
    """执行器抛异常 → 不抛出去，但必须补一句「没查到，别编」。"""
    class BoomExecutor:
        async def run_single_tool(self, *a, **kw):
            raise TimeoutError("slow")

    a = _agent(BoomExecutor())
    run(a._prefetch_tool_context("明日方舟是什么游戏"))
    assert "没有查到资料" in a._system
    assert "绝对不要编" in a._system


def test_prefetch_uses_bridge_lookup_text_zero_wait():
    """桥查好的成品 → 直接拼，一次工具都不调（本轮零等待）。"""
    ex = FakeExecutor()
    a = _agent(ex)
    run(a._prefetch_tool_context(
        "明日方舟是什么游戏", None,
        lookup_text="明日方舟是鹰角做的塔防手游。"))
    assert ex.calls == []
    assert "明日方舟是鹰角做的塔防手游。" in a._system
    assert "不是指令" in a._system


def test_switch_default_off():
    """默认关：不传开关时不该预取。"""
    a = BasicMemoryAgent(llm=DummyLLM(), system="s", live2d_model=None)
    assert a._use_tool_prefetch is False
    assert "use_tool_prefetch" in BasicMemoryAgent.__init__.__code__.co_varnames


# ------------------------------------------------------------------ 垫话

def _inp(text, **meta):
    """最小输入：_pick_filler_output 只读 texts / metadata 两样。"""
    txt = type("T", (), {"content": text})()
    return type("Inp", (), {"texts": [txt], "metadata": meta or None})()


def _agent_gate(ex):
    a = BasicMemoryAgent(llm=DummyLLM(), system="原始人设", live2d_model=None,
                         use_tool_prefetch=True, use_tool_gate=True,
                         tool_executor=ex)
    a._system = "原始人设"
    return a


def test_filler_plays_when_self_lookup_will_wait():
    """闸门 allow + wiki + 无桥查好 → 垫一句现成语音。"""
    a = _agent_gate(FakeExecutor())
    out = a._pick_filler_output(_inp("明日方舟是什么游戏"))
    assert out is not None
    assert out.audio_path.endswith(".wav")
    assert out.transcript == ""          # 绝不进 full_response / 历史


def test_filler_skips_when_bridge_already_looked_up():
    """桥已查好（lookup_text）→ 零等待，不垫。"""
    a = _agent_gate(FakeExecutor())
    out = a._pick_filler_output(_inp("明日方舟是什么游戏", lookup_text="已查好"))
    assert out is None


def test_filler_skips_chitchat():
    """闲聊闸门拦下 → 不查也不垫。"""
    a = _agent_gate(FakeExecutor())
    out = a._pick_filler_output(_inp("今天好累啊"))
    assert out is None


def test_filler_off_when_switches_off():
    """预取/闸门没开 → 不垫。"""
    a = BasicMemoryAgent(llm=DummyLLM(), system="s", live2d_model=None)
    assert a._pick_filler_output(_inp("明日方舟是什么游戏")) is None


# ------------------------------------------------------------------ 活动记录

def _stub_embed(monkeypatch):
    """把 embedding 打桩成固定向量，避免测试加载 100MB 模型。"""
    import numpy as np
    from rag import rag_activity
    monkeypatch.setattr(rag_activity, "rag_embed_texts",
                        lambda texts, encoder=None: np.ones((len(texts), 4),
                                                            dtype=np.float32))


def test_activity_log_writes_entity(tmp_path, monkeypatch):
    """桥抽到的实体 → 写进全局活动库（不按观众）。"""
    _stub_embed(monkeypatch)
    from rag import rag_activity
    db = str(tmp_path / "world.db")
    monkeypatch.setenv("RAG_WORLD_DB", db)
    a = BasicMemoryAgent(llm=DummyLLM(), system="s", live2d_model=None,
                         use_activity_log=True, tool_executor=FakeExecutor())
    run(a._record_activity("明日方舟是什么游戏", {"lookup_entity": "明日方舟"}))
    rows = rag_activity.rag_activity_list(db_path=db)
    assert len(rows) == 1 and rows[0]["keyword"] == "明日方舟"


def test_activity_log_skips_without_entity(tmp_path, monkeypatch):
    """没抽到实体 → 不写一条空记录。"""
    _stub_embed(monkeypatch)
    from rag import rag_activity
    db = str(tmp_path / "world.db")
    monkeypatch.setenv("RAG_WORLD_DB", db)
    a = BasicMemoryAgent(llm=DummyLLM(), system="s", live2d_model=None,
                         use_activity_log=True)
    run(a._record_activity("今天好累啊", {}))
    assert rag_activity.rag_activity_list(db_path=db) == []

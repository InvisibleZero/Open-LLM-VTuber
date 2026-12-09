# -*- coding: utf-8 -*-
"""弹幕旁路抽词器单测。

要钉住三件事：
    1. **严格串行**——同时最多一条在跑（主 AI 来抢时最多等一条）
    2. **三态脏标记**——「抽了但没有」必须是 done+entity空，不能和 pending 混
    3. 抽词挂了不能影响调度——标 failed，继续下一条
"""

import asyncio
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from open_llm_vtuber.live.danmaku_extract import (   # noqa: E402
    DANMAKU_EXTRACT_DONE,
    DANMAKU_EXTRACT_FAILED,
    DANMAKU_EXTRACT_PENDING,
    DanmakuExtractWorker,
)


def run_until(worker, payloads, timeout=3.0):
    """起 worker、喂 payload、等全部处理完、停掉。"""

    async def _go():
        w = worker
        task = asyncio.create_task(w.run())
        for p in payloads:
            w.submit(p)
        import time
        t0 = time.time()
        while time.time() - t0 < timeout:
            if all(p.get("extract") in (DANMAKU_EXTRACT_DONE, DANMAKU_EXTRACT_FAILED)
                   for p in payloads):
                break
            await asyncio.sleep(0.01)
        w.stop()
        try:
            await asyncio.wait_for(task, timeout=2)
        except asyncio.TimeoutError:
            task.cancel()
        return payloads

    return asyncio.run(_go())


def test_submit_marks_pending():
    w = DanmakuExtractWorker(extract=lambda t: None)
    p = {"text": "明日方舟是什么"}
    assert w.submit(p) == DANMAKU_EXTRACT_PENDING
    assert p["extract"] == DANMAKU_EXTRACT_PENDING and p["entity"] is None


def test_extract_writes_back_entity():
    w = DanmakuExtractWorker(extract=lambda t: "明日方舟", idle_sleep=0)
    p = {"text": "明日方舟新出的那个角色有点难以评价"}
    run_until(w, [p])
    assert p["extract"] == DANMAKU_EXTRACT_DONE
    assert p["entity"] == "明日方舟"


def test_no_entity_is_done_not_pending():
    """抽完了但没东西可查 —— 必须是 done+空，不能停在 pending。"""
    w = DanmakuExtractWorker(extract=lambda t: None, idle_sleep=0)
    p = {"text": "今天好累啊"}
    run_until(w, [p])
    assert p["extract"] == DANMAKU_EXTRACT_DONE
    assert p["entity"] is None
    assert w.stat["empty"] == 1 and w.stat["hit"] == 0


def test_failure_marks_failed_and_continues():
    def boom(t):
        if "炸" in t:
            raise RuntimeError("模型挂了")
        return "原神"

    w = DanmakuExtractWorker(extract=boom, idle_sleep=0)
    bad, good = {"text": "这句要炸"}, {"text": "原神是什么"}
    run_until(w, [bad, good])
    assert bad["extract"] == DANMAKU_EXTRACT_FAILED
    assert good["extract"] == DANMAKU_EXTRACT_DONE and good["entity"] == "原神"


def test_strict_serial():
    """同时最多一条在跑。"""

    async def _go():
        live = {"now": 0, "max": 0}

        def slow(t):
            live["now"] += 1
            live["max"] = max(live["max"], live["now"])
            import time
            time.sleep(0.03)          # 同步阻塞，模拟 HTTP
            live["now"] -= 1
            return "x"

        w = DanmakuExtractWorker(extract=slow, idle_sleep=0)
        task = asyncio.create_task(w.run())
        ps = [{"text": f"q{i}"} for i in range(5)]
        for p in ps:
            w.submit(p)
        import time
        t0 = time.time()
        while time.time() - t0 < 5:
            if all(p.get("extract") == DANMAKU_EXTRACT_DONE for p in ps):
                break
            await asyncio.sleep(0.01)
        w.stop()
        try:
            await asyncio.wait_for(task, timeout=2)
        except asyncio.TimeoutError:
            task.cancel()
        return live["max"], ps

    peak, ps = asyncio.run(_go())
    assert peak == 1, f"出现了并发 {peak}，应当严格串行"
    assert all(p["extract"] == DANMAKU_EXTRACT_DONE for p in ps)


def test_backlog_drops_oldest():
    w = DanmakuExtractWorker(extract=lambda t: None, max_backlog=2)
    ps = [{"text": f"q{i}"} for i in range(4)]
    for p in ps:
        w.submit(p)
    # 前两条被丢
    assert ps[0]["extract"] == DANMAKU_EXTRACT_FAILED
    assert ps[1]["extract"] == DANMAKU_EXTRACT_FAILED
    assert w.stat["dropped"] == 2
    assert w.backlog() == 2


def test_lookup_runs_after_extract():
    """抽到词就把百科查完——主服务拿到成品，不用等网络。"""
    def lookup(entity, question):
        assert entity == "明日方舟"
        return "明日方舟是鹰角做的塔防手游。"

    w = DanmakuExtractWorker(extract=lambda t: "明日方舟",
                             lookup=lookup, idle_sleep=0)
    p = {"text": "明日方舟新出的那个角色有点难以评价"}
    run_until(w, [p])
    assert p["lookup_text"] == "明日方舟是鹰角做的塔防手游。"
    assert p["lookup_ms"] >= 0
    assert w.stat["lookup_hit"] == 1


def test_lookup_skipped_when_no_entity():
    """没抽到词就不查，别浪费两秒网络。"""
    called = []
    w = DanmakuExtractWorker(extract=lambda t: None,
                             lookup=lambda e, q: called.append(e) or "x",
                             idle_sleep=0)
    p = {"text": "今天好累啊"}
    run_until(w, [p])
    assert called == []
    assert p.get("lookup_text") is None


def test_lookup_failure_is_soft():
    """查百科挂了 → lookup_text 置空，抽词结果照常保留。"""
    def boom(e, q):
        raise TimeoutError("萌娘超时")

    w = DanmakuExtractWorker(extract=lambda t: "原神", lookup=boom, idle_sleep=0)
    p = {"text": "原神是什么"}
    run_until(w, [p])
    assert p["entity"] == "原神"
    assert p["lookup_text"] == ""
    assert w.stat["lookup_miss"] == 1


def test_extract_timeout_marks_failed_and_moves_on():
    """抽词卡住 → 硬超时标 failed，继续下一条（队列不能因一条停摆）。"""
    import time as _t

    def slow(t):
        _t.sleep(1.5)
        return "x"

    w = DanmakuExtractWorker(extract=slow, extract_timeout=0.2, idle_sleep=0)
    p = {"text": "很慢的一句"}
    run_until(w, [p], timeout=5)
    assert p["extract"] == DANMAKU_EXTRACT_FAILED
    assert w.stat["timeout"] >= 1


def test_lookup_timeout_is_soft():
    """预查卡住 → 只丢这一条的预查结果，抽词结果保留。"""
    import time as _t

    def slow_lookup(e, q):
        _t.sleep(1.5)
        return "不该等到"

    w = DanmakuExtractWorker(extract=lambda t: "原神",
                             lookup=slow_lookup, lookup_timeout=0.2,
                             idle_sleep=0)
    p = {"text": "原神是什么"}
    run_until(w, [p], timeout=5)
    assert p["entity"] == "原神"
    assert p["lookup_text"] == ""
    assert w.stat["timeout"] >= 1


def test_stat_line_readable():
    w = DanmakuExtractWorker(extract=lambda t: "x", idle_sleep=0)
    run_until(w, [{"text": "原神是什么"}])
    line = w.stat_line()
    assert "提交" in line and "命中" in line and "积压" in line

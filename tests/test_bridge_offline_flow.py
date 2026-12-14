"""Offline bridge contract: fake platform callbacks and an in-memory backend.

Don't run the CLI or LiveBridge.main(): those entry points use live configuration,
PID files and network connections. Run the real bridge logic between the stubs.
"""

import asyncio
import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import live_bridge as lb  # noqa: E402
from evaluators.intake import check_intake  # noqa: E402


@pytest.fixture
def offline_bridge(monkeypatch):
    monkeypatch.setattr(lb, "build_lookup", lambda: None)
    monkeypatch.setattr(lb, "load_sensitive_words", lambda: ["测试禁词"])
    # Only the bridge sees the fake wall clock; asyncio deadlines stay real.
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(lb, "time", SimpleNamespace(time=lambda: clock.now))
    monkeypatch.setattr(lb, "DANMAKU_COOLDOWN", 0)
    monkeypatch.setattr(
        lb.websockets,
        "connect",
        AsyncMock(side_effect=AssertionError("real WS forbidden")),
    )
    monkeypatch.setitem(
        sys.modules, "live_program", SimpleNamespace(live_program_current=lambda: {})
    )
    events = []
    monkeypatch.setitem(
        sys.modules, "panel_events", SimpleNamespace(panel_events_write=events.append)
    )
    bridge = lb.LiveBridge(room_ids=[1])  # no credentials; all external I/O is stubbed
    submit = Mock()
    monkeypatch.setattr(bridge.extract_worker, "submit", submit)
    return bridge, clock, events, submit


async def bounded(awaitable):
    """Fail rather than hang on a lost wakeup; this is not a timing assertion."""
    return await asyncio.wait_for(awaitable, timeout=3)


@asynccontextmanager
async def running(coro):
    task = asyncio.create_task(coro)
    try:
        yield task
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


class MemoryWS:
    def __init__(self):
        self.sent = asyncio.Queue()
        self.incoming = asyncio.Queue()

    async def send(self, raw):
        self.sent.put_nowait(json.loads(raw))

    def receive(self, **frame):
        self.incoming.put_nowait(json.dumps(frame))

    def __aiter__(self):
        return self

    async def __anext__(self):
        raw = await self.incoming.get()
        if isinstance(raw, Exception):
            raise raw
        return raw


def fake_platform(monkeypatch):
    """Capture the real adapter's registered handler, without any SDK or HTTP I/O."""
    started = asyncio.Queue()
    closed = Mock()

    class Client:
        def __init__(self, room_id, session):
            self.room_id = room_id

        def set_handler(self, handler):
            self.handler = handler

        def start(self):
            started.put_nowait(self)

        async def stop_and_close(self):
            closed()

    @asynccontextmanager
    async def session(*, cookies):
        assert cookies == {}
        yield object()

    sdk = ModuleType("blivedm")
    sdk.BLiveClient = Client
    monkeypatch.setitem(sys.modules, "blivedm", sdk)
    monkeypatch.setitem(
        sys.modules, "blivedm.handlers", SimpleNamespace(BaseHandler=object)
    )
    monkeypatch.setitem(
        sys.modules,
        "blivedm.models",
        SimpleNamespace(web=SimpleNamespace(DanmakuMessage=object)),
    )
    monkeypatch.setitem(sys.modules, "aiohttp", SimpleNamespace(ClientSession=session))
    return started, closed


@pytest.mark.parametrize(
    ("message", "reason"),
    [
        ("今" * (lb.MAX_CHAR + 1), "太长"),
        ("？？！", "纯符号"),
        ("看看 https://example.invalid", "含链接"),
        ("包含测试禁词", "命中黑名单"),
    ],
    ids=["too-long", "symbols", "url", "blacklist"],
)
def test_intake_rules_drop_without_queueing_or_extracting(
    offline_bridge, message, reason
):
    bridge, _, events, submit = offline_bridge
    asyncio.run(bridge.on_danmaku("观众", message, uid="42"))
    assert bridge.queue == []
    assert bridge.stat_skip == {reason: 1}
    assert events == [
        {
            "type": "intake_drop",
            "drop_reason": reason,
            "sender": {"ref": "bilibili:42", "name": "观众"},
            "input": {"raw": message},
        }
    ]
    submit.assert_not_called()


def test_intake_user_cooldown_and_cross_user_duplicate(offline_bridge):
    bridge, clock, events, _ = offline_bridge

    async def scenario():
        await bridge.on_danmaku("甲", "主播今天播什么", uid="1")
        await bridge.on_danmaku("甲", "另外想问几点下播", uid="1")
        await bridge.on_danmaku("乙", " 主播今天播什么 ", uid="2")
        clock.now += max(lb.USER_COOLDOWN, lb.DUPLICATE_WINDOW)
        await bridge.on_danmaku("甲", "主播今天播什么", uid="1")

    asyncio.run(scenario())
    assert [(e["type"], e.get("drop_reason")) for e in events] == [
        ("intake", None),
        ("intake_drop", "该用户冷却中"),
        ("intake_drop", "复读"),
        ("intake", None),
    ]
    assert len(bridge.queue) == 2


def test_sdk_callbacks_to_reply_in_priority_order(offline_bridge, monkeypatch):
    bridge, clock, events, submit = offline_bridge
    started, closed = fake_platform(monkeypatch)

    async def scenario():
        ws = bridge.ws = MemoryWS()

        # Seed both side-channel outcomes explicitly; no small model or lookup runs.
        def extraction(payload):
            if payload.get("uid") == "42":
                payload.update(
                    extract=lb.DANMAKU_EXTRACT_DONE, entity="白鹭", lookup_text="一种鸟"
                )
            elif payload["kind"] == "danmaku":
                payload.update(extract="pending", entity="不可传递")

        submit.side_effect = extraction
        monkeypatch.setattr(bridge, "_should_record_said", lambda _: False)
        # Synchronize all SDK callbacks on their actual enqueue boundary.
        enqueued = asyncio.Queue()
        enqueue = bridge._enqueue

        async def observe_enqueue(payload):
            await enqueue(payload)
            enqueued.put_nowait(payload)

        monkeypatch.setattr(bridge, "_enqueue", observe_enqueue)
        async with running(bridge.run_bilibili()), running(bridge._recv_loop()):
            client = await bounded(started.get())
            handler = client.handler
            handler._on_danmaku(
                client, SimpleNamespace(uname="观众", msg=" 主播认识白鹭吗 ", uid=42)
            )
            intake = await bounded(enqueued.get())
            assert (intake["kind"], intake["uid"]) == ("danmaku", "42")
            assert check_intake(events[0])["codes"] == []
            async with running(bridge.worker()):
                assert await bounded(ws.sent.get()) == {
                    "type": "text-input",
                    "text": "主播认识白鹭吗",
                    "sender": {"uid": "42", "name": "观众"},
                    "lookup_entity": "白鹭",
                    "lookup_text": "一种鸟",
                }
                # Queue more input during the first reply. Paid entries overtake the earlier
                # question; equal priority SC and guard keep callback order.
                handler._on_danmaku(
                    client, SimpleNamespace(uname="路人", msg="几点下播？", uid=43)
                )
                handler._on_gift(
                    client,
                    SimpleNamespace(
                        uname="送礼者",
                        gift_name="小花",
                        num=1,
                        coin_type="gold",
                        total_coin=1000,
                    ),
                )
                handler._on_super_chat(
                    client,
                    SimpleNamespace(uname="付费观众", message="谢谢分享", price=30),
                )
                handler._on_buy_guard(
                    client,
                    SimpleNamespace(username="舰员", price=198000, guard_level=3),
                )
                for _ in range(4):
                    await bounded(enqueued.get())
                assert bridge.busy and ws.sent.empty()
                assert [(p["kind"], p["prio"]) for p in bridge.queue] == [
                    ("sc", lb.PRIO_HIGH),
                    ("guard", lb.PRIO_HIGH),
                    ("gift", lb.PRIO_HIGHISH),
                    ("danmaku", lb.PRIO_MID),
                ]
                assert [
                    (event["kind"], event["paid_yuan"], event["guard_level"])
                    for event in events[2:]
                ] == [
                    ("gift", 1.0, 0),
                    ("sc", 30.0, None),
                    ("guard", 198.0, 3),
                ]
                ws.receive(type="full-text", text="白鹭是一种鸟。")
                ws.receive(type="backend-synth-complete")
                for sender, text_value in [
                    ("付费观众", "谢谢分享"),
                    ("舰员", "开通了舰长"),
                    ("送礼者", "送出了 小花 x1"),
                ]:
                    assert await bounded(ws.sent.get()) == {
                        "type": "text-input",
                        "text": text_value,
                        "sender": {"uid": "", "name": sender},
                        "task_hint": "这条是礼物 / 舰长 / SC，用一句话表示感谢。",
                    }
                    ws.receive(type="backend-synth-complete")
                assert await bounded(ws.sent.get()) == {
                    "type": "text-input",
                    "text": "几点下播？",
                    "sender": {"uid": "43", "name": "路人"},
                }
                assert bridge.last_ai_text == "白鹭是一种鸟。"
                assert bridge.last_reply_time == clock.now
        closed.assert_called_once_with()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "reply",
    ["backend-synth-complete", "error", None],
    ids=["synth-complete", "backend-error", "missing-reply"],
)
def test_worker_wakes_and_continues_after_reply_or_timeout(
    offline_bridge, monkeypatch, reply
):
    bridge, _, _, _ = offline_bridge
    if reply is None:
        # Real timeout path, immediate deadline: no sleep or wall-clock race.
        monkeypatch.setattr(lb, "WAIT_REPLY_TIMEOUT", 0)

    async def scenario():
        ws = bridge.ws = MemoryWS()
        waiting = asyncio.Event()
        wake = bridge._queue_wake.wait

        async def observe_wait():
            waiting.set()
            return await wake()

        monkeypatch.setattr(bridge._queue_wake, "wait", observe_wait)
        async with running(bridge.worker()), running(bridge._recv_loop()):
            await bounded(waiting.wait())
            await bridge.on_danmaku("甲", "主播在吗", uid="1")
            await bridge.on_danmaku("乙", "主播今天播什么", uid="2")
            first = await bounded(ws.sent.get())
            assert first["sender"]["uid"] == "1"
            if reply is not None:
                assert bridge.busy and ws.sent.empty()
                ws.receive(type=reply)
            second = await bounded(ws.sent.get())
            assert second["sender"]["uid"] == "2"
            waiting.clear()
            if reply is not None:
                ws.receive(type=reply)
            await bounded(waiting.wait())
            assert not bridge.busy and bridge.queue == [] and bridge.ws is ws
            if reply is None:
                assert not bridge.reply_done.is_set()

    asyncio.run(scenario())


def test_worker_drops_payload_that_expires_while_waiting_for_busy(
    offline_bridge, monkeypatch
):
    bridge, clock, _, _ = offline_bridge
    monkeypatch.setattr(lb, "WAIT_REPLY_TIMEOUT", 0)

    async def scenario():
        ws = bridge.ws = MemoryWS()
        await bridge.on_danmaku("甲", "主播在吗", uid="1")
        bridge.busy = True
        waiting_for_busy = asyncio.Event()
        allow_reply = asyncio.Event()

        async def wait_for_busy(_delay):
            waiting_for_busy.set()
            await allow_reply.wait()

        # Replace sleep only for the bridge, not the event loop or test deadlines.
        monkeypatch.setattr(
            lb,
            "asyncio",
            SimpleNamespace(wait_for=asyncio.wait_for, sleep=wait_for_busy),
        )
        async with running(bridge.worker()):
            await bounded(waiting_for_busy.wait())
            assert bridge.queue == []  # the worker already popped the older question
            clock.now += lb.EXPIRE_HIGHISH_S + 1
            await bridge.on_super_chat("乙", "谢谢主播", price=30)
            bridge.busy = False
            allow_reply.set()
            # This must be the first frame: the popped item expired off-queue.
            assert (await bounded(ws.sent.get()))["text"] == "谢谢主播"

    asyncio.run(scenario())


@pytest.mark.parametrize("broken_side", ["recv", "send"])
def test_socket_error_clears_connection(offline_bridge, broken_side):
    bridge, clock, _, _ = offline_bridge

    async def scenario():
        ws = bridge.ws = MemoryWS()
        if broken_side == "recv":
            ws.incoming.put_nowait(OSError("offline receive failure"))
            await bounded(bridge._recv_loop())
        else:
            ws.send = AsyncMock(side_effect=OSError("offline send failure"))
            await bridge.on_danmaku("甲", "主播在吗", uid="1")
            await bounded(bridge._speak(bridge.queue.pop(0)))
            ws.send.assert_awaited_once()
            assert not bridge.busy and bridge.last_reply_time == clock.now
        assert bridge.ws is None

    asyncio.run(scenario())

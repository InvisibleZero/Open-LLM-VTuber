"""桥的接入埋点（坑 1）契约：**落什么字段、什么时候不落**。

## 为什么要这组测试

`_note_intake` / `_note_intake_drop` 是「为什么这条没回」的唯一事后证据，
但它们都是 `try/except` 包住的旁路 —— 写错了不会报错，只是安静地少一条数据。
所以这里用**假 `panel_events` 模块**把写入截下来，逐字段断言：

- 进队的那条：`type=intake` + `sender.ref`（含 uid）+ `kind` + `prio`
- 被挡在门外的那条：`type=intake_drop` + `drop_reason`
- **测试模式一条都不写**（否则跑测几十条假弹幕会把真水位冲掉）
- `uid` 真的从回调走到了 payload（2026-12-09 之前它根本没被传下来，记忆按人隔离因此失效）

假模块用 `monkeypatch.setitem(sys.modules, "panel_events", fake)` 注入 ——
桥里是 `import panel_events as _pe`，所以替换 sys.modules 就够，不用改桥的代码。
"""

import asyncio
import os
import sys
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import live_bridge as lb  # noqa: E402


class _FakePanelEvents:
    """只实现桥用到的那个函数：`panel_events_write(event)`。"""

    def __init__(self):
        self.events = []

    def panel_events_write(self, event):
        self.events.append(event)
        return True


def _bridge(monkeypatch, test_mode=False):
    fake = _FakePanelEvents()
    monkeypatch.setitem(sys.modules, "panel_events", fake)
    monkeypatch.setitem(sys.modules, "live_program", SimpleNamespace(live_program_current=lambda: {}))
    monkeypatch.setattr(lb, "build_lookup", lambda: None)
    b = lb.LiveBridge(room_ids=[], test_mode=test_mode)
    # 抽词器不真跑：本测试只验埋点，不验旁路抽词。
    b.extract_worker.submit = lambda payload: "pending"
    return b, fake


def test_intake_event_fields(monkeypatch):
    """进队那条：身份带 uid、类型带 kind、排队带 prio。"""
    b, fake = _bridge(monkeypatch)
    b._note_intake({"kind": "danmaku", "uname": "小明", "text": "主播好",
                    "uid": "12345", "prio": 2})
    assert len(fake.events) == 1
    ev = fake.events[0]
    assert ev["type"] == "intake"
    assert ev["sender"] == {"ref": "bilibili:12345", "name": "小明"}
    assert ev["input"] == {"raw": "主播好"}
    assert ev["kind"] == "danmaku"
    assert ev["prio"] == 2


def test_intake_drop_reason(monkeypatch):
    """被挡在门外那条：必须带原因，否则「为什么没回」还是查不出。"""
    b, fake = _bridge(monkeypatch)
    b._note_intake_drop("太短", "小明", "哦", "12345")
    ev = fake.events[0]
    assert ev["type"] == "intake_drop"
    assert ev["drop_reason"] == "太短"
    assert ev["sender"]["ref"] == "bilibili:12345"


def test_test_mode_writes_nothing(monkeypatch):
    """测试模式不写：跑测/单测的假弹幕不该进真实事件流。"""
    b, fake = _bridge(monkeypatch, test_mode=True)
    b._note_intake({"kind": "danmaku", "uname": "u", "text": "主播好", "uid": "1", "prio": 2})
    b._note_intake_drop("复读", "u", "主播好", "1")
    assert fake.events == []


def test_danmaku_uid_reaches_payload(monkeypatch):
    """uid 从回调传进 payload —— 主服务靠它拼 `bilibili:<uid>` 当记忆主键。"""
    b, fake = _bridge(monkeypatch)
    asyncio.run(b.on_danmaku("小明", "主播今天播到几点", uid="12345"))
    assert b.queue, "这条该入队"
    assert b.queue[-1].get("uid") == "12345"
    assert fake.events[0]["type"] == "intake"


def test_skip_writes_drop(monkeypatch):
    """被 `should_skip` 挡掉的也留痕，且理由与判定一致。"""
    b, fake = _bridge(monkeypatch)
    asyncio.run(b.on_danmaku("小明", "哦", uid="1"))       # 1 字，判「太短」
    assert not b.queue, "太短的弹幕不该入队"
    drops = [e for e in fake.events if e.get("type") == "intake_drop"]
    assert drops and drops[0]["drop_reason"] == "太短"

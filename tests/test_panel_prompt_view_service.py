# -*- coding: utf-8 -*-
"""panel 提示词只读视图（本批）特征测试。

先把旧 panel.prompt_layers_view / prompt_program_view / prompt_probe_hash /
activity_list_view / prompt_bundle_view 的行为钉住并跑基线，再迁到
console/services/prompt_view_service.py；迁移后同一批用例必须逐条给出同样结果，
证明：

- 五个只读入口的入参形状、返回键、返回值与调用次数逐字不变；
- prompt_program_view 仍按「调用时」解析 prompt_probe_hash（外部 monkeypatch 生效）；
- activity_list_view 的 items/options/sources/activity_current 归属与去重规则不变；
- prompt_bundle_view 的 active 字段裁剪、None 分支与 state/items/drift 原样返回不变；
- 没有任何异常捕获范围变化（这些入口原本就不吞异常）；
- 服务不反向 import panel / panel_events，prompt_stack / live_program / rag
  的延迟导入全部由 panel 侧注入。

所有假件都在内存里；不读真实企划库、活动记录、提示词层表或包状态，
不启动服务 / 网络 / 实播，也不写任何真实业务数据。
"""

import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import panel  # noqa: E402


# ---------------------------------------------------------------- 假模块工具


def _fake_pkg(monkeypatch, name):
    """在 sys.modules 里放一个空包，供 `from pkg.sub import x` 使用。"""
    mod = types.ModuleType(name)
    mod.__path__ = []
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


def _fake_sub(monkeypatch, name):
    mod = types.ModuleType(name)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


def _recorder(store, key, result):
    """记录调用参数的假实现：返回值固定，调用按 (key, args, kwargs) 记下。"""

    def fn(*args, **kwargs):
        store.append((key, args, kwargs))
        return result

    return fn


# ---------------------------------------------------------------- 提示词层


@pytest.fixture
def layers_env(monkeypatch):
    pkg = _fake_pkg(monkeypatch, "prompt_stack")
    spec = {
        "version": 3,
        "layers": [{"id": "identity", "budget": 100}, {"id": "program", "budget": 50}],
        "total_budget_tokens": 4000,
    }
    calls = []
    pkg.prompt_layer_spec = _recorder(calls, "spec", spec)
    pkg.prompt_layer_budget_total = _recorder(calls, "budget", 123)
    pkg.prompt_layer_source_check = _recorder(calls, "check", ["identity 来源缺失"])
    return {"spec": spec, "calls": calls}


def test_prompt_layers_view_returns_contract(layers_env):
    out = panel.prompt_layers_view()
    assert out == {
        "ok": True,
        "version": 3,
        "layers": [{"id": "identity", "budget": 100}, {"id": "program", "budget": 50}],
        "budget_total": 123,
        "cap": 4000,
        "issues": ["identity 来源缺失"],
    }


def test_prompt_layers_view_reads_spec_without_strict(layers_env):
    panel.prompt_layers_view({"ignored": True})
    assert layers_env["calls"] == [
        ("spec", (), {"strict_sources": False}),
        ("budget", (layers_env["spec"],), {}),
        ("check", (layers_env["spec"],), {}),
    ]


# ---------------------------------------------------------------- 企划 / 指纹


@pytest.fixture
def program_env(monkeypatch):
    _fake_pkg(monkeypatch, "prompt_stack")
    turn = _fake_sub(monkeypatch, "prompt_stack.prompt_turn")
    live = _fake_pkg(monkeypatch, "live_program")
    calls = []
    lib = {"version": 2, "items": [{"id": "game", "label": "游戏"}]}
    current = {"id": "game.s1", "sub": "s1", "label": "恐怖游戏"}
    live.live_program_lib = _recorder(calls, "lib", lib)
    live.live_program_current = _recorder(calls, "current", current)
    turn.prompt_turn_build = _recorder(calls, "build", {"system_hash": "h-base"})
    return {"lib": lib, "current": current, "calls": calls, "turn": turn}


def test_prompt_program_view_returns_lib_current_and_probe(program_env):
    out = panel.prompt_program_view()
    assert out == {
        "ok": True,
        "items": [{"id": "game", "label": "游戏"}],
        "current": {"id": "game.s1", "sub": "s1", "label": "恐怖游戏"},
        "probe_hash": "h-base",
    }
    assert [c[0] for c in program_env["calls"]] == ["lib", "current", "build"]


def test_prompt_program_view_uses_patched_probe(program_env, monkeypatch):
    """迁移前后都必须按调用时解析 panel.prompt_probe_hash。"""
    monkeypatch.setattr(panel, "prompt_probe_hash", lambda: "h-patched")
    out = panel.prompt_program_view()
    assert out["probe_hash"] == "h-patched"
    assert [c[0] for c in program_env["calls"]] == ["lib", "current"]


def test_prompt_probe_hash_default_utterance(program_env):
    assert panel.prompt_probe_hash() == "h-base"
    assert program_env["calls"] == [
        (
            "build",
            (),
            {
                "sender": {"ref": ""},
                "utterance": "预热",
                "marker": "PROBE",
                "use_rag": False,
            },
        ),
    ]


def test_prompt_probe_hash_custom_utterance(program_env):
    assert panel.prompt_probe_hash("测试") == "h-base"
    assert program_env["calls"][0][2]["utterance"] == "测试"


# ---------------------------------------------------------------- 活动记录


@pytest.fixture
def activity_env(monkeypatch):
    live = _fake_pkg(monkeypatch, "live_program")
    _fake_pkg(monkeypatch, "rag")
    activity = _fake_sub(monkeypatch, "rag.rag_activity")
    calls = []

    lib_items = [
        {"id": "game", "label": "游戏"},
        {"id": "video", "label": "视频"},
        {"id": "talk", "label": "杂谈"},
        {
            "id": "game.s1",
            "category": "game",
            "sub": "s1",
            "label": "恐怖游戏",
            "subjects": ["生化危机", "寂静岭"],
        },
        {
            "id": "video.s1",
            "category": "video",
            "sub": "s1",
            "label": "恐怖视频",
            "subjects": ["生化危机", "午夜凶铃"],
        },
        {
            "id": "talk.s1",
            "category": "talk",
            "sub": "s1",
            "label": "夜谈",
            "subjects": ["寂静岭"],
        },
    ]
    current = {
        "id": "game.s1",
        "sub": "s1",
        "label": "恐怖游戏",
        "subjects": ["生化危机", "寂静岭"],
    }
    items = [
        {
            "keyword": "生化危机",
            "program_id": "game.s1",
            "source_programs": "game.s1, video.s1",
            "mention_count": 3,
            "last_seen": "2026-12-10",
        },
        {
            "keyword": "零",
            "program_id": "game.s1",
            "source_programs": "",
            "mention_count": 1,
            "last_seen": "2026-12-11",
        },
        {
            "keyword": " 原神 ",
            "program_id": "game.s1",
            "source_programs": "game.s1",
            "mention_count": 2,
            "last_seen": "2026-12-09",
        },
    ]
    activity_current = {"program_id": "game.s1", "keyword": "生化危机"}

    live.live_program_lib = _recorder(calls, "lib", {"version": 2, "items": lib_items})
    live.live_program_current = _recorder(calls, "current", current)
    activity.rag_activity_list = _recorder(calls, "list", items)
    activity.rag_activity_current = _recorder(
        calls, "activity_current", activity_current
    )
    return {
        "calls": calls,
        "live": live,
        "activity": activity,
        "lib_items": lib_items,
        "current": current,
        "items": items,
    }


def test_activity_list_view_sub_program_contract(activity_env):
    out = panel.activity_list_view()
    assert out == {
        "ok": True,
        "items": activity_env["items"],
        "options": ["生化危机", "寂静岭", "零", "原神"],
        "sources": {
            "生化危机": [
                {
                    "sub": "game.s1",
                    "label": "恐怖游戏",
                    "category": "game",
                    "cat_label": "游戏",
                    "count": 3,
                    "last_seen": "2026-12-10",
                    "from": "activity",
                },
                # 旧实现只对切分后的项做 truthiness 判断、不 strip，
                # 所以 "game.s1, video.s1" 的第二项会带着前导空格进 sources。
                {
                    "sub": " video.s1",
                    "label": " video.s1",
                    "category": " video.s1",
                    "cat_label": " video.s1",
                    "count": 3,
                    "last_seen": "2026-12-10",
                    "from": "activity",
                },
                # 因为上面那条键带空格，config 里真正的 video.s1 没被判重，
                # 会再补一条 count=0 / from=config —— 这是旧实现的既成行为。
                {
                    "sub": "video.s1",
                    "label": "恐怖视频",
                    "category": "video",
                    "cat_label": "视频",
                    "count": 0,
                    "last_seen": None,
                    "from": "config",
                },
            ],
            "寂静岭": [
                {
                    "sub": "talk.s1",
                    "label": "夜谈",
                    "category": "talk",
                    "cat_label": "杂谈",
                    "count": 0,
                    "last_seen": None,
                    "from": "config",
                },
            ],
            "零": [
                {
                    "sub": "game.s1",
                    "label": "恐怖游戏",
                    "category": "game",
                    "cat_label": "游戏",
                    "count": 1,
                    "last_seen": "2026-12-11",
                    "from": "activity",
                },
            ],
        },
        "activity_current": {"program_id": "game.s1", "keyword": "生化危机"},
        "program": activity_env["current"],
        "lib": activity_env["lib_items"],
    }
    assert [c[0] for c in activity_env["calls"]] == [
        "current",
        "list",
        "activity_current",
        "lib",
    ]
    assert activity_env["calls"][1] == (
        "list",
        (),
        {"limit": 100, "program_id": "game.s1", "status": "active"},
    )


def test_activity_list_view_category_has_no_items(activity_env):
    activity_env["live"].live_program_current = _recorder(
        activity_env["calls"],
        "current",
        {"id": "game", "label": "游戏", "subjects": ["生化危机"]},
    )
    out = panel.activity_list_view()
    assert out["items"] == []
    assert out["options"] == ["生化危机"]
    assert out["sources"] == {
        "生化危机": [
            {
                "sub": "game.s1",
                "label": "恐怖游戏",
                "category": "game",
                "cat_label": "游戏",
                "count": 0,
                "last_seen": None,
                "from": "config",
            },
            {
                "sub": "video.s1",
                "label": "恐怖视频",
                "category": "video",
                "cat_label": "视频",
                "count": 0,
                "last_seen": None,
                "from": "config",
            },
        ],
    }
    # 当前是大类时不能按小类查活动记录
    assert [c[0] for c in activity_env["calls"]] == [
        "current",
        "activity_current",
        "lib",
    ]


def test_activity_list_view_drops_activity_current_from_other_program(activity_env):
    activity_env["activity"].rag_activity_current = _recorder(
        activity_env["calls"],
        "activity_current",
        {"program_id": "video.s1", "keyword": "午夜凶铃"},
    )
    assert panel.activity_list_view()["activity_current"] is None


def test_activity_list_view_keeps_same_program_activity_current(activity_env):
    assert panel.activity_list_view()["activity_current"] == {
        "program_id": "game.s1",
        "keyword": "生化危机",
    }


def test_activity_list_view_reads_lib_once(activity_env):
    panel.activity_list_view()
    assert [c[0] for c in activity_env["calls"]].count("lib") == 1


# ---------------------------------------------------------------- 出包状态


@pytest.fixture
def bundle_env(monkeypatch):
    _fake_pkg(monkeypatch, "prompt_stack")
    bundle = _fake_sub(monkeypatch, "prompt_stack.prompt_bundle")
    calls = []
    active = {
        "bundle_id": "b-1",
        "fingerprint": "fp-1",
        "created_at": "2026-12-10 20:00:00",
        "regression": {"passed_at": "2026-12-10 20:05:00"},
        "note": "首包",
        "extra": "不应出现在返回里",
    }
    state = {"active": "b-1"}
    items = [{"bundle_id": "b-1"}]
    drift = {"drifted": False}
    bundle.prompt_bundle_active = _recorder(calls, "active", active)
    bundle.prompt_bundle_state = _recorder(calls, "state", state)
    bundle.prompt_bundle_list = _recorder(calls, "list", items)
    bundle.prompt_bundle_drift = _recorder(calls, "drift", drift)
    return {
        "calls": calls,
        "active": active,
        "bundle": bundle,
        "state": state,
        "items": items,
        "drift": drift,
    }


def test_prompt_bundle_view_active_contract(bundle_env):
    out = panel.prompt_bundle_view()
    assert out == {
        "ok": True,
        "active": {
            "bundle_id": "b-1",
            "fingerprint": "fp-1",
            "created_at": "2026-12-10 20:00:00",
            "passed_at": "2026-12-10 20:05:00",
            "note": "首包",
        },
        "state": {"active": "b-1"},
        "items": [{"bundle_id": "b-1"}],
        "drift": {"drifted": False},
    }
    assert [c[0] for c in bundle_env["calls"]] == ["active", "state", "list", "drift"]


def test_prompt_bundle_view_empty_active_returns_none(bundle_env):
    bundle_env["bundle"].prompt_bundle_active = _recorder(
        bundle_env["calls"], "active", None
    )
    out = panel.prompt_bundle_view()
    assert out["active"] is None
    assert out["state"] == {"active": "b-1"}


def test_prompt_bundle_view_active_missing_optional_fields(bundle_env):
    bundle_env["bundle"].prompt_bundle_active = _recorder(
        bundle_env["calls"], "active", {"bundle_id": "b-2", "fingerprint": "fp-2"}
    )
    out = panel.prompt_bundle_view()
    assert out["active"] == {
        "bundle_id": "b-2",
        "fingerprint": "fp-2",
        "created_at": None,
        "passed_at": None,
        "note": None,
    }


def test_prompt_bundle_view_returns_collections_as_is(bundle_env):
    """state/items/drift 是原对象直出，不拷贝、不改写。"""
    out = panel.prompt_bundle_view()
    assert out["state"] is bundle_env["state"]
    assert out["items"] is bundle_env["items"]
    assert out["drift"] is bundle_env["drift"]


# ---------------------------------------------------------------- 服务独立测试

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _service():
    """延迟导入服务，保证迁移前也能先跑 panel 基线用例。"""
    from open_llm_vtuber.console.services import prompt_view_service

    return prompt_view_service


def test_service_imports_without_panel_or_panel_events():
    code = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "import open_llm_vtuber.console.services.prompt_view_service as s\n"
        "assert 'panel' not in sys.modules, 'service 反向导入了 panel'\n"
        "assert 'panel_events' not in sys.modules, 'service 反向导入了 panel_events'\n"
        "assert 'prompt_stack' not in sys.modules, 'service 顶层导入了 prompt_stack'\n"
        "assert 'live_program' not in sys.modules, 'service 顶层导入了 live_program'\n"
        "assert 'rag' not in sys.modules, 'service 顶层导入了 rag'\n"
        "assert s.prompt_probe_hash('x', build=lambda **kw: {'system_hash': kw['utterance']})"
        " == 'x'\n"
    ) % str(SRC)
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        check=True,
        capture_output=True,
        text=True,
    )


def test_service_prompt_layers_view_contract():
    svc = _service()
    spec = {"version": 1, "layers": [], "total_budget_tokens": 10}
    out = svc.prompt_layers_view(
        spec_fn=lambda **kw: spec, budget_fn=lambda s: 3, source_check_fn=lambda s: []
    )
    assert out == {
        "ok": True,
        "version": 1,
        "layers": [],
        "budget_total": 3,
        "cap": 10,
        "issues": [],
    }


def test_service_prompt_probe_hash_contract():
    svc = _service()
    seen = {}

    def build(**kw):
        seen.update(kw)
        return {"system_hash": "h"}

    assert svc.prompt_probe_hash(build=build) == "h"
    assert seen == {
        "sender": {"ref": ""},
        "utterance": "预热",
        "marker": "PROBE",
        "use_rag": False,
    }


def test_service_prompt_program_view_contract():
    svc = _service()
    out = svc.prompt_program_view(
        lib_fn=lambda: {"items": [1]},
        current_fn=lambda: {"id": "x"},
        probe_fn=lambda: "p",
    )
    assert out == {"ok": True, "items": [1], "current": {"id": "x"}, "probe_hash": "p"}


def test_service_activity_list_view_contract():
    svc = _service()
    out = svc.activity_list_view(
        current_fn=lambda: {"id": "game.s1", "sub": "s1", "subjects": ["A"]},
        list_fn=lambda **kw: [
            {
                "keyword": "A",
                "program_id": "game.s1",
                "source_programs": "game.s1",
                "mention_count": 2,
            },
            {"keyword": "B", "program_id": "game.s1"},
        ],
        activity_current_fn=lambda: {"program_id": "other"},
        lib_fn=lambda: {
            "items": [
                {"id": "game", "label": "游戏"},
                {"id": "game.s1", "category": "game", "sub": "s1", "label": "恐怖游戏"},
                {
                    "id": "video.s1",
                    "category": "video",
                    "sub": "s1",
                    "label": "视频",
                    "subjects": ["A"],
                },
            ]
        },
    )
    assert out["options"] == ["A", "B"]
    assert out["activity_current"] is None
    assert out["sources"]["A"] == [
        {
            "sub": "game.s1",
            "label": "恐怖游戏",
            "category": "game",
            "cat_label": "游戏",
            "count": 2,
            "last_seen": None,
            "from": "activity",
        },
        {
            "sub": "video.s1",
            "label": "视频",
            "category": "video",
            "cat_label": "video",
            "count": 0,
            "last_seen": None,
            "from": "config",
        },
    ]
    assert out["sources"]["B"] == [
        {
            "sub": "game.s1",
            "label": "恐怖游戏",
            "category": "game",
            "cat_label": "游戏",
            "count": 1,
            "last_seen": None,
            "from": "activity",
        },
    ]


def test_service_prompt_bundle_view_contract():
    svc = _service()
    out = svc.prompt_bundle_view(
        active_fn=lambda: {"bundle_id": "b", "fingerprint": "f"},
        state_fn=lambda: {"active": "b"},
        list_fn=lambda: [{"bundle_id": "b"}],
        drift_fn=lambda: {"drifted": False},
    )
    assert out == {
        "ok": True,
        "active": {
            "bundle_id": "b",
            "fingerprint": "f",
            "created_at": None,
            "passed_at": None,
            "note": None,
        },
        "state": {"active": "b"},
        "items": [{"bundle_id": "b"}],
        "drift": {"drifted": False},
    }

# -*- coding: utf-8 -*-
"""panel 企划 / 活动对象 / 小类 / 出包写侧（本批）特征测试。

先把旧 panel.prompt_program_switch / activity_option_add / activity_option_delete /
activity_set_subject / program_sub_add / program_sub_delete /
prompt_bundle_build_view / prompt_bundle_activate_view 的行为钉住并跑基线，再迁到
console/services/prompt_mutation_service.py；迁移后同一批用例必须逐条给出同样结果，
证明：

- 八个写入口的入参形状、返回键、拒绝文案、异常范围与日志文案逐字不变；
- prompt_program_switch 仍按「调用时」解析 panel.prompt_probe_hash（外部 monkeypatch 生效）；
- activity_option_delete 先删配置再摘来源，摘来源失败只记日志、不影响删除结果；
- program_sub_delete 正在用的也能删并自动切同类第一个，归档失败只记日志；
- prompt_bundle_activate_view 仅转发一次调用并吞掉所有异常，**不会**真的上线；
- 服务不反向 import panel / panel_events，live_program / rag / prompt_stack / 日志
  全部由 panel 侧注入。

所有假件都在内存里；不读真实企划库、活动记录或包目录，不启动服务 / 网络 / 实播，
不写任何真实业务数据，也不触发任何 bundle 上线。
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


@pytest.fixture
def logs(monkeypatch):
    """替换 panel.log；服务按调用时注入，故此替换对迁移前后都生效。"""
    store = []

    def fake_log(text, tag="panel"):
        store.append((text, tag))
        return text

    monkeypatch.setattr(panel, "log", fake_log)
    return store


# ---------------------------------------------------------------- 切企划


@pytest.fixture
def switch_env(monkeypatch):
    live = _fake_pkg(monkeypatch, "live_program")
    calls = []
    live.live_program_set = _recorder(calls, "set", {"on_air": "game.s2"})
    return {"live": live, "calls": calls}


def _seq_probe(monkeypatch, values):
    it = iter(values)
    calls = []

    def probe():
        calls.append(1)
        return next(it)

    monkeypatch.setattr(panel, "prompt_probe_hash", probe)
    return calls


def test_switch_success_contract(switch_env, logs, monkeypatch):
    probes = _seq_probe(monkeypatch, ["h1", "h2"])
    out = panel.prompt_program_switch({"id": " game.s2 "})
    assert out == {
        "ok": True,
        "on_air": "game.s2",
        "probe_hash": "h2",
        "changed": True,
    }
    assert switch_env["calls"] == [("set", ("game.s2",), {})]
    assert len(probes) == 2
    assert logs == [("切企划 → game.s2（system 指纹 h1 → h2）", "live")]


def test_switch_same_probe_not_changed(switch_env, logs, monkeypatch):
    _seq_probe(monkeypatch, ["h1", "h1"])
    out = panel.prompt_program_switch({"id": "game.s2"})
    assert out["changed"] is False
    assert out["probe_hash"] == "h1"


def test_switch_value_error_is_returned(switch_env, logs, monkeypatch):
    probes = _seq_probe(monkeypatch, ["h1", "h2"])

    def boom(_pid):
        raise ValueError("没有这个企划")

    switch_env["live"].live_program_set = boom
    out = panel.prompt_program_switch({"id": "gone"})
    assert out == {"ok": False, "error": "没有这个企划"}
    assert len(probes) == 1          # 失败后不再取 after 指纹
    assert logs == []


def test_switch_probe_resolved_at_call_time(switch_env, logs, monkeypatch):
    """迁移前后都必须按调用时解析 panel.prompt_probe_hash。"""
    monkeypatch.setattr(panel, "prompt_probe_hash", lambda: "h-patched")
    out = panel.prompt_program_switch({"id": "game.s2"})
    assert out["probe_hash"] == "h-patched"
    assert out["changed"] is False


# ---------------------------------------------------------------- 加活动对象


@pytest.fixture
def option_add_env(monkeypatch):
    live = _fake_pkg(monkeypatch, "live_program")
    calls = []
    live.live_program_current = _recorder(
        calls, "current", {"id": "game.s1", "sub": "s1", "label": "恐怖游戏"})
    live.live_program_subject_option_add = _recorder(
        calls, "add", {"subjects": ["生化危机", "零"]})
    return {"live": live, "calls": calls}


def test_option_add_explicit_sub(option_add_env, logs):
    out = panel.activity_option_add({"sub": "video.s1", "name": " 零 "})
    assert out == {"ok": True, "subjects": ["生化危机", "零"]}
    assert option_add_env["calls"] == [("add", ("video.s1", "零"), {})]
    assert logs == [("小类 video.s1 加候选对象 → 零", "live")]


def test_option_add_falls_back_to_current(option_add_env, logs):
    panel.activity_option_add({"name": "零"})
    assert option_add_env["calls"] == [
        ("current", (), {}),
        ("add", ("game.s1", "零"), {}),
    ]


def test_option_add_empty_name(option_add_env, logs):
    out = panel.activity_option_add({"sub": "game.s1", "name": "   "})
    assert out == {"ok": False, "error": "对象名不能为空"}
    assert option_add_env["calls"] == []
    assert logs == []


def test_option_add_no_current_sub(option_add_env, logs):
    option_add_env["live"].live_program_current = _recorder(
        option_add_env["calls"], "current", {"id": "game", "label": "游戏"})
    out = panel.activity_option_add({"name": "零"})
    assert out == {"ok": False, "error": "当前还没选小类，先选一个小类再加对象"}
    assert [c[0] for c in option_add_env["calls"]] == ["current"]
    assert logs == []


def test_option_add_value_error(option_add_env, logs):
    def boom(_sid, _name):
        raise ValueError("已存在")

    option_add_env["live"].live_program_subject_option_add = boom
    out = panel.activity_option_add({"sub": "game.s1", "name": "零"})
    assert out == {"ok": False, "error": "已存在"}
    assert logs == []


# ---------------------------------------------------------------- 删活动对象


@pytest.fixture
def option_delete_env(monkeypatch):
    live = _fake_pkg(monkeypatch, "live_program")
    _fake_pkg(monkeypatch, "rag")
    activity = _fake_sub(monkeypatch, "rag.rag_activity")
    calls = []
    live.live_program_current = _recorder(
        calls, "current", {"id": "game.s1", "sub": "s1", "label": "恐怖游戏"})
    live.live_program_subject_option_remove = _recorder(
        calls, "remove", {"subjects": ["生化危机"]})
    activity.rag_activity_remove_source = _recorder(
        calls, "remove_source", {"removed": True, "archived": False})
    return {"live": live, "activity": activity, "calls": calls}


def test_option_delete_success_contract(option_delete_env, logs):
    out = panel.activity_option_delete({"sub": "game.s1", "name": "零"})
    assert out == {
        "ok": True,
        "subjects": ["生化危机"],
        "detached": 1,
        "archived": 0,
    }
    assert option_delete_env["calls"] == [
        ("remove", ("game.s1", "零"), {}),
        ("remove_source", ("零", "game.s1"), {}),
    ]
    assert logs == [("小类 game.s1 删对象 → 零（摘来源 1，整条归档 0）", "live")]


def test_option_delete_archived_flag(option_delete_env, logs):
    option_delete_env["activity"].rag_activity_remove_source = _recorder(
        option_delete_env["calls"], "remove_source", {"removed": False, "archived": True})
    out = panel.activity_option_delete({"sub": "game.s1", "name": "零"})
    assert out["detached"] == 0
    assert out["archived"] == 1


def test_option_delete_empty_name(option_delete_env, logs):
    out = panel.activity_option_delete({"sub": "game.s1", "name": ""})
    assert out == {"ok": False, "error": "对象名为空"}
    assert option_delete_env["calls"] == []


def test_option_delete_no_current_sub(option_delete_env, logs):
    option_delete_env["live"].live_program_current = _recorder(
        option_delete_env["calls"], "current", {"id": "game", "label": "游戏"})
    out = panel.activity_option_delete({"name": "零"})
    assert out == {"ok": False, "error": "当前没选小类"}
    assert option_delete_env["calls"] == [("current", (), {})]


def test_option_delete_remove_value_error(option_delete_env, logs):
    def boom(_sid, _name):
        raise ValueError("没有这个对象")

    option_delete_env["live"].live_program_subject_option_remove = boom
    out = panel.activity_option_delete({"sub": "game.s1", "name": "零"})
    assert out == {"ok": False, "error": "没有这个对象"}
    # 配置都没删成，不能再去摘来源
    assert [c[0] for c in option_delete_env["calls"]] == []
    assert logs == []


def test_option_delete_source_error_is_swallowed(option_delete_env, logs):
    def boom(_name, _sid):
        raise RuntimeError("活动库打不开")

    option_delete_env["activity"].rag_activity_remove_source = boom
    out = panel.activity_option_delete({"sub": "game.s1", "name": "零"})
    assert out == {
        "ok": True,
        "subjects": ["生化危机"],
        "detached": 0,
        "archived": 0,
    }
    assert logs == [
        ("摘除活动来源失败（不影响删除）：活动库打不开", "live"),
        ("小类 game.s1 删对象 → 零（摘来源 0，整条归档 0）", "live"),
    ]


def test_option_delete_source_import_error_is_swallowed(option_delete_env, logs, monkeypatch):
    """rag 导入失败也在旧的 try 范围内：只记日志，删除仍成功。"""
    monkeypatch.delitem(sys.modules, "rag.rag_activity", raising=False)

    def missing(_name, _sid):
        raise ImportError("no module named rag.rag_activity")

    option_delete_env["activity"].rag_activity_remove_source = missing
    out = panel.activity_option_delete({"sub": "game.s1", "name": "零"})
    assert out["ok"] is True
    assert out["detached"] == 0
    assert logs[0][1] == "live"


# ---------------------------------------------------------------- 设当前对象


@pytest.fixture
def subject_env(monkeypatch):
    live = _fake_pkg(monkeypatch, "live_program")
    calls = []
    live.live_program_set_subject = _recorder(
        calls, "subject", {"subject": "生化危机", "subject_kind": "game"})
    return {"live": live, "calls": calls}


def test_set_subject_contract(subject_env, logs):
    out = panel.activity_set_subject({"subject": " 生化危机 "})
    assert out == {"ok": True, "subject": "生化危机", "subject_kind": "game"}
    assert subject_env["calls"] == [("subject", ("生化危机",), {})]
    assert logs == [("设当前对象 → 生化危机（game）", "live")]


def test_set_subject_empty_uses_placeholder(subject_env, logs):
    subject_env["live"].live_program_set_subject = _recorder(
        subject_env["calls"], "subject", {"subject": "", "subject_kind": ""})
    panel.activity_set_subject(None)
    assert subject_env["calls"] == [("subject", ("",), {})]
    assert logs == [("设当前对象 → (空)（-）", "live")]


# ---------------------------------------------------------------- 新增小类


@pytest.fixture
def sub_add_env(monkeypatch):
    import hashlib

    live = _fake_pkg(monkeypatch, "live_program")
    calls = []
    lib = {"version": 2, "items": [{"id": "game", "label": "游戏"},
                                   {"id": "video", "label": "视频"}]}
    live.live_program_lib = _recorder(calls, "lib", lib)
    live.live_program_write = _recorder(calls, "write", None)
    sid = "game.s" + hashlib.md5("恐怖游戏".encode("utf-8")).hexdigest()[:6]
    return {"live": live, "calls": calls, "lib": lib, "sid": sid}


def test_sub_add_success_contract(sub_add_env, logs):
    out = panel.program_sub_add({"category": "game", "label": "恐怖游戏"})
    assert out == {"ok": True, "id": sub_add_env["sid"]}
    # 写的是 version=2 的全新字典，不是 lib 本身
    wrote = sub_add_env["calls"][-1]
    assert wrote[0] == "write"
    payload = wrote[1][0]
    assert payload["version"] == 2
    assert payload["items"][-1] == {
        "id": sub_add_env["sid"],
        "category": "game",
        "sub": "s" + sub_add_env["sid"].split(".s")[-1],
        "label": "恐怖游戏",
        "verb": "",
        "note": "",
        "task_text": "",
        "style_override": "",
        "max_chars_per_segment": 0,
        "rag_policy": "on",
        "subjects": [],
    }
    assert logs == [(f"新增小类 恐怖游戏 → {sub_add_env['sid']}", "live")]


def test_sub_add_missing_fields(sub_add_env, logs):
    assert panel.program_sub_add({"category": "game"}) == {
        "ok": False, "error": "缺 category 或 label"}
    assert panel.program_sub_add({"label": "x"}) == {
        "ok": False, "error": "缺 category 或 label"}
    assert sub_add_env["calls"] == []


def test_sub_add_unknown_category(sub_add_env, logs):
    out = panel.program_sub_add({"category": "nope", "label": "x"})
    assert out == {"ok": False, "error": "没有这个大类：nope"}
    assert [c[0] for c in sub_add_env["calls"]] == ["lib"]


def test_sub_add_duplicate(sub_add_env, logs):
    sub_add_env["lib"]["items"].append(
        {"id": sub_add_env["sid"], "category": "game", "sub": "s1"})
    out = panel.program_sub_add({"category": "game", "label": "恐怖游戏"})
    assert out == {"ok": False, "error": "已存在：恐怖游戏"}
    assert [c[0] for c in sub_add_env["calls"]] == ["lib"]


def test_sub_add_write_value_error(sub_add_env, logs):
    def boom(_lib):
        raise ValueError("写盘失败")

    sub_add_env["live"].live_program_write = boom
    out = panel.program_sub_add({"category": "game", "label": "恐怖游戏"})
    assert out == {"ok": False, "error": "写盘失败"}
    assert logs == []


# ---------------------------------------------------------------- 删小类


@pytest.fixture
def sub_delete_env(monkeypatch):
    live = _fake_pkg(monkeypatch, "live_program")
    _fake_pkg(monkeypatch, "rag")
    activity = _fake_sub(monkeypatch, "rag.rag_activity")
    calls = []
    lib = {
        "version": 2,
        "items": [
            {"id": "game", "label": "游戏"},
            {"id": "game.s1", "category": "game", "sub": "s1", "label": "恐怖游戏"},
            {"id": "game.s2", "category": "game", "sub": "s2", "label": "休闲游戏"},
            {"id": "video.s1", "category": "video", "sub": "s1", "label": "视频"},
        ],
    }
    live.live_program_current = _recorder(
        calls, "current", {"id": "game.s1", "sub": "s1"})
    live.live_program_lib = _recorder(calls, "lib", lib)
    live.live_program_write = _recorder(calls, "write", None)
    live.live_program_state = _recorder(calls, "state", {"on_air": ""})
    live.live_program_set = _recorder(calls, "set", {"on_air": "game.s2"})
    activity.rag_activity_archive_program = _recorder(calls, "archive", None)
    return {"live": live, "activity": activity, "calls": calls, "lib": lib}


def test_sub_delete_not_found(sub_delete_env, logs):
    out = panel.program_sub_delete({"id": "game.s9"})
    assert out == {"ok": False, "error": "没有这个小类：game.s9"}
    assert [c[0] for c in sub_delete_env["calls"]] == ["lib"]


def test_sub_delete_category_target(sub_delete_env, logs):
    """大类本身不是小类，不能删。"""
    out = panel.program_sub_delete({"id": "game"})
    assert out == {"ok": False, "error": "没有这个小类：game"}


def test_sub_delete_last_in_category(sub_delete_env, logs):
    out = panel.program_sub_delete({"id": "video.s1"})
    assert out == {
        "ok": False,
        "error": "这是该大类唯一的小类，删了就没得切换。先加一个再删",
    }
    assert [c[0] for c in sub_delete_env["calls"]] == ["lib"]


def test_sub_delete_normal_contract(sub_delete_env, logs):
    out = panel.program_sub_delete({"id": "game.s1"})
    assert out == {"ok": True, "id": "game.s1", "switched_to": None}
    # 丢弃的小类不再出现在写回的 lib 里
    payload = next(c for c in sub_delete_env["calls"] if c[0] == "write")[1][0]
    assert [x["id"] for x in payload["items"]] == ["game", "game.s2", "video.s1"]
    # 没在播就不切
    assert not any(c[0] == "set" for c in sub_delete_env["calls"])
    assert logs == [("删除小类 game.s1", "live")]


def test_sub_delete_in_use_switches_to_sibling(sub_delete_env, logs):
    sub_delete_env["live"].live_program_state = _recorder(
        sub_delete_env["calls"], "state", {"on_air": "game.s1"})
    out = panel.program_sub_delete({"id": "game.s1"})
    assert out == {
        "ok": True,
        "id": "game.s1",
        "switched_to": {"id": "game.s2", "label": "休闲游戏"},
    }
    assert ("set", ("game.s2",), {}) in sub_delete_env["calls"]
    assert logs == [("删除小类 game.s1，自动切到 game.s2", "live")]


def test_sub_delete_archive_error_is_swallowed(sub_delete_env, logs):
    def boom(_sid):
        raise RuntimeError("归档失败")

    sub_delete_env["activity"].rag_activity_archive_program = boom
    out = panel.program_sub_delete({"id": "game.s1"})
    assert out == {"ok": True, "id": "game.s1", "switched_to": None}
    assert logs == [
        ("归档该小类活动记录失败（不影响删除）：归档失败", "live"),
        ("删除小类 game.s1", "live"),
    ]


def test_sub_delete_write_value_error(sub_delete_env, logs):
    def boom(_lib):
        raise ValueError("写盘失败")

    sub_delete_env["live"].live_program_write = boom
    out = panel.program_sub_delete({"id": "game.s1"})
    assert out == {"ok": False, "error": "写盘失败"}
    assert not any(c[0] == "archive" for c in sub_delete_env["calls"])
    assert logs == []


# ---------------------------------------------------------------- 出包 / 上线


@pytest.fixture
def bundle_env(monkeypatch):
    _fake_pkg(monkeypatch, "prompt_stack")
    bundle = _fake_sub(monkeypatch, "prompt_stack.prompt_bundle")
    calls = []
    bundle.prompt_bundle_build = _recorder(
        calls, "build", {"bundle_id": "b-9", "fingerprint": "fp-9"})
    bundle.prompt_bundle_activate = _recorder(
        calls, "activate", {"active": "b-9", "next_turn": True})
    return {"bundle": bundle, "calls": calls}


def test_bundle_build_view_contract(bundle_env, logs):
    out = panel.prompt_bundle_build_view({"note": " 首包 "})
    assert out == {
        "ok": True,
        "bundle_id": "b-9",
        "fingerprint": "fp-9",
        "next": "python scripts/prompt_bundle_regression.py --bundle b-9",
    }
    assert bundle_env["calls"] == [("build", (), {"note": "首包"})]
    assert logs == [("出包 b-9（指纹 fp-9，未验）", "live")]


def test_bundle_activate_view_forwards_once(bundle_env, logs):
    """只模拟转发，不触发任何真实上线。"""
    out = panel.prompt_bundle_activate_view({"id": " b-9 "})
    assert out == {"ok": True, "active": "b-9", "next_turn": True}
    assert bundle_env["calls"] == [("activate", ("b-9",), {})]
    assert logs == [("上线包 b-9（下一轮生效，不重启主服务）", "live")]


def test_bundle_activate_view_wraps_exception(bundle_env, logs):
    def boom(_bid):
        raise RuntimeError("包未通过回归")

    bundle_env["bundle"].prompt_bundle_activate = boom
    out = panel.prompt_bundle_activate_view({"id": "b-9"})
    assert out == {"ok": False, "msg": "RuntimeError: 包未通过回归"}
    assert logs == []


# ---------------------------------------------------------------- 不落盘


def test_entries_do_not_write_files(tmp_path, switch_env, logs, monkeypatch):
    """所有入口都用假件；切到空目录跑一遍，不能凭空产生文件。"""
    monkeypatch.chdir(tmp_path)
    _seq_probe(monkeypatch, ["h1", "h2"])
    panel.prompt_program_switch({"id": "game.s2"})
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------- 服务独立测试

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _service():
    """延迟导入服务，保证迁移前也能先跑 panel 基线用例。"""
    from open_llm_vtuber.console.services import prompt_mutation_service

    return prompt_mutation_service


def test_service_imports_without_panel_or_panel_events():
    code = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "import open_llm_vtuber.console.services.prompt_mutation_service as s\n"
        "assert 'panel' not in sys.modules, 'service 反向导入了 panel'\n"
        "assert 'panel_events' not in sys.modules, 'service 反向导入了 panel_events'\n"
        "assert 'prompt_stack' not in sys.modules, 'service 顶层导入了 prompt_stack'\n"
        "assert 'live_program' not in sys.modules, 'service 顶层导入了 live_program'\n"
        "assert 'rag' not in sys.modules, 'service 顶层导入了 rag'\n"
        "assert s.program_sub_add({'category': 'game', 'label': 'x'},\n"
        "    lib_fn=lambda: {'items': [{'id': 'game'}]},\n"
        "    write_fn=lambda lib: None, log=lambda *a: None)['ok']\n"
    ) % str(SRC)
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        check=True,
        capture_output=True,
        text=True,
    )


def test_service_switch_contract():
    svc = _service()
    seen = []
    out = svc.prompt_program_switch(
        {"id": "p"}, set_fn=lambda pid: seen.append(pid) or {"on_air": pid},
        probe_fn=lambda: "h", log=lambda *a: None)
    assert out == {"ok": True, "on_air": "p", "probe_hash": "h", "changed": False}
    assert seen == ["p"]


def test_service_option_delete_swallows_source_error():
    svc = _service()
    def boom(_name, _sid):
        raise RuntimeError("x")
    out = svc.activity_option_delete(
        {"sub": "s", "name": "n"}, current_fn=lambda: {},
        remove_fn=lambda sid, name: {"subjects": []},
        remove_source_fn=boom, log=lambda *a: None)
    assert out == {"ok": True, "subjects": [], "detached": 0, "archived": 0}


def test_service_sub_delete_switches_in_use():
    svc = _service()
    lib = {"items": [
        {"id": "game.s1", "category": "game", "sub": "s1", "label": "A"},
        {"id": "game.s2", "category": "game", "sub": "s2", "label": "B"},
    ]}
    switched = []
    out = svc.program_sub_delete(
        {"id": "game.s1"}, lib_fn=lambda: lib, write_fn=lambda _l: None,
        state_fn=lambda: {"on_air": "game.s1"},
        set_fn=switched.append, archive_fn=lambda _sid: None,
        log=lambda *a: None)
    assert out == {"ok": True, "id": "game.s1",
                   "switched_to": {"id": "game.s2", "label": "B"}}
    assert switched == ["game.s2"]


def test_service_activate_never_calls_real_bundle():
    svc = _service()
    calls = []
    out = svc.prompt_bundle_activate_view(
        {"id": "b"}, activate_fn=lambda bid: calls.append(bid) or {"active": bid},
        log=lambda *a: None)
    assert out == {"ok": True, "active": "b"}
    assert calls == ["b"]

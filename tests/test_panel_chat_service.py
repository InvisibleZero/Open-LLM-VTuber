# -*- coding: utf-8 -*-
"""panel 对话测试与聊天日志域（chat_test / chat_log_* / _sender_parse）特征测试。

先对旧 panel.chat_test / chat_log_read / chat_log_write / chat_combo /
chat_log_get / chat_clear / _sender_parse 跑通并记录基线，再迁移到
console/services/chat_service.py；同一批用例保持通过，证明：

- chat_test 的拼装出口（build / gate / snapshot）、模型与参数、快照字段、
  trace 复用、失败快照、异常上挂 prompt_built、record 开关、返回键全部不变；
- chat_log_read 只留 user/assistant、坏文件空列表、非 dict 顶层按列表处理、
  只留最近 CHAT_LOG_MAX 条；
- chat_log_write 的 version / items / 截断 / UTF-8 中文不转义 / indent=1 /
  os.replace 覆盖 / 不留 .tmp 全部不变；
- chat_combo 读 conf 的模型 / 人设 / 音色 / 温度与空音色行为不变；
- chat_log_get 的 ok / items / combo / max / ctx_turns 不变；
- chat_clear 写空并返回固定文案；
- _sender_parse 的默认身份、bench 身份、ref 复合键、reply_duty 三值、
  非法输入直接抛出的错误文案不变；
- panel 仍是 prompt_turn 回调、CHAT_LOG / CHAT_LOG_MAX / CHAT_CTX_TURNS、
  load_conf / _active_chara / get_path / CONF_FIELDS、hashlib / time / log /
  no_proxy_open / OLLAMA_BASE / panel_events 的替换点；
- 服务不反向 import panel / panel_events，依赖全部由调用方注入。

所有文件落 tmp_path，模型 / HTTP / 事件 / 时钟全部假实现；不联网、不启动模型、
不合成音频、不启动服务或实播、不读写真实聊天记录。
"""

import hashlib
import json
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
import prompt_stack.prompt_turn as prompt_turn  # noqa: E402


# ---------------------------------------------------------------- 共用假件

def _built(**over):
    """一份最小但键齐全的 prompt_turn_build 结果。"""
    built = {
        "system": "SYS",
        "messages": [{"role": "system", "content": "SYS"},
                     {"role": "user", "content": "U"}],
        "params": {"num_predict": 128, "temperature": 0.6, "model": "m1"},
        "manifest": [{"layer": "base"}],
        "tokens": 42,
        "system_hash": "syshash",
        "program": {"id": "prog"},
        "audit": {"injection_hints": []},
        "bundle": None,
        "bundle_error": "",
        "build_ms": 3.5,
    }
    built.update(over)
    return built


def _patch_prompt_turn(monkeypatch, built, *, gate=None):
    calls = {"build": [], "gate": [], "snapshot": []}

    def fake_build(**kwargs):
        calls["build"].append(kwargs)
        return built

    def fake_gate(answer, built_arg, max_chars=None):
        calls["gate"].append((answer, built_arg, max_chars))
        return (gate or {"text": answer, "blocked": False, "reasons": [],
                         "original": answer, "stripped": False})

    def fake_snapshot(built_arg, gate_arg=None):
        calls["snapshot"].append((built_arg, gate_arg))
        return {"layers": built_arg["manifest"], "tokens": built_arg["tokens"],
                "system_hash": built_arg["system_hash"],
                "gate": {"blocked": gate_arg["blocked"],
                         "reasons": gate_arg["reasons"]}}

    monkeypatch.setattr(prompt_turn, "prompt_turn_build", fake_build)
    monkeypatch.setattr(prompt_turn, "prompt_turn_answer_gate", fake_gate)
    monkeypatch.setattr(prompt_turn, "prompt_turn_snapshot", fake_snapshot)
    return calls


def _patch_events(monkeypatch, trace=""):
    turns = []

    monkeypatch.setattr(panel.panel_events, "panel_events_turn",
                        lambda turn: turns.append(turn))
    monkeypatch.setattr(panel.panel_events, "panel_events_current_trace",
                        lambda: None)
    monkeypatch.setattr(panel.panel_events, "panel_events_trace_id",
                        lambda: trace or "T1")
    return turns


@pytest.fixture
def chat_env(monkeypatch, tmp_path):
    log_path = tmp_path / "chat_test_history.json"
    monkeypatch.setattr(panel, "CHAT_LOG", str(log_path))
    monkeypatch.setattr(panel, "OLLAMA_BASE", "http://fake:11434")
    return log_path


# ---------------------------------------------------------------- chat_test

def test_chat_test_success_records_snapshot(monkeypatch, chat_env):
    built = _built()
    calls = _patch_prompt_turn(monkeypatch, built)
    turns = _patch_events(monkeypatch)
    opened = {}

    def fake_open(url, data=None, timeout=10, method=None):
        opened.update(url=url, data=data, timeout=timeout)
        return {"message": {"content": "hello"}}

    monkeypatch.setattr(panel, "no_proxy_open", fake_open)
    ticks = iter([100.0, 100.25])
    monkeypatch.setattr(panel.time, "time", lambda: next(ticks))

    out = panel.chat_test("hi", history=[{"role": "user", "content": "前文"}])

    # 返回键与取值
    assert out["ok"] is True
    assert out["reply"] == "hello"
    assert out["elapsed"] == 0.25
    assert out["model"] == "m1"
    assert out["trace_id"] == "T1"
    assert out["system"] == "SYS"
    assert out["messages"] == built["messages"]
    assert out["temperature"] == 0.6
    assert out["num_predict"] == 128
    assert out["layers"] == built["manifest"]
    assert out["prompt_tokens"] == 42
    assert out["system_hash"] == "syshash"
    assert out["program"] == {"id": "prog"}
    assert out["audit"] == {"injection_hints": []}
    assert out["gate"]["text"] == "hello"
    assert out["bundle"] is None
    assert out["bundle_error"] == ""
    assert out["build_ms"] == 3.5

    # 拼装出口只被调用一次，模型 / 历史原样传入
    assert len(calls["build"]) == 1
    assert calls["build"][0]["utterance"] == "hi"
    assert calls["build"][0]["history"] == [{"role": "user", "content": "前文"}]
    assert calls["build"][0]["model"] is None
    assert calls["build"][0]["sender"] == {"ref": "self:operator",
                                           "name": "控制台测试"}
    # HTTP 出口参数
    assert opened["url"] == "http://fake:11434/api/chat"
    assert opened["data"]["model"] == "m1"
    assert opened["data"]["stream"] is False
    assert opened["data"]["options"] == {"num_predict": 128, "temperature": 0.6}
    assert opened["timeout"] == 180

    # 快照字段
    assert len(turns) == 1
    turn = turns[0]
    prompt_hash = hashlib.md5(b"hi").hexdigest()[:12]
    assert turn["trace_id"] == "T1"
    assert turn["channel"] == "chat_test"
    assert turn["sender"] == {"ref": "self:operator", "name": "控制台测试",
                              "reply_duty": "optional"}
    assert turn["input"] == {"raw": "hi", "hash": prompt_hash}
    assert turn["prompt"]["system"] == "SYS"
    assert turn["prompt"]["history_turns"] == 1
    assert turn["prompt"]["messages"] == built["messages"]
    assert turn["prompt"]["layers"] == built["manifest"]
    assert turn["prompt"]["tokens"] == 42
    assert turn["prompt"]["gate"] == {"blocked": False, "reasons": []}
    assert turn["params"]["model"] == "m1"
    assert turn["params"]["temperature"] == 0.6
    assert turn["params"]["num_predict"] == 128
    assert turn["params"]["persona_hash"] == hashlib.md5(b"SYS").hexdigest()[:12]
    assert turn["output"] == {"text": "hello", "chars": 5, "raw_text": None}
    assert turn["audio"] is None
    assert turn["durations"] == {"gen_ms": 250, "total_ms": 250}
    assert turn["status"] == "ok"


def test_chat_test_gate_block_keeps_raw_text(monkeypatch, chat_env):
    built = _built()
    _patch_prompt_turn(monkeypatch, built,
                       gate={"text": "兜底", "blocked": True,
                             "reasons": ["echo"], "original": "原话"})
    turns = _patch_events(monkeypatch)
    monkeypatch.setattr(panel, "no_proxy_open",
                        lambda *a, **k: {"message": {"content": "原话"}})
    monkeypatch.setattr(panel.time, "time", lambda: 100.0)

    out = panel.chat_test("hi", record=True, sender={"ref": "bilibili:1",
                                                     "name": "观众",
                                                     "reply_duty": "must"})
    assert out["reply"] == "兜底"
    assert out["gate"]["blocked"] is True
    assert turns[0]["output"] == {"text": "兜底", "chars": 2, "raw_text": "原话"}


def test_chat_test_record_false_skips_snapshot(monkeypatch, chat_env):
    built = _built()
    _patch_prompt_turn(monkeypatch, built)
    turns = _patch_events(monkeypatch)
    monkeypatch.setattr(panel, "no_proxy_open",
                        lambda *a, **k: {"message": {"content": "hello"}})
    monkeypatch.setattr(panel.time, "time", lambda: 100.0)

    panel.chat_test("hi", record=False)
    assert turns == []


def test_chat_test_http_failure_records_and_attaches_built(monkeypatch, chat_env):
    built = _built()
    _patch_prompt_turn(monkeypatch, built)
    turns = _patch_events(monkeypatch)

    def boom(*a, **k):
        raise TimeoutError("read timeout")

    monkeypatch.setattr(panel, "no_proxy_open", boom)
    monkeypatch.setattr(panel.time, "time", lambda: 100.0)

    with pytest.raises(TimeoutError) as ei:
        panel.chat_test("hi")
    assert getattr(ei.value, "prompt_built") is built

    assert len(turns) == 1
    turn = turns[0]
    assert turn["status"] == "fail"
    assert turn["error"] == "TimeoutError: read timeout"
    assert turn["output"] is None
    assert turn["audio"] is None
    assert turn["prompt"]["system"] == "SYS"
    assert turn["prompt"]["layers"] == built["manifest"]
    assert turn["prompt"]["tokens"] == 42
    assert turn["prompt"]["system_hash"] == "syshash"
    assert turn["prompt"]["program"] == {"id": "prog"}
    assert turn["params"] == {"model": "m1", "temperature": 0.6}
    assert turn["input"]["hash"] == hashlib.md5(b"hi").hexdigest()[:12]


def test_chat_test_failure_record_false_skips_snapshot(monkeypatch, chat_env):
    built = _built()
    _patch_prompt_turn(monkeypatch, built)
    turns = _patch_events(monkeypatch)
    monkeypatch.setattr(panel, "no_proxy_open",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    monkeypatch.setattr(panel.time, "time", lambda: 100.0)

    with pytest.raises(RuntimeError):
        panel.chat_test("hi", record=False)
    assert turns == []


def test_chat_test_bundle_load_error_wraps_runtime_error(monkeypatch, chat_env):
    built = _built()
    calls = _patch_prompt_turn(monkeypatch, built)
    turns = _patch_events(monkeypatch)

    import prompt_stack.prompt_bundle as prompt_bundle

    def bad_load(bundle_id):
        raise prompt_bundle.PromptBundleError("包坏了")

    monkeypatch.setattr(prompt_bundle, "prompt_bundle_load", bad_load)
    monkeypatch.setattr(panel, "no_proxy_open",
                        lambda *a, **k: pytest.fail("不应发起请求"))
    monkeypatch.setattr(panel.time, "time", lambda: 100.0)

    with pytest.raises(RuntimeError, match="测包失败：包坏了"):
        panel.chat_test("hi", bundle_id="b1")
    assert calls["build"] == []
    assert turns == []


def test_chat_test_bundle_passes_loaded_bundle(monkeypatch, chat_env):
    bundle = {"bundle_id": "b1", "fingerprint": "fp", "params": {}}
    built = _built(bundle={"bundle_id": "b1"})
    calls = _patch_prompt_turn(monkeypatch, built)
    _patch_events(monkeypatch)

    import prompt_stack.prompt_bundle as prompt_bundle

    monkeypatch.setattr(prompt_bundle, "prompt_bundle_load",
                        lambda bundle_id: bundle)
    monkeypatch.setattr(panel, "no_proxy_open",
                        lambda *a, **k: {"message": {"content": "hello"}})
    monkeypatch.setattr(panel.time, "time", lambda: 100.0)

    out = panel.chat_test("hi", bundle_id="b1")
    assert calls["build"][0]["bundle"] is bundle
    assert out["bundle"] == {"bundle_id": "b1"}


# ---------------------------------------------------------------- 聊天日志

def test_chat_log_read_missing_returns_empty(chat_env):
    assert panel.chat_log_read() == []


def test_chat_log_read_filters_and_truncates(chat_env):
    items = []
    for i in range(panel.CHAT_LOG_MAX + 10):
        role = "user" if i % 2 == 0 else "assistant"
        items.append({"role": role, "content": str(i)})
    items.append({"role": "system", "content": "skip"})
    items.append({"nope": 1})
    chat_env.write_text(json.dumps({"version": 1, "items": items}), encoding="utf-8")

    out = panel.chat_log_read()
    assert len(out) == panel.CHAT_LOG_MAX
    # 过滤后再截断：最后一条是 user 角色，system / 无 role 已被剔除
    assert out[-1]["content"] == str(panel.CHAT_LOG_MAX + 9)
    assert all(x["role"] in ("user", "assistant") for x in out)


def test_chat_log_read_accepts_top_level_list(chat_env):
    chat_env.write_text(json.dumps([{"role": "user", "content": "a"}]), encoding="utf-8")
    assert panel.chat_log_read() == [{"role": "user", "content": "a"}]


def test_chat_log_read_bad_json_returns_empty(chat_env):
    chat_env.write_text("{not json", encoding="utf-8")
    assert panel.chat_log_read() == []


def test_chat_log_write_truncates_and_replaces(chat_env):
    items = [{"role": "user", "content": f"第{i}条"} for i in range(panel.CHAT_LOG_MAX + 5)]
    panel.chat_log_write(items)

    raw = chat_env.read_text(encoding="utf-8")
    assert "第" in raw and "\\u" not in raw
    data = json.loads(raw)
    assert data["version"] == 1
    assert len(data["items"]) == panel.CHAT_LOG_MAX
    assert data["items"][0]["content"] == "第5条"
    assert not (chat_env.parent / (chat_env.name + ".tmp")).exists()


def test_chat_log_get_shape(monkeypatch, chat_env):
    chat_env.write_text(json.dumps({"items": [
        {"role": "user", "content": "hi"}]}), encoding="utf-8")
    monkeypatch.setattr(panel, "load_conf", lambda: {"C": 1})
    monkeypatch.setattr(panel, "_active_chara", lambda: {"name": "小深"})
    monkeypatch.setattr(panel, "CONF_FIELDS",
                        {"index.speaker": "speaker",
                         "llm.temperature": "temp",
                         "llm.model": "model"})

    def fake_get_path(conf, key, default=None):
        return {"speaker": "voices/x.wav", "temp": 0.7, "model": "qwen"}.get(key, default)

    monkeypatch.setattr(panel, "get_path", fake_get_path)

    out = panel.chat_log_get()
    assert out["ok"] is True
    assert out["items"] == [{"role": "user", "content": "hi"}]
    assert out["combo"] == {"model": "qwen", "persona": "小深",
                            "voice": "x", "temperature": 0.7}
    assert out["max"] == panel.CHAT_LOG_MAX
    assert out["ctx_turns"] == panel.CHAT_CTX_TURNS


def test_chat_combo_empty_speaker_and_missing_values(monkeypatch):
    monkeypatch.setattr(panel, "load_conf", lambda: {})
    monkeypatch.setattr(panel, "_active_chara", lambda: None)
    monkeypatch.setattr(panel, "CONF_FIELDS",
                        {"index.speaker": "speaker",
                         "llm.temperature": "temp",
                         "llm.model": "model"})
    monkeypatch.setattr(panel, "get_path",
                        lambda conf, key, default=None: default)
    assert panel.chat_combo() == {"model": "", "persona": "",
                                  "voice": "", "temperature": None}


def test_chat_clear_writes_empty(chat_env):
    panel.chat_log_write([{"role": "user", "content": "x"}])
    out = panel.chat_clear()
    assert out == {"ok": True, "msg": "记录已清空", "items": []}
    assert json.loads(chat_env.read_text(encoding="utf-8")) == {
        "version": 1, "items": []}


# ---------------------------------------------------------------- sender 解析

def test_sender_parse_default_operator():
    assert panel._sender_parse(None) == {
        "ref": "self:operator", "name": "控制台测试", "reply_duty": "optional"}


def test_sender_parse_default_bench():
    assert panel._sender_parse(None, bench=True) == {
        "ref": "self:bench", "name": "跑测", "reply_duty": "optional"}


def test_sender_parse_valid_and_name_fallback():
    assert panel._sender_parse({"ref": "bilibili:12345"}) == {
        "ref": "bilibili:12345", "name": "12345", "reply_duty": "optional"}
    assert panel._sender_parse({"ref": "bilibili:12345", "name": "观众",
                                "reply_duty": "must"}) == {
        "ref": "bilibili:12345", "name": "观众", "reply_duty": "must"}


@pytest.mark.parametrize("raw,msg", [
    ("str", "sender 必须是对象"),
    ({"ref": "no-colon"}, "sender.ref 必须是「渠道:编号」，例如 bilibili:12345"),
    ({"ref": ":123"}, "sender.ref 必须是「渠道:编号」，例如 bilibili:12345"),
    ({"ref": "bili:1", "reply_duty": "maybe"},
     "sender.reply_duty 只能是 must/optional/ignore，收到「maybe」"),
])
def test_sender_parse_rejects_invalid(raw, msg):
    with pytest.raises(RuntimeError, match=msg):
        panel._sender_parse(raw)


# ---------------------------------------------------------------- 服务直测

def _service():
    from open_llm_vtuber.console.services import chat_service
    return chat_service


def test_service_imports_without_panel_or_panel_events():
    code = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "import open_llm_vtuber.console.services.chat_service as s\n"
        "assert 'panel' not in sys.modules, 'service 反向导入了 panel'\n"
        "assert 'panel_events' not in sys.modules, 'service 反向导入了 panel_events'\n"
        "assert s.CHAT_LOG_MAX == 50\n"
        "assert s.CHAT_CTX_TURNS == 6\n"
        "assert s.REPLY_DUTIES == ('must', 'optional', 'ignore')\n"
    ) % str(SRC)
    subprocess.run([sys.executable, "-c", code], cwd=str(ROOT),
                   check=True, capture_output=True, text=True)


def test_service_chat_test_standalone():
    svc = _service()
    built = _built()
    turns = []
    ticks = iter([10.0, 10.5])
    out = svc.chat_test(
        "hi",
        build=lambda **kwargs: built,
        answer_gate=lambda answer, b: {"text": answer + "!", "blocked": False,
                                       "reasons": [], "original": answer},
        snapshot=lambda b, g: {"layers": b["manifest"], "tokens": b["tokens"],
                               "gate": {"blocked": g["blocked"],
                                        "reasons": g["reasons"]}},
        open_chat=lambda url, data, timeout=None: {"message": {"content": "ok"}},
        ollama_base="http://fake",
        events_turn=turns.append,
        events_current_trace=lambda: None,
        events_trace_id=lambda: "T9",
        md5_hex=lambda text: "H",
        time_module=types.SimpleNamespace(time=lambda: next(ticks)))

    assert out["reply"] == "ok!"
    assert out["trace_id"] == "T9"
    assert out["elapsed"] == 0.5
    assert turns[0]["prompt"]["gate"] == {"blocked": False, "reasons": []}
    assert turns[0]["params"]["persona_hash"] == "H"


def test_service_chat_log_roundtrip_standalone(tmp_path):
    svc = _service()
    path = str(tmp_path / "chat.json")
    svc.chat_log_write([{"role": "user", "content": "中文"}], log_path=path)
    assert svc.chat_log_read(log_path=path) == [{"role": "user", "content": "中文"}]
    svc.chat_log_write([], log_path=path)
    assert svc.chat_log_read(log_path=path) == []


def test_service_chat_combo_and_clear_standalone(tmp_path):
    svc = _service()
    combo = svc.chat_combo(
        load_conf=lambda: {},
        active_chara=lambda: {"name": "小深"},
        get_path=lambda conf, key, default=None:
        {"speaker": "a/b.wav", "temp": 0.3, "model": "m"}.get(key, default),
        conf_fields={"index.speaker": "speaker",
                     "llm.temperature": "temp", "llm.model": "model"})
    assert combo == {"model": "m", "persona": "小深",
                     "voice": "b", "temperature": 0.3}

    logs = []
    assert svc.chat_clear(write_items=logs.append) == {
        "ok": True, "msg": "记录已清空", "items": []}
    assert logs == [[]]


def test_service_chat_log_get_standalone():
    svc = _service()
    out = svc.chat_log_get(max_items=50, ctx_turns=6,
                           read_items=lambda: [{"role": "user"}],
                           combo=lambda: {"model": "m"})
    assert out == {"ok": True, "items": [{"role": "user"}],
                   "combo": {"model": "m"}, "max": 50, "ctx_turns": 6}


def test_service_sender_parse_standalone():
    svc = _service()
    assert svc.sender_parse(None)["ref"] == "self:operator"
    assert svc.sender_parse(None, True)["ref"] == "self:bench"
    assert svc.sender_parse({"ref": "bili:1"}) == {
        "ref": "bili:1", "name": "1", "reply_duty": "optional"}

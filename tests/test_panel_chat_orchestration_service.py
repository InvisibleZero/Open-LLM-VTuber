# -*- coding: utf-8 -*-
"""panel 对话编排域（llm_warmup / chat_say / tts_text / parse_emo_vector）特征测试。

先对旧 panel.llm_warmup / chat_say / tts_text / parse_emo_vector 跑通并记录
基线，再迁移到 console/services/chat_orchestration_service.py；同一批用例保持
通过，证明：

- llm_warmup 的 /api/generate 请求体（空 prompt、num_predict=0、keep_alive=30m）、
  固定 URL / 300 秒超时 / Content-Type、成功与失败日志文案、空模型静默返回不变；
- chat_say 的空提示词拒绝、sender / bench 语义、历史读写的条数与截断、
  检索注入、记忆写入开关、chat_test 的 record=False 与 prefetched_rag、
  TTS 关闭 / 无文字 / 合成失败 / 合成成功四条出口、快照字段与状态不变；
- tts_text 的五类清理开关、开关缺省视为 True、空白折叠、纯标点判空不变；
- parse_emo_vector 的中英文逗号、非法项归零、负数截零、八位截断不变；
- panel 仍是 load_conf / get_path / CONF_FIELDS / chat_log_read / chat_log_write /
  CHAT_LOG_MAX / CHAT_CTX_TURNS / _rag_for_turn / _memory_note_local / chat_test /
  chat_combo / index_synth / tts_text / parse_emo_vector / panel_events / hashlib /
  time / json / urllib / log 的替换点；
- 服务不反向 import panel / panel_events，依赖全部由调用方注入。

所有模型、TTS、网络、快照、聊天记录与时钟都是假实现，文件落 tmp_path；
不联网、不加载模型、不合成音频、不启动服务或实播、不读写真实记录。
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


# ---------------------------------------------------------------- 假配置与取值

FIELDS = {
    "llm.model": "llm_model",
    "index.speaker": "index_speaker",
    "index.emo_vector": "index_emo_vector",
    "index.emo_alpha": "index_emo_alpha",
    "index.interval_silence": "index_interval_silence",
    "index.max_tokens": "index_max_tokens",
    "index.timeout": "index_timeout",
    "preproc.remove_special_char": "preproc_remove_special",
    "preproc.ignore_brackets": "preproc_ignore_brackets",
    "preproc.ignore_parentheses": "preproc_ignore_parentheses",
    "preproc.ignore_asterisks": "preproc_ignore_asterisks",
    "preproc.ignore_angle_brackets": "preproc_ignore_angle_brackets",
}

BASE_CONF = {
    "llm_model": "m1",
    "index_speaker": "voices/v.wav",
    "index_emo_vector": "",
    "index_emo_alpha": 1.0,
    "index_interval_silence": 200,
    "index_max_tokens": 120,
    "index_timeout": 300,
    "preproc_remove_special": True,
    "preproc_ignore_brackets": True,
    "preproc_ignore_parentheses": True,
    "preproc_ignore_asterisks": True,
    "preproc_ignore_angle_brackets": True,
}


def _get_path(conf, key, default=None):
    return conf.get(key, default)


# ---------------------------------------------------------------- 假 HTTP

class FakeResponse:
    def __init__(self, raw):
        self._raw = raw

    def read(self):
        return self._raw


class FakeRequest:
    def __init__(self, url, data=None, method=None, headers=None):
        self.url = url
        self.data = data
        self.method = method
        self.headers = headers


class FakeOpener:
    def __init__(self, state):
        self.state = state

    def open(self, req, timeout=None):
        self.state["opened"].append((req, timeout))
        if self.state["error"] is not None:
            raise self.state["error"]
        return FakeResponse(b"{}")


def _fake_urllib(state):
    """最小 urllib 替身：Request / ProxyHandler / build_opener。"""

    def build_opener(*handlers):
        return FakeOpener(state)

    return types.SimpleNamespace(
        request=types.SimpleNamespace(
            Request=FakeRequest,
            ProxyHandler=lambda proxies: proxies,
            build_opener=build_opener))


# ---------------------------------------------------------------- 假聊天结果

def _chat_result(**over):
    out = {
        "ok": True,
        "reply": "回话",
        "model": "m1",
        "elapsed": 0.75,
        "trace_id": "T1",
        "system": "SYS",
        "messages": [{"role": "user", "content": "你好"}],
        "layers": [{"layer": "base"}],
        "prompt_tokens": 21,
        "system_hash": "sh",
        "program": {"id": "p"},
        "audit": {"injection_hints": []},
        "gate": {"blocked": False, "reasons": [], "original": "回话"},
        "bundle": {"bundle_id": "b1"},
        "bundle_error": "",
        "build_ms": 4.5,
        "temperature": 0.6,
        "num_predict": 128,
    }
    out.update(over)
    return out


def _rag_result(**over):
    out = {
        "memory": "记忆段",
        "world": "世界观段",
        "status": "ok",
        "inject_tokens": 33,
        "items": [{"id": "c1", "tokens": 10, "source": "memory"}],
        "dropped": [],
        "latency": {"recall_ms": 12},
        "gate": {"allow": True},
        "sources": {"memory": 1, "world": 0},
        "error": None,
    }
    out.update(over)
    return out


def _patch_events(monkeypatch):
    turns = []
    monkeypatch.setattr(panel.panel_events, "panel_events_turn",
                        lambda turn: turns.append(turn))
    monkeypatch.setattr(panel.panel_events, "panel_events_current_trace",
                        lambda: None)
    monkeypatch.setattr(panel.panel_events, "panel_events_trace_id",
                        lambda: "T1")
    return turns


def _patch_clock(monkeypatch, ticks):
    it = iter(ticks)

    def perf():
        try:
            return next(it)
        except StopIteration:
            pytest.fail("perf_counter 调用次数超出预期")

    monkeypatch.setattr(panel, "time", types.SimpleNamespace(
        perf_counter=perf, time=lambda: 1234.5))


@pytest.fixture
def say_env(monkeypatch, tmp_path):
    """统一把配置 / 记录 / 组合 / 假件挂到 panel 的替换点上。"""
    log_path = tmp_path / "chat_test_history.json"
    monkeypatch.setattr(panel, "CHAT_LOG", str(log_path))
    monkeypatch.setattr(panel, "CONF_FIELDS", FIELDS)
    monkeypatch.setattr(panel, "load_conf", lambda: dict(BASE_CONF))
    monkeypatch.setattr(panel, "get_path", _get_path)
    monkeypatch.setattr(panel, "chat_combo", lambda: {"model": "m1"})
    return log_path


def _seed_log(n=14):
    items = [{"role": "user" if i % 2 == 0 else "assistant",
              "content": f"第{i}条"} for i in range(n)]
    panel.chat_log_write(items)
    return items


# ---------------------------------------------------------------- llm_warmup

def test_llm_warmup_success_request_and_log(monkeypatch):
    state = {"opened": [], "error": None}
    logs = []

    def fake_log(text, tag="panel"):
        logs.append((text, tag))
        return text

    monkeypatch.setattr(panel, "load_conf", lambda: dict(BASE_CONF))
    monkeypatch.setattr(panel, "get_path", _get_path)
    monkeypatch.setattr(panel, "CONF_FIELDS", FIELDS)
    monkeypatch.setattr(panel, "log", fake_log)
    monkeypatch.setattr(panel, "urllib", _fake_urllib(state))
    _patch_clock(monkeypatch, [1.0, 2.5])

    assert panel.llm_warmup() is None

    assert len(state["opened"]) == 1
    req, timeout = state["opened"][0]
    assert req.url == "http://127.0.0.1:11434/api/generate"
    assert req.headers == {"Content-Type": "application/json"}
    assert json.loads(req.data.decode("utf-8")) == {
        "model": "m1", "prompt": "", "keep_alive": "30m",
        "options": {"num_predict": 0}}
    assert timeout == 300
    assert logs == [("LLM 预热完成 m1 1500ms", "model")]


def test_llm_warmup_empty_model_skips_request(monkeypatch):
    state = {"opened": [], "error": None}
    logs = []

    monkeypatch.setattr(panel, "load_conf", lambda: dict(BASE_CONF, llm_model=""))
    monkeypatch.setattr(panel, "get_path", _get_path)
    monkeypatch.setattr(panel, "CONF_FIELDS", FIELDS)
    monkeypatch.setattr(panel, "log",
                        lambda text, tag="panel": logs.append((text, tag)))
    monkeypatch.setattr(panel, "urllib", _fake_urllib(state))
    _patch_clock(monkeypatch, [1.0])

    assert panel.llm_warmup() is None
    assert state["opened"] == []
    assert logs == []


def test_llm_warmup_failure_logs_and_swallows(monkeypatch):
    state = {"opened": [], "error": None}
    logs = []

    monkeypatch.setattr(panel, "load_conf",
                        lambda: (_ for _ in ()).throw(ValueError("conf 坏了")))
    monkeypatch.setattr(panel, "get_path", _get_path)
    monkeypatch.setattr(panel, "CONF_FIELDS", FIELDS)
    monkeypatch.setattr(panel, "log",
                        lambda text, tag="panel": logs.append((text, tag)))
    monkeypatch.setattr(panel, "urllib", _fake_urllib(state))
    _patch_clock(monkeypatch, [1.0])

    assert panel.llm_warmup() is None
    assert logs == [("LLM 预热失败（首条会等模型加载）：conf 坏了", "model")]


def test_llm_warmup_http_error_logs_and_swallows(monkeypatch):
    state = {"opened": [], "error": TimeoutError("连接超时")}
    logs = []

    monkeypatch.setattr(panel, "load_conf", lambda: dict(BASE_CONF))
    monkeypatch.setattr(panel, "get_path", _get_path)
    monkeypatch.setattr(panel, "CONF_FIELDS", FIELDS)
    monkeypatch.setattr(panel, "log",
                        lambda text, tag="panel": logs.append((text, tag)))
    monkeypatch.setattr(panel, "urllib", _fake_urllib(state))
    _patch_clock(monkeypatch, [1.0])

    assert panel.llm_warmup() is None
    assert len(state["opened"]) == 1
    assert logs == [("LLM 预热失败（首条会等模型加载）：连接超时", "model")]


# ---------------------------------------------------------------- chat_say 成功

def test_chat_say_rejects_empty_prompt(say_env):
    with pytest.raises(RuntimeError, match="先说点什么"):
        panel.chat_say({"prompt": "   "})


def test_chat_say_no_tts_success(monkeypatch, say_env):
    turns = _patch_events(monkeypatch)
    _patch_clock(monkeypatch, [100.0, 100.0, 103.0, 105.0])
    seeded = _seed_log(14)
    calls = {}

    def fake_chat_test(prompt, model=None, history=None, record=True,
                       sender=None, prefetched_rag=None, bundle_id=None):
        calls.update(prompt=prompt, model=model, history=history,
                     record=record, sender=sender,
                     prefetched_rag=prefetched_rag, bundle_id=bundle_id)
        return _chat_result(reply="你好呀")

    monkeypatch.setattr(panel, "chat_test", fake_chat_test)
    monkeypatch.setattr(panel, "_rag_for_turn",
                        lambda uid, text: _rag_result(status="ok"))
    notes = []
    monkeypatch.setattr(panel, "_memory_note_local",
                        lambda uid, text: notes.append((uid, text)))
    synth = []
    monkeypatch.setattr(panel, "index_synth",
                        lambda body: synth.append(body))

    out = panel.chat_say({"prompt": "你好"})

    # chat_test 入参：record=False（快照由 chat_say 统一写）、检索结果前传
    assert calls["prompt"] == "你好"
    assert calls["model"] is None
    assert calls["record"] is False
    assert calls["sender"] == {"ref": "self:operator", "name": "控制台测试",
                               "reply_duty": "optional"}
    assert calls["prefetched_rag"] == {
        "memory": "记忆段", "world": "世界观段", "latency": {"recall_ms": 12}}
    assert calls["bundle_id"] is None
    # 历史只带最近 CHAT_CTX_TURNS*2 条，且只保留 role / content
    assert len(calls["history"]) == panel.CHAT_CTX_TURNS * 2
    assert calls["history"][0] == {"role": "user", "content": "第2条"}

    assert notes == [("self:operator", "你好")]
    assert synth == []

    assert out == {"ok": True, "reply": "你好呀", "model": "m1",
                   "elapsed": 0.75, "audio": None, "tts_error": None,
                   "items": out["items"], "combo": {"model": "m1"},
                   "trace_id": "T1"}
    # 聊天记录写入 user + assistant，并带模型与耗时
    assert [x["role"] for x in out["items"][-2:]] == ["user", "assistant"]
    assert out["items"][-2]["content"] == "你好"
    assert out["items"][-1]["content"] == "你好呀"
    assert out["items"][-1]["ts"] == 1234.5
    assert out["items"][-1]["model"] == "m1"
    assert out["items"][-1]["elapsed"] == 0.75
    on_disk = json.loads(say_env.read_text(encoding="utf-8"))
    assert len(on_disk["items"]) == len(seeded) + 2

    assert len(turns) == 1
    turn = turns[0]
    assert turn["trace_id"] == "T1"
    assert turn["channel"] == "chat_test"
    assert turn["sender"]["ref"] == "self:operator"
    assert turn["input"] == {"raw": "你好",
                             "hash": hashlib.md5("你好".encode()).hexdigest()[:12]}
    assert turn["prompt"]["system"] == "SYS"
    assert turn["prompt"]["history_turns"] == panel.CHAT_CTX_TURNS * 2
    assert turn["prompt"]["messages"] == _chat_result()["messages"]
    assert turn["prompt"]["layers"] == [{"layer": "base"}]
    assert turn["prompt"]["tokens"] == 21
    assert turn["prompt"]["system_hash"] == "sh"
    assert turn["prompt"]["program"] == {"id": "p"}
    assert turn["prompt"]["audit"] == {"injection_hints": []}
    assert turn["prompt"]["bundle"] == {"bundle_id": "b1"}
    assert turn["prompt"]["bundle_error"] == ""
    assert turn["prompt"]["build_ms"] == 4.5
    assert turn["prompt"]["gate"] == {"blocked": False, "reasons": []}
    assert turn["params"] == {"model": "m1", "temperature": 0.6,
                              "num_predict": 128, "requested_tts": False}
    assert turn["recall"] == {"status": "ok", "inject_tokens": 33,
                              "items": [{"id": "c1", "tokens": 10,
                                         "source": "memory"}],
                              "dropped": [], "sources": {"memory": 1, "world": 0},
                              "gate": {"allow": True},
                              "latency": {"recall_ms": 12}, "error": None}
    assert turn["output"] == {"text": "你好呀", "chars": 3,
                              "tts_text": None, "raw_text": None}
    assert turn["audio"] is None
    assert turn["durations"] == {"gen_ms": 3000, "retrieval_ms": 0,
                                 "synth_ms": None, "total_ms": 5000}
    assert turn["status"] == "ok"
    assert turn["error"] is None


def test_chat_say_bench_uses_probe_channel(monkeypatch, say_env):
    turns = _patch_events(monkeypatch)
    _patch_clock(monkeypatch, [100.0, 100.0, 101.0, 102.0])
    _seed_log(4)
    calls = {}

    def fake_chat_test(prompt, model=None, history=None, record=True,
                       sender=None, prefetched_rag=None, bundle_id=None):
        calls.update(history=history, sender=sender)
        return _chat_result()

    monkeypatch.setattr(panel, "chat_test", fake_chat_test)
    monkeypatch.setattr(panel, "_rag_for_turn",
                        lambda uid, text: _rag_result())
    notes = []
    monkeypatch.setattr(panel, "_memory_note_local",
                        lambda uid, text: notes.append(uid))

    panel.chat_say({"prompt": "跑测句", "bench": True})

    assert calls["history"] == []
    assert calls["sender"] == {"ref": "self:bench", "name": "跑测",
                               "reply_duty": "optional"}
    assert notes == []
    assert turns[0]["channel"] == "probe"
    assert turns[0]["sender"]["ref"] == "self:bench"
    # 跑测不写聊天记录：仍是播种的 4 条
    assert len(panel.chat_log_read()) == 4


def test_chat_say_gate_block_keeps_raw_text(monkeypatch, say_env):
    turns = _patch_events(monkeypatch)
    _patch_clock(monkeypatch, [100.0, 100.0, 101.0, 102.0])
    monkeypatch.setattr(panel, "chat_test", lambda *a, **k: _chat_result(
        reply="兜底话术",
        gate={"blocked": True, "reasons": ["echo"], "original": "原话"}))
    monkeypatch.setattr(panel, "_rag_for_turn",
                        lambda uid, text: _rag_result())
    monkeypatch.setattr(panel, "_memory_note_local", lambda uid, text: None)

    out = panel.chat_say({"prompt": "你好"})

    assert out["reply"] == "兜底话术"
    assert turns[0]["output"]["raw_text"] == "原话"
    assert turns[0]["prompt"]["gate"] == {"blocked": True, "reasons": ["echo"]}


# ---------------------------------------------------------------- chat_say 失败

def test_chat_say_model_failure_writes_turn_and_raises(monkeypatch, say_env):
    turns = _patch_events(monkeypatch)
    _patch_clock(monkeypatch, [100.0, 100.0, 107.0])
    seed = _seed_log(2)
    built = {"system": "S", "manifest": [{"layer": "base"}], "tokens": 9,
             "system_hash": "h", "program": {"id": "p"},
             "params": {"model": "mx", "temperature": 0.2}}

    def boom(*a, **k):
        err = RuntimeError("模型没起")
        err.prompt_built = built
        raise err

    monkeypatch.setattr(panel, "chat_test", boom)
    monkeypatch.setattr(panel, "_rag_for_turn",
                        lambda uid, text: _rag_result(status="degraded",
                                                     error="索引没建"))
    notes = []
    monkeypatch.setattr(panel, "_memory_note_local",
                        lambda uid, text: notes.append((uid, text)))

    with pytest.raises(RuntimeError, match="模型没起"):
        panel.chat_say({"prompt": "你好"})

    # 记忆在提问前写入，失败轮也要留下痕迹
    assert notes == [("self:operator", "你好")]
    assert len(turns) == 1
    turn = turns[0]
    assert turn["channel"] == "chat_test"
    assert turn["status"] == "fail"
    assert turn["error"] == "RuntimeError: 模型没起"
    assert turn["output"] is None
    assert turn["audio"] is None
    assert turn["prompt"] == {"system": "S", "layers": [{"layer": "base"}],
                              "tokens": 9, "system_hash": "h",
                              "program": {"id": "p"}}
    assert turn["params"] == {"model": "mx", "temperature": 0.2}
    assert turn["durations"] == {"gen_ms": 7000}
    # 失败轮不写聊天记录
    assert len(panel.chat_log_read()) == len(seed)


def test_chat_say_model_failure_without_built(monkeypatch, say_env):
    turns = _patch_events(monkeypatch)
    _patch_clock(monkeypatch, [100.0, 100.0, 100.0])
    monkeypatch.setattr(panel, "chat_test",
                        lambda *a, **k: (_ for _ in ()).throw(ValueError("x")))
    monkeypatch.setattr(panel, "_rag_for_turn",
                        lambda uid, text: _rag_result())
    monkeypatch.setattr(panel, "_memory_note_local", lambda uid, text: None)

    with pytest.raises(ValueError):
        panel.chat_say({"prompt": "hi"})
    assert turns[0]["prompt"] is None
    assert turns[0]["params"] is None
    assert turns[0]["error"] == "ValueError: x"


def test_chat_say_snapshot_failure_propagates(monkeypatch, say_env):
    def bad_turn(turn):
        raise RuntimeError("快照写不了")

    monkeypatch.setattr(panel.panel_events, "panel_events_turn", bad_turn)
    monkeypatch.setattr(panel.panel_events, "panel_events_current_trace",
                        lambda: None)
    monkeypatch.setattr(panel.panel_events, "panel_events_trace_id",
                        lambda: "T1")
    _patch_clock(monkeypatch, [100.0, 100.0, 101.0, 102.0])
    monkeypatch.setattr(panel, "chat_test", lambda *a, **k: _chat_result())
    monkeypatch.setattr(panel, "_rag_for_turn",
                        lambda uid, text: _rag_result())
    monkeypatch.setattr(panel, "_memory_note_local", lambda uid, text: None)

    with pytest.raises(RuntimeError, match="快照写不了"):
        panel.chat_say({"prompt": "你好"})
    # 聊天记录在写快照之前已落盘（旧实现顺序，勿改）
    assert len(panel.chat_log_read()) == 2


# ---------------------------------------------------------------- chat_say TTS

def test_chat_say_tts_empty_text_reports_reason(monkeypatch, say_env):
    turns = _patch_events(monkeypatch)
    _patch_clock(monkeypatch, [100.0, 100.0, 101.0, 102.0])
    monkeypatch.setattr(panel, "chat_test", lambda *a, **k: _chat_result(
        reply="（笑）"))
    monkeypatch.setattr(panel, "_rag_for_turn",
                        lambda uid, text: _rag_result())
    monkeypatch.setattr(panel, "_memory_note_local", lambda uid, text: None)
    synth = []
    monkeypatch.setattr(panel, "index_synth",
                        lambda body: synth.append(body))

    out = panel.chat_say({"prompt": "你好", "tts": True})

    assert out["audio"] is None
    assert out["tts_error"] == "回复里没有可读文字（可能整句都在括号里）"
    assert synth == []
    assert turns[0]["status"] == "degraded"
    assert turns[0]["error"] == "回复里没有可读文字（可能整句都在括号里）"
    assert turns[0]["output"]["tts_text"] == ""


def test_chat_say_tts_success_params_and_audio(monkeypatch, say_env):
    turns = _patch_events(monkeypatch)
    _patch_clock(monkeypatch, [100.0, 100.0, 101.0, 110.0])
    conf = dict(BASE_CONF, index_speaker="voices/a.wav",
                index_emo_vector="0.1,0.2", index_emo_alpha=1.2,
                index_interval_silence=100, index_max_tokens=50,
                index_timeout=60)
    monkeypatch.setattr(panel, "load_conf", lambda: conf)
    monkeypatch.setattr(panel, "chat_test", lambda *a, **k: _chat_result(
        reply="你好呀"))
    monkeypatch.setattr(panel, "_rag_for_turn",
                        lambda uid, text: _rag_result())
    monkeypatch.setattr(panel, "_memory_note_local", lambda uid, text: None)
    synth = []

    def fake_synth(body):
        synth.append(body)
        return {"audio": "a.wav", "duration": 1.25, "voice": "v1",
                "elapsed": 0.5}

    monkeypatch.setattr(panel, "index_synth", fake_synth)

    out = panel.chat_say({"prompt": "你好", "tts": True})

    assert synth == [{"text": "你好呀", "speaker": "voices/a.wav",
                      "emo_vector": [0.1, 0.2], "emo_alpha": 1.2,
                      "interval_silence": 100, "max_tokens": 50,
                      "timeout": 60}]
    assert out["audio"] == "a.wav"
    assert out["duration"] == 1.25
    assert out["voice"] == "v1"
    assert out["tts_elapsed"] == 0.5
    assert out["tts_text"] == "你好呀"
    assert out["tts_error"] is None

    turn = turns[0]
    assert turn["status"] == "ok"
    assert turn["error"] is None
    assert turn["audio"] == {"ref": "a.wav", "duration_s": 1.25,
                             "missing": False}
    assert turn["output"]["tts_text"] == "你好呀"
    assert turn["params"]["requested_tts"] is True
    assert turn["durations"] == {"gen_ms": 1000, "retrieval_ms": 0,
                                 "synth_ms": 500, "total_ms": 10000}


def test_chat_say_tts_failure_degrades(monkeypatch, say_env):
    turns = _patch_events(monkeypatch)
    _patch_clock(monkeypatch, [100.0, 100.0, 101.0, 103.0])
    monkeypatch.setattr(panel, "chat_test", lambda *a, **k: _chat_result(
        reply="你好"))
    monkeypatch.setattr(panel, "_rag_for_turn",
                        lambda uid, text: _rag_result())
    monkeypatch.setattr(panel, "_memory_note_local", lambda uid, text: None)

    def bad_synth(body):
        raise RuntimeError("TTS 挂了")

    monkeypatch.setattr(panel, "index_synth", bad_synth)

    out = panel.chat_say({"prompt": "你好", "tts": True})

    assert out["audio"] is None
    assert out["tts_error"] == "TTS 挂了"
    assert out["reply"] == "你好"
    assert turns[0]["status"] == "degraded"
    assert turns[0]["error"] == "TTS 挂了"
    assert turns[0]["audio"] is None
    assert turns[0]["output"]["tts_text"] == "你好"
    assert turns[0]["durations"]["synth_ms"] is None


def test_chat_say_bundle_overrides_tts_conf(monkeypatch, say_env):
    _patch_events(monkeypatch)
    _patch_clock(monkeypatch, [100.0, 100.0, 101.0, 102.0])
    calls = {}

    def fake_chat_test(prompt, model=None, history=None, record=True,
                       sender=None, prefetched_rag=None, bundle_id=None):
        calls["bundle_id"] = bundle_id
        return _chat_result(reply="你好")

    monkeypatch.setattr(panel, "chat_test", fake_chat_test)
    monkeypatch.setattr(panel, "_rag_for_turn",
                        lambda uid, text: _rag_result())
    monkeypatch.setattr(panel, "_memory_note_local", lambda uid, text: None)

    import prompt_stack.prompt_bundle as prompt_bundle

    monkeypatch.setattr(prompt_bundle, "prompt_bundle_load",
                        lambda bid: {"bundle_id": bid})
    monkeypatch.setattr(prompt_bundle, "pack_conf_payload",
                        lambda bundle: {"index.speaker": "voices/b.wav",
                                        "index.emo_alpha": 0.5})
    synth = []
    monkeypatch.setattr(panel, "index_synth", lambda body: (
        synth.append(body), {"audio": "x", "duration": 1, "voice": "v",
                             "elapsed": 0.1})[1])

    panel.chat_say({"prompt": "你好", "tts": True, "bundle_id": "b1"})

    assert calls["bundle_id"] == "b1"
    assert synth[0]["speaker"] == "voices/b.wav"
    assert synth[0]["emo_alpha"] == 0.5
    assert synth[0]["timeout"] == 300          # 包里没有的键仍回落到 conf


# ---------------------------------------------------------------- tts_text

def _tts_env(monkeypatch, **over):
    conf = dict(BASE_CONF, **over)
    monkeypatch.setattr(panel, "CONF_FIELDS", FIELDS)
    monkeypatch.setattr(panel, "get_path", _get_path)
    monkeypatch.setattr(panel, "load_conf", lambda: conf)
    return conf


def test_tts_text_strips_all_markers_by_default(monkeypatch):
    _tts_env(monkeypatch)
    assert panel.tts_text("你好（笑）【旁白】*动作*<tag>！") == "你好！"


def test_tts_text_flag_off_keeps_marker(monkeypatch):
    _tts_env(monkeypatch, preproc_ignore_parentheses=False,
             preproc_remove_special=False)
    assert panel.tts_text("好（笑）") == "好（笑）"


def test_tts_text_none_flag_means_true(monkeypatch):
    _tts_env(monkeypatch, preproc_ignore_brackets=None)
    assert panel.tts_text("你好【旁白】") == "你好"


def test_tts_text_removes_special_and_collapses_space(monkeypatch):
    _tts_env(monkeypatch)
    assert panel.tts_text("a★b   c…") == "ab c…"


def test_tts_text_punctuation_only_is_empty(monkeypatch):
    _tts_env(monkeypatch)
    assert panel.tts_text("！？…") == ""


def test_tts_text_none_text_is_empty(monkeypatch):
    _tts_env(monkeypatch)
    assert panel.tts_text(None) == ""


def test_tts_text_reads_conf_when_not_given(monkeypatch):
    _tts_env(monkeypatch, preproc_ignore_parentheses=False,
             preproc_ignore_brackets=False, preproc_ignore_asterisks=False,
             preproc_ignore_angle_brackets=False,
             preproc_remove_special=False)
    assert panel.tts_text("（笑）") == "（笑）"


# ---------------------------------------------------------------- emo 向量

def test_parse_emo_vector_list_and_numeric_strings():
    assert panel.parse_emo_vector([0.1, "0.2", 3]) == [0.1, 0.2, 3.0]


def test_parse_emo_vector_chinese_comma_and_bad_values():
    assert panel.parse_emo_vector("0.1，0.2,-1,x") == [0.1, 0.2, 0.0, 0.0]


def test_parse_emo_vector_truncates_to_eight():
    assert panel.parse_emo_vector(",".join(str(i) for i in range(12))) == [
        float(i) for i in range(8)]


def test_parse_emo_vector_empty_and_tuple():
    assert panel.parse_emo_vector(None) == [0.0]
    assert panel.parse_emo_vector((1, 2)) == [1.0, 2.0]


# ---------------------------------------------------------------- 服务直测

def _service():
    from open_llm_vtuber.console.services import chat_orchestration_service
    return chat_orchestration_service


def test_service_imports_without_panel_or_panel_events():
    code = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "import open_llm_vtuber.console.services.chat_orchestration_service as s\n"
        "assert 'panel' not in sys.modules, 'service 反向导入了 panel'\n"
        "assert 'panel_events' not in sys.modules, 'service 反向导入了 panel_events'\n"
        "assert s.parse_emo_vector('1,2') == [1.0, 2.0]\n"
    ) % str(SRC)
    subprocess.run([sys.executable, "-c", code], cwd=str(ROOT),
                   check=True, capture_output=True, text=True)


def test_service_llm_warmup_standalone():
    svc = _service()
    state = {"opened": [], "error": None}
    logs = []
    tick = iter([10.0, 11.0])

    svc.llm_warmup(
        load_conf=lambda: dict(BASE_CONF), get_path=_get_path,
        conf_fields=FIELDS,
        log=lambda text, tag="panel": logs.append((text, tag)),
        clock=lambda: next(tick),
        json_module=json,
        urllib_request=_fake_urllib(state).request)

    req, timeout = state["opened"][0]
    assert json.loads(req.data.decode("utf-8"))["options"]["num_predict"] == 0
    assert timeout == 300
    assert logs == [("LLM 预热完成 m1 1000ms", "model")]


def test_service_tts_text_and_emo_standalone():
    svc = _service()
    assert svc.tts_text("你好（笑）", BASE_CONF, load_conf=lambda: {},
                        get_path=_get_path, conf_fields=FIELDS) == "你好"
    assert svc.tts_text("（笑）", BASE_CONF, load_conf=lambda: {},
                        get_path=_get_path, conf_fields=FIELDS) == ""
    assert svc.parse_emo_vector("1，2,x") == [1.0, 2.0, 0.0]


def test_service_chat_say_standalone():
    svc = _service()
    ticks = iter([0.0, 0.0, 2.0, 3.0])
    turns = []
    written = []
    result = _chat_result()

    out = svc.chat_say(
        {"prompt": "hi", "tts": False},
        load_conf=lambda: dict(BASE_CONF), get_path=_get_path,
        conf_fields=FIELDS,
        chat_log_read=lambda: [], chat_log_write=written.append,
        chat_log_max=50, ctx_turns=6,
        sender_parse=lambda raw, bench=False: {"ref": "self:operator",
                                                "name": "控制台测试",
                                                "reply_duty": "optional"},
        rag_for_turn=lambda uid, text: _rag_result(),
        memory_note=lambda uid, text: None,
        chat_test=lambda *a, **k: result,
        chat_combo=lambda: {"model": "m1"},
        index_synth=lambda body: pytest.fail("不应合成"),
        tts_text=lambda text, conf: text,
        parse_emo_vector=lambda v: [],
        events_turn=turns.append,
        events_current_trace=lambda: None,
        events_trace_id=lambda: "T9",
        md5_hex=lambda text: "H",
        clock=lambda: next(ticks),
        time_module=types.SimpleNamespace(time=lambda: 1.0))

    assert out["reply"] == "回话"
    assert out["trace_id"] == "T1"
    assert out["tts_error"] is None
    assert written and len(written[0]) == 2
    assert turns[0]["status"] == "ok"
    assert turns[0]["durations"] == {"gen_ms": 2000, "retrieval_ms": 0,
                                     "synth_ms": None, "total_ms": 3000}
    assert turns[0]["input"] == {"raw": "hi", "hash": "H"}


def test_service_chat_say_tts_degrade_standalone():
    svc = _service()
    ticks = iter([0.0, 0.0, 1.0, 2.0])
    turns = []

    out = svc.chat_say(
        {"prompt": "hi", "tts": True},
        load_conf=lambda: dict(BASE_CONF), get_path=_get_path,
        conf_fields=FIELDS,
        chat_log_read=lambda: [], chat_log_write=lambda items: None,
        chat_log_max=50, ctx_turns=6,
        sender_parse=lambda raw, bench=False: {"ref": "self:operator",
                                                "name": "控制台测试",
                                                "reply_duty": "optional"},
        rag_for_turn=lambda uid, text: _rag_result(),
        memory_note=lambda uid, text: None,
        chat_test=lambda *a, **k: _chat_result(),
        chat_combo=lambda: {},
        index_synth=lambda body: (_ for _ in ()).throw(RuntimeError("合成坏了")),
        tts_text=lambda text, conf: "清理后",
        parse_emo_vector=lambda v: [],
        events_turn=turns.append,
        events_current_trace=lambda: None,
        events_trace_id=lambda: "T9",
        md5_hex=lambda text: "H",
        clock=lambda: next(ticks),
        time_module=types.SimpleNamespace(time=lambda: 1.0))

    assert out["tts_error"] == "合成坏了"
    assert out["audio"] is None
    assert turns[0]["status"] == "degraded"
    assert turns[0]["output"]["tts_text"] == "清理后"

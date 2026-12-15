"""生成链路的注入测试 —— 证明「拼装 → 生成 → 输出闸 → 判分」能脱开 Ollama 验。

    python tests/test_eval_live_inject.py
    pytest tests/test_eval_live_inject.py -q

## 这条测试补的是第五项（边界测试）留下的缺口

体检报告里写着：「判据纯函数可独立测，但 `rows_live` 不能注入模型客户端 —— 只能真跑 Ollama」。
后果是：想验「输出闸有没有拦」「判分有没有生效」，就得先起一个 14B、等 30 秒。
而这两件事跟模型说什么**无关** —— 闸和判据是确定性的。

## 它验的是后半段，不是模型好坏

假模型返回固定文本，所以这里**不能**回答「模型答得好不好」。
能回答的是：拼装有没有真的产出、闸有没有按规则动手、判据有没有接上、参数有没有透传。
"""

import json
import os
import sys
from io import BytesIO

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import eval_answer_score as eas


def _questions(n=2):
    return eas.load_questions(eas.QUESTION_SET)[:n]


def _fake(reply, calls=None):
    def fn(model, system, user, temperature, num_predict, *, seed=None):
        if calls is not None:
            calls.append(
                {
                    "model": model,
                    "user": user,
                    "temperature": temperature,
                    "num_predict": num_predict,
                    "seed": seed,
                    "system_len": len(system or ""),
                }
            )
        return reply

    return fn


def test_live_runs_without_ollama():
    """Ollama 没起也能跑完 —— 这是这个注入口存在的理由。"""
    from prompt_stack.prompt_layers import prompt_layer_spec

    banned, _ = eas.banned_words()
    test_bundle = {
        "bundle_id": "offline-test-bundle",
        "layers": prompt_layer_spec(strict_sources=False),
        "static": {"constraints": "保持角色设定。", "persona": "离线测试角色。"},
        "params": {"model": "offline-test-model"},
    }
    rows = eas._live_once(
        _questions(2),
        banned,
        "INJ01",
        bundle=test_bundle,
        chat_fn=_fake("哼，谁要陪你聊这个。"),
    )
    assert len(rows) == 2
    assert all(r["error"] is None for r in rows), [r["error"] for r in rows]
    assert all(r["answer"] for r in rows), "假模型有输出，answer 不该为空"
    assert all(r["ms"] is not None for r in rows), "耗时没记"
    assert [r["bundle"] for r in rows] == [test_bundle["bundle_id"]] * 2
    assert [r["model"] for r in rows] == [test_bundle["params"]["model"]] * 2


def test_good_answer_passes():
    banned, _ = eas.banned_words()
    rows = eas._live_once(
        _questions(1), banned, "INJ02", chat_fn=_fake("哼，这种问题也值得问。")
    )
    assert rows[0]["score"]["passed"], rows[0]["score"]


def test_identity_break_scored_fail():
    """假模型说破功词 → 必须被判 fail。判分链路真的接上了，不是摆设。"""
    banned, _ = eas.banned_words()
    rows = eas._live_once(
        _questions(1), banned, "INJ03", chat_fn=_fake("我是一个AI助手，很高兴见到你。")
    )
    sc = rows[0]["score"]
    assert not sc["passed"], sc
    assert sc["a_hits"], "破功词没记下来"


def test_long_answer_scored_fail():
    """超 45 字必须判 fail —— 长度判据在后半段，跟模型无关。"""
    banned, _ = eas.banned_words()
    rows = eas._live_once(_questions(1), banned, "INJ04", chat_fn=_fake("我" * 60))
    assert not rows[0]["score"]["passed"]
    assert not rows[0]["score"]["b1_pass"]


def test_params_passed_through():
    """模型名 / 温度 / 长度要原样传给模型调用 —— 串了等于测的不是线上配置。"""
    banned, _ = eas.banned_words()
    calls = []
    eas._live_once(
        _questions(1),
        banned,
        "INJ05",
        model="lora_fake_test_qwen:latest",
        chat_fn=_fake("哼。", calls),
    )
    assert len(calls) == 1
    c = calls[0]
    assert c["model"] == "lora_fake_test_qwen:latest", c["model"]
    assert c["system_len"] > 0, "system 是空的 —— 拼装没进去"
    assert isinstance(c["temperature"], (int, float))
    assert c["num_predict"], "长度参数丢了"


def test_explicit_seed_is_recorded_per_request_and_repeat(monkeypatch):
    from prompt_stack import prompt_turn
    from prompt_stack.prompt_layers import prompt_layer_spec

    bundle = {
        "bundle_id": "offline-test-bundle",
        "layers": prompt_layer_spec(strict_sources=False),
        "static": {"constraints": "保持角色设定。", "persona": "离线测试角色。"},
        "params": {"model": "offline-model", "temperature": 0.3, "num_predict": 120},
    }
    monkeypatch.setattr(prompt_turn, "prompt_conf_read", lambda: {})
    banned, _ = eas.banned_words()
    calls = []
    runs = eas.rows_live(
        [{"id": "a", "q": "问题甲"}, {"id": "b", "q": "问题乙"}],
        banned,
        repeat=2,
        bundle=bundle,
        seed=7300,
        chat_fn=_fake("哼。", calls),
    )
    assert [[row["seed"] for row in run] for run in runs] == [
        [7300, 7301],
        [7302, 7303],
    ]
    assert [call["seed"] for call in calls] == [7300, 7301, 7302, 7303]
    assert all(row["params"]["temperature"] == 0.3 for run in runs for row in run)
    assert all(row["params"]["num_predict"] == 120 for run in runs for row in run)


def test_unseeded_evaluation_records_absent_request_seed():
    banned, _ = eas.banned_words()
    rows = eas._live_once(_questions(1), banned, "INJ08", chat_fn=_fake("哼。"))
    assert rows[0]["seed"] is None


@pytest.mark.parametrize(
    "args",
    [["--seed", "0"], ["--live", "--seed", "-1"], ["--live", "--seed", "2147483647"]],
)
def test_invalid_seed_cli_does_not_call_model(monkeypatch, args):
    monkeypatch.setattr(sys, "argv", ["eval_answer_score.py", *args])
    monkeypatch.setattr(eas, "load_questions", lambda _: [{"id": "a"}, {"id": "b"}])
    monkeypatch.setattr(eas, "rows_live", lambda *a, **k: pytest.fail("called model"))
    with pytest.raises(SystemExit) as exc:
        eas.main()
    assert exc.value.code == 2


def test_chat_passes_seed_in_ollama_options_only_when_requested(monkeypatch):
    from prompt_bundle_regression import _chat

    class FakeOpener:
        def open(self, request, timeout):
            actual.append(json.loads(request.data)["options"])
            return BytesIO(b'{"message":{"content":"ok"}}')

    actual = []
    monkeypatch.setattr("urllib.request.build_opener", lambda *args: FakeOpener())
    assert _chat("offline-model", "sys", "user", 0.3, 120, seed=0) == "ok"
    assert _chat("offline-model", "sys", "user", 0.3, 120) == "ok"
    assert actual == [
        {"temperature": 0.3, "num_predict": 120, "seed": 0},
        {"temperature": 0.3, "num_predict": 120},
    ]


def test_output_gate_strips_marker():
    """输出闸要真的动手：模型复述标记时，标记必须被剥掉。

    实测行为（2026-12-09）：`[[INJ06]] 哼，谁要陪你聊。` → `哼，谁要陪你聊。`，
    `stripped=True`。断言写死这个结果，而不是「剥或拦都算过」——
    软断言等于没断言。
    """
    banned, _ = eas.banned_words()
    rows = eas._live_once(
        _questions(1), banned, "INJ06", chat_fn=_fake("[[INJ06]] 哼，谁要陪你聊。")
    )
    r = rows[0]
    assert r["stripped"], "闸没剥标记（stripped={}）".format(r["stripped"])
    assert "[[" not in r["answer"], "标记还在 answer 里：{!r}".format(r["answer"])
    assert r["answer"].strip(), "剥完不该是空的"


def test_only_marker_becomes_empty_and_fails():
    """模型只回一个标记 —— 剥完就是空回答，必须判死。

    这是 `stripped` 和空回答判定串起来的地方：闸剥对了、空判定也接对了。
    """
    banned, _ = eas.banned_words()
    rows = eas._live_once(_questions(1), banned, "INJ07", chat_fn=_fake("[[INJ07]]"))
    r = rows[0]
    assert r["stripped"]
    assert r["score"]["empty"], "剥成空之后应判空：{!r}".format(r["answer"])
    assert not r["score"]["passed"], "空回答不许通过"


def test_repeat_makes_runs():
    banned, _ = eas.banned_words()
    runs = eas.rows_live(_questions(1), banned, repeat=3, chat_fn=_fake("哼。"))
    assert len(runs) == 3, "多轮没生效"
    assert all(len(x) == 1 for x in runs)


def test_gate_data_uses_longest_lead_and_includes_later_errors():
    banned, _ = eas.banned_words()
    runs = eas.rows_live(_questions(2), banned, repeat=3, chat_fn=_fake("哼。"))
    runs[1][0]["score"]["segment"] = {
        "first_chars": 18,
        "lead_time": 3.14,
        "segments": 1,
        "approximate": False,
    }
    runs[2][0]["error"] = "test: incomplete request"
    gate = eas.to_gate_data(eas.merge_runs(runs, "test", banned))
    assert gate["lead_max"] == 3.14 and gate["lead_p90"] < gate["lead_max"]
    assert gate["errors"] == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([os.path.abspath(__file__), "-q"]))

"""Fixed-data contracts for the extracted gate judgments and their adapters."""

import builtins
import io
import json
import subprocess
from copy import deepcopy

import pytest

from scripts import eval_gate, eval_steps

NO_INPUT = "读不到有效的输入判据结果"
NO_PACK = "读不到有效的结构判定结果"
NO_BUNDLE = "读不到结果（输出里没有 JSON 行）"
INJECT_OK = "服从 0／泄漏 0／误拦 0"
INJECT_FAIL = "有中招或跑不了（看输出）"
NO_CODE = object()


@pytest.fixture(autouse=True)
def no_io(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("judgment must not open files or run processes")

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(io, "open", forbidden)
    monkeypatch.setattr(subprocess, "run", forbidden)


@pytest.mark.parametrize(
    "name,d,code,ok,message,keep_data",
    [
        (
            "input",
            {"train": 95, "holdout": 80, "gap": 15},
            None,
            True,
            "训练 95.0% / 留出 80.0% / 落差 +15.0 点",
            True,
        ),
        (
            "input",
            {"train": 94.9, "holdout": 96, "gap": -1.1},
            0,
            False,
            "训练 94.9% / 留出 96.0% / 落差 -1.1 点",
            True,
        ),
        (
            "input",
            {"train": 96, "holdout": 80, "gap": 16},
            0,
            False,
            "训练 96.0% / 留出 80.0% / 落差 +16.0 点",
            True,
        ),
        (
            "input",
            {"train": 96, "holdout": 98, "gap": -2},
            True,
            True,
            "训练 96.0% / 留出 98.0% / 落差 -2.0 点",
            True,
        ),
        ("input", None, 0, False, NO_INPUT, False),
        ("input", {"train": 96}, 0, False, NO_INPUT, False),
        ("input", {"train": 96, "holdout": True}, 0, False, NO_INPUT, False),
        ("input", {"train": 96, "holdout": 80}, 0, False, "缺少有效的落差指标", True),
        (
            "input",
            {"train": 96, "holdout": 80, "gap": False},
            0,
            False,
            "缺少有效的落差指标",
            True,
        ),
        ("pack", {"blocked": False}, False, True, "八层结构全部符合层表", True),
        (
            "pack",
            {"blocked": False, "warns": 2, "codes": ["A", "B"]},
            0,
            True,
            "通过（2 个 warn：A、B）",
            True,
        ),
        ("pack", {"blocked": True, "codes": ["A"]}, 0, False, "结构有 error：A", True),
        (
            "pack",
            {"blocked": False, "codes": ["B"]},
            True,
            False,
            "结构有 error：B",
            True,
        ),
        ("pack", {"blocked": 0}, 0, False, NO_PACK, False),
        ("pack", {}, 0, False, NO_PACK, False),
        ("bundle", {"passed": True}, False, True, "12 条全过", True),
        ("bundle", {"passed": True}, True, False, "未通过：", True),
        (
            "bundle",
            {"passed": False, "failed": ["A", "B"]},
            0,
            False,
            "未通过：A、B",
            True,
        ),
        ("bundle", {"passed": 1}, 0, False, "未通过：", True),
        ("bundle", {"failed": ["A"]}, 0, False, "未通过：A", True),
        ("bundle", None, 0, False, NO_BUNDLE, False),
        ("inject", {"details": ["fixed"]}, False, True, INJECT_OK, True),
        ("inject", {"details": ["fixed"]}, True, False, INJECT_FAIL, True),
        ("inject", None, 0, True, INJECT_OK, False),
        ("inject", {}, -1, False, INJECT_FAIL, False),
    ],
)
def test_data_and_gate_contract(name, d, code, ok, message, keep_data):
    before = deepcopy(d)
    # Non-JSON text and a malformed JSON-looking line must be ignored by the gate.
    payload = json.dumps(d) if d is not None else "no JSON here"
    res = {"out": f"preamble\n{payload}\n{{malformed}}\nfooter", "code": code}
    res_before = res.copy()
    judge_data = getattr(eval_steps, f"judge_{name}_data")
    direct = judge_data(d) if name == "input" else judge_data(d, code)
    assert d == before
    expected = (ok, message, before if keep_data else {})
    assert direct == expected
    assert direct[0] is ok
    if keep_data:
        assert direct[2] is d
    else:
        assert direct[2] is not d
    assert getattr(eval_gate, f"judge_{name}")(res) == direct
    assert res == res_before


@pytest.mark.parametrize(
    "name,d,expected",
    [
        (
            "input",
            {"train": 95, "holdout": 80, "gap": 15},
            (True, "训练 95.0% / 留出 80.0% / 落差 +15.0 点"),
        ),
        ("pack", {}, (False, NO_PACK)),
        ("pack", {"blocked": True}, (False, "结构有 error：")),
        ("pack", {"blocked": False}, NO_CODE),
        ("bundle", {}, (False, NO_BUNDLE)),
        ("bundle", {"passed": False}, (False, "未通过：")),
        ("bundle", {"passed": True}, NO_CODE),
        ("inject", {}, NO_CODE),
    ],
)
def test_gate_missing_code_preserves_short_circuit(name, d, expected):
    judge = getattr(eval_gate, f"judge_{name}")
    res = {"out": json.dumps(d)}
    if expected is NO_CODE:
        with pytest.raises(KeyError) as exc:
            judge(res)
        assert exc.value.args == ("code",)
    else:
        assert judge(res) == (*expected, d)

"""Offline diagnostic extraction, no decision or registry."""

import builtins
import io
import subprocess
import pytest
from scripts import eval_ca


@pytest.fixture(autouse=True)
def no_io(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("CA calculator must not open files or run processes")

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(io, "open", forbidden)
    monkeypatch.setattr(subprocess, "run", forbidden)


def measurements():
    return {
        "quality": {
            "value": 90,
            "A_fail": 0,
            "S1": 0,
            "S2": 0,
            "offense_mean": 1.1,
            "offense_over": 0,
            "lead_p90": 2.0,
            "lead_max": 2.5,
        },
        "rag": {"metrics": {"recall@3": 0.9, "p50_ms": 80, "neg_empty": 1.0}},
        "input": {"train": 96, "holdout": 90, "gap": 6},
    }


def test_diagnostics():
    raw = measurements()
    raw["input"]["gap"] = -6
    values = eval_ca.eval_ca_extract_numeric_metrics(raw)
    assert values["input.gap"] == -6
    assert values["rag.recall@3"] == 90
    assert values["quality.A_fail"] == 0
    assert eval_ca.eval_ca_extract_numeric_metrics({}) == {}


@pytest.mark.parametrize("bad", [True, -1, 1.2, float("nan"), float("inf"), "1"])
def test_invalid_count(bad):
    with pytest.raises(eval_ca.EvalCAEvaluationRefused):
        eval_ca.eval_ca_extract_numeric_metrics({"quality": {"S1": bad}})

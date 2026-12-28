"""Offline contract tests for the CA metric registry and pure calculator API."""

import builtins
import copy
import io
import json
import subprocess
from copy import deepcopy

import pytest

from scripts import eval_ca


@pytest.fixture(autouse=True)
def no_io(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("CA calculator must not open files or run processes")

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(io, "open", forbidden)
    monkeypatch.setattr(subprocess, "run", forbidden)


def registry_ids():
    return [entry["id"] for entry in eval_ca.eval_ca_metric_registry()]


def baseline(values=None, **extra):
    return {
        "version": 1,
        "values": values or {"quality.pass_rate": 80, "rag.p50_ms": 100},
        "custom": {"source": "synthetic"},
        "source": "test-only",
        "registry": [
            {"id": key, "name": key, "unit": "unit"} for key in (values or {})
        ],
        **extra,
    }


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


def decide(*_args, **_kwargs):
    return {"passed": True, "upgrade": False, "text": "项目决定"}


def test_registry_is_explicit_and_read_only():
    first = eval_ca.eval_ca_metric_registry()
    assert first
    assert len({entry["id"] for entry in first}) == len(first)
    for entry in first:
        assert set(entry) == {"id", "name", "unit"}
        assert all(isinstance(entry[key], str) and entry[key].strip() for key in entry)
    assert "quality.pass_rate" in registry_ids()
    assert "rag.recall@3" in registry_ids()
    assert "input.gap" in registry_ids()
    first[0]["name"] = "tampered"
    assert eval_ca.eval_ca_metric_registry()[0]["name"] != "tampered"
    assert all(isinstance(entry, dict) for entry in first)


def test_public_exports_use_module_prefix_and_have_no_cli():
    for name in eval_ca.__all__:
        assert name.startswith("eval_ca_") or name == "EvalCAEvaluationRefused"
        assert hasattr(eval_ca, name)
    assert not hasattr(eval_ca, "main")
    assert "metric_type_registry" not in eval_ca.__all__
    assert "calculate_ca_evaluation" not in eval_ca.__all__
    assert "handle_ca_request" not in eval_ca.__all__


def test_no_numeric_baseline_refuses_without_calling_decision():
    called = []

    def decision(_context):
        called.append(True)
        return decide()

    for base in ({}, {"values": {}}, BaselineNone(), {"values": None}):
        with pytest.raises(eval_ca.EvalCAEvaluationRefused) as exc:
            eval_ca.eval_ca_calculate_evaluation(
                {"baseline": base, "rule_version": "R1"},
                measurements=measurements(),
                decision=decision,
            )
        assert (exc.value.status, exc.value.code) == (
            "action_required",
            "baseline_required",
        )
        assert "baseline" in exc.value.code
    assert called == []


class BaselineNone(dict):
    def get(self, key, default=None):
        if key == "values":
            return None
        return super().get(key, default)


def test_missing_measurements_is_blocked_without_scores():
    with pytest.raises(eval_ca.EvalCAEvaluationRefused) as exc:
        eval_ca.eval_ca_calculate_evaluation(
            {"baseline": baseline(), "rule_version": "R1"}, decision=decide
        )
    assert (exc.value.status, exc.value.code) == ("blocked", "measurements_required")
    payload = eval_ca.eval_ca_handle_request(
        {"baseline": baseline(), "rule_version": "R1"}
    )
    assert payload["status"] == "blocked"
    assert "metrics" not in payload and "report" not in payload


def test_calculate_returns_ca_contract_and_items():
    values = {"quality.pass_rate": 80, "rag.p50_ms": 100, "rag.recall@3": 80}
    request = {"baseline": baseline(values), "rule_version": "R1"}
    data = measurements()
    seen = {}

    def project_decision(context):
        seen.update(copy.deepcopy(context))
        context["metrics"]["quality.pass_rate"] = -1
        context["items"]["rag.p50_ms"]["percentage"] = 999
        return {
            "passed": True,
            "upgrade": False,
            "text": "整体无升版建议",
            "overall_percentage": 1.5,
        }

    before = deepcopy((request, data))
    result = eval_ca.eval_ca_calculate_evaluation(
        request, measurements=data, decision=project_decision
    )
    assert (request, data) == before
    assert set(result) == {"gate", "metrics", "custom", "report"}
    assert result["gate"] == "passed"
    assert result["metrics"] == {
        "quality.pass_rate": 90,
        "rag.p50_ms": 80,
        "rag.recall@3": 90.0,
    }
    assert result["report"]["upgrade"] is False
    assert result["report"]["text"] == "整体无升版建议"
    assert result["report"]["overall_percentage"] == 1.5
    assert set(result["report"]["items"]) == set(result["metrics"])
    for item in result["report"]["items"].values():
        assert set(item) == {"percentage", "text"}
        assert item["percentage"] is None or isinstance(
            item["percentage"], (int, float)
        )
        assert isinstance(item["text"], str) and item["text"]
    assert result["report"]["items"]["quality.pass_rate"]["percentage"] == 12.5
    assert "改善" in result["report"]["items"]["quality.pass_rate"]["text"]
    assert result["report"]["items"]["rag.p50_ms"]["percentage"] == -20.0
    assert "改善" in result["report"]["items"]["rag.p50_ms"]["text"]
    assert result["custom"]["rule_version"] == "R1"
    assert result["custom"]["groups"] == ["quality", "rag"]
    assert seen["metrics"]["quality.pass_rate"] == 90
    assert seen["items"]["rag.p50_ms"]["percentage"] == -20.0
    assert seen["baseline_custom"] == {"source": "synthetic"}
    json.dumps(result, allow_nan=False)


def test_regression_lower_is_better_and_zero_baseline():
    values = {"quality.A_fail": 0, "quality.offense_mean": 1.0, "rag.recall@3": 0}
    request = {"baseline": baseline(values), "rule_version": "R2"}
    data = {
        "quality": {
            "value": 90,
            "A_fail": 1,
            "S1": 0,
            "S2": 0,
            "offense_mean": 1.2,
            "offense_over": 0,
            "lead_p90": 2,
            "lead_max": 3,
        },
        "rag": {"metrics": {"recall@3": 0.5, "p50_ms": 80, "neg_empty": 1.0}},
    }
    result = eval_ca.eval_ca_calculate_evaluation(
        request, measurements=data, decision=decide
    )
    items = result["report"]["items"]
    assert items["quality.A_fail"]["percentage"] is None
    assert "零分母" in items["quality.A_fail"]["text"]
    assert items["quality.offense_mean"]["percentage"] == 20.0
    assert "退化" in items["quality.offense_mean"]["text"]
    assert items["rag.recall@3"]["percentage"] is None
    assert "零分母" in items["rag.recall@3"]["text"]


def test_missing_or_invalid_measurements_and_decisions_are_blocked():
    request = {"baseline": baseline({"quality.pass_rate": 80}), "rule_version": "R1"}
    with pytest.raises(eval_ca.EvalCAEvaluationRefused) as exc:
        eval_ca.eval_ca_calculate_evaluation(
            request, measurements={"rag": measurements()["rag"]}, decision=decide
        )
    assert exc.value.code == "measurement_missing"

    bad = measurements()
    bad["quality"]["value"] = True
    with pytest.raises(eval_ca.EvalCAEvaluationRefused) as exc:
        eval_ca.eval_ca_calculate_evaluation(request, measurements=bad, decision=decide)
    assert exc.value.code == "invalid_measurement"

    with pytest.raises(eval_ca.EvalCAEvaluationRefused) as exc:
        eval_ca.eval_ca_calculate_evaluation(request, measurements=measurements())
    assert exc.value.code == "decision_required"

    for bad_decision in (
        lambda _c: {"passed": "yes", "upgrade": False, "text": "x"},
        lambda _c: {"passed": True, "upgrade": False, "text": "x", "extra": 1},
        lambda _c: {
            "passed": True,
            "upgrade": False,
            "text": "x",
            "overall_percentage": float("nan"),
        },
    ):
        with pytest.raises(eval_ca.EvalCAEvaluationRefused) as exc:
            eval_ca.eval_ca_calculate_evaluation(
                request, measurements=measurements(), decision=bad_decision
            )
        assert exc.value.code == "invalid_decision"


def test_invalid_request_and_unknown_metric_are_blocked():
    for request in (
        None,
        {},
        {"baseline": baseline(), "rule_version": ""},
        {"baseline": baseline(), "rule_version": "R", "extra": 1},
    ):
        with pytest.raises(eval_ca.EvalCAEvaluationRefused) as exc:
            eval_ca.eval_ca_calculate_evaluation(
                request, measurements=measurements(), decision=decide
            )
        assert exc.value.code == "invalid_request"
    with pytest.raises(eval_ca.EvalCAEvaluationRefused) as exc:
        eval_ca.eval_ca_calculate_evaluation(
            {"baseline": baseline({"unknown.metric": 1}), "rule_version": "R"},
            measurements=measurements(),
            decision=decide,
        )
    assert exc.value.code == "unknown_metric"


@pytest.mark.parametrize(
    "values",
    [
        {"quality.pass_rate": 101},
        {"quality.pass_rate": -1},
        {"rag.recall@3": 100.1},
        {"rag.neg_empty": -0.1},
        {"input.train": 101},
        {"input.holdout": -1},
        {"quality.A_fail": -1},
        {"quality.A_fail": 1.0},
        {"quality.A_fail": True},
        {"quality.S1": 1.5},
        {"quality.lead_max": -0.1},
        {"rag.p50_ms": -1},
        {"quality.offense_mean": -0.1},
    ],
)
def test_invalid_baseline_values_are_refused(values):
    with pytest.raises(eval_ca.EvalCAEvaluationRefused) as exc:
        eval_ca.eval_ca_calculate_evaluation(
            {"baseline": baseline(values), "rule_version": "R1"},
            measurements=measurements(),
            decision=decide,
        )
    assert (exc.value.status, exc.value.code) == ("blocked", "invalid_baseline")


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d["quality"].__setitem__("value", 101),
        lambda d: d["quality"].__setitem__("value", -1),
        lambda d: d["quality"].__setitem__("A_fail", -1),
        lambda d: d["quality"].__setitem__("A_fail", 1.0),
        lambda d: d["quality"].__setitem__("A_fail", False),
        lambda d: d["quality"].__setitem__("S2", 0.5),
        lambda d: d["quality"].__setitem__("lead_p90", -0.1),
        lambda d: d["quality"].__setitem__("lead_max", float("inf")),
        lambda d: d["quality"].__setitem__("offense_mean", -0.1),
        lambda d: d["rag"]["metrics"].__setitem__("recall@3", 1.1),
        lambda d: d["rag"]["metrics"].__setitem__("recall@3", -0.1),
        lambda d: d["rag"]["metrics"].__setitem__("neg_empty", 1.01),
        lambda d: d["rag"]["metrics"].__setitem__("p50_ms", -1),
        lambda d: d["input"].__setitem__("train", 100.5),
        lambda d: d["input"].__setitem__("holdout", -0.5),
    ],
)
def test_invalid_measurement_samples_are_refused_not_scored(mutate):
    data = measurements()
    mutate(data)
    request = {"baseline": baseline({"quality.pass_rate": 80}), "rule_version": "R1"}
    with pytest.raises(eval_ca.EvalCAEvaluationRefused) as exc:
        eval_ca.eval_ca_calculate_evaluation(
            request, measurements=data, decision=decide
        )
    assert (exc.value.status, exc.value.code) == ("blocked", "invalid_measurement")
    payload = eval_ca.eval_ca_handle_request(
        request, measurements=data, decision=decide
    )
    assert payload["status"] == "blocked"
    assert payload["code"] == "invalid_measurement"
    assert "metrics" not in payload and "report" not in payload


def test_invalid_sample_outside_compared_baseline_still_blocks():
    request = {"baseline": baseline({"quality.pass_rate": 80}), "rule_version": "R1"}
    data = measurements()
    data["quality"]["A_fail"] = -1
    with pytest.raises(eval_ca.EvalCAEvaluationRefused) as exc:
        eval_ca.eval_ca_calculate_evaluation(
            request, measurements=data, decision=decide
        )
    assert exc.value.code == "invalid_measurement"


def test_signed_gap_is_allowed_for_baseline_and_current():
    request = {"baseline": baseline({"input.gap": -5}), "rule_version": "R1"}
    data = measurements()
    data["input"]["gap"] = -6
    result = eval_ca.eval_ca_calculate_evaluation(
        request, measurements=data, decision=decide
    )
    assert result["metrics"] == {"input.gap": -6}
    assert result["report"]["items"]["input.gap"]["percentage"] == -20.0
    assert "改善" in result["report"]["items"]["input.gap"]["text"]

import copy
import json

from scripts.eval_summary import summarize


def _json_bytes(data):
    return json.dumps(data, ensure_ascii=False).encode("utf-8")


def test_summarize_uses_values_and_direction_not_delta():
    result = {
        "status": "matched",
        "gate": "passed",
        "metrics": {
            "accuracy": {
                "baseline": 90,
                "value": 85,
                "ok": False,
                "delta": 999,
            },
            "latency": {
                "baseline": 2.5,
                "value": 2,
                "ok": True,
                "delta": 123,
            },
            "steady": {
                "baseline": 50,
                "value": 50,
                "ok": True,
                "delta": 42,
            },
            "zero_steady": {
                "baseline": 0,
                "value": 0,
                "ok": True,
                "delta": 7,
            },
            "zero_high_better": {
                "baseline": 0,
                "value": 5,
                "ok": True,
                "delta": -999,
            },
            "zero_low_better": {
                "baseline": 0,
                "value": 5,
                "ok": False,
                "delta": -999,
            },
        },
    }
    baseline = _json_bytes(
        {
            "metrics": {
                "accuracy": {"higher_is_better": True},
                "latency": {"higher_is_better": False},
                "steady": {"higher_is_better": True},
                "zero_steady": {"higher_is_better": False},
                "zero_high_better": {"higher_is_better": True},
                "zero_low_better": {"higher_is_better": False},
            }
        }
    )

    assert summarize(result, baseline) == {
        "status": "matched",
        "gate": "passed",
        "metrics": {
            "accuracy": {
                "value": 85,
                "change": "退化",
                "percent": 5.56,
            },
            "latency": {
                "value": 2,
                "change": "改善",
                "percent": 20.0,
            },
            "steady": {
                "value": 50,
                "change": "持平",
                "percent": 0.0,
            },
            "zero_steady": {
                "value": 0,
                "change": "持平",
                "percent": 0.0,
            },
            "zero_high_better": {
                "value": 5,
                "change": "改善",
                "percent": None,
            },
            "zero_low_better": {
                "value": 5,
                "change": "退化",
                "percent": None,
            },
        },
    }


def test_summarize_preserves_failed_gate_when_metrics_improve():
    result = {
        "status": "matched",
        "gate": "failed",
        "metrics": {
            "score": {
                "baseline": 80,
                "value": 90,
                "ok": True,
                "delta": 55,
            }
        },
    }
    baseline = _json_bytes(
        {"metrics": {"score": {"higher_is_better": True}}}
    )

    assert summarize(result, baseline) == {
        "status": "matched",
        "gate": "failed",
        "metrics": {
            "score": {
                "value": 90,
                "change": "改善",
                "percent": 12.5,
            }
        },
    }


def test_summarize_marks_missing_and_directionless_metrics():
    result = {
        "status": "matched",
        "gate": "passed",
        "metrics": {
            "missing_metric": {"status": "missing"},
            "unknown_direction": {
                "baseline": 10,
                "value": 20,
                "ok": False,
                "delta": 7,
            },
        },
    }
    baseline = _json_bytes(
        {
            "metrics": {
                "missing_metric": {"higher_is_better": True},
                "unknown_direction": {},
            }
        }
    )

    assert summarize(result, baseline) == {
        "status": "matched",
        "gate": "passed",
        "metrics": {
            "missing_metric": {
                "value": None,
                "change": "未评估",
                "percent": None,
            },
            "unknown_direction": {
                "value": 20,
                "change": "不可比较",
                "percent": None,
            },
        },
    }


def test_summarize_does_not_mutate_inputs():
    result = {
        "status": "matched",
        "gate": "passed",
        "metrics": {
            "accuracy": {
                "baseline": 90,
                "value": 85,
                "ok": False,
                "delta": 5,
            }
        },
    }
    snapshot = copy.deepcopy(result)
    baseline = _json_bytes(
        {"metrics": {"accuracy": {"higher_is_better": True}}}
    )

    summarized = summarize(result, baseline)

    assert result == snapshot
    assert summarized is not result
    assert summarized["metrics"] is not result["metrics"]
    assert summarized["metrics"]["accuracy"] == {
        "value": 85,
        "change": "退化",
        "percent": 5.56,
    }

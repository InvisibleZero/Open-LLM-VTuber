import copy
import hashlib
import json

import pytest

from scripts.eval_link import inspect_gate

RUN_ID = "run-001"
UNVERIFIED = {"status": "unverified"}


def _base():
    evaluation = {"quality_seeds": ["seed-a", "seed-b"], "judge": {"version": "judge-v1"}}
    plan = {"design": {"bundle_id": "bundle-a", "fingerprint": "fp-a", "model": "model-a"}}
    baseline = {
        "initialization": {"evaluation": copy.deepcopy(evaluation)},
        "judge": {"version": "judge-v1"},
        "metrics": {"accuracy": {"value": 0.8}, "latency_ms": {"value": 100.0}},
    }
    report = {
        "mode": "regression",
        "bundle": "bundle-a",
        "bundle_identity": {
            "bundle": "bundle-a",
            "fingerprint": "fp-a",
            "model": "model-a",
            "evaluation": copy.deepcopy(evaluation),
        },
        "status": "passed",
        "passed": True,
        "skipped": [],
        "steps": [
            {"id": "pack"},
            {"id": "rag"},
            {"id": "input"},
            {
                "id": "quality",
                "data": {
                    "judge_version": "judge-v1",
                    "baseline_compare": [
                        {"name": "accuracy", "baseline": 0.8, "value": 0.75, "delta": 0.05, "ok": True},
                        {"name": "latency_ms", "baseline": 100.0, "value": 90.0, "delta": -10.0, "ok": True},
                    ],
                },
            },
            {"id": "bundle"},
            {"id": "inject"},
        ],
    }
    return plan, baseline, report


def _raws(plan, baseline, report):
    return tuple(
        json.dumps(item, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        for item in (plan, baseline, report)
    )


def _receipt(raws, run_id=RUN_ID):
    return {
        "run_id": run_id,
        "plan_sha256": hashlib.sha256(raws[0]).hexdigest(),
        "baseline_sha256": hashlib.sha256(raws[1]).hexdigest(),
        "report_sha256": hashlib.sha256(raws[2]).hexdigest(),
    }


def _call(plan, baseline, report, run_id=RUN_ID):
    raws = _raws(plan, baseline, report)
    return inspect_gate(run_id, _receipt(raws), *raws)


def _quality_data(report):
    return next(step["data"] for step in report["steps"] if step["id"] == "quality")


def test_matched_projects_positive_delta_without_recomputing_gate():
    plan, baseline, report = _base()
    _quality_data(report)["baseline_compare"][1].update(value=120.0, delta=20.0, ok=True)
    assert _call(plan, baseline, report) == {
        "status": "matched",
        "gate": "passed",
        "metrics": {
            "accuracy": {"value": 0.75, "baseline": 0.8, "delta": 0.05, "ok": True},
            "latency_ms": {"value": 120.0, "baseline": 100.0, "delta": 20.0, "ok": True},
        },
    }


def test_missing_metric_row_is_projected_as_missing():
    plan, baseline, report = _base()
    _quality_data(report)["baseline_compare"].pop(1)
    assert _call(plan, baseline, report) == {
        "status": "matched",
        "gate": "passed",
        "metrics": {
            "accuracy": {"value": 0.75, "baseline": 0.8, "delta": 0.05, "ok": True},
            "latency_ms": {"status": "missing"},
        },
    }


def test_failed_gate_is_projected():
    plan, baseline, report = _base()
    report["status"] = "failed"
    report["passed"] = False
    result = _call(plan, baseline, report)
    assert result["status"] == "matched"
    assert result["gate"] == "failed"
    assert set(result["metrics"]) == {"accuracy", "latency_ms"}


@pytest.mark.parametrize("index", [0, 1, 2])
def test_replaced_original_bytes_are_rejected(index):
    raws = list(_raws(*_base()))
    receipt = _receipt(tuple(raws))
    raws[index] += b"\n"
    assert inspect_gate(RUN_ID, receipt, *raws) == UNVERIFIED


def test_recomputed_receipt_hashes_do_not_allow_wrong_bundle():
    plan, baseline, report = _base()
    report["bundle"] = "bundle-b"
    report["bundle_identity"]["bundle"] = "bundle-b"
    assert _call(plan, baseline, report) == UNVERIFIED


def _drift_seeds(plan, baseline, report):
    report["bundle_identity"]["evaluation"]["quality_seeds"] = ["seed-x"]


def _drift_baseline_judge(plan, baseline, report):
    baseline["judge"]["version"] = "judge-v2"


def _drift_quality_judge(plan, baseline, report):
    _quality_data(report)["judge_version"] = "judge-v2"


def _drift_empty_seeds(plan, baseline, report):
    baseline["initialization"]["evaluation"]["quality_seeds"] = []
    report["bundle_identity"]["evaluation"]["quality_seeds"] = []


@pytest.mark.parametrize(
    "mutate",
    [_drift_seeds, _drift_baseline_judge, _drift_quality_judge, _drift_empty_seeds],
    ids=["seeds-mismatch", "baseline-judge", "quality-judge", "empty-seeds"],
)
def test_criterion_drift_is_rejected(mutate):
    plan, baseline, report = _base()
    mutate(plan, baseline, report)
    assert _call(plan, baseline, report) == UNVERIFIED


def test_wrong_run_id_is_rejected():
    raws = _raws(*_base())
    assert inspect_gate("run-002", _receipt(raws), *raws) == UNVERIFIED


@pytest.mark.parametrize("receipt", [None, {}], ids=["none", "empty"])
def test_missing_receipt_is_rejected(receipt):
    raws = _raws(*_base())
    assert inspect_gate(RUN_ID, receipt, *raws) == UNVERIFIED


@pytest.mark.parametrize("key", ["run_id", "plan_sha256", "baseline_sha256", "report_sha256"])
def test_missing_receipt_field_is_rejected(key):
    raws = _raws(*_base())
    receipt = _receipt(raws)
    receipt.pop(key)
    assert inspect_gate(RUN_ID, receipt, *raws) == UNVERIFIED


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("baseline", 0.81),
        ("baseline", True),
        ("baseline", float("nan")),
        ("value", True),
        ("value", float("inf")),
        ("delta", True),
        ("delta", float("nan")),
    ],
)
def test_metric_row_rejects_mismatch_nonfinite_and_bool(field, bad):
    plan, baseline, report = _base()
    _quality_data(report)["baseline_compare"][0][field] = bad
    assert _call(plan, baseline, report) == UNVERIFIED


@pytest.mark.parametrize("bad", [True, float("nan"), float("inf")])
def test_baseline_metric_values_must_be_finite_non_bool(bad):
    plan, baseline, report = _base()
    baseline["metrics"]["accuracy"]["value"] = bad
    _quality_data(report)["baseline_compare"].pop(0)
    assert _call(plan, baseline, report) == UNVERIFIED


@pytest.mark.parametrize(
    "extra",
    [
        {"name": "accuracy", "baseline": 0.8, "value": 0.8, "delta": 0.0, "ok": True},
        {"name": "ghost", "baseline": 0.1, "value": 0.1, "delta": 0.0, "ok": True},
    ],
    ids=["duplicate", "unknown"],
)
def test_duplicate_and_unknown_metric_rows_are_rejected(extra):
    plan, baseline, report = _base()
    _quality_data(report)["baseline_compare"].append(extra)
    assert _call(plan, baseline, report) == UNVERIFIED


def _shape_mode(plan, baseline, report):
    report["mode"] = "training"


def _shape_skipped(plan, baseline, report):
    report["skipped"] = ["inject"]


def _shape_passed(plan, baseline, report):
    report["passed"] = False


def _shape_duplicate_step(plan, baseline, report):
    report["steps"].append(copy.deepcopy(report["steps"][0]))


def _shape_extra_step(plan, baseline, report):
    report["steps"].append({"id": "other"})


def _shape_missing_step(plan, baseline, report):
    report["steps"].pop(0)


def _shape_compare(plan, baseline, report):
    _quality_data(report)["baseline_compare"] = None


def _shape_model(plan, baseline, report):
    plan["design"]["model"] = ""
    report["bundle_identity"]["model"] = ""


@pytest.mark.parametrize(
    "mutate",
    [
        _shape_mode,
        _shape_skipped,
        _shape_passed,
        _shape_duplicate_step,
        _shape_extra_step,
        _shape_missing_step,
        _shape_compare,
        _shape_model,
    ],
    ids=["mode", "skipped", "passed", "dup-step", "extra-step", "missing-step", "compare", "model"],
)
def test_report_shape_drift_is_rejected(mutate):
    plan, baseline, report = _base()
    mutate(plan, baseline, report)
    assert _call(plan, baseline, report) == UNVERIFIED


def test_malformed_original_is_unverified_without_leaking_payload():
    plan_raw, baseline_raw, _ = _raws(*_base())
    secret = b'{"secret":"TOP-SECRET"'
    receipt = _receipt((plan_raw, baseline_raw, secret))
    result = inspect_gate(RUN_ID, receipt, plan_raw, baseline_raw, secret)
    assert result == UNVERIFIED
    assert "TOP-SECRET" not in repr(result)

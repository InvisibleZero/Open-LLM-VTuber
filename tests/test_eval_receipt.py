"""Isolated tests for the receipt prototype; only temporary files are used."""

import copy
import hashlib
import json
import runpy

import pytest

from scripts import eval_gate
from scripts.eval_link import inspect_gate
from scripts.eval_receipt import capture

_CHECKED = ("pack", "quality", "bundle", "inject")


def _raw(value):
    return json.dumps(
        value, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")


def _case():
    plan, baseline, report = copy.deepcopy(
        runpy.run_path("tests/test_eval_link.py")["_base"]()
    )

    identity = report["bundle_identity"]
    judge = identity["evaluation"]["judge"]
    judge["parts"] = {}
    baseline["initialization"]["evaluation"]["judge"] = dict(judge)
    baseline["judge"]["version"] = judge["version"]

    baseline["metrics"] = {
        "pass_rate": {
            "value": 90,
            "higher_is_better": True,
            "tolerance": 5,
        }
    }
    fails, warns, rows = eval_gate._metric_failures(
        {"pass_rate": 85}, baseline
    )
    assert not fails and warns

    for step in report["steps"]:
        step["state"] = "pass"
        if step["id"] in _CHECKED:
            data = step.setdefault("data", {})
            data["bundle"] = identity["bundle"]
            data["fingerprint"] = identity["fingerprint"]
            if step["id"] != "pack":
                data["model"] = identity["model"]
            if step["id"] == "quality":
                data["judge_version"] = judge["version"]
                data["judge_parts"] = {}
                data["baseline_compare"] = rows

    report["mode"] = "regression"
    report["skipped"] = []
    report["status"] = "passed"
    report["passed"] = True
    return plan, baseline, report


def _encoded(parts):
    return tuple(_raw(part) for part in parts)


def _rejects(tmp_path, plan, baseline, report):
    dest = tmp_path / "receipt.json"
    with pytest.raises(ValueError):
        capture("run-1", plan, baseline, lambda p, b: report, dest)
    assert not dest.exists()


def test_capture_is_persisted_and_baseline_file_is_unchanged(tmp_path):
    plan, baseline, report = _encoded(_case())
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_bytes(baseline)
    before = baseline_path.read_bytes()
    dest = tmp_path / "receipt.json"
    seen = []

    def evaluate(got_plan, got_baseline):
        seen.append((got_plan, got_baseline))
        return report

    receipt = capture("run-1", plan, baseline, evaluate, dest)

    assert seen == [(plan, baseline)]
    assert receipt == {
        "run_id": "run-1",
        "plan_sha256": hashlib.sha256(plan).hexdigest(),
        "baseline_sha256": hashlib.sha256(baseline).hexdigest(),
        "report_sha256": hashlib.sha256(report).hexdigest(),
    }
    assert (
        inspect_gate("run-1", receipt, plan, baseline, report)["status"]
        == "matched"
    )
    assert json.loads(dest.read_text(encoding="utf-8")) == receipt
    assert baseline_path.read_bytes() == before


def test_existing_destination_is_not_overwritten(tmp_path):
    plan, baseline, report = _encoded(_case())
    dest = tmp_path / "receipt.json"
    dest.write_text("keep", encoding="utf-8")

    with pytest.raises(FileExistsError):
        capture("run-1", plan, baseline, lambda p, b: report, dest)

    assert dest.read_text(encoding="utf-8") == "keep"


def test_invalid_step_state_is_rejected_without_receipt(tmp_path):
    plan, baseline, report = _case()
    next(step for step in report["steps"] if step["id"] == "pack")[
        "state"
    ] = "skip"
    _rejects(tmp_path, *_encoded((plan, baseline, report)))


def test_passed_mismatch_is_rejected_without_receipt(tmp_path):
    plan, baseline, report = _case()
    report["status"] = "failed"
    report["passed"] = False
    _rejects(tmp_path, *_encoded((plan, baseline, report)))


@pytest.mark.parametrize(
    ("step_id", "field", "bad"),
    [
        ("pack", "fingerprint", "other"),
        ("quality", "judge_version", "other"),
        ("quality", "judge_parts", {"other": True}),
        ("bundle", "model", "other"),
        ("inject", "fingerprint", "other"),
    ],
)
def test_step_identity_mismatch_leaves_no_receipt(
    tmp_path, step_id, field, bad
):
    plan, baseline, report = _case()
    step = next(item for item in report["steps"] if item["id"] == step_id)
    step["data"][field] = bad
    _rejects(tmp_path, *_encoded((plan, baseline, report)))

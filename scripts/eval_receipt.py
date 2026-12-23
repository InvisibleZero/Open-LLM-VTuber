"""Isolated receipt prototype. Passing these checks is not authorization."""

import hashlib
import json

from scripts import eval_gate, eval_link

_CHECKED = ("pack", "quality", "bundle", "inject")


def _digest(raw, label):
    if type(raw) is not bytes:
        raise ValueError(f"{label} must be bytes")
    return hashlib.sha256(raw).hexdigest()


def _load_report(raw):
    try:
        report = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError("invalid report JSON") from exc
    if not isinstance(report, dict):
        raise ValueError("report must be an object")
    return report


def _steps(report):
    steps = report.get("steps")
    if not isinstance(steps, list):
        raise ValueError("steps must be a list")

    by_id = {}
    for step in steps:
        if not isinstance(step, dict):
            raise ValueError("invalid step")
        step_id = step.get("id")
        if not isinstance(step_id, str) or step_id in by_id:
            raise ValueError("invalid step id")
        if step.get("state") not in ("pass", "fail"):
            raise ValueError("step state must be pass or fail")
        by_id[step_id] = step

    passed = report.get("passed")
    if type(passed) is not bool or passed != all(
        step["state"] == "pass" for step in by_id.values()
    ):
        raise ValueError("passed must match all-pass state")

    for step_id in _CHECKED:
        if step_id not in by_id:
            raise ValueError("missing checked step")
    return by_id


def _verify_identity(report, by_id):
    identity = report.get("bundle_identity")
    if not isinstance(identity, dict):
        raise ValueError("invalid bundle identity")
    for key in ("bundle", "fingerprint", "model"):
        if not isinstance(identity.get(key), str) or not identity[key].strip():
            raise ValueError("invalid bundle identity")

    evaluation = identity.get("evaluation")
    judge = evaluation.get("judge") if isinstance(evaluation, dict) else None
    if not isinstance(judge, dict):
        raise ValueError("invalid judge identity")
    if not isinstance(judge.get("version"), str) or not judge["version"].strip():
        raise ValueError("invalid judge identity")
    if not isinstance(judge.get("parts"), dict):
        raise ValueError("invalid judge identity")

    for step_id in _CHECKED:
        data = by_id[step_id].get("data")
        if not isinstance(data, dict):
            raise ValueError("invalid step data")

        if step_id == "quality" and (
            data.get("judge_version") != judge.get("version")
            or data.get("judge_parts") != judge.get("parts")
        ):
            raise ValueError("quality judge identity mismatch")

        try:
            matched = eval_gate._step_has_identity(step_id, data, identity)
        except (KeyError, TypeError, AttributeError):
            matched = False
        if not matched:
            raise ValueError("step identity mismatch")


def capture(run_id, plan, baseline, evaluate, dest):
    """Return a receipt after local checks, writing it exclusively to dest."""
    plan_hash = _digest(plan, "plan")
    baseline_hash = _digest(baseline, "baseline")

    report = evaluate(plan, baseline)
    report_hash = _digest(report, "report")

    receipt = {
        "run_id": run_id,
        "plan_sha256": plan_hash,
        "baseline_sha256": baseline_hash,
        "report_sha256": report_hash,
    }

    projection = eval_link.inspect_gate(
        run_id, receipt, plan, baseline, report
    )
    if not isinstance(projection, dict) or projection.get("status") != "matched":
        raise ValueError("receipt binding rejected")

    report_obj = _load_report(report)
    by_id = _steps(report_obj)
    _verify_identity(report_obj, by_id)

    payload = json.dumps(
        receipt, ensure_ascii=False, indent=2, sort_keys=True
    ) + "\n"
    with dest.open("x", encoding="utf-8") as handle:
        handle.write(payload)
    return receipt

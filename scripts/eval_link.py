"""Project a trusted acceptance receipt onto eval gate results.

The receipt is supplied out of band by a controlled acceptance party that
hashed the exact original bytes given to ``inspect_gate``. This module only
verifies that binding and projects an already-computed gate report; it never
recomputes metrics, reads files, or establishes adoption or causation.
"""

import hashlib
import json
import math

_STEP_IDS = ("pack", "rag", "input", "quality", "bundle", "inject")


class _Reject(ValueError):
    pass


def _pairs(pairs):
    seen = {}
    for key, value in pairs:
        if key in seen:
            raise _Reject("duplicate")
        seen[key] = value
    return seen


def _load(raw):
    if not isinstance(raw, (bytes, bytearray)):
        raise _Reject("raw")
    return json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs)


def _text(value):
    if not isinstance(value, str) or not value.strip():
        raise _Reject("text")
    return value


def _sha(value):
    _text(value)
    if len(value) != 64 or any(c not in "0123456789abcdefABCDEF" for c in value):
        raise _Reject("sha256")
    return value.lower()


def _number(value):
    if (not isinstance(value, (int, float)) or isinstance(value, bool)
            or not math.isfinite(value)):
        raise _Reject("number")
    return value


def _bool(value):
    if not isinstance(value, bool):
        raise _Reject("bool")
    return value


def _mapping(value):
    if not isinstance(value, dict):
        raise _Reject("mapping")
    return value


def _child(obj, key):
    return _mapping(obj.get(key))


def inspect_gate(run_id, receipt, plan, baseline, report):
    """Return a projection of the gate report bound to a trusted receipt.

    Preconditions: ``receipt`` is a dict supplied by an external, controlled
    acceptance party, computed from the exact original bytes passed as
    ``plan``, ``baseline`` and ``report``, and carrying ``run_id`` plus the
    three SHA256 digests. This function checks that binding and projects the
    existing gate output; it does not recompute metrics and does not prove
    causal effect or formal adoption. Any mismatch or error yields
    ``{"status": "unverified"}`` with no input content exposed.
    """
    try:
        return _inspect(run_id, receipt, plan, baseline, report)
    except Exception:
        return {"status": "unverified"}


def _inspect(run_id, receipt, plan, baseline, report):
    _text(run_id)
    receipt = _mapping(receipt)
    if receipt.get("run_id") != run_id:
        raise _Reject("run_id")

    for key, raw in (("plan_sha256", plan), ("baseline_sha256", baseline),
                     ("report_sha256", report)):
        if not isinstance(raw, (bytes, bytearray)):
            raise _Reject(key)
        if _sha(receipt.get(key)) != hashlib.sha256(bytes(raw)).hexdigest():
            raise _Reject(key)

    plan_obj = _mapping(_load(plan))
    baseline_obj = _mapping(_load(baseline))
    report_obj = _mapping(_load(report))

    design = _child(plan_obj, "design")
    bundle = _text(design.get("bundle_id"))
    fingerprint = _text(design.get("fingerprint"))
    model = _text(design.get("model"))
    identity = _child(report_obj, "bundle_identity")
    if (_text(identity.get("bundle")) != bundle
            or _text(identity.get("fingerprint")) != fingerprint
            or _text(identity.get("model")) != model
            or _text(report_obj.get("bundle")) != bundle):
        raise _Reject("bundle")

    evaluation = _child(_child(baseline_obj, "initialization"), "evaluation")
    if evaluation != _child(identity, "evaluation"):
        raise _Reject("evaluation")
    seeds = evaluation.get("quality_seeds")
    if not isinstance(seeds, list) or not seeds:
        raise _Reject("seeds")
    judge_version = _text(_child(evaluation, "judge").get("version"))
    if _text(_child(baseline_obj, "judge").get("version")) != judge_version:
        raise _Reject("judge")

    if report_obj.get("mode") != "regression":
        raise _Reject("mode")
    skipped = report_obj.get("skipped")
    if not isinstance(skipped, list) or skipped:
        raise _Reject("skipped")
    gate = report_obj.get("status")
    if gate not in ("passed", "failed"):
        raise _Reject("status")
    if _bool(report_obj.get("passed")) != (gate == "passed"):
        raise _Reject("passed")

    steps = report_obj.get("steps")
    if not isinstance(steps, list) or len(steps) != len(_STEP_IDS):
        raise _Reject("steps")
    by_id = {}
    for step in steps:
        step = _mapping(step)
        step_id = _text(step.get("id"))
        if step_id in by_id:
            raise _Reject("step")
        by_id[step_id] = step
    if set(by_id) != set(_STEP_IDS):
        raise _Reject("step ids")

    quality = _child(by_id["quality"], "data")
    if quality.get("judge_version") != judge_version:
        raise _Reject("judge_version")
    rows = quality.get("baseline_compare")
    if not isinstance(rows, list):
        raise _Reject("baseline_compare")

    metrics = _child(baseline_obj, "metrics")
    base_values = {}
    for name, entry in metrics.items():
        _text(name)
        base_values[name] = _number(_mapping(entry).get("value"))

    projected = {}
    for row in rows:
        row = _mapping(row)
        name = _text(row.get("name"))
        if name not in base_values or name in projected:
            raise _Reject("row")
        row_baseline = _number(row.get("baseline"))
        if row_baseline != base_values[name]:
            raise _Reject("row baseline")
        projected[name] = {
            "value": _number(row.get("value")),
            "baseline": row_baseline,
            "delta": _number(row.get("delta")),
            "ok": _bool(row.get("ok")),
        }

    return {
        "status": "matched",
        "gate": gate,
        "metrics": {
            name: projected.get(name, {"status": "missing"})
            for name in base_values
        },
    }

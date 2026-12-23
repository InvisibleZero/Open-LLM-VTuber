"""Read-only proposal precheck prototype. This is not an execution contract."""

import json
import sys
from collections.abc import Mapping

from scripts.optimization_history import collect_history
from scripts.optimization_plan import optimization_plan_validate

VARIABLE_TAG = "host_only"
STOP_TAG = "on_regression_or_memory_loss"
REMINDERS = (
    "人工核对：原问保持不变",
    "人工核对：单变量",
    "人工核对：非机械拒答",
    "人工核对：历史重复",
    "人工核对：回归阻塞",
)


def _is_text(value):
    return isinstance(value, str) and bool(value.strip())


def _entry_value(entry, name):
    if isinstance(entry, Mapping):
        return entry.get(name)
    return getattr(entry, name, None)


def _diagnosis_wording(entry):
    for name in ("conclusion_boundary",):
        value = _entry_value(entry, name)
        if _is_text(value):
            return value
    return None


def _result(status, codes, clues=None):
    result = {
        "status": status,
        "authorized": False,
        "reason_codes": list(dict.fromkeys(codes)),
        "reminders": list(REMINDERS),
    }
    if clues is not None:
        result["design_clues"] = list(clues)
    return result


def _blocked(codes):
    return _result("blocked", codes)


def _precheck(plan):
    if not isinstance(plan, Mapping):
        return _blocked(["invalid_plan"])

    codes = []
    if optimization_plan_validate(plan):
        codes.append("legacy_validation_failed")

    source_run = plan.get("source_run")
    evidence = plan.get("evidence")

    if not _is_text(source_run):
        codes.append("source_run_required")
    if not _is_text(evidence) or not _is_text(source_run) or evidence != source_run:
        codes.append("evidence_not_source_run")
    if plan.get("variable") != VARIABLE_TAG:
        codes.append("variable_not_host_only")
    if plan.get("stop") != STOP_TAG:
        codes.append("stop_not_on_regression_or_memory_loss")

    if codes:
        return _blocked(codes)

    try:
        entries, code = collect_history()
    except Exception:
        return _blocked(["history_unavailable"])

    if code != 0:
        return _blocked(["history_unavailable"])

    try:
        if entries is None or isinstance(entries, (str, bytes, Mapping)):
            return _blocked(["history_unavailable"])
        entries = list(entries)
    except Exception:
        return _blocked(["history_unavailable"])

    matches = [
        entry
        for entry in entries
        if _entry_value(entry, "run_id") == source_run
        and _entry_value(entry, "status") == "support"
    ]
    if not matches:
        return _blocked(["history_support_missing"])

    clues = []
    for entry in matches:
        clue = _diagnosis_wording(entry)
        if clue is None:
            return _blocked(["history_diagnosis_missing"])
        clues.append(clue)

    return _result("needs_review", ["manual_review_required"], clues)


def precheck(plan):
    """Return a review result without authorizing or executing anything."""
    try:
        return _precheck(plan)
    except Exception:
        return _blocked(["internal_error"])


def main():
    try:
        payload = json.loads(sys.stdin.read())
    except Exception:
        print(json.dumps(_blocked(["invalid_json"]), ensure_ascii=False, sort_keys=True))
        return 2

    if not isinstance(payload, dict):
        print(json.dumps(_blocked(["invalid_input"]), ensure_ascii=False, sort_keys=True))
        return 2

    result = precheck(payload)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 2 if result["status"] == "blocked" else 0


if __name__ == "__main__":
    raise SystemExit(main())

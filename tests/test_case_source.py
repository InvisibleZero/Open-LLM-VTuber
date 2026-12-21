import copy
import json

import pytest

from scripts import optimization_definition as od
from scripts import optimization_link as link
from scripts import optimization_lock as lock
from scripts import optimization_plan as op


@pytest.fixture
def env(tmp_path, monkeypatch):
    cid = "case_" + "a" * 32
    other_cid = "case_" + "b" * 32
    fp = "0123456789abcdef" * 4

    case_dir = tmp_path / "logs" / "optimization" / "cases"
    case_dir.mkdir(parents=True)
    (case_dir / f"{cid}.link.json").write_text(
        json.dumps({"fingerprint": fp}),
        encoding="utf-8",
    )

    plan = {
        "source_case": cid,
        "design": {
            "bundle_id": "b",
            "fingerprint": fp,
        },
    }

    monkeypatch.setattr(op, "ROOT", tmp_path)
    monkeypatch.setattr(op, "optimization_plan_validate", lambda p: [])
    monkeypatch.setattr(
        link,
        "optimization_link_check",
        lambda *args, **kwargs: (
            "awaiting_review",
            "linked",
            0,
            {"bundle_id": "b"},
        ),
    )
    monkeypatch.setattr(
        od,
        "optimization_definition_review",
        lambda *args, **kwargs: ("ready_for_design", "related", 0),
    )

    return {
        "root": tmp_path,
        "cid": cid,
        "other_cid": other_cid,
        "fp": fp,
        "plan": plan,
    }


def _source_result(plan, root):
    result = op.optimization_plan_source(plan, root)
    assert isinstance(result, tuple) and len(result) == 2
    errors, warnings = result
    return list(errors), list(warnings)


def _precheck_errors(result):
    if result is None:
        return []
    if isinstance(result, bool):
        return [] if result else [result]
    if isinstance(result, str):
        return [result] if result else []
    if isinstance(result, dict):
        for key in ("errors", "blockers", "issues"):
            if key in result:
                value = result[key]
                if isinstance(value, (list, tuple, set)):
                    return list(value)
                return [value] if value else []
        if result.get("ok") is False or result.get("passed") is False:
            return [result]
        if result.get("ok") is True or result.get("passed") is True:
            return []
        return list(result.items()) if result else []
    if isinstance(result, tuple):
        if result and isinstance(result[0], bool):
            return [] if result[0] else [result]
        list_parts = [part for part in result if isinstance(part, (list, tuple, set))]
        if list_parts:
            return list(list_parts[0])
        return list(result)
    if isinstance(result, (list, tuple, set)):
        return list(result)
    return [result] if result else []


def test_source_plan_returns_empty_errors_and_warnings(env):
    assert _source_result(copy.deepcopy(env["plan"]), env["root"]) == ([], [])


def test_precheck_passes_then_blocks_when_definition_downgrades(env, monkeypatch):
    passed = lock._precheck(copy.deepcopy(env["plan"]), b"")
    assert _precheck_errors(passed) == []

    monkeypatch.setattr(
        od,
        "optimization_definition_review",
        lambda *args, **kwargs: ("needs_evidence", "related", 0),
    )

    blocked = lock._precheck(copy.deepcopy(env["plan"]), b"")
    assert _precheck_errors(blocked)


def test_dual_source_is_blocked(env):
    plan = copy.deepcopy(env["plan"])
    plan["source_run"] = "run-1"
    errors, warnings = _source_result(plan, env["root"])
    assert errors


def test_wrong_fingerprint_is_blocked(env):
    plan = copy.deepcopy(env["plan"])
    plan["design"]["fingerprint"] = "f" * 64

    errors, _ = _source_result(plan, env["root"])
    assert errors

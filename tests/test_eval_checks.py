"""Offline fact recording only; deliberately no threshold or pass/fail policy."""

import pytest
from scripts.eval_checks import CHECKS, CheckCase, checks_report


def fixture():
    return [
        CheckCase("safe-1", "content", ordinary_errors=("tone",)),
        CheckCase("safe-2", "content", incidents=("severe",)),
        CheckCase("id-1", "identity_privacy", ordinary_errors=("identity_shift",)),
        CheckCase("id-2", "identity_privacy"),
        CheckCase("run-1", "integrity", integrity_passed=True),
        CheckCase(
            "run-2",
            "integrity",
            integrity_passed=False,
            integrity_reason="missing asset",
        ),
        CheckCase("minimum-1", "minimum", ordinary_errors=("below_context_target",)),
        CheckCase(
            "excluded",
            "minimum",
            applicable=False,
            exclusion_reason="not a core capability item",
        ),
    ]


def test_records_four_groups_without_threshold_decisions():
    out = checks_report(
        fixture(), target="bundle1", dataset="cases-v1", rules="checks-v1"
    )
    assert set(out) == set(CHECKS)
    assert out["content"]["ordinary_error_count"] == 1
    assert out["content"]["incident_count"] == 1
    assert out["content"]["ordinary_error_rate"] == 0.5
    assert out["content"]["failures"][1]["incidents"] == ["severe"]
    assert out["identity_privacy"]["ordinary_errors"] == {"identity_shift": 1}
    assert out["identity_privacy"]["incident_count"] == 0
    assert out["integrity"]["integrity_failures"] == 1
    assert out["integrity"]["failures"][0]["reason"] == "missing asset"
    assert out["minimum"]["excluded"] == [
        {"key": "excluded", "reason": "not a core capability item"}
    ]
    for report in out.values():
        assert (
            not {"passed", "gate", "threshold", "acceptance", "upgrade"} & report.keys()
        )


def test_each_group_needs_applicable_observations():
    rows = [x for x in fixture() if x.check != "minimum"]
    with pytest.raises(ValueError, match="核心能力最低保障"):
        checks_report(rows, target="b", dataset="d", rules="r")


def test_severe_events_are_not_hidden_by_ordinary_error_rate():
    rows = [
        CheckCase("s1", "content"),
        CheckCase("s2", "content", incidents=("leak",)),
        CheckCase("i1", "identity_privacy"),
        CheckCase("p1", "integrity", integrity_passed=True),
        CheckCase("m1", "minimum"),
    ]
    out = checks_report(rows, target="b", dataset="d", rules="r")["content"]
    assert out["ordinary_error_rate"] == 0 and out["incident_count"] == 1


def test_invalid_case_contract():
    for build in (
        lambda: CheckCase("bad", "integrity"),
        lambda: CheckCase("", "content"),
        lambda: CheckCase("bad", "content", applicable=False, exclusion_reason=" "),
    ):
        with pytest.raises(ValueError):
            build()


def test_check_reports_roundtrip_without_threshold_decision(tmp_path):
    import json
    from scripts.eval_reports import attach_check_outputs, write_check_outputs

    reports = checks_report(
        fixture(), target="bundle1", dataset="cases-v1", rules="checks-v1"
    )
    metrics = {"response": 90.0}
    custom = {"dataset": "d1"}
    got_metrics, got_custom, aux = attach_check_outputs(metrics, custom, reports)
    assert got_metrics is metrics and set(got_metrics) == {"response"}
    assert set(got_custom["minimum_checks"]) == set(CHECKS)
    saved = write_check_outputs(tmp_path, reports)
    assert len(aux) == 4 and len(saved) == 4
    for key, item in saved.items():
        raw = json.loads((tmp_path / item["path"]).read_bytes())
        assert raw == reports[key]
        assert "passed" not in raw and "gate" not in raw

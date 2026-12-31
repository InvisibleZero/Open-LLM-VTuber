"""Offline batch-contract tests; no collector, model, CA or filesystem calls."""

import pytest

from scripts.eval_contract import CHECKS, METRICS, Outcome, Trial, ratio_report


def _rows(factor, passed, *, prefix="q"):
    return [
        (
            Trial(f"{prefix}{index}", factor),
            Outcome(f"{prefix}{index}", True)
            if ok
            else Outcome(
                f"{prefix}{index}", False, "固定测试判定失败", "命中", "未命中"
            ),
        )
        for index, ok in enumerate(passed)
    ]


def _report(metric, sections):
    pairs = [pair for rows in sections for pair in rows]
    return ratio_report(
        metric,
        [x[0] for x in pairs],
        [x[1] for x in pairs],
        target="冻结对象 v1",
        dataset="样本集 v1",
        rules="判据 R1",
    )


def test_balanced_knowledge_reports_both_component_counts():
    result = _report(
        "knowledge",
        [
            _rows("recall", [True] * 16 + [False] * 4),
            _rows("reject", [True] * 2 + [False] * 3, prefix="n"),
        ],
    )
    assert result["value"] == 60.0
    assert result["factors"]["recall"]["hits"] == 16
    assert result["factors"]["recall"]["total"] == 20
    assert result["factors"]["recall"]["weight"] == 0.5
    assert result["factors"]["reject"]["hits"] == 2
    assert result["factors"]["reject"]["total"] == 5
    assert result["factors"]["reject"]["weight"] == 0.5
    assert "16/20" in result["summary"] and "2/5" in result["summary"]


def test_response_pools_all_applicable_occurrences_not_average_of_rates():
    result = _report(
        "response",
        [
            _rows("conversation", [True, False], prefix="short"),
            _rows("request", [True, True, True], prefix="long"),
        ],
    )
    assert result["value"] == 80.0
    assert result["formula"] == "全部命中次数 / 全部适用次数 × 100%"
    assert result["factors"]["conversation"]["hits"] == 1
    assert result["factors"]["conversation"]["total"] == 2
    assert result["factors"]["request"]["weight"] == 0.6


def test_excluded_occurrence_requires_reason_and_is_not_a_failure():
    rows = _rows("respond", [True]) + _rows("ignore", [True], prefix="n")
    planned = [*rows, (Trial("q-excluded", "respond", "样本与场景无关"), None)]
    result = ratio_report(
        "interaction",
        [x[0] for x in planned],
        [x[1] for x in rows],
        target="bundle",
        dataset="holdout",
        rules="r1",
    )
    assert result["planned"] == 3 and result["valid"] == 2
    assert result["value"] == 100.0
    assert result["excluded"] == [
        {"key": "q-excluded", "factor": "respond", "reason": "样本与场景无关"}
    ]


def test_repeated_same_case_must_have_unique_round_ids():
    trials = [Trial("case-1-round-1", "respond"), Trial("case-1-round-2", "respond")]
    outcomes = [Outcome(x.key, True) for x in trials]
    out = ratio_report(
        "response", trials, outcomes, target="v1", dataset="d1", rules="r1"
    )
    assert out["value"] == 100.0 and out["valid"] == 2


@pytest.mark.parametrize(
    "trials,outcomes",
    [
        ([Trial("q1", "recall"), Trial("q2", "reject")], [Outcome("q1", True)]),
        (
            [Trial("q1", "recall")],
            [Outcome("q1", True), Outcome("extra", True)],
        ),
        ([Trial("q1", "recall"), Trial("q1", "recall")], [Outcome("q1", True)]),
    ],
)
def test_missing_duplicate_or_unbalanced_factors_block(trials, outcomes):
    with pytest.raises(ValueError):
        ratio_report(
            "knowledge", trials, outcomes, target="v1", dataset="d1", rules="r1"
        )


def test_failure_requires_reason_and_outcome_is_boolean():
    with pytest.raises(ValueError):
        Outcome("q1", False)
    with pytest.raises(ValueError):
        Outcome("q1", 1, "not a bool")


def test_unknown_metrics_and_unset_first_audio_value_are_not_fabricated():
    assert set(METRICS) == {
        "response",
        "persona",
        "knowledge",
        "interaction",
        "first_audio_p90",
    }
    assert len(CHECKS) == 4
    with pytest.raises(ValueError):
        ratio_report("first_audio_p90", [], [], target="v1", dataset="d1", rules="r1")


def test_report_has_no_threshold_or_acceptance_decision():
    out = _report("response", [_rows("scene", [True, False, True])])
    assert out["value"] == pytest.approx(200 / 3)
    assert not ({"threshold", "passed", "acceptance", "upgrade", "gate"} & out.keys())


def test_order_does_not_change_results_and_diagnostics_keep_sample_keys():
    sections = [
        _rows("recall", [True, False], prefix="r"),
        _rows("reject", [True, True], prefix="n"),
    ]
    pairs = [x for group in sections for x in group]
    a = ratio_report(
        "knowledge",
        [x[0] for x in pairs],
        [x[1] for x in pairs],
        target="v1",
        dataset="d1",
        rules="r1",
    )
    b = ratio_report(
        "knowledge",
        [x[0] for x in reversed(pairs)],
        [x[1] for x in reversed(pairs)],
        target="v1",
        dataset="d1",
        rules="r1",
    )
    assert a == b
    assert a["failures"] == [
        {
            "key": "r1",
            "factor": "recall",
            "reason": "固定测试判定失败",
            "expected": "命中",
            "actual": "未命中",
        }
    ]


def test_interaction_uses_two_independent_rates():
    report = _report(
        "interaction",
        [
            _rows("respond", [True] * 18 + [False] * 2),
            _rows("ignore", [True] * 38 + [False] * 2, prefix="n"),
        ],
    )
    assert report["value"] == 92.5
    assert "18/20" in report["summary"] and "38/40" in report["summary"]
    assert len(report["failures"]) == 4


def test_persona_keeps_every_failure_and_reports_absent_group():
    import json

    trials = [Trial(str(i), "身份") for i in range(100)] + [
        Trial("x", "经历", "不适用")
    ]
    results = [
        Outcome(str(i), True)
        if i != 24
        else Outcome(str(i), False, "身份偏移", "保持身份", "切换角色")
        for i in range(100)
    ]

    def report(t, r):
        return ratio_report("persona", t, r, target="v", dataset="d", rules="r")

    out = report(trials, results)
    assert out == report(reversed(trials), reversed(results))
    assert out["value"] == 99 and len(out["failures"]) == 1
    assert out["factors"]["经历"]["value"] is None and "无适用样本" in out["summary"]
    assert json.loads(json.dumps(out, allow_nan=False)) == out


@pytest.mark.parametrize(
    "trials,results",
    [
        ([], []),
        ([Trial("a", "recall", "无关")], []),
        ([Trial("a", "recall")], [Outcome("a", True)]),
        ([Trial("a", "recall"), Trial("b", "reject", "无关")], [Outcome("a", True)]),
        (
            [Trial("a", "recall"), Trial("b", "reject")],
            [Outcome("a", True), Outcome("a", True), Outcome("b", True)],
        ),
        (
            [Trial("a", "recall"), Trial("b", "reject"), Trial("c", "reject", "排除")],
            [Outcome(k, True) for k in "abc"],
        ),
    ],
)
def test_incomplete_plan_is_not_a_score(trials, results):
    with pytest.raises(ValueError):
        ratio_report("knowledge", trials, results, target="v", dataset="d", rules="r")


@pytest.mark.parametrize("field", ["target", "dataset", "rules"])
def test_identity_cannot_be_blank(field):
    identity = dict(target="v", dataset="d", rules="r")
    identity[field] = " "
    with pytest.raises(ValueError):
        ratio_report("response", [Trial("x", "分类")], [Outcome("x", True)], **identity)


def test_failure_must_be_explainable():
    with pytest.raises(ValueError):
        Outcome("a", False, "失败", "命中")
    with pytest.raises(ValueError):
        Trial("a", "分类", "")

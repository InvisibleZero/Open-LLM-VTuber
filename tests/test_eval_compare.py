import copy

import pytest

from scripts.eval_compare import compare_groups


def quality_pair(current=90, baseline=80):
    return {
        "data": {"value": current, "A_fail": 0, "lead_p90": 1, "lead_max": 2},
        "baseline": {
            "headline": {"value": baseline},
            "veto": {"A_identity_fail": 0},
            "segment": {
                "thresholds": {"lead_max": 3, "lead_p90_rise": 0.5},
                "measured": {"lead_p90": 1},
            },
            "metrics": {
                "pass_rate": {
                    "value": baseline,
                    "field": "value",
                    "higher_is_better": True,
                    "tolerance": 20,
                }
            },
            "pass_ids": [],
        },
    }


def rag_pair(recall=0.9, baseline=0.8):
    return {
        "data": {"metrics": {"recall@3": recall, "p50_ms": 80, "neg_empty": 1.0}},
        "baseline": {
            "thresholds": {"p50_ms": 100, "recall3_drop": 0.1, "neg_empty_drop": 0.4},
            "measured": {"recall@3": baseline, "neg_empty": 1.0},
        },
    }


def decide(result, passed=True, upgrade=False):
    return {"passed": passed, "upgrade": upgrade, "text": "调用方组合决定"}


def call(groups, decision=decide, **kwargs):
    return compare_groups(
        groups,
        required_groups=list(groups),
        baseline_version="B-1",
        rule_version="R-2",
        decision=decision,
        **kwargs,
    )


@pytest.mark.parametrize(
    "passed,upgrade", [(False, False), (False, True), (True, False), (True, True)]
)
def test_four_independent_project_decisions_are_allowed(passed, upgrade):
    result = call(
        {"quality": quality_pair()},
        decision=lambda result: decide(result, passed, upgrade),
    )
    assert (result["passed"], result["upgrade"]) == (passed, upgrade)
    assert result["combination_only"] is True


def test_required_groups_and_coverage_are_strict():
    result = call({"quality": quality_pair(), "rag": rag_pair()})
    assert result["coverage"] == {
        "scope": "quality/RAG",
        "required_groups": ["quality", "rag"],
    }
    assert set(result["groups"]) == {"quality", "rag"}
    with pytest.raises(ValueError):
        compare_groups(
            {"quality": quality_pair()},
            required_groups=["quality", "quality"],
            baseline_version="B",
            rule_version="R",
            decision=decide,
        )
    with pytest.raises(ValueError):
        compare_groups(
            {"quality": quality_pair(), "rag": rag_pair()},
            required_groups=["quality"],
            baseline_version="B",
            rule_version="R",
            decision=decide,
        )
    with pytest.raises(ValueError):
        compare_groups(
            {"quality": quality_pair()},
            required_groups=["quality", "rag"],
            baseline_version="B",
            rule_version="R",
            decision=decide,
        )


def test_spec_only_data_baseline_and_mapping():
    with pytest.raises(ValueError):
        call({"quality": {**quality_pair(), "initialize": False}})
    with pytest.raises(ValueError):
        call(
            {
                "quality": {
                    "data": quality_pair()["data"],
                    "baseline": quality_pair()["baseline"],
                    "extra": 1,
                }
            }
        )


def test_invalid_numbers_and_percentage_overflow_fail():
    for data in (
        {"value": float("nan"), "A_fail": 0, "lead_p90": 1, "lead_max": 2},
        {"value": 101, "A_fail": 0, "lead_p90": 1, "lead_max": 2},
        {"value": True, "A_fail": 0, "lead_p90": 1, "lead_max": 2},
    ):
        with pytest.raises(ValueError):
            call({"quality": {"data": data, "baseline": quality_pair()["baseline"]}})
    with pytest.raises(ValueError, match="有限结果"):
        call({"rag": rag_pair(recall=1.0, baseline=5e-324)})


def test_quality_segment_measurements_are_required_before_decision():
    pair = quality_pair()
    del pair["baseline"]["segment"]["measured"]["lead_p90"]
    decision_called = False

    def decision(_result):
        nonlocal decision_called
        decision_called = True
        return decide(_result)

    with pytest.raises(ValueError, match="lead_p90"):
        call({"quality": pair}, decision=decision)
    assert decision_called is False


def test_overall_percentage_allows_negative_finite_values():
    result = call(
        {"quality": quality_pair()},
        decision=lambda _result: {
            "passed": True,
            "upgrade": False,
            "text": "ok",
            "overall_percentage": -1.25,
        },
    )
    assert result["overall_percentage"] == -1.25


def test_tiny_unrounded_change_keeps_direction():
    result = call({"quality": quality_pair(current=80.0000001, baseline=80)})
    assert result["groups"]["quality"]["percentage"] == 0.0
    assert result["groups"]["quality"]["direction"] == "up"


def test_decision_version_callback_copy_and_optional_overall_percentage():
    seen = {}

    def decision(result):
        result["groups"]["quality"]["current"] = -1
        seen.update(result)
        return {
            "passed": True,
            "upgrade": False,
            "text": "ok",
            "overall_percentage": 1.5,
        }

    result = call({"quality": quality_pair()}, decision=decision)
    assert result["groups"]["quality"]["current"] == 90
    assert result["rule_version"] == "R-2"
    assert seen["rule_version"] == "R-2"


def test_direction_change_and_zero_are_explicit():
    result = call({"quality": quality_pair(90, 80), "rag": rag_pair(0.6, 0.8)})
    assert result["groups"]["quality"]["direction"] == "up"
    assert result["groups"]["quality"]["change"] == "改善"
    assert result["groups"]["rag"]["change"] == "退化"
    result = call({"rag": rag_pair(recall=0.2, baseline=0)})
    assert result["groups"]["rag"]["percentage"] is None
    assert result["groups"]["rag"]["direction"] == "not_comparable"
    assert result["groups"]["rag"]["change"] == "不可比较"


def test_inputs_are_not_mutated_and_aliases_are_removed():
    groups = {"quality": quality_pair(), "rag": rag_pair()}
    before = copy.deepcopy(groups)
    call(groups)
    assert groups == before
    import scripts.eval_compare as module

    assert not hasattr(module, "compare")
    assert not hasattr(module, "compare_all")


def test_missing_decision_and_versions_fail_loudly():
    with pytest.raises(ValueError, match="decision"):
        compare_groups(
            {"quality": quality_pair()},
            required_groups=["quality"],
            baseline_version="B",
            rule_version="R",
            decision=None,
        )
    with pytest.raises(ValueError, match="rule_version"):
        compare_groups(
            {"quality": quality_pair()},
            required_groups=["quality"],
            baseline_version="B",
            rule_version="",
            decision=decide,
        )

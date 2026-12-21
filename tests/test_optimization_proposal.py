# tests/test_optimization_proposal.py
import pytest
from scripts import optimization_plan as op

STRUCTURE_TARGETS = [
    "prompt_layer_add",
    "prompt_layer_remove",
    "prompt_layer_reorder",
]
GOVERNANCE_TARGETS = [
    "eval_metric",
    "eval_baseline",
    "eval_threshold",
    "gate_rule",
    "permission",
]


@pytest.mark.parametrize("target", STRUCTURE_TARGETS)
def test_upgrade_structure_target_via_top_level(target):
    plan = {"target": target}
    assert op.optimization_plan_upgrade(plan) == (
        "pending_structure_review",
        "escalate_to_structure_review",
    )
    assert op.optimization_plan_validate(plan) == [{"code": "upgrade_required"}]


@pytest.mark.parametrize("target", GOVERNANCE_TARGETS)
def test_upgrade_governance_target_via_top_level(target):
    plan = {"target": target}
    assert op.optimization_plan_upgrade(plan) == (
        "pending_governance_review",
        "escalate_to_governance_review",
    )
    assert op.optimization_plan_validate(plan) == [{"code": "upgrade_required"}]


@pytest.mark.parametrize(
    ("target", "expected_status"),
    [(t, "pending_structure_review") for t in STRUCTURE_TARGETS]
    + [(t, "pending_governance_review") for t in GOVERNANCE_TARGETS],
)
def test_upgrade_design_variable_takes_target(target, expected_status):
    plan = {"design": {"variable": target}, "target": "question_wording"}
    result = op.optimization_plan_upgrade(plan)
    assert result is not None
    assert result[0] == expected_status
    assert op.optimization_plan_validate(plan) == [{"code": "upgrade_required"}]


def test_upgrade_ignores_self_reported_level_and_bypass_fields():
    plan = {
        "target": "prompt_layer_add",
        "level": "low",
        "locked": True,
        "approved": True,
    }
    assert op.optimization_plan_upgrade(plan) == (
        "pending_structure_review",
        "escalate_to_structure_review",
    )
    assert op.optimization_plan_validate(plan) == [{"code": "upgrade_required"}]


def test_upgrade_governance_has_highest_priority():
    plan = {"target": ["eval_metric", "prompt_layer_reorder"]}
    result = op.optimization_plan_upgrade(plan)
    assert result is not None
    assert result[0] == "pending_governance_review"
    assert op.optimization_plan_validate(plan) == [{"code": "upgrade_required"}]


@pytest.mark.parametrize("target", ["unknown_operation", "prompt_layer_delete", ""])
def test_upgrade_unknown_target_is_unsupported(target):
    plan = {"target": target}
    assert op.optimization_plan_upgrade(plan) == (
        "unsupported",
        "reject_unsupported_target",
    )
    assert op.optimization_plan_validate(plan) == [{"code": "upgrade_required"}]


@pytest.mark.parametrize(
    "plan",
    [
        {},
        {"question_wording": "更口语化"},
        {"target": "question_wording"},
        {"design": {"variable": "question_wording"}},
        {"level": "low"},
        None,
        "not-a-dict",
    ],
)
def test_upgrade_allows_legacy_or_question_wording_only(plan):
    assert op.optimization_plan_upgrade(plan) is None


def test_governance_target_is_not_downgraded_by_question_wording_design():
    from scripts.optimization_plan import optimization_plan_upgrade

    assert optimization_plan_upgrade(
        {
            "target": "eval_baseline",
            "design": {"variable": "question_wording"},
        }
    ) == ("pending_governance_review", "escalate_to_governance_review")

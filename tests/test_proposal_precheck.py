import io
import json
import sys

import pytest

from scripts import proposal_precheck as pp

REMINDERS = [
    "人工核对：原问保持不变",
    "人工核对：单变量",
    "人工核对：非机械拒答",
    "人工核对：历史重复",
    "人工核对：回归阻塞",
]
CLUE = "仅措辞敏感，非模型改善"


def entry(**changes):
    value = {
        "run_id": "run-7",
        "status": "support",
        "conclusion_boundary": CLUE,
    }
    value.update(changes)
    return value


def make_plan(**changes):
    value = {
        "diagnosis": "grounding_v1",
        "scope": "offline_only",
        "memory": "2/2",
        "source_run": "run-7",
        "hypothesis": "仅切换宿主提示，原问保持不变，单变量复核。",
        "evidence": "run-7",
        "variable": "host_only",
        "control": "保持原提示与原问",
        "expected": "观察拒答措辞是否变化",
        "side_effect": "可能改变拒答措辞，需要人工复核",
        "stop": "on_regression_or_memory_loss",
        "support": [0, 1, 2, 3],
        "refute": [4, 5],
        "uncertain": [6],
    }
    value.update(changes)
    return value


def run_precheck(monkeypatch, plan, *, errors=None, history=None):
    monkeypatch.setattr(
        pp,
        "optimization_plan_validate",
        lambda _plan: list(errors or []),
    )
    history_value = ([entry()], 0) if history is None else history
    monkeypatch.setattr(pp, "collect_history", lambda: history_value)
    return pp.precheck(plan)


def test_normal_requires_review_and_never_authorizes(monkeypatch):
    result = run_precheck(monkeypatch, make_plan())

    assert result["status"] == "needs_review"
    assert result["authorized"] is False
    assert result["reason_codes"] == ["manual_review_required"]
    assert result["design_clues"] == [CLUE]
    assert result["reminders"] == REMINDERS


@pytest.mark.parametrize(
    ("override", "expected_code"),
    [
        ({"evidence": "none"}, "evidence_not_source_run"),
        ({"variable": "rewrite audience question"}, "variable_not_host_only"),
        ({"stop": "never"}, "stop_not_on_regression_or_memory_loss"),
    ],
)
def test_old_validator_accepts_but_prototype_blocks(
    monkeypatch, override, expected_code
):
    assert pp.optimization_plan_validate(make_plan(**override)) == []
    result = pp.precheck(make_plan(**override))

    assert result["status"] == "blocked"
    assert result["authorized"] is False
    assert expected_code in result["reason_codes"]


def test_old_validator_errors_still_block(monkeypatch):
    result = run_precheck(
        monkeypatch,
        make_plan(),
        errors=[{"field": "hypothesis", "code": "required"}],
    )

    assert result["status"] == "blocked"
    assert result["authorized"] is False
    assert result["reason_codes"] == ["legacy_validation_failed"]


@pytest.mark.parametrize(
    ("history", "expected_code"),
    [
        (([entry()], 2), "history_unavailable"),
        (([entry(run_id="run-8")], 0), "history_support_missing"),
        (([entry(status="refute")], 0), "history_support_missing"),
        (([entry(conclusion_boundary="")], 0), "history_diagnosis_missing"),
    ],
)
def test_history_must_provide_matching_support_diagnosis(
    monkeypatch, history, expected_code
):
    result = run_precheck(monkeypatch, make_plan(), history=history)

    assert result["status"] == "blocked"
    assert result["authorized"] is False
    assert result["reason_codes"] == [expected_code]


def test_text_is_not_used_for_semantic_guessing(monkeypatch):
    clue = "诊断原文，含 rewrite audience question 与 never 也不参与判定"
    plan = make_plan(
        hypothesis="细节只记录在文本中；stop=never 是旧文案，不是字段值。"
    )
    history = ([entry(conclusion_boundary=clue)], 0)

    result = run_precheck(monkeypatch, plan, history=history)

    assert result["status"] == "needs_review"
    assert result["reason_codes"] == ["manual_review_required"]
    assert result["design_clues"] == [clue]


def test_cli_normal_exit_zero(monkeypatch, capsys):
    monkeypatch.setattr(pp, "optimization_plan_validate", lambda _plan: [])
    monkeypatch.setattr(pp, "collect_history", lambda: ([entry()], 0))
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(make_plan())))

    code = pp.main()
    result = json.loads(capsys.readouterr().out)

    assert code == 0
    assert result["status"] == "needs_review"
    assert result["authorized"] is False


def test_cli_blocked_exit_two_on_missing_old_field(monkeypatch, capsys):
    monkeypatch.setattr(
        pp,
        "optimization_plan_validate",
        lambda _plan: [{"field": "source_run", "code": "required"}],
    )
    monkeypatch.setattr(pp, "collect_history", lambda: ([entry()], 0))
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(make_plan())))

    code = pp.main()
    result = json.loads(capsys.readouterr().out)

    assert code == 2
    assert result["status"] == "blocked"
    assert result["authorized"] is False
    assert "legacy_validation_failed" in result["reason_codes"]


@pytest.mark.parametrize(
    ("raw", "expected_code"),
    [
        ('{"SECRET"', "invalid_json"),
        ("[]", "invalid_input"),
    ],
)
def test_cli_rejects_bad_input_without_echo(
    monkeypatch, capsys, raw, expected_code
):
    monkeypatch.setattr(sys, "stdin", io.StringIO(raw))

    code = pp.main()
    output = capsys.readouterr().out
    result = json.loads(output)

    assert code == 2
    assert result["status"] == "blocked"
    assert result["authorized"] is False
    assert result["reason_codes"] == [expected_code]
    assert "SECRET" not in output


def test_internal_exception_is_blocked_without_leak(monkeypatch, capsys):
    def boom(_plan):
        raise RuntimeError("TOKEN=must-not-leak")

    monkeypatch.setattr(pp, "optimization_plan_validate", boom)
    monkeypatch.setattr(pp, "collect_history", lambda: ([entry()], 0))
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(make_plan())))

    code = pp.main()
    output = capsys.readouterr().out
    result = json.loads(output)

    assert code == 2
    assert result["status"] == "blocked"
    assert result["authorized"] is False
    assert result["reason_codes"] == ["internal_error"]
    assert "TOKEN" not in output
    assert "Traceback" not in output

"""Exercise the gate with a temporary baseline and no model or live services."""

import json
import sys
from unittest.mock import Mock

import pytest

from scripts import eval_gate


REQUIRED_STEPS = ["pack", "rag", "input", "quality", "bundle"]


@pytest.fixture
def gate(tmp_path, monkeypatch, capsys):
    baseline = tmp_path / "eval_baseline.json"
    baseline.write_text(
        json.dumps(
            {
                "headline": {"value": 85, "total": 20},
                "thresholds": {"hard_drop": 15, "warn_drop": 10},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(eval_gate, "BASELINE", str(baseline))
    monkeypatch.setattr(eval_gate, "RESULT_DIR", str(tmp_path))
    monkeypatch.setattr(eval_gate, "_active_bundle", lambda: "")
    model_ok = Mock(return_value=True)
    monkeypatch.setattr(eval_gate, "_model_ok", model_ok)
    run = Mock(return_value={"code": 0, "out": "", "err": "", "ms": 1})
    monkeypatch.setattr(eval_gate, "_run", run)
    judge = Mock(return_value=(True, "ok", {}))
    monkeypatch.setattr(eval_gate, "judge_quality", judge)
    monkeypatch.setattr(eval_gate, "judge_rag", judge)
    monkeypatch.setattr(
        eval_gate, "STEPS", [dict(s, judge=judge) for s in eval_gate.STEPS]
    )

    def invoke(*args):
        monkeypatch.setattr(sys, "argv", ["eval_gate.py", "--json", *args])
        rc = eval_gate.main()
        summary = json.loads(capsys.readouterr().out.splitlines()[-1])
        (report_path,) = tmp_path.glob("eval_gate_*.json")
        return rc, summary, json.loads(report_path.read_text(encoding="utf-8"))

    return invoke, run, model_ok, judge, baseline


@pytest.mark.parametrize(
    ("skip", "args"),
    [(",".join(REQUIRED_STEPS + ["inject"]), ()), ("quality", ("--accept",))],
)
def test_skipping_required_steps_blocks_before_running_anything(gate, skip, args):
    invoke, run, model_ok, _, baseline = gate
    original = baseline.read_bytes()

    rc, summary, report = invoke("--skip", skip, *args)

    assert rc == 3
    assert summary == {"status": "blocked", "passed": False, "failed": []}
    assert report["status"] == "blocked"
    assert report["passed"] is False
    assert report["skipped"] == sorted(skip.split(","))
    run.assert_not_called()
    model_ok.assert_not_called()
    assert baseline.read_bytes() == original


@pytest.mark.parametrize(("code", "out"), [(2, "missing pack"), (2, ""), (-1, "")])
def test_required_step_unavailable_blocks_and_stops_following_steps(gate, code, out):
    invoke, run, _, judge, baseline = gate
    original = baseline.read_bytes()
    run.return_value = {"code": code, "out": out, "err": "", "ms": 1}

    rc, summary, report = invoke("--accept")

    assert rc == 3
    assert summary == {"status": "blocked", "passed": False, "failed": []}
    assert report["status"] == "blocked"
    assert [row["state"] for row in report["steps"]] == ["skip"] * 6
    run.assert_called_once()
    judge.assert_not_called()
    assert baseline.read_bytes() == original


def test_optional_injection_can_still_be_skipped(gate):
    invoke, run, _, _, _ = gate

    rc, summary, report = invoke("--skip", "inject")

    assert rc == 0
    assert summary == {"status": "passed", "passed": True, "failed": []}
    assert report["status"] == "passed"
    assert [row["id"] for row in report["steps"]] == REQUIRED_STEPS
    assert run.call_count == len(REQUIRED_STEPS)


def test_missing_baseline_cannot_be_initialized_by_accept(gate, tmp_path, monkeypatch):
    _, run, model_ok, _, baseline = gate
    original = baseline.read_bytes()
    missing = tmp_path / "new_baseline.json"
    monkeypatch.setattr(
        sys, "argv", ["eval_gate.py", "--baseline", str(missing), "--accept"]
    )

    assert eval_gate.main() == 2
    run.assert_not_called()
    model_ok.assert_not_called()
    assert not missing.exists()
    assert baseline.read_bytes() == original
    assert not list(tmp_path.glob("eval_gate_*.json"))


def test_failed_step_is_a_failure_not_a_block(gate):
    invoke, run, _, judge, _ = gate
    judge.return_value = (False, "not ok", {})

    rc, summary, report = invoke()

    assert rc == 1
    assert summary == {"status": "failed", "passed": False, "failed": ["pack"]}
    assert report["steps"][0]["state"] == "fail"
    run.assert_called_once()

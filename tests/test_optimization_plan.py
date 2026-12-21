import hashlib
import json

import pytest

from scripts import optimization_plan as op


def make_plan(**changes):
    plan = {
        "diagnosis": "grounding_v1",
        "source_run": "run-001",
        "hypothesis": "h",
        "evidence": "e",
        "variable": "v",
        "control": "c",
        "expected": "x",
        "side_effect": "s",
        "stop": "stop",
        "scope": "offline_only",
        "memory": "2/2",
        "support": [0, 1, 2, 3],
        "refute": [4, 5, 6],
        "uncertain": [],
    }
    plan.update(changes)
    return plan


@pytest.fixture
def env(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    calls = []

    def fake_review(root_arg, source_run):
        calls.append((root_arg, source_run))
        return {
            "status": "rejected",
            "checkpoint": {"reviewed": True},
            "regression": {"status": "ok"},
        }

    monkeypatch.setattr(op, "ROOT", root)
    monkeypatch.setattr(op, "optimization_review_run", fake_review)
    return root, calls


def run_plan(tmp_path, plan, capsys):
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    code = op.main(["--plan", str(path)])
    return code, json.loads(capsys.readouterr().out), path


def read_logs(root):
    logs = sorted((root / "logs" / "optimization").glob("*.jsonl"))
    rows = [
        json.loads(line) for line in logs[-1].read_text(encoding="utf-8").splitlines()
    ]
    return logs, rows


def test_gap_lists_missing_and_overlap(tmp_path, env, capsys):
    root, calls = env
    code, out, path = run_plan(tmp_path, make_plan(refute=[6], uncertain=[]), capsys)
    assert code == 2 and out["status"] == "blocked"
    part = next(e for e in out["errors"] if e["code"] == "partition_coverage")
    assert part == {
        "code": "partition_coverage",
        "missing": [4, 5],
        "overlap": [],
    }
    assert calls == [(root, "run-001")]
    logs, rows = read_logs(root)
    assert len(logs) == 1
    assert [r["event"] for r in rows] == ["start", "final"]
    assert rows[0]["at"].endswith("Z")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert rows[1]["plan_sha256"] == digest
    assert rows[1]["status"] == "blocked"
    assert rows[1]["elapsed_s"] >= 0


def test_complete_plan_ready_and_regression_blocked_only_warns(
    tmp_path, env, capsys, monkeypatch
):
    def review(_root, _source):
        return {
            "status": "rejected",
            "checkpoint": {"reviewed": True},
            "regression": {"status": "blocked"},
        }

    monkeypatch.setattr(op, "optimization_review_run", review)
    code, out, _ = run_plan(tmp_path, make_plan(), capsys)
    assert code == 0 and out["status"] == "ready_for_review"
    assert out["warnings"] == ["regression_status_blocked"]
    assert out["next_step"] == "submit_to_director_for_review"


def test_partition_overlap_duplicate_bool_and_range(tmp_path, env, capsys):
    plan = make_plan(support=[0, 1, 1, True, 7], uncertain=[0])
    code, out, _ = run_plan(tmp_path, plan, capsys)
    assert code == 2 and out["status"] == "blocked"
    codes = {e["code"] for e in out["errors"]}
    assert {
        "partition_non_integer",
        "partition_out_of_range",
        "partition_coverage",
    } <= codes
    part = next(e for e in out["errors"] if e["code"] == "partition_coverage")
    assert part["overlap"] == [0, 1]
    assert part["missing"] == [2, 3]


def test_empty_support_and_refute_rejected(tmp_path, env, capsys):
    code, out, _ = run_plan(tmp_path, make_plan(support=[]), capsys)
    assert code == 2
    assert any(e["code"] == "support_empty" for e in out["errors"])
    code, out, _ = run_plan(tmp_path, make_plan(refute=[], uncertain=[4, 5, 6]), capsys)
    assert code == 2
    assert any(e["code"] == "refute_empty" for e in out["errors"])


def test_missing_bucket_blocked(tmp_path, env, capsys):
    plan = make_plan()
    del plan["uncertain"]
    code, out, _ = run_plan(tmp_path, plan, capsys)
    assert code == 2
    assert {"code": "bucket_not_list", "bucket": "uncertain"} in out["errors"]


def test_memory_precondition_is_independent_veto(tmp_path, env, capsys):
    code, out, _ = run_plan(tmp_path, make_plan(memory="1/2"), capsys)
    assert code == 2 and out["status"] == "blocked"
    assert {"code": "memory_precondition"} in out["errors"]


@pytest.mark.parametrize(
    "review",
    [
        {"status": "approved", "checkpoint": {"reviewed": True}},
        {"status": "rejected", "checkpoint": {"reviewed": False}},
        {"status": "rejected"},
    ],
)
def test_source_review_rejected_and_reviewed_required(
    tmp_path, env, capsys, monkeypatch, review
):
    monkeypatch.setattr(op, "optimization_review_run", lambda r, s: review)
    code, out, _ = run_plan(tmp_path, make_plan(), capsys)
    assert code == 2 and out["status"] == "blocked"


def test_review_exception_sanitized(tmp_path, env, capsys, monkeypatch):
    def boom(_root, _source):
        raise RuntimeError("SECRET C:/private/plan.json")

    monkeypatch.setattr(op, "optimization_review_run", boom)
    code, out, _ = run_plan(tmp_path, make_plan(), capsys)
    text = json.dumps(out)
    assert code == 2 and out["status"] == "blocked"
    assert {"code": "review_unavailable"} in out["errors"]
    assert "SECRET" not in text
    assert "private" not in text


def test_required_text_fields_scope_and_diagnosis(tmp_path, env, capsys):
    plan = make_plan(hypothesis=" ", scope="online", diagnosis="other")
    del plan["stop"]
    code, out, _ = run_plan(tmp_path, plan, capsys)
    assert code == 2
    assert {"code": "diagnosis_not_grounding_v1"} in out["errors"]
    assert {"code": "scope_not_offline_only"} in out["errors"]
    assert {"code": "missing_field", "field": "hypothesis"} in out["errors"]
    assert {"code": "missing_field", "field": "stop"} in out["errors"]


def test_exclusive_new_log_and_invalid_json(tmp_path, env, capsys):
    root, _ = env
    run_plan(tmp_path, make_plan(), capsys)
    run_plan(tmp_path, make_plan(), capsys)
    logs, _ = read_logs(root)
    assert len(logs) == 2 and logs[0].name != logs[1].name
    bad = tmp_path / "bad.json"
    bad.write_bytes(b"{broken")
    code = op.main(["--plan", str(bad)])
    out = json.loads(capsys.readouterr().out)
    assert code == 2 and out["status"] == "blocked"
    assert out["errors"] == [{"code": "plan_unreadable_or_invalid"}]
    assert str(bad) not in json.dumps(out)

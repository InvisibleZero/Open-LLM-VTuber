import pytest
from scripts.optimization_events import OptimizationEvents
from scripts.optimization_review import optimization_review_run

RID = "a" * 32


def _ctx(tmp_path, rid=RID):
    return optimization_review_run(tmp_path, rid)["execution_context"]


def _done(c):
    p = c["progress"]
    return p.get("completed") if isinstance(p, dict) else c.get("completed")


@pytest.mark.parametrize(
    "stage,exc,code",
    [
        ("generation", ConnectionError("SECRET"), "DEPENDENCY_UNAVAILABLE"),
        ("storage", OSError("SECRET"), "STORAGE_FAILED"),
        ("bundle", RuntimeError("params"), "VERSION_MISMATCH"),
    ],
)
def test_failure(tmp_path, stage, exc, code):
    e = OptimizationEvents(tmp_path, RID)
    e.stage(stage, 8, plan_frozen=True)
    e.finish("blocked", 8, exc)
    c = _ctx(tmp_path)
    assert c["stage"] == stage and c["error_code"] == code
    assert c["preconditions"]["plan_frozen"] is True and _done(c) == 8
    log = tmp_path / "logs" / "optimization" / "events" / f"{RID}.jsonl"
    assert "SECRET" not in log.read_text(encoding="utf-8")


def test_verify_ok(tmp_path):
    e = OptimizationEvents(tmp_path, RID)
    e.stage("verify", 8, plan_frozen=True)
    e.finish("awaiting_review", 8)
    c = _ctx(tmp_path)
    assert c["stage"] == "verify" and "error_code" not in c
    assert c["preconditions"]["plan_frozen"] is True and _done(c) == 8


def test_interrupted(tmp_path):
    rid = "b" * 32
    OptimizationEvents(tmp_path, rid).stage("generation", 8, plan_frozen=True)
    c = _ctx(tmp_path, rid)
    assert c["stage"] == "generation" and c["error_code"] == "INCOMPLETE"

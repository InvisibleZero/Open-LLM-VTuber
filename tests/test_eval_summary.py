import json
import scripts.eval_summary as mod

BASE = json.dumps(
    {"metrics": {"x": {"higher_is_better": True}}, "secret": "s3cr3t"}
).encode()
RES = {
    "status": "matched",
    "gate": "passed",
    "metrics": {"x": {"value": 85, "baseline": 90, "delta": 5, "ok": True}},
}


def test_no_tool(monkeypatch):
    monkeypatch.delenv("CHANGE_ACCEPTANCE_HOME", raising=False)
    s = mod.summarize(RES, BASE)
    assert s["summary_status"] == "unavailable"
    assert s["gate"] == "passed"
    assert s["metrics"]["x"] == {"value": 85, "baseline": 90, "ok": True}
    assert "delta" not in s["metrics"]["x"]


def test_external_environment_is_ignored(monkeypatch, tmp_path):
    import subprocess

    monkeypatch.setenv("CHANGE_ACCEPTANCE_HOME", str(tmp_path))

    def reject(*args, **kwargs):
        raise AssertionError("external process started")

    monkeypatch.setattr(subprocess, "run", reject)
    before = json.dumps(RES, sort_keys=True)
    s = mod.summarize(RES, BASE)
    assert s["metrics"]["x"] == {"value": 85, "baseline": 90, "ok": True}
    assert s["summary_status"] == "unavailable"
    assert before == json.dumps(RES, sort_keys=True)
    assert "secret" not in json.dumps(s)


def test_missing_metric():
    result = {
        "status": "matched",
        "gate": "failed",
        "metrics": {"x": {"status": "missing"}},
    }
    assert mod.summarize(result, BASE)["metrics"]["x"] == {"status": "missing"}

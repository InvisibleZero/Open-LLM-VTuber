"""Offline current-AI handoff. Never invoke the real collector."""

import json
import pytest
from scripts import eval_session, eval_ca_adapter
from tests.test_eval_measure import setup_run, fake_judge


def setup(root, monkeypatch):
    data = setup_run(root)
    monkeypatch.setattr(eval_session, "_sources", lambda r: {"fixture": "same"})
    calls = []

    def collect(r):
        calls.append("once")
        return "bundle-1", "fp-1", data

    monkeypatch.setattr(eval_ca_adapter, "collect_latest_validated", collect)
    request = eval_session.prepare(
        root, version="current-ai-fixture", short_persona="test"
    )
    scoring = json.loads(request.with_name("scoring.json").read_bytes())
    receipt = {
        "request_id": scoring["request_id"],
        "judge_identity": "current-ai-fixture",
        **fake_judge(scoring["plan"]),
    }
    path = request.with_name("submitted.json")
    path.write_text(json.dumps(receipt), encoding="utf8")
    return request, path, calls


def test_prepare_finish_and_repeat_collect_once(tmp_path, monkeypatch):
    request, receipt, calls = setup(tmp_path, monkeypatch)
    a = eval_session.finish(tmp_path, request, receipt)
    b = eval_session.finish(tmp_path, request, receipt)
    assert a == b and calls == ["once"]
    assert len(a["metrics"]) == 4 and len(a["checks"]) == 4
    assert a["custom"]["judge_identity"] == "current-ai-fixture"
    assert not (tmp_path / ".change-acceptance").exists()
    scoring = json.loads(request.with_name("scoring.json").read_bytes())
    assert not {"data", "cases", "quality", "metrics"} & scoring.keys()


@pytest.mark.parametrize(
    "problem", ["request", "source", "evidence", "receipt", "judge", "bundle"]
)
def test_drift_blocks_without_recollection(tmp_path, monkeypatch, problem):
    request, path, calls = setup(tmp_path, monkeypatch)
    if problem == "request":
        r = json.loads(request.read_bytes())
        r["pending"]["dataset"] = "other"
        request.write_text(json.dumps(r))
    if problem == "source":
        monkeypatch.setattr(
            eval_session, "_sources", lambda r: {"fixture": "different"}
        )
    if problem == "evidence":
        (tmp_path / "logs/probe/eval_fixture/answers.json").write_text("{}")
    if problem == "bundle":
        (tmp_path / "prompt_bundles/bundle-1.json").write_text("{}")
    if problem in ("receipt", "judge"):
        r = json.loads(path.read_bytes())
        r["request_id" if problem == "receipt" else "judge_identity"] = "other"
        path.write_text(json.dumps(r))
    with pytest.raises((ValueError, KeyError)):
        eval_session.finish(tmp_path, request, path)
    assert calls == ["once"] and not request.with_name("result.json").exists()


def test_incomplete_receipt_can_be_corrected_without_collect(tmp_path, monkeypatch):
    request, path, calls = setup(tmp_path, monkeypatch)
    good = path.read_bytes()
    r = json.loads(good)
    r["ratings"]["response"].pop()
    path.write_text(json.dumps(r))
    with pytest.raises(ValueError):
        eval_session.finish(tmp_path, request, path)
    path.write_bytes(good)
    assert eval_session.finish(tmp_path, request, path)["metrics"] and calls == ["once"]


def test_conflicting_completed_receipt_and_missing_copy_block(tmp_path, monkeypatch):
    request, path, calls = setup(tmp_path, monkeypatch)
    value = eval_session.finish(tmp_path, request, path)
    original = path.read_bytes()
    r = json.loads(original)
    r["safety"]["switch:1"]["content"] = ["不当冒犯"]
    path.write_text(json.dumps(r))
    with pytest.raises(ValueError):
        eval_session.finish(tmp_path, request, path)
    path.write_bytes(original)
    (tmp_path / value["measurement"]["reports"][0]["path"]).unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        eval_session.finish(tmp_path, request, path)
    assert calls == ["once"]


def test_interrupted_result_write_recovers_without_collect(tmp_path, monkeypatch):
    request, path, calls = setup(tmp_path, monkeypatch)
    write = eval_session._write

    def interrupt(p, obj):
        if p.name == "result.json":
            raise OSError("simulated write failure")
        return write(p, obj)

    monkeypatch.setattr(eval_session, "_write", interrupt)
    with pytest.raises(OSError):
        eval_session.finish(tmp_path, request, path)
    assert request.with_name("receipt.json").exists()
    monkeypatch.setattr(eval_session, "_write", write)
    assert eval_session.finish(tmp_path, request, path)["metrics"] and calls == ["once"]


def test_recovery_lock_is_not_automatically_stolen(tmp_path, monkeypatch):
    request, path, calls = setup(tmp_path, monkeypatch)
    request.with_name(".finishing").write_text("still running")
    with pytest.raises(ValueError, match="先核对现场"):
        eval_session.finish(tmp_path, request, path)
    assert calls == ["once"] and request.with_name(".finishing").exists()

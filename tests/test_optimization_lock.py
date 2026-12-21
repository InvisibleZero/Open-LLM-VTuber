import hashlib
import json

import pytest

from scripts import optimization_lock as lock
from scripts import optimization_plan as op


def _design(**over):
    d = {
        "variable": "question_wording",
        "bundle_id": "b1",
        "fingerprint": "fp1",
        "model": "m1",
        "temperature": 0.2,
        "num_predict": 64,
        "seeds": [41, 42],
        "questions": ["q0", "q1", "q2", "q3"],
        "variants": ["v0", "v1", "v2", "q3"],
        "memory": ["", "", "", "mem"],
    }
    d.update(over)
    return d


def _raw(design=None):
    raw = json.dumps(
        {"source_run": {"id": "s1"}, "design": design or _design()},
        ensure_ascii=False,
        sort_keys=True,
    ).encode("utf-8")
    return raw, hashlib.sha256(raw).hexdigest()


def _actual(design):
    rows = []
    for arm in ("parent", "child"):
        for case in range(4):
            for seed in design["seeds"]:
                rows.append(
                    {
                        "arm": arm,
                        "case": case,
                        "seed": seed,
                        "question": design["variants"][case]
                        if arm == "child"
                        else design["questions"][case],
                        "memory": design["memory"][case],
                        "model": design["model"],
                        "temperature": design["temperature"],
                        "num_predict": design["num_predict"],
                        "bundle_id": design["bundle_id"],
                        "fingerprint": design["fingerprint"],
                    }
                )
    return rows


@pytest.fixture(autouse=True)
def _stub(monkeypatch):
    monkeypatch.setattr(op, "optimization_plan_validate", lambda p: [], raising=False)
    monkeypatch.setattr(op, "_review", lambda sr: ([], ["warn"]), raising=False)


def _frozen(tmp_path):
    raw, sha = _raw()
    res = lock.optimization_lock_freeze(raw, sha, tmp_path)
    assert res["status"] == "ok"
    assert res["warnings"] == ["warn"]
    return res["run_id"], raw


def test_freeze_and_verify_ok(tmp_path):
    rid, raw = _frozen(tmp_path)
    snap = tmp_path / "logs" / "optimization" / f"{rid}.plan.json"
    log = tmp_path / "logs" / "optimization" / f"{rid}.jsonl"
    assert snap.read_bytes() == raw
    text = log.read_text(encoding="utf-8")
    assert raw.decode("utf-8") not in text
    assert '"event": "start"' in text
    v = lock.optimization_lock_verify(tmp_path, rid, _actual(_design()))
    assert v["status"] == "ok"
    assert v["errors"] == []
    assert '"event": "verify"' in log.read_text(encoding="utf-8")


def test_freeze_rejects_hash_mismatch(tmp_path):
    raw, _ = _raw()
    res = lock.optimization_lock_freeze(raw, "0" * 64, tmp_path)
    assert res["status"] == "error"
    assert "expected_sha256" in res["errors"]
    assert not list((tmp_path / "logs" / "optimization").glob("*.plan.json"))


def test_freeze_rejects_design_violation(tmp_path):
    raw, sha = _raw(_design(seeds=[41, 43], variants=["v0", "v1", "v2", "v3"]))
    res = lock.optimization_lock_freeze(raw, sha, tmp_path)
    assert res["status"] == "error"
    assert "seeds" in res["errors"]
    assert "variants" in res["errors"]


def test_verify_reports_question_tamper(tmp_path):
    rid, _ = _frozen(tmp_path)
    rows = _actual(_design())
    assert rows[8]["question"] == "v0"
    rows[8]["question"] = "q0"
    errors = lock.optimization_lock_verify(tmp_path, rid, rows)
    assert "question" in errors["errors"]


def test_freeze_reports_persona_variable(tmp_path):
    raw, sha = _raw(_design(variable="persona"))
    errors = lock.optimization_lock_freeze(raw, sha, tmp_path)
    assert "variable" in errors["errors"]


def test_verify_detects_tamper(tmp_path):
    rid, _ = _frozen(tmp_path)
    actual = _actual(_design())
    actual[0]["fingerprint"] = "bad"
    v = lock.optimization_lock_verify(tmp_path, rid, actual)
    assert v["status"] == "error"
    assert "fingerprint" in v["errors"]
    assert "bad" not in str(v)
    snap = tmp_path / "logs" / "optimization" / f"{rid}.plan.json"
    snap.write_bytes(snap.read_bytes() + b" ")
    v = lock.optimization_lock_verify(tmp_path, rid, _actual(_design()))
    assert v["status"] == "error"
    assert "fingerprint" in v["errors"]


def test_verify_detects_seed_and_temperature(tmp_path):
    rid, _ = _frozen(tmp_path)
    actual = _actual(_design())
    actual[0]["seed"] = 43
    v = lock.optimization_lock_verify(tmp_path, rid, actual)
    assert "seed" in v["errors"]
    actual = _actual(_design())
    actual[1]["temperature"] = 0.9
    v = lock.optimization_lock_verify(tmp_path, rid, actual)
    assert "temperature" in v["errors"]


def test_verify_detects_missing_and_duplicate(tmp_path):
    rid, _ = _frozen(tmp_path)
    actual = _actual(_design())
    actual.pop()
    v = lock.optimization_lock_verify(tmp_path, rid, actual)
    assert "missing" in v["errors"]
    actual = _actual(_design())
    actual[-1] = dict(actual[0])
    v = lock.optimization_lock_verify(tmp_path, rid, actual)
    assert "duplicate" in v["errors"]

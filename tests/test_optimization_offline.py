# tests/test_optimization_offline.py
import hashlib
import json

from scripts import optimization_offline as offline


def test_bad_params_blocks_before_model(tmp_path, monkeypatch, capsys):
    root = tmp_path
    opt = root / "logs" / "optimization"
    opt.mkdir(parents=True)
    design = {
        "bundle_id": "real-bundle",
        "fingerprint": "fp-real",
        "model": "m",
        "temperature": 0.2,
        "num_predict": 64,
        "questions": ["q0", "q1", "q2", "q3"],
        "variants": ["v0", "v1", "v2", "v3"],
        "memory": ["m0", "m1", "m2", "m3"],
    }
    raw = json.dumps({"design": design}).encode("utf-8")
    sha = hashlib.sha256(raw).hexdigest()
    plan = root / "source.plan"
    plan.write_bytes(raw)
    chat_calls, build_calls = [], []

    def freeze(data, digest, root_arg):
        assert root_arg == root
        assert digest == sha
        (opt / "run-1.plan.json").write_bytes(data)
        return {"status": "ok", "run_id": "run-1", "warnings": ["w"]}

    def load(bundle_id):
        assert bundle_id == "real-bundle"
        return {
            "bundle_id": "real-bundle",
            "fingerprint": "fp-real",
            "mock": False,
            "params": {"model": "m", "temperature": 0.9, "num_predict": 64},
        }

    def build(**kwargs):
        build_calls.append(kwargs)
        raise AssertionError("build must not be called")

    def chat(*args, **kwargs):
        chat_calls.append((args, kwargs))
        raise AssertionError("model must not be called")

    monkeypatch.setattr(offline, "ROOT", root)
    monkeypatch.setattr(offline, "optimization_lock_freeze", freeze)
    monkeypatch.setattr(offline, "prompt_bundle_load", load)
    monkeypatch.setattr(offline, "prompt_turn_build", build)
    monkeypatch.setattr(offline, "_chat", chat)

    code = offline.main(["--plan", str(plan), "--sha256", sha])
    out = capsys.readouterr().out
    summary = json.loads(out)
    assert code == 2
    assert summary["status"] == "blocked"
    assert summary["count"] == 0
    assert chat_calls == []
    assert build_calls == []
    assert str(plan) not in out
    assert not (root / "logs" / "turns" / "offline_run-1.jsonl").exists()
    rows = [
        json.loads(line)
        for line in (opt / "run-1.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [row["stage"] for row in rows] == ["start", "blocked"]

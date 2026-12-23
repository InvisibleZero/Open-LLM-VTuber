import copy
import hashlib
import json
import runpy
from pathlib import Path

import pytest

from scripts import eval_bridge
from scripts import reproduce_eval_baseline as rb

_RID = "0123456789abcdef0123456789abcdef"


def _encode(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _files(root):
    return {path for path in root.rglob("*") if path.is_file()}


def _case():
    case_path = Path(__file__).with_name("test_eval_receipt.py")
    return runpy.run_path(str(case_path))["_case"]()


def _prepare(monkeypatch, tmp_path, *, gate_result):
    plan, base, report = _case()
    origin = copy.deepcopy(report["bundle_identity"])

    plan = copy.deepcopy(plan)
    design = plan.get("design")
    if not isinstance(design, dict):
        design = {}
        plan["design"] = design
    design["bundle_id"] = origin["bundle"]
    design["fingerprint"] = origin["fingerprint"]
    design["model"] = origin["model"]

    frozen_plan = _encode(plan)
    frozen_base = _encode(base)
    if gate_result == 1:
        report["status"] = "failed"
        report["passed"] = False
        report["steps"][-1]["state"] = "fail"
    report_bytes = _encode(report)

    optimization = tmp_path / "logs" / "optimization"
    optimization.mkdir(parents=True)
    plan_path = optimization / f"{_RID}.plan.json"
    plan_path.write_bytes(frozen_plan)

    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_bytes(frozen_base)

    manifest = {
        "bundle": origin["bundle"],
        "baseline_sha256": hashlib.sha256(frozen_base).hexdigest(),
    }
    calls = {"gate": 0}

    def gate(path, got_origin, got_manifest, *, on_report):
        calls["gate"] += 1
        assert path == baseline_path
        assert got_origin == origin
        assert got_manifest == manifest
        on_report(report_bytes)
        return gate_result

    def check_baseline(path, got_manifest, bundle_id):
        assert path == baseline_path
        assert got_manifest == manifest
        assert bundle_id == origin["bundle"]
        return origin

    monkeypatch.setattr(rb, "_ROOT", tmp_path)
    monkeypatch.setattr(rb, "_read_json", lambda path: manifest)
    monkeypatch.setattr(rb, "_check_baseline", check_baseline)
    monkeypatch.setattr(
        rb,
        "_check_local_assets",
        lambda bundle_id, got_origin, got_manifest: None,
    )
    monkeypatch.setattr(rb, "_run_gate", gate)

    return {
        "rid": _RID,
        "plan_path": plan_path,
        "baseline_path": baseline_path,
        "baseline_bytes": frozen_base,
        "report_bytes": report_bytes,
        "expected_digest": hashlib.sha256(frozen_plan).hexdigest(),
        "calls": calls,
    }


def test_default_store_writes_receipt(monkeypatch, tmp_path):
    fixture = _prepare(monkeypatch, tmp_path, gate_result=1)
    before = _files(tmp_path)

    result = eval_bridge.record_candidate(
        fixture["rid"],
        fixture["baseline_path"],
        fixture["expected_digest"],
    )

    assert result == 1
    assert fixture["calls"]["gate"] == 1
    assert _files(tmp_path) - before


def test_wrong_digest_does_not_run_gate(monkeypatch, tmp_path):
    fixture = _prepare(monkeypatch, tmp_path, gate_result=0)
    store_calls = []

    def store(*args):
        store_calls.append(args)

    with pytest.raises(ValueError, match="digest"):
        eval_bridge.record_candidate(
            fixture["rid"],
            fixture["baseline_path"],
            "0" * 64,
            store=store,
        )

    assert fixture["calls"]["gate"] == 0
    assert store_calls == []


def test_replacement_store_does_not_write(monkeypatch, tmp_path):
    fixture = _prepare(monkeypatch, tmp_path, gate_result=0)
    seen = {}

    def store(root, rid, baseline_bytes, evaluate):
        seen["root"] = root
        seen["rid"] = rid
        seen["baseline_bytes"] = baseline_bytes
        seen["report"] = evaluate(fixture["plan_path"].read_bytes(), baseline_bytes)
        return "store-return-is-not-the-gate-result"

    before = _files(tmp_path)
    result = eval_bridge.record_candidate(
        fixture["rid"],
        fixture["baseline_path"],
        fixture["expected_digest"],
        store=store,
    )

    assert result == 0
    assert fixture["calls"]["gate"] == 1
    assert seen["root"] == tmp_path
    assert seen["rid"] == fixture["rid"]
    assert seen["baseline_bytes"] == fixture["baseline_bytes"]
    assert seen["report"] == fixture["report_bytes"]
    assert _files(tmp_path) == before

"""Evaluation bundle registration must neither read local config nor publish to active."""

import copy
import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from prompt_stack import prompt_bundle as pb, prompt_turn as pt


def test_frozen_evaluation_derivation_registers_only_new_files(tmp_path, monkeypatch):
    monkeypatch.setattr(pb, "BUNDLE_DIR", str(tmp_path))
    state = tmp_path / "state"
    state.write_bytes(b'{"active":"pb_20260101_010101"}')
    monkeypatch.setattr(pb, "BUNDLE_STATE", str(state))
    monkeypatch.setattr(
        pt, "prompt_conf_read", Mock(side_effect=AssertionError("local config"))
    )
    monkeypatch.setattr(
        pb, "prompt_bundle_sources", Mock(side_effect=AssertionError("local sources"))
    )
    parent = {
        "bundle_id": "pb_20260101_010101",
        "static": {"constraints": "fixture", "persona": "test"},
        "layers": {"total_budget_tokens": 100, "layers": []},
        "programs": [{"id": "p", "task_text": "fixture"}],
        "budget_total": 10,
        "source_hashes": {"layers": "fixture"},
        "params": {"model": "parent-model", "temperature": 0.3, "num_predict": 120},
        "deploy": {"model_digest": "old-digest"},
        "regression": {"passed": True},
    }
    other = copy.deepcopy(parent)
    other["bundle_id"] = "pb_20260101_010102"
    other["params"]["model"] = "candidate-model"
    for b in (parent, other):
        b["fingerprint"] = pb.prompt_bundle_fingerprint(b)
        pb._publish_new_bundle(b, tmp_path)
    before = {f: f.read_bytes() for f in tmp_path.iterdir()}
    provenance = {
        "experiment": "test/X",
        "source_commit": "a" * 40,
        "judge": {"version": "test", "parts": {}},
        "model_digest": "candidate-digest",
        "model_sampling_defaults": {"top_p": 0.9},
        "quality_seeds": [7300, 7400, 7500],
    }
    first = pb.prompt_bundle_build_evaluation(
        parent["bundle_id"], other["bundle_id"], provenance
    )
    # Re-register identical bytes, exercising the no-replace collision path deterministically.
    first_path = Path(pb.prompt_bundle_path(first["bundle_id"]))
    first_bytes = first_path.read_bytes()
    again = pb._publish_new_bundle(copy.deepcopy(first), tmp_path)
    assert first["bundle_id"] != again["bundle_id"]
    assert first_path.read_bytes() == first_bytes
    assert all(f.read_bytes() == contents for f, contents in before.items())
    assert not list(tmp_path.glob(".pb-*"))
    assert (
        pb.prompt_bundle_load(again["bundle_id"])["fingerprint"] == first["fingerprint"]
    )
    assert first["fingerprint"] != parent["fingerprint"]
    assert first["params"] == dict(parent["params"], model="candidate-model")
    assert all(
        first[k] == parent[k] for k in ("static", "layers", "programs", "budget_total")
    )
    assert first["evaluation"]["parent"]["fingerprint"] == parent["fingerprint"]
    assert first["evaluation"]["judge"] == provenance["judge"]
    assert first["regression"] is None and "model_digest" not in first["deploy"]

    persona = "Synthetic persona override"
    variant = pb.prompt_bundle_build_evaluation(
        parent["bundle_id"],
        other["bundle_id"],
        provenance,
        persona_text=f" {persona}\n",
    )
    assert variant["static"] == dict(
        first["static"], persona=persona, persona_from="evaluation override"
    )
    assert variant["evaluation"] == dict(
        first["evaluation"],
        created_at=variant["evaluation"]["created_at"],
        persona_sha256=hashlib.sha256(persona.encode("utf-8")).hexdigest(),
    )
    assert variant["fingerprint"] != first["fingerprint"]
    assert all(
        variant[k] == first[k]
        for k in (
            "params",
            "deploy",
            "layers",
            "programs",
            "budget_total",
            "source_hashes",
        )
    )
    assert variant["regression"] is None
    assert (
        pb.prompt_bundle_load(variant["bundle_id"])["fingerprint"]
        == variant["fingerprint"]
    )
    with pytest.raises(pb.PromptBundleError, match="仅供评估"):
        pb.prompt_bundle_activate(variant["bundle_id"])
    files = set(tmp_path.iterdir())
    with pytest.raises(pb.PromptBundleError, match="不能为空"):
        pb.prompt_bundle_build_evaluation(
            parent["bundle_id"], other["bundle_id"], provenance, persona_text=" \n"
        )
    assert set(tmp_path.iterdir()) == files
    assert all(f.read_bytes() == contents for f, contents in before.items())

    first["regression"] = {"passed": True, "fingerprint": first["fingerprint"]}
    first_path.write_text(json.dumps(first), encoding="utf-8")
    with pytest.raises(pb.PromptBundleError, match="仅供评估"):
        pb.prompt_bundle_activate(first["bundle_id"])
    first["evaluation"]["model_digest"] = "tampered"
    first_path.write_text(json.dumps(first), encoding="utf-8")
    with pytest.raises(pb.PromptBundleError, match="指纹"):
        pb.prompt_bundle_load(first["bundle_id"])


def test_complete_bundle_assembly_does_not_read_local_config(monkeypatch):
    monkeypatch.setattr(
        pt, "prompt_conf_read", Mock(side_effect=AssertionError("local config"))
    )
    spec = pt.prompt_layer_spec(strict_sources=False)
    bundle = {
        "bundle_id": "pb_20260101_010101",
        "static": {"constraints": "test", "persona": "test"},
        "layers": spec,
        "programs": [],
        "params": {"model": "candidate-model", "temperature": 0.3, "num_predict": 120},
    }
    built = pt.prompt_turn_build(
        bundle=bundle, prefetched_rag={"memory": "", "world": ""}
    )
    assert built["params"] == bundle["params"]
    assert built["bundle"]["bundle_id"] == bundle["bundle_id"]


def test_filler_verification_does_not_require_conf_or_synthesis(tmp_path, monkeypatch):
    import wave

    from scripts import filler_build as filler

    monkeypatch.setattr(filler, "OUT_DIR", str(tmp_path))
    monkeypatch.setattr(filler, "META", str(tmp_path / "_meta.json"))
    monkeypatch.setattr(
        filler, "_index_conf", Mock(side_effect=AssertionError("local config"))
    )
    monkeypatch.setattr(
        filler, "ensure_tts_running", Mock(side_effect=AssertionError("synthesis"))
    )
    items = []
    for i in range(filler.MIN_ITEMS):
        filename = f"filler_{i}.wav"
        with wave.open(str(tmp_path / filename), "wb") as stream:
            stream.setparams((1, 1, 8000, 0, "NONE", "not compressed"))
            stream.writeframes(b"\x80" * 8000 * (1 + int(filler.MIN_TOTAL_SECONDS)))
        items.append({"file": filename})
    (tmp_path / "_meta.json").write_text(
        json.dumps({"speaker": "voice.wav", "items": items})
    )
    assert filler.check(False, speaker="voice.wav")["ok"]
    assert not filler.check(False, speaker="other.wav")["ok"]

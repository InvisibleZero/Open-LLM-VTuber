import io
import json
import sys

import pytest

from scripts.optimization_definition import optimization_definition_review


def _write_link(tmp_path, text="{}"):
    (tmp_path / "case_x.link.json").write_text(text, encoding="utf-8")


def _run(tmp_path, monkeypatch, payload):
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
    return optimization_definition_review(tmp_path, "case_x", submit=True)


def _base_payload(relevance="insufficient"):
    return {
        "reviewer": "agent",
        "relevance": relevance,
        "rationale": "agent reviewed linked evidence",
    }


def _related_payload():
    payload = _base_payload("related")
    payload.update(
        {
            "observed": "current behavior",
            "expected": "target behavior",
            "positive": "positive example",
            "negative": "negative example",
            "metric": "success rate",
        }
    )
    return payload


@pytest.mark.parametrize("relevance", ["insufficient", "unrelated"])
def test_non_related_review_returns_needs_evidence(tmp_path, monkeypatch, relevance):
    _write_link(tmp_path)
    status, reason, code = _run(tmp_path, monkeypatch, _base_payload(relevance))
    assert status == "needs_evidence"
    assert code != 2


def test_related_review_returns_ready_for_design(tmp_path, monkeypatch):
    _write_link(tmp_path)
    status, reason, code = _run(tmp_path, monkeypatch, _related_payload())
    assert status == "ready_for_design"
    assert code != 2


def test_restore(tmp_path, monkeypatch):
    _write_link(tmp_path, "{}")
    payload = _related_payload()
    status, reason, code = _run(tmp_path, monkeypatch, payload)
    assert status == "ready_for_design"
    assert code == 0

    status, reason, code = _run(tmp_path, monkeypatch, payload)
    assert status == "ready_for_design"
    assert code == 0

    _write_link(tmp_path, '{"changed": true}')
    from scripts.optimization_definition import optimization_definition_review

    status, reason, code = optimization_definition_review(tmp_path, "case_x")
    assert status == "blocked"
    assert code != 0


def test_no_link_blocked(tmp_path, monkeypatch):
    payload = _related_payload()
    status, reason, code = _run(tmp_path, monkeypatch, payload)
    assert status == "blocked"
    assert code != 0

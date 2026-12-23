import copy
import json

import scripts.experience_view as ev

A = "a" * 32
B = "b" * 32
C = "c" * 32
D = "d" * 32
E = "e" * 32
F = "f" * 32


def write_plan(root, run_id, variable="question_wording"):
    folder = root / "logs" / "optimization"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{run_id}.plan.json"
    path.write_text(json.dumps({"design": {"variable": variable}}), encoding="utf-8")


def make_review(run_id, status="support", blocked=False, parent_q=2, child_q=1):
    warnings = ["regression_status_blocked"] if blocked else []
    return {
        "run_id": run_id,
        "kind": "diagnostic",
        "status": status,
        "parent": {"failures": 6, "case3_qualified": parent_q, "extra": 1},
        "child": {"failures": 3, "case3_qualified": child_q, "extra": 2},
        "warnings": warnings,
    }


def test_multilabel_dedup_projection_and_no_mutation(tmp_path, monkeypatch):
    write_plan(tmp_path, A)
    node = {
        "status": "ready_for_design",
        "experiments": [{"run_id": A}],
        "scan_incomplete": False,
        "keep": 1,
    }
    selected = ["f1", "f2"]
    registry = {
        "f1": {"question_wording": "direct"},
        "f2": {"question_wording": "context"},
    }
    before = copy.deepcopy((node, selected, registry))
    calls = []

    def fake(root, run_id):
        calls.append((root, run_id))
        return make_review(run_id, blocked=True)

    monkeypatch.setattr(ev, "optimization_review_run", fake)
    out = ev.view(node, selected, registry, tmp_path)
    assert out is not node
    assert (node, selected, registry) == before
    assert calls == [(tmp_path, A)]
    history = out["history"]
    assert history["total"] == 1
    assert history["truncated"] is False
    assert history["incomplete"] is False
    assert history["unknown_features"] == []
    assert history["diagnosis_only"] is True
    assert history["items"] == [
        {
            "run_id": A,
            "status": "support",
            "same_case": True,
            "features": {"f1": "direct", "f2": "context"},
            "parent": {"failures": 6, "case3_qualified": 2},
            "child": {"failures": 3, "case3_qualified": 1},
            "regression_status_blocked": True,
        }
    ]
    assert out["keep"] == 1


def test_cross_case_dynamic_feature_unknown_and_truncation(tmp_path, monkeypatch):
    run_ids = [c * 32 for c in "abcd"]
    for run_id in run_ids:
        write_plan(tmp_path, run_id)
    node = {
        "status": "ready_for_design",
        "experiments": [{"run_id": run_ids[0]}],
        "scan_incomplete": False,
    }
    feature = "feature_dynamic"
    new_feature = "feature_later"
    selected = [feature, "ghost"]
    registry = {feature: {"question_wording": "direct"}}
    reviews = {run_id: make_review(run_id) for run_id in run_ids}
    monkeypatch.setattr(
        ev, "optimization_review_run", lambda root, run_id: reviews[run_id]
    )
    first = ev.view(node, selected, registry, tmp_path)["history"]
    assert first["total"] == 4
    assert len(first["items"]) == 3
    assert first["truncated"] is True
    assert [item["run_id"] for item in first["items"]] == run_ids[:3]
    assert first["items"][0]["same_case"] is True
    assert first["items"][1]["same_case"] is False
    assert first["items"][0]["features"] == {feature: "direct"}
    assert first["unknown_features"] == ["ghost"]
    assert first["incomplete"] is False

    selected.append(new_feature)
    registry[new_feature] = {}
    known_empty = ev.view(node, selected, registry, tmp_path)["history"]
    assert known_empty["unknown_features"] == ["ghost"]
    assert all(new_feature not in item["features"] for item in known_empty["items"])

    registry[new_feature]["question_wording"] = "context"
    extended = ev.view(node, selected, registry, tmp_path)["history"]
    assert extended["items"][0]["features"] == {
        feature: "direct",
        new_feature: "context",
    }


def test_incomplete_cases_and_non_ready(tmp_path, monkeypatch):
    for run_id in (D, A, E, F):
        write_plan(tmp_path, run_id)
    folder = tmp_path / "logs" / "optimization"
    (folder / f"{B}.plan.json").write_text("{", encoding="utf-8")
    node = {
        "status": "ready_for_design",
        "experiments": [{"run_id": C}],
        "scan_incomplete": False,
    }
    selected = ["f"]
    registry = {"f": {"question_wording": "direct"}}

    def fake(root, run_id):
        if run_id == A:
            raise RuntimeError("boom")
        if run_id == E:
            return make_review("0" * 32)
        if run_id == F:
            return make_review(run_id, child_q=3)
        return make_review(run_id)

    monkeypatch.setattr(ev, "optimization_review_run", fake)
    history = ev.view(node, selected, registry, tmp_path)["history"]
    assert history["incomplete"] is True
    assert history["total"] == 1
    assert [item["run_id"] for item in history["items"]] == [D]
    assert history["truncated"] is False

    blocked = {"status": "blocked"}
    assert ev.view(blocked, [], {}, tmp_path) is blocked
    no_dir = ev.view(
        {"status": "ready_for_design", "experiments": [], "scan_incomplete": False},
        [],
        {},
        tmp_path / "absent",
    )["history"]
    assert no_dir["incomplete"] is True
    assert no_dir["total"] == 0
    flagged = ev.view(
        {"status": "ready_for_design", "experiments": [], "scan_incomplete": True},
        [],
        {},
        tmp_path,
    )["history"]
    assert flagged["incomplete"] is True


def test_project_rejects_invalid():
    assert ev._project([]) is None
    assert ev._project([1, 2]) is None
    assert ev._project({"failures": -1, "case3_qualified": 0}) is None
    assert ev._project({"failures": 7, "case3_qualified": 0}) is None
    assert ev._project({"failures": 0, "case3_qualified": -1}) is None
    assert ev._project({"failures": 0, "case3_qualified": 3}) is None
    assert ev._project({"failures": True, "case3_qualified": 0}) is None
    assert ev._project({"failures": 0, "case3_qualified": False}) is None

import copy
import json

import pytest

from scripts import experience_view
from scripts.experience_registry import attach, load_registry

RUN_ID = "0123456789abcdef0123456789abcdef"
VARIABLE = "question_wording"


def _review(run_id):
    return {
        "id": run_id,
        "run_id": run_id,
        "kind": "diagnostic",
        "status": "refute",
        "failures": 6,
        "case3_qualified": 2,
        "parent": {"failures": 6, "case3_qualified": 2},
        "child": {"failures": 6, "case3_qualified": 2},
    }


def _node():
    return {
        "id": RUN_ID,
        "run_id": RUN_ID,
        "status": "ready_for_design",
        "design": {"variable": VARIABLE},
    }


def _registry(context_mapping):
    return {
        "question.wording": {
            "label": "提问措辞",
            "mapping": {VARIABLE: "direct"},
        },
        "new.feature": {
            "label": "新增功能",
            "mapping": context_mapping,
        },
    }


def _write_plan(root):
    path = root / "logs" / "optimization" / f"{RUN_ID}.plan.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_node(), ensure_ascii=False), encoding="utf-8")
    return path


def test_attach_merges_direct_and_context_into_one_history(tmp_path, monkeypatch):
    config_path = tmp_path / "registry.json"
    config_path.write_text(
        json.dumps(_registry({}), ensure_ascii=False), encoding="utf-8"
    )
    assert load_registry(config_path)["new.feature"] == {}

    config_path.write_text(
        json.dumps(_registry({VARIABLE: "context"}), ensure_ascii=False),
        encoding="utf-8",
    )
    loaded = load_registry(config_path)
    assert loaded["new.feature"] == {VARIABLE: "context"}

    _write_plan(tmp_path)
    monkeypatch.setattr(
        experience_view, "optimization_review_run", lambda root, run_id: _review(run_id)
    )

    node = _node()
    before = copy.deepcopy(node)
    attached = attach(
        node,
        ["new.feature", "question.wording"],
        tmp_path,
        path=config_path,
    )

    assert node == before
    assert attached is not node
    history = attached["history"]
    assert len(history["items"]) == 1
    features = history["items"][0]["features"]
    assert isinstance(features, dict)
    assert set(features) == {"new.feature", "question.wording"}


@pytest.mark.parametrize("history", [{}, []])
def test_attach_rejects_existing_empty_history(tmp_path, history):
    node = _node()
    node["history"] = history

    with pytest.raises(ValueError):
        attach(node, ["question.wording"], tmp_path)


def test_load_registry_rejects_invalid_relation(tmp_path):
    path = tmp_path / "invalid.json"
    payload = {
        "bad.feature": {
            "label": "非法关系",
            "mapping": {VARIABLE: "sideways"},
        }
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    with pytest.raises(ValueError):
        load_registry(path)


@pytest.mark.parametrize(
    "raw",
    [
        (
            '{"dup.feature":{"label":"重复一","mapping":{}},'
            '"dup.feature":{"label":"重复二","mapping":{}}}'
        ),
        (
            '{"dup.feature":{"label":"重复映射","mapping":'
            '{"question_wording":"direct","question_wording":"context"}}}'
        ),
    ],
)
def test_load_registry_rejects_duplicate_json_keys(tmp_path, raw):
    path = tmp_path / "duplicate.json"
    path.write_text(raw, encoding="utf-8")

    with pytest.raises(ValueError):
        load_registry(path)


def test_default_attach_reports_only_unregistered_features(tmp_path, monkeypatch):
    monkeypatch.setattr(
        experience_view, "optimization_review_run", lambda root, run_id: _review(run_id)
    )

    unknown_id = "unknown.feature"
    attached = attach(
        _node(),
        ["question.wording", "memory.retrieval", unknown_id],
        tmp_path,
    )

    unknown = list(attached["history"]["unknown_features"])
    assert set(unknown) == {unknown_id}
    assert "question.wording" not in unknown
    assert "memory.retrieval" not in unknown

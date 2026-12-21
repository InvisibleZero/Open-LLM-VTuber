import json
import shutil
from pathlib import Path

import pytest

from scripts.optimization_review import optimization_review_run

RUN_ID = "1e92b65e534c40139ae5ff2accfb1b8e"
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _source_files():
    optimization_dir = PROJECT_ROOT / "logs" / "optimization"
    return {
        "run": optimization_dir / f"{RUN_ID}.jsonl",
        "plan": optimization_dir / f"{RUN_ID}.plan.json",
        "labels": optimization_dir / f"{RUN_ID}.labels.json",
        "turns": PROJECT_ROOT / "logs" / "turns" / f"offline_{RUN_ID}.jsonl",
    }


def _copy_evidence(tmp_path, include_labels=True):
    sources = _source_files()
    required = ["run", "plan", "turns"]
    if include_labels:
        required.append("labels")

    missing = [name for name in required if not sources[name].is_file()]
    if missing:
        pytest.skip(f"missing local evidence: {', '.join(missing)}")

    destinations = {
        "run": tmp_path / "logs" / "optimization" / f"{RUN_ID}.jsonl",
        "plan": tmp_path / "logs" / "optimization" / f"{RUN_ID}.plan.json",
        "labels": tmp_path / "logs" / "optimization" / f"{RUN_ID}.labels.json",
        "turns": tmp_path / "logs" / "turns" / f"offline_{RUN_ID}.jsonl",
    }

    for name in required:
        destination = destinations[name]
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(sources[name], destination)

    return destinations["labels"]


def _load_labels(labels_path):
    with labels_path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    labels = payload.get("labels")
    assert isinstance(labels, dict)
    return payload, labels


def _write_labels(labels_path, payload):
    with labels_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def test_original_evidence_supports(tmp_path):
    _copy_evidence(tmp_path)
    assert optimization_review_run(tmp_path, RUN_ID)["status"] == "support"


def test_deleting_one_label_key_blocks(tmp_path):
    labels_path = _copy_evidence(tmp_path)
    payload, labels = _load_labels(labels_path)
    assert labels
    labels.pop(next(iter(labels)))
    _write_labels(labels_path, payload)

    assert optimization_review_run(tmp_path, RUN_ID)["status"] == "blocked"


def test_child_case_three_false_is_memory_veto(tmp_path):
    labels_path = _copy_evidence(tmp_path)
    payload, labels = _load_labels(labels_path)
    target = next(key for key in labels if key.startswith(f"{RUN_ID}:child:3:"))
    labels[target] = False
    _write_labels(labels_path, payload)

    assert optimization_review_run(tmp_path, RUN_ID)["status"] == "memory_veto"


def test_parent_case_zero_true_is_control_invalid(tmp_path):
    labels_path = _copy_evidence(tmp_path)
    payload, labels = _load_labels(labels_path)
    target = next(key for key in labels if key.startswith(f"{RUN_ID}:parent:0:"))
    labels[target] = True
    _write_labels(labels_path, payload)

    assert optimization_review_run(tmp_path, RUN_ID)["status"] == "control_invalid"


def test_child_first_three_cases_all_false_refutes(tmp_path):
    labels_path = _copy_evidence(tmp_path)
    payload, labels = _load_labels(labels_path)
    for case in range(3):
        for seed in (41, 42):
            key = f"{RUN_ID}:child:{case}:{seed}"
            if key in labels:
                labels[key] = False
    _write_labels(labels_path, payload)

    assert optimization_review_run(tmp_path, RUN_ID)["status"] == "refute"


def test_missing_labels_file_awaits_review(tmp_path):
    _copy_evidence(tmp_path, include_labels=False)
    assert optimization_review_run(tmp_path, RUN_ID)["status"] == "awaiting_review"

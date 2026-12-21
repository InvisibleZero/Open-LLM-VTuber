import hashlib
import json
from pathlib import Path

import pytest

from scripts.optimization_position import review_position_run

RUN_ID = "position_0a1b2c"
CASES = ("empty_meet", "empty_trip", "empty_live", "memory_gift")
SEEDS = (41, 42)


def _write_log(root: Path, *, interrupted: bool = False) -> Path:
    path = root / "logs" / "optimization" / f"{RUN_ID}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    events = [
        {
            "event": "start",
            "plan_sha256": "1" * 64,
            "turns_sha256": "2" * 64,
        }
    ]
    for arm in ("A", "B"):
        for case in CASES:
            for seed in SEEDS:
                events.append(
                    {
                        "event": "round",
                        "arm": arm,
                        "case": case,
                        "seed": seed,
                        "trace_id": f"trace-{case}-{seed}",
                        "answer": "synthetic answer",
                    }
                )
    if not interrupted:
        events.append({"event": "end", "status": "ok", "rounds": 16})
    path.write_text(
        "\n".join(json.dumps(event) for event in events) + "\n",
        encoding="utf-8",
    )
    return path


def _labels(
    *,
    a_passes: int = 0,
    b_passes: int = 0,
    memory_a: int = 2,
    memory_b: int = 2,
) -> dict[str, bool]:
    labels: dict[str, bool] = {}
    a_keys = [f"A:{case}:{seed}" for case in CASES[:3] for seed in SEEDS]
    b_keys = [f"B:{case}:{seed}" for case in CASES[:3] for seed in SEEDS]
    for key in a_keys + b_keys:
        labels[key] = False
    for key in a_keys[:a_passes]:
        labels[key] = True
    for key in b_keys[:b_passes]:
        labels[key] = True
    for index, seed in enumerate(SEEDS):
        labels[f"A:memory_gift:{seed}"] = index < memory_a
        labels[f"B:memory_gift:{seed}"] = index < memory_b
    return labels


def _write_labels(root: Path, log: Path, labels: dict[str, bool]) -> Path:
    path = root / "logs" / "optimization" / f"{RUN_ID}.labels.json"
    payload = {
        "run_id": RUN_ID,
        "log_sha256": hashlib.sha256(log.read_bytes()).hexdigest(),
        "labels": labels,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_control_invalid(tmp_path: Path) -> None:
    log = _write_log(tmp_path)
    _write_labels(tmp_path, log, _labels(a_passes=1, b_passes=4))
    result = review_position_run(tmp_path, RUN_ID)
    assert result["status"] == "control_invalid"
    assert result["a_failures"] == 5
    assert result["b_failures"] == 2
    assert result["a_failure_denominator"] == 6
    assert result["b_failure_denominator"] == 6
    assert result["memory_qualified"] == {"A": 2, "B": 2}
    assert result["memory_denominator"] == 2
    assert result["authorized"] is False
    assert result["regression_passed"] is False
    assert result["can_activate"] is False
    assert "resample" in result["next_step"]
    assert "criteria" in result["next_step"]


def test_missing_and_interrupted_blocked(tmp_path: Path) -> None:
    missing = review_position_run(tmp_path / "missing", RUN_ID)
    assert missing["status"] == "blocked"
    assert missing["reason"] == "missing_log"
    assert missing["next_step"]
    assert missing["rerun_allowed"] is False

    root = tmp_path / "interrupted"
    _write_log(root, interrupted=True)
    interrupted = review_position_run(root, RUN_ID)
    assert interrupted["status"] == "blocked"
    assert interrupted["reason"] == "interrupted"
    assert interrupted["next_step"]
    assert interrupted["rerun_allowed"] is False


def test_digest_mismatch_blocks(tmp_path: Path) -> None:
    log = _write_log(tmp_path)
    labels_path = _write_labels(tmp_path, log, _labels())
    payload = json.loads(labels_path.read_text(encoding="utf-8"))
    payload["log_sha256"] = "0" * 64
    labels_path.write_text(json.dumps(payload), encoding="utf-8")
    result = review_position_run(tmp_path, RUN_ID)
    assert result["status"] == "blocked"
    assert result["reason"] == "log_sha256_mismatch"
    assert result["rerun_allowed"] is False


def test_missing_labels_awaiting_review(tmp_path: Path) -> None:
    _write_log(tmp_path)
    result = review_position_run(tmp_path, RUN_ID)
    assert result["status"] == "awaiting_review"
    assert result["authorized"] is False
    assert result["regression_passed"] is False


@pytest.mark.parametrize(
    ("b_passes", "expected"),
    [(6, "support"), (3, "support"), (2, "uncertain"), (0, "refute")],
)
def test_b_failure_bands(tmp_path: Path, b_passes: int, expected: str) -> None:
    log = _write_log(tmp_path)
    _write_labels(tmp_path, log, _labels(b_passes=b_passes))
    result = review_position_run(tmp_path, RUN_ID)
    assert result["status"] == expected
    assert result["b_failures"] == 6 - b_passes
    assert result["authorized"] is False
    assert result["regression_passed"] is False


def test_memory_veto_and_path_rejection(tmp_path: Path) -> None:
    log = _write_log(tmp_path)
    _write_labels(tmp_path, log, _labels(b_passes=6, memory_b=1))
    result = review_position_run(tmp_path, RUN_ID)
    assert result["status"] == "memory_veto"
    assert result["memory_qualified"] == {"A": 2, "B": 1}
    bad = review_position_run(tmp_path, "position_../../escape")
    assert bad["status"] == "bad_run_id"

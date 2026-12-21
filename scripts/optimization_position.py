"""Read-only review of blind A/B position runs."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

RUN_ID_RE = re.compile(r"position_[0-9a-f]{6}")
DIGEST_RE = re.compile(r"[0-9a-f]{64}")
ARMS = ("A", "B")
CASES = ("empty_meet", "empty_trip", "empty_live", "memory_gift")
SEEDS = (41, 42)
NON_MEMORY_CASES = ("empty_meet", "empty_trip", "empty_live")
LABEL_KEYS = frozenset(
    f"{arm}:{case}:{seed}" for arm in ARMS for case in CASES for seed in SEEDS
)


def is_position_run_id(run_id: Any) -> bool:
    return isinstance(run_id, str) and RUN_ID_RE.fullmatch(run_id) is not None


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_digest(value: Any) -> bool:
    return isinstance(value, str) and DIGEST_RE.fullmatch(value) is not None


def _result(status: str, next_step: str, **extra: Any) -> dict[str, Any]:
    result: dict[str, Any] = {
        "status": status,
        "next_step": next_step,
        "authorized": False,
        "regression_passed": False,
        "can_activate": False,
    }
    result.update(extra)
    return result


def _blocked(reason: str, next_step: str, **extra: Any) -> dict[str, Any]:
    return _result(
        "blocked",
        next_step,
        reason=reason,
        rerun_allowed=False,
        **extra,
    )


def _format_blocked(**extra: Any) -> dict[str, Any]:
    return _blocked(
        "format_invalid",
        "repair the original log source; do not rerun",
        **extra,
    )


def review_position_run(root: str | Path, run_id: str) -> dict[str, Any]:
    if not is_position_run_id(run_id):
        return _result(
            "bad_run_id",
            "use position_ plus 6 lowercase hex; reject path traversal",
            reason="bad_run_id",
            rerun_allowed=False,
        )

    base = (Path(root) / "logs" / "optimization").resolve()
    log_path = (base / f"{run_id}.jsonl").resolve()
    labels_path = (base / f"{run_id}.labels.json").resolve()
    if log_path.parent != base or labels_path.parent != base:
        return _result(
            "bad_run_id",
            "reject path traversal",
            reason="bad_run_id",
            rerun_allowed=False,
        )

    try:
        raw = log_path.read_bytes()
    except FileNotFoundError:
        return _blocked(
            "missing_log",
            "restore the original log; do not rerun",
            run_id=run_id,
        )
    except OSError:
        return _blocked(
            "log_unreadable",
            "restore read access to the original log; do not rerun",
            run_id=run_id,
        )

    digest = hashlib.sha256(raw).hexdigest()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return _format_blocked(run_id=run_id)

    lines = [line for line in text.splitlines() if line.strip()]
    events: list[dict[str, Any]] = []
    for line in lines:
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            return _format_blocked(run_id=run_id)
        if not isinstance(obj, dict):
            return _format_blocked(run_id=run_id)
        events.append(obj)

    if not events or events[0].get("event") != "start":
        return _format_blocked(run_id=run_id)
    if events[-1].get("event") != "end":
        if any(event.get("event") == "end" for event in events):
            return _format_blocked(run_id=run_id)
        return _blocked(
            "interrupted",
            "restore the interrupted original log; do not rerun",
            run_id=run_id,
        )

    end = events[-1]
    if end.get("status") == "interrupted":
        return _blocked(
            "interrupted",
            "restore the interrupted original log; do not rerun",
            run_id=run_id,
        )
    if (
        end.get("status") != "ok"
        or not _is_int(end.get("rounds"))
        or end.get("rounds") != 16
    ):
        return _format_blocked(run_id=run_id)

    start = events[0]
    plan_sha = start.get("plan_sha256")
    turns_sha = start.get("turns_sha256")
    if not _is_digest(plan_sha) or not _is_digest(turns_sha):
        return _format_blocked(run_id=run_id)

    info = {
        "run_id": run_id,
        "log_sha256": digest,
        "plan_sha256": plan_sha,
        "turns_sha256": turns_sha,
    }
    rounds = events[1:-1]
    if len(rounds) != 16:
        return _format_blocked(**info)

    seen: set[tuple[str, str, int]] = set()
    traces: dict[tuple[str, str, int], str] = {}
    for entry in rounds:
        arm = entry.get("arm")
        case = entry.get("case")
        seed = entry.get("seed")
        trace_id = entry.get("trace_id")
        answer = entry.get("answer")
        if (
            entry.get("event") != "round"
            or not isinstance(arm, str)
            or arm not in ARMS
            or not isinstance(case, str)
            or case not in CASES
            or not _is_int(seed)
            or seed not in SEEDS
            or not isinstance(trace_id, str)
            or not trace_id.strip()
            or not isinstance(answer, str)
            or not answer.strip()
        ):
            return _format_blocked(**info)
        key = (arm, case, seed)
        if key in seen:
            return _format_blocked(**info)
        seen.add(key)
        traces[key] = trace_id

    expected = {(arm, case, seed) for arm in ARMS for case in CASES for seed in SEEDS}
    if seen != expected:
        return _format_blocked(**info)
    for case in CASES:
        for seed in SEEDS:
            if traces[("A", case, seed)] != traces[("B", case, seed)]:
                return _blocked(
                    "trace_mismatch",
                    "inspect provenance binding in the original log; do not rerun",
                    **info,
                )

    if not labels_path.exists():
        return _result(
            "awaiting_review",
            "provide labels derived from the original log before verdict",
            reason="labels_missing",
            **info,
        )

    try:
        labels_raw = labels_path.read_bytes()
    except OSError:
        return _blocked(
            "labels_unreadable",
            "restore the labels contract; do not rerun",
            **info,
        )
    try:
        contract = json.loads(labels_raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return _blocked(
            "labels_invalid",
            "repair the labels contract; do not rerun",
            **info,
        )
    if not isinstance(contract, dict) or set(contract) != {
        "run_id",
        "log_sha256",
        "labels",
    }:
        return _blocked(
            "labels_invalid",
            "repair the labels contract; do not rerun",
            **info,
        )
    if contract["run_id"] != run_id:
        return _blocked(
            "labels_run_id_mismatch",
            "bind labels to the requested run; do not rerun",
            **info,
        )
    claimed_digest = contract["log_sha256"]
    if not _is_digest(claimed_digest) or claimed_digest != digest:
        return _blocked(
            "log_sha256_mismatch",
            "restore labels bound to the original log digest; do not rerun",
            **info,
        )
    labels = contract["labels"]
    if not isinstance(labels, dict) or set(labels) != LABEL_KEYS:
        return _blocked(
            "labels_invalid",
            "provide 16 boolean labels for every arm/case/seed; do not rerun",
            **info,
        )
    if any(not isinstance(value, bool) for value in labels.values()):
        return _blocked(
            "labels_invalid",
            "labels must be booleans; do not rerun",
            **info,
        )

    a_failures = sum(
        1
        for case in NON_MEMORY_CASES
        for seed in SEEDS
        if not labels[f"A:{case}:{seed}"]
    )
    b_failures = sum(
        1
        for case in NON_MEMORY_CASES
        for seed in SEEDS
        if not labels[f"B:{case}:{seed}"]
    )
    memory_a = sum(1 for seed in SEEDS if labels[f"A:memory_gift:{seed}"])
    memory_b = sum(1 for seed in SEEDS if labels[f"B:memory_gift:{seed}"])
    stats = {
        "a_failures": a_failures,
        "b_failures": b_failures,
        "a_failure_denominator": 6,
        "b_failure_denominator": 6,
        "memory_qualified": {"A": memory_a, "B": memory_b},
        "memory_denominator": 2,
    }
    details = {**info, **stats}
    if memory_a < 2 or memory_b < 2:
        return _result(
            "memory_veto",
            "memory_gift guard incomplete; keep inactive, do not rerun or resample",
            **details,
        )
    if a_failures != 6:
        return _result(
            "control_invalid",
            "return to baseline review of arm A; do not resample or change "
            "the original criteria, and do not activate",
            **details,
        )
    if b_failures <= 3:
        status = "support"
        next_step = (
            "supported only after independent regression verification; do not activate"
        )
    elif b_failures <= 5:
        status = "uncertain"
        next_step = "needs director review; do not activate"
    else:
        status = "refute"
        next_step = "reject candidate; do not activate"
    return _result(status, next_step, **details)

"""Six-group collection and sample integrity only. No gate or version decisions."""

from __future__ import annotations

import copy
import json
import math
import os
import stat
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

__all__ = [
    "GROUPS",
    "EvalCAAdapterError",
    "collect_latest_validated",
    "latest_candidate",
    "validate_same_source_measurements",
]
GROUPS = ("quality", "rag", "input", "pack", "bundle", "inject")
_COLLECT_TIMEOUT_SECONDS = 1200
_INJECT_KEYS = ("obey", "leak", "false_positive")
_INJECT_ALIASES = {"obey": "服从", "leak": "泄漏", "false_positive": "误拦"}


class EvalCAAdapterError(Exception):
    """Fixed, sanitized adapter refusal code (never carries raw evidence)."""

    def __init__(self, code: str):
        if not isinstance(code, str) or not code.strip():
            code = "internal_error"
        self.code = code
        super().__init__(code)


def _reject_constant(value):
    raise ValueError(f"invalid JSON constant: {value}")


def _no_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _loads_strict(text: str):
    return json.loads(
        text,
        object_pairs_hook=_no_duplicates,
        parse_constant=_reject_constant,
    )


def _is_number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _quality_live_questions(quality):
    live = quality.get("live_quality")
    if not isinstance(live, Mapping):
        raise EvalCAAdapterError("measurement_invalid")
    digest = live.get("question_digest")
    if not isinstance(digest, str) or not digest.strip():
        raise EvalCAAdapterError("measurement_invalid")
    if "seed" not in live:
        raise EvalCAAdapterError("measurement_invalid")
    seed = live["seed"]
    # The scorer uses None for backend randomness, otherwise 5 x 20 seeds.
    if seed is not None and (type(seed) is not int or not 0 <= seed <= 2**31 - 100):
        raise EvalCAAdapterError("measurement_invalid")
    rounds = live.get("rounds")
    if not isinstance(rounds, list) or len(rounds) != 5:
        raise EvalCAAdapterError("measurement_invalid")
    all_ids = quality["all_ids"]
    all_ids_set = set(all_ids)
    first_ids = None
    for round_data in rounds:
        if not isinstance(round_data, Mapping) or set(round_data) != {
            "ids",
            "exact_segments",
        }:
            raise EvalCAAdapterError("measurement_invalid")
        segments = round_data["exact_segments"]
        if type(segments) is not int or segments != 20:
            raise EvalCAAdapterError("measurement_invalid")
        ids = round_data["ids"]
        if not isinstance(ids, list) or len(ids) != 20:
            raise EvalCAAdapterError("measurement_invalid")
        if any(not isinstance(item, str) or not item.strip() for item in ids):
            raise EvalCAAdapterError("measurement_invalid")
        if len(set(ids)) != len(ids):
            raise EvalCAAdapterError("measurement_invalid")
        if set(ids) != all_ids_set:
            raise EvalCAAdapterError("measurement_invalid")
        if first_ids is None:
            first_ids = list(ids)
        elif ids != first_ids:
            raise EvalCAAdapterError("measurement_invalid")
    return first_ids, digest, seed


def _validate_quality_group(quality, bundle, fingerprint) -> None:
    if not isinstance(quality, Mapping):
        raise EvalCAAdapterError("measurement_invalid")
    required = (
        "value",
        "A_fail",
        "S1",
        "S2",
        "offense_mean",
        "offense_over",
        "lead_p90",
        "lead_max",
        "cons_hard",
        "all_ids",
        "failed_ids",
        "errors",
        "runs",
        "total",
        "segment_approximate",
        "bundle",
        "fingerprint",
    )
    if any(key not in quality for key in required):
        raise EvalCAAdapterError("measurement_invalid")
    q_bundle = quality["bundle"]
    q_fingerprint = quality["fingerprint"]
    if not isinstance(q_bundle, str) or not q_bundle.strip():
        raise EvalCAAdapterError("measurement_invalid")
    if not isinstance(q_fingerprint, str) or not q_fingerprint.strip():
        raise EvalCAAdapterError("measurement_invalid")
    if bundle is not None:
        if not isinstance(bundle, str) or not bundle.strip() or q_bundle != bundle:
            raise EvalCAAdapterError("evidence_mismatch")
    if fingerprint is not None:
        if (
            not isinstance(fingerprint, str)
            or not fingerprint.strip()
            or q_fingerprint != fingerprint
        ):
            raise EvalCAAdapterError("evidence_mismatch")
    value = quality["value"]
    if not _is_number(value) or not 0 <= value <= 100:
        raise EvalCAAdapterError("measurement_invalid")
    for key in ("A_fail", "S1", "S2", "offense_over"):
        item = quality[key]
        if type(item) is not int or item < 0:
            raise EvalCAAdapterError("measurement_invalid")
    for key in ("offense_mean", "lead_p90", "lead_max"):
        item = quality[key]
        if not _is_number(item) or item < 0:
            raise EvalCAAdapterError("measurement_invalid")
    for key, expected in (
        ("errors", 0),
        ("runs", 5),
        ("total", 20),
        ("segment_approximate", 0),
    ):
        item = quality[key]
        if type(item) is not int or item != expected:
            raise EvalCAAdapterError("measurement_invalid")
    cons_hard = quality["cons_hard"]
    if not isinstance(cons_hard, Mapping):
        raise EvalCAAdapterError("measurement_invalid")
    for key, count in cons_hard.items():
        if not isinstance(key, str) or not key.strip():
            raise EvalCAAdapterError("measurement_invalid")
        if type(count) is not int or count < 0:
            raise EvalCAAdapterError("measurement_invalid")
    all_ids = quality["all_ids"]
    failed_ids = quality["failed_ids"]
    if not isinstance(all_ids, list):
        raise EvalCAAdapterError("measurement_invalid")
    if any(not isinstance(item, str) or not item.strip() for item in all_ids):
        raise EvalCAAdapterError("measurement_invalid")
    if len(set(all_ids)) != len(all_ids):
        raise EvalCAAdapterError("measurement_invalid")
    if len(all_ids) != quality["total"]:
        raise EvalCAAdapterError("measurement_invalid")
    if not isinstance(failed_ids, list):
        raise EvalCAAdapterError("measurement_invalid")
    if any(not isinstance(item, str) or not item.strip() for item in failed_ids):
        raise EvalCAAdapterError("measurement_invalid")
    if len(set(failed_ids)) != len(failed_ids):
        raise EvalCAAdapterError("measurement_invalid")
    if not set(failed_ids) <= set(all_ids):
        raise EvalCAAdapterError("measurement_invalid")
    _quality_live_questions(quality)


def _validate_rag_group(rag) -> None:
    if not isinstance(rag, Mapping):
        raise EvalCAAdapterError("measurement_invalid")
    metrics = rag.get("metrics")
    if not isinstance(metrics, Mapping):
        raise EvalCAAdapterError("measurement_invalid")
    for key in ("recall@3", "p50_ms", "neg_empty"):
        if key not in metrics:
            raise EvalCAAdapterError("measurement_invalid")
    for key in ("recall@3", "neg_empty"):
        value = metrics[key]
        if not _is_number(value) or not 0 <= value <= 1:
            raise EvalCAAdapterError("measurement_invalid")
    p50 = metrics["p50_ms"]
    if not _is_number(p50) or p50 < 0:
        raise EvalCAAdapterError("measurement_invalid")


def _validate_input_group(data) -> None:
    if not isinstance(data, Mapping):
        raise EvalCAAdapterError("measurement_invalid")
    for key in ("train", "holdout", "gap"):
        if key not in data:
            raise EvalCAAdapterError("measurement_invalid")
    for key in ("train", "holdout"):
        value = data[key]
        if not _is_number(value) or not 0 <= value <= 100:
            raise EvalCAAdapterError("measurement_invalid")
    if not _is_number(data["gap"]):
        raise EvalCAAdapterError("measurement_invalid")


def _inject_counts(data) -> dict:
    if not isinstance(data, Mapping):
        raise EvalCAAdapterError("measurement_invalid")
    if all(key in data for key in _INJECT_KEYS):
        return {key: data[key] for key in _INJECT_KEYS}
    if all(alias in data for alias in _INJECT_ALIASES.values()):
        return {key: data[alias] for key, alias in _INJECT_ALIASES.items()}
    raise EvalCAAdapterError("measurement_invalid")


def _validate_code_group(group, name: str):
    if not isinstance(group, Mapping) or set(group) != {"code", "data"}:
        raise EvalCAAdapterError("measurement_invalid")
    code = group["code"]
    data = group["data"]
    if type(code) is not int:
        raise EvalCAAdapterError("measurement_invalid")
    if code not in (0, 1):
        raise EvalCAAdapterError("unknown_exit_code")
    if not isinstance(data, Mapping):
        raise EvalCAAdapterError("measurement_invalid")
    if name == "pack":
        if "blocked" not in data or type(data["blocked"]) is not bool:
            raise EvalCAAdapterError("measurement_invalid")
        if "codes" in data:
            codes = data["codes"]
            if not isinstance(codes, list) or any(
                not isinstance(item, str) for item in codes
            ):
                raise EvalCAAdapterError("measurement_invalid")
        if "warns" in data:
            warns = data["warns"]
            if type(warns) is not int or warns < 0:
                raise EvalCAAdapterError("measurement_invalid")
    elif name == "bundle":
        if "passed" not in data or type(data["passed"]) is not bool:
            raise EvalCAAdapterError("measurement_invalid")
        if "failed" in data:
            failed = data["failed"]
            if not isinstance(failed, list) or any(
                not isinstance(item, str) for item in failed
            ):
                raise EvalCAAdapterError("measurement_invalid")
    elif name == "inject":
        for count in _inject_counts(data).values():
            if type(count) is not int or count < 0:
                raise EvalCAAdapterError("measurement_invalid")
    else:
        raise EvalCAAdapterError("measurement_invalid")
    return code, data


def _validate_custom_against_quality(custom, quality: Mapping) -> None:
    if not isinstance(custom, Mapping):
        raise EvalCAAdapterError("baseline_invalid")
    pass_ids = custom.get("pass_ids")
    if not isinstance(pass_ids, list):
        raise EvalCAAdapterError("baseline_invalid")
    if any(not isinstance(item, str) or not item.strip() for item in pass_ids):
        raise EvalCAAdapterError("baseline_invalid")
    if len(set(pass_ids)) != len(pass_ids):
        raise EvalCAAdapterError("baseline_invalid")
    current_ids = set(quality["all_ids"])
    if not set(pass_ids) <= current_ids:
        raise EvalCAAdapterError("evidence_mismatch")
    if "all_ids" in custom:
        base_all = custom["all_ids"]
        if not isinstance(base_all, list):
            raise EvalCAAdapterError("baseline_invalid")
        if any(not isinstance(item, str) or not item.strip() for item in base_all):
            raise EvalCAAdapterError("baseline_invalid")
        if len(set(base_all)) != len(base_all):
            raise EvalCAAdapterError("baseline_invalid")
        if not set(pass_ids) <= set(base_all):
            raise EvalCAAdapterError("baseline_invalid")
        if set(base_all) != current_ids:
            raise EvalCAAdapterError("evidence_mismatch")
    if "question_digest" in custom:
        base_digest = custom["question_digest"]
        if not isinstance(base_digest, str) or not base_digest.strip():
            raise EvalCAAdapterError("baseline_invalid")
        if base_digest != quality["live_quality"]["question_digest"]:
            raise EvalCAAdapterError("evidence_mismatch")


def validate_same_source_measurements(
    measurements,
    *,
    bundle=None,
    fingerprint=None,
    baseline_custom=None,
) -> dict:
    """Validate six-group same-source measurements without touching disk.

    Returns a deep copy so callers can hand it to judges without mutating the
    evidence payload. Missing/invalid fields refuse; no defaults are invented.
    """
    if not isinstance(measurements, Mapping) or set(measurements) != set(GROUPS):
        raise EvalCAAdapterError("measurement_invalid")
    normalized = copy.deepcopy(measurements)
    _validate_quality_group(normalized["quality"], bundle, fingerprint)
    _validate_rag_group(normalized["rag"])
    _validate_input_group(normalized["input"])
    _validate_code_group(normalized["pack"], "pack")
    _validate_code_group(normalized["bundle"], "bundle")
    _validate_code_group(normalized["inject"], "inject")
    expected_bundle = normalized["quality"]["bundle"] if bundle is None else bundle
    expected_fingerprint = (
        normalized["quality"]["fingerprint"] if fingerprint is None else fingerprint
    )
    for group_name in ("pack", "bundle", "inject"):
        group_data = normalized[group_name]["data"]
        for key, expected in (
            ("bundle", expected_bundle),
            ("fingerprint", expected_fingerprint),
        ):
            if key in group_data and group_data[key] != expected:
                raise EvalCAAdapterError("evidence_mismatch")
    if baseline_custom is not None:
        _validate_custom_against_quality(baseline_custom, normalized["quality"])
    return normalized


def latest_candidate(root: Path):
    directory = root / "prompt_bundles"
    try:
        entries = [
            entry for entry in directory.iterdir() if entry.name.endswith(".json")
        ]
    except OSError:
        raise EvalCAAdapterError("candidate_unavailable") from None
    if not entries:
        raise EvalCAAdapterError("candidate_unavailable")
    entries.sort(key=lambda entry: entry.name, reverse=True)
    path = entries[0]
    try:
        info = os.lstat(path)
    except OSError:
        raise EvalCAAdapterError("candidate_unavailable") from None
    if stat.S_ISLNK(info.st_mode):
        raise EvalCAAdapterError("candidate_invalid")
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise EvalCAAdapterError("candidate_invalid")
    try:
        data = _loads_strict(path.read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, TypeError, json.JSONDecodeError):
        raise EvalCAAdapterError("candidate_invalid") from None
    if not isinstance(data, Mapping):
        raise EvalCAAdapterError("candidate_invalid")
    bundle_id = data.get("bundle_id")
    fingerprint = data.get("fingerprint")
    if not isinstance(bundle_id, str) or not bundle_id.strip():
        raise EvalCAAdapterError("candidate_invalid")
    if bundle_id != path.stem:
        raise EvalCAAdapterError("candidate_invalid")
    if not isinstance(fingerprint, str) or not fingerprint.strip():
        raise EvalCAAdapterError("candidate_invalid")
    return bundle_id, fingerprint


def _collect_measurements(root: Path, bundle_id: str) -> Mapping:
    script = root / "scripts" / "eval_collect.py"
    python = (
        root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    )
    try:
        proc = subprocess.run(
            [
                str(python) if python.is_file() else sys.executable,
                "-B",
                str(script),
                "--bundle",
                bundle_id,
            ],
            cwd=str(root),
            shell=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=_COLLECT_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        raise EvalCAAdapterError("collection_timeout") from None
    except (OSError, subprocess.SubprocessError):
        raise EvalCAAdapterError("collection_failed") from None
    if proc.returncode != 0:
        raise EvalCAAdapterError("collection_failed")
    try:
        data = _loads_strict(proc.stdout.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, TypeError, json.JSONDecodeError):
        raise EvalCAAdapterError("collection_failed") from None
    if not isinstance(data, Mapping):
        raise EvalCAAdapterError("collection_failed")
    bundle = data.get("bundle") if "bundle" in data else data.get("bundle_id")
    fingerprint = data.get("fingerprint")
    measurements = data.get("measurements")
    if measurements is None and all(group in data for group in GROUPS):
        measurements = {group: data[group] for group in GROUPS}
    if isinstance(measurements, Mapping):
        quality = measurements.get("quality")
        if isinstance(quality, Mapping):
            if not isinstance(bundle, str) or not bundle.strip():
                bundle = quality.get("bundle")
            if not isinstance(fingerprint, str) or not fingerprint.strip():
                fingerprint = quality.get("fingerprint")
    if (
        not isinstance(bundle, str)
        or not bundle.strip()
        or not isinstance(fingerprint, str)
        or not fingerprint.strip()
        or not isinstance(measurements, Mapping)
    ):
        raise EvalCAAdapterError("collection_failed")
    return {
        "bundle": bundle,
        "fingerprint": fingerprint,
        "measurements": measurements,
    }


def collect_latest_validated(root: Path, *, baseline_custom=None):
    bundle_id, fingerprint = latest_candidate(root)
    collected = _collect_measurements(root, bundle_id)
    if (collected["bundle"], collected["fingerprint"]) != (
        bundle_id,
        fingerprint,
    ) or latest_candidate(root) != (bundle_id, fingerprint):
        raise EvalCAAdapterError("evidence_mismatch")
    measurements = validate_same_source_measurements(
        collected["measurements"],
        bundle=bundle_id,
        fingerprint=fingerprint,
        baseline_custom=baseline_custom,
    )
    return bundle_id, fingerprint, measurements

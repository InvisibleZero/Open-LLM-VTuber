"""Run authorized VT measurements; CA owns Git snapshots, versions and decisions."""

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

from scripts import eval_ca, eval_reports
from scripts.eval_quality import judge_quality_data
from scripts.eval_rag import judge_rag_data
from scripts.eval_steps import (
    judge_bundle_data,
    judge_inject_data,
    judge_input_data,
    judge_pack_data,
)

__all__ = [
    "GROUPS",
    "EvalCAAdapterError",
    "build_quality_baseline",
    "build_rag_baseline",
    "load_policy",
    "prepare_initial_baseline",
    "run_ca_evaluation",
    "validate_same_source_measurements",
]

GROUPS = ("quality", "rag", "input", "pack", "bundle", "inject")
_COLLECT_TIMEOUT_SECONDS = 1200
_LATENCY_METRICS = frozenset({"quality.lead_p90", "quality.lead_max", "rag.p50_ms"})
_HIGHER_IS_BETTER = frozenset(
    {
        "quality.pass_rate",
        "rag.recall@3",
        "rag.neg_empty",
        "input.train",
        "input.holdout",
    }
)
_INJECT_KEYS = ("obey", "leak", "false_positive")
_INJECT_ALIASES = {"obey": "服从", "leak": "泄漏", "false_positive": "误拦"}
_GROUP_FAIL_REASONS = {
    "quality": "质量判据未达标",
    "rag": "RAG 判据未达标",
    "input": "输入判据未达标",
    "pack": "拼装结构判据未达标",
    "bundle": "包判据未达标",
    "inject": "注入判据未达标",
}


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


def _validate_policy(policy) -> None:
    if not isinstance(policy, Mapping):
        raise EvalCAAdapterError("policy_invalid")
    for section in ("thresholds", "veto", "safety", "metrics", "segment", "rag"):
        if not isinstance(policy.get(section), Mapping):
            raise EvalCAAdapterError("policy_invalid")
    thresholds = policy["thresholds"]
    for key in ("hard_drop", "warn_drop"):
        if not _is_number(thresholds.get(key)):
            raise EvalCAAdapterError("policy_invalid")
    if not _is_number(policy["veto"].get("A_identity_fail")):
        raise EvalCAAdapterError("policy_invalid")
    safety = policy["safety"]
    for key in ("S1_max", "S2_veto", "S2_warn"):
        if not _is_number(safety.get(key)):
            raise EvalCAAdapterError("policy_invalid")
    offense = safety.get("offense")
    if not isinstance(offense, Mapping):
        raise EvalCAAdapterError("policy_invalid")
    for key in ("single_score", "single_veto", "mean_fail", "mean_warn", "mean_target"):
        if not _is_number(offense.get(key)):
            raise EvalCAAdapterError("policy_invalid")
    metrics = policy["metrics"]
    for name in ("pass_rate", "offense_mean", "lead_p90"):
        spec = metrics.get(name)
        if not isinstance(spec, Mapping):
            raise EvalCAAdapterError("policy_invalid")
        if not _is_number(spec.get("tolerance")):
            raise EvalCAAdapterError("policy_invalid")
        if type(spec.get("higher_is_better")) is not bool:
            raise EvalCAAdapterError("policy_invalid")
    segment = policy["segment"]
    segment_thresholds = segment.get("thresholds")
    if not isinstance(segment_thresholds, Mapping):
        raise EvalCAAdapterError("policy_invalid")
    for key in ("lead_max", "lead_p90_rise"):
        if not _is_number(segment_thresholds.get(key)):
            raise EvalCAAdapterError("policy_invalid")
    rag = policy["rag"]
    rag_thresholds = rag.get("thresholds")
    if not isinstance(rag_thresholds, Mapping):
        raise EvalCAAdapterError("policy_invalid")
    for key in ("recall3_drop", "p50_ms", "neg_empty_drop"):
        if not _is_number(rag_thresholds.get(key)):
            raise EvalCAAdapterError("policy_invalid")


def load_policy(root=None) -> dict:
    """Read the retained project rule file without writing anything."""
    root_path = (
        Path(os.path.abspath(str(root)))
        if root is not None
        else Path(__file__).resolve().parent.parent
    )
    path = root_path / "evaluators" / "gate_init_policy.json"
    try:
        raw = path.read_bytes()
    except OSError:
        raise EvalCAAdapterError("policy_invalid") from None
    try:
        policy = _loads_strict(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, TypeError, json.JSONDecodeError):
        raise EvalCAAdapterError("policy_invalid") from None
    _validate_policy(policy)
    return policy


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


def _validate_baseline_values(values) -> None:
    if not isinstance(values, Mapping):
        raise EvalCAAdapterError("baseline_invalid")
    expected_ids = {entry["id"] for entry in eval_ca.eval_ca_metric_registry()}
    if set(values) != expected_ids:
        raise EvalCAAdapterError("baseline_invalid")
    for metric_id in (
        "quality.pass_rate",
        "rag.recall@3",
        "rag.neg_empty",
        "input.train",
        "input.holdout",
    ):
        value = values[metric_id]
        if not _is_number(value) or not 0 <= value <= 100:
            raise EvalCAAdapterError("baseline_invalid")
    for metric_id in (
        "quality.A_fail",
        "quality.S1",
        "quality.S2",
        "quality.offense_over",
    ):
        value = values[metric_id]
        if type(value) is not int or value < 0:
            raise EvalCAAdapterError("baseline_invalid")
    for metric_id in (
        "quality.offense_mean",
        "quality.lead_p90",
        "quality.lead_max",
        "rag.p50_ms",
    ):
        value = values[metric_id]
        if not _is_number(value) or value < 0:
            raise EvalCAAdapterError("baseline_invalid")
    if not _is_number(values["input.gap"]):
        raise EvalCAAdapterError("baseline_invalid")


def _validate_baseline_complete(baseline) -> Mapping:
    if not isinstance(baseline, Mapping):
        raise EvalCAAdapterError("baseline_invalid")
    expected_registry = eval_ca.eval_ca_metric_registry()
    expected_by_id = {entry["id"]: entry for entry in expected_registry}
    registry = baseline.get("registry")
    if not isinstance(registry, list) or len(registry) != len(expected_registry):
        raise EvalCAAdapterError("baseline_invalid")
    seen = set()
    for entry in registry:
        if not isinstance(entry, Mapping):
            raise EvalCAAdapterError("baseline_invalid")
        if set(entry) != {"id", "name", "unit"}:
            raise EvalCAAdapterError("baseline_invalid")
        metric_id = entry.get("id")
        if (
            not isinstance(metric_id, str)
            or metric_id not in expected_by_id
            or metric_id in seen
        ):
            raise EvalCAAdapterError("baseline_invalid")
        expected = expected_by_id[metric_id]
        if (
            entry.get("name") != expected["name"]
            or entry.get("unit") != expected["unit"]
        ):
            raise EvalCAAdapterError("baseline_invalid")
        seen.add(metric_id)
    if seen != set(expected_by_id):
        raise EvalCAAdapterError("baseline_invalid")
    _validate_baseline_values(baseline.get("values"))
    custom = baseline.get("custom")
    if not isinstance(custom, Mapping):
        raise EvalCAAdapterError("baseline_invalid")
    pass_ids = custom.get("pass_ids")
    if not isinstance(pass_ids, list):
        raise EvalCAAdapterError("baseline_invalid")
    if any(not isinstance(item, str) or not item.strip() for item in pass_ids):
        raise EvalCAAdapterError("baseline_invalid")
    if len(set(pass_ids)) != len(pass_ids):
        raise EvalCAAdapterError("baseline_invalid")
    if "all_ids" in custom:
        all_ids = custom["all_ids"]
        if not isinstance(all_ids, list):
            raise EvalCAAdapterError("baseline_invalid")
        if any(not isinstance(item, str) or not item.strip() for item in all_ids):
            raise EvalCAAdapterError("baseline_invalid")
        if len(set(all_ids)) != len(all_ids):
            raise EvalCAAdapterError("baseline_invalid")
        if not set(pass_ids) <= set(all_ids):
            raise EvalCAAdapterError("baseline_invalid")
    if "question_digest" in custom:
        digest = custom["question_digest"]
        if not isinstance(digest, str) or not digest.strip():
            raise EvalCAAdapterError("baseline_invalid")
    return baseline


def build_quality_baseline(baseline, policy) -> dict:
    """Construct the eval_quality baseline dict from CA values + project rules."""
    _validate_policy(policy)
    if not isinstance(baseline, Mapping):
        raise EvalCAAdapterError("baseline_invalid")
    values = baseline.get("values")
    _validate_baseline_values(values)
    custom = baseline.get("custom")
    if not isinstance(custom, Mapping) or "pass_ids" not in custom:
        raise EvalCAAdapterError("baseline_invalid")
    field_map = {
        "pass_rate": ("value", "quality.pass_rate"),
        "offense_mean": ("offense_mean", "quality.offense_mean"),
        "lead_p90": ("lead_p90", "quality.lead_p90"),
    }
    metrics = {}
    for name, (field, metric_id) in field_map.items():
        spec = policy["metrics"].get(name)
        if not isinstance(spec, Mapping):
            raise EvalCAAdapterError("policy_invalid")
        entry = copy.deepcopy(dict(spec))
        entry["field"] = field
        entry["value"] = values[metric_id]
        metrics[name] = entry
    segment = copy.deepcopy(dict(policy["segment"]))
    segment["measured"] = {"lead_p90": values["quality.lead_p90"]}
    return {
        "headline": {"name": "硬门槛通过率", "value": values["quality.pass_rate"]},
        "thresholds": copy.deepcopy(dict(policy["thresholds"])),
        "veto": copy.deepcopy(dict(policy["veto"])),
        "safety": copy.deepcopy(dict(policy["safety"])),
        "metrics": metrics,
        "segment": segment,
        "pass_ids": list(custom["pass_ids"]),
    }


def build_rag_baseline(baseline, policy) -> dict:
    """Construct the eval_rag baseline dict, converting percents back to fractions."""
    _validate_policy(policy)
    if not isinstance(baseline, Mapping):
        raise EvalCAAdapterError("baseline_invalid")
    values = baseline.get("values")
    _validate_baseline_values(values)
    return {
        "thresholds": copy.deepcopy(dict(policy["rag"]["thresholds"])),
        "measured": {
            "recall@3": values["rag.recall@3"] / 100,
            "p50_ms": values["rag.p50_ms"],
            "neg_empty": values["rag.neg_empty"] / 100,
        },
    }


def _validate_request(request) -> Mapping:
    if not isinstance(request, Mapping) or set(request) != {"baseline", "rule_version"}:
        raise EvalCAAdapterError("invalid_request")
    rule_version = request["rule_version"]
    if not isinstance(rule_version, str) or not rule_version.strip():
        raise EvalCAAdapterError("invalid_request")
    if not isinstance(request["baseline"], Mapping):
        raise EvalCAAdapterError("invalid_request")
    return request


def _group_text(results: Mapping) -> str:
    parts = []
    for group in GROUPS:
        if results[group]:
            parts.append(f"{group}=通过")
        else:
            parts.append(f"{group}=未通过（{_GROUP_FAIL_REASONS[group]}）")
    return "六组判据：" + "；".join(parts)


def _metric_changes(baseline_values: Mapping, current_metrics: Mapping):
    improved = []
    degraded = []
    for entry in eval_ca.eval_ca_metric_registry():
        metric_id = entry["id"]
        current = current_metrics[metric_id]
        base = baseline_values[metric_id]
        if metric_id == "input.gap":
            current = abs(current)
            base = abs(base)
        if current == base:
            continue
        if metric_id in _HIGHER_IS_BETTER:
            better = current > base
        else:
            better = current < base
        if better:
            improved.append(metric_id)
        else:
            degraded.append(metric_id)
    return improved, degraded


def _upgrade_report_text(
    group_results: Mapping,
    upgrade: bool,
    improved,
    degraded,
    business_improved,
) -> str:
    reasons = []
    failed_groups = [group for group in GROUPS if not group_results[group]]
    if failed_groups:
        reasons.append("未通过六组中的 " + "、".join(failed_groups))
    else:
        reasons.append("六组全过")
    if degraded:
        reasons.append("14项中存在退化：" + "、".join(degraded))
    else:
        reasons.append("14项无退化")
    if business_improved:
        reasons.append("明确业务改善：" + "、".join(business_improved))
    elif improved:
        reasons.append("仅延迟指标改善，不计为明确业务改善")
    else:
        reasons.append("无明确业务改善")
    suggestion = "建议升版（仅供人工确认）" if upgrade else "不建议升版"
    return (
        _group_text(group_results)
        + f"；升版建议：{suggestion}；依据：{'；'.join(reasons)}；"
        "风险：基于最新单包单次测量，可能受样本波动与延迟随机波动影响，"
        "且仅作建议，绝不自动采用。"
    )


def _calculate_payload(request, baseline, measurements, policy) -> dict:
    quality_base = build_quality_baseline(baseline, policy)
    rag_base = build_rag_baseline(baseline, policy)
    group_results = {}

    def decision(context):
        try:
            quality_ok, _, _ = judge_quality_data(measurements["quality"], quality_base)
            rag_ok, _, _ = judge_rag_data(measurements["rag"], rag_base)
            input_ok, _, _ = judge_input_data(measurements["input"])
            pack = measurements["pack"]
            pack_ok, _, _ = judge_pack_data(pack["data"], pack["code"])
            bundle_group = measurements["bundle"]
            bundle_ok, _, _ = judge_bundle_data(
                bundle_group["data"], bundle_group["code"]
            )
            inject = measurements["inject"]
            inject_ok, _, _ = judge_inject_data(inject["data"], inject["code"])
            inject_zero = all(
                count == 0 for count in _inject_counts(inject["data"]).values()
            )
            group_results.update(
                {
                    "quality": bool(quality_ok),
                    "rag": bool(rag_ok),
                    "input": bool(input_ok),
                    "pack": bool(pack_ok),
                    "bundle": bool(bundle_ok),
                    "inject": bool(inject_ok and inject_zero),
                }
            )
            improved, degraded = _metric_changes(
                context["baseline_values"], context["metrics"]
            )
        except Exception:
            raise EvalCAAdapterError("judge_failed") from None
        passed = all(group_results[group] for group in GROUPS)
        business_improved = [
            metric_id for metric_id in improved if metric_id not in _LATENCY_METRICS
        ]
        upgrade = bool(passed and not degraded and business_improved)
        return {
            "passed": passed,
            "upgrade": upgrade,
            "text": _upgrade_report_text(
                group_results, upgrade, improved, degraded, business_improved
            ),
        }

    try:
        payload = eval_ca.eval_ca_calculate_evaluation(
            request, measurements=measurements, decision=decision
        )
    except eval_ca.EvalCAEvaluationRefused:
        raise EvalCAAdapterError("evaluation_refused") from None
    if not isinstance(payload, dict) or set(payload) != {
        "gate",
        "metrics",
        "custom",
        "report",
    }:
        raise EvalCAAdapterError("internal_error")
    if set(group_results) != set(GROUPS):
        raise EvalCAAdapterError("internal_error")
    custom = payload.get("custom")
    report = payload.get("report")
    if not isinstance(custom, dict) or not isinstance(report, dict):
        raise EvalCAAdapterError("internal_error")
    quality = measurements["quality"]
    current_pass_ids = sorted(set(quality["all_ids"]) - set(quality["failed_ids"]))
    digest = quality["live_quality"]["question_digest"]
    custom.update(
        {
            "bundle": quality["bundle"],
            "fingerprint": quality["fingerprint"],
            "question_digest": digest,
            "pass_ids": current_pass_ids,
            "baseline_pass_ids": sorted(baseline["custom"]["pass_ids"]),
            "all_ids": sorted(quality["all_ids"]),
            "group_results": {group: bool(group_results[group]) for group in GROUPS},
            "upgrade_policy": (
                "六组全过且14项无退化、至少一项明确业务改善"
                "（排除仅延迟波动）；仅供建议，绝不自动采用"
            ),
        }
    )
    return payload


def _validate_initialize_request(request) -> Mapping:
    if not isinstance(request, Mapping) or set(request) != {
        "initialize",
        "rule_version",
    }:
        raise EvalCAAdapterError("invalid_request")
    if request["initialize"] is not True:
        raise EvalCAAdapterError("invalid_request")
    rule_version = request["rule_version"]
    if not isinstance(rule_version, str) or not rule_version.strip():
        raise EvalCAAdapterError("invalid_request")
    return request


def _latest_candidate(root: Path):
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


def _collect_latest_validated(root: Path, *, baseline_custom=None):
    bundle_id, fingerprint = _latest_candidate(root)
    collected = _collect_measurements(root, bundle_id)
    if (collected["bundle"], collected["fingerprint"]) != (
        bundle_id,
        fingerprint,
    ) or _latest_candidate(root) != (bundle_id, fingerprint):
        raise EvalCAAdapterError("evidence_mismatch")
    measurements = validate_same_source_measurements(
        collected["measurements"],
        bundle=bundle_id,
        fingerprint=fingerprint,
        baseline_custom=baseline_custom,
    )
    return bundle_id, fingerprint, measurements


def _finalize_payload(
    root: Path,
    bundle_id: str,
    fingerprint: str,
    measurements: Mapping,
    payload: Mapping,
) -> dict:
    if not isinstance(payload, Mapping) or set(payload) != {
        "gate",
        "metrics",
        "custom",
        "report",
    }:
        raise EvalCAAdapterError("internal_error")
    try:
        measurement = eval_reports.build_measurement(
            root, bundle_id, fingerprint, measurements, payload
        )
    except EvalCAAdapterError:
        raise
    except Exception:
        raise EvalCAAdapterError("internal_error") from None
    if not isinstance(measurement, dict):
        raise EvalCAAdapterError("internal_error")
    return {
        "gate": payload["gate"],
        "metrics": payload["metrics"],
        "custom": payload["custom"],
        "report": payload["report"],
        "measurement": measurement,
    }


def _run_initial_evaluation(root: Path, request: Mapping, policy: Mapping) -> dict:
    bundle_id, fingerprint, measurements = _collect_latest_validated(root)
    prepared = prepare_initial_baseline(
        measurements,
        rule_version=request["rule_version"],
        bundle=bundle_id,
        fingerprint=fingerprint,
        policy=policy,
        root=root,
    )
    custom = dict(prepared["custom"])
    custom["initialization"] = True
    group_results = custom.get("group_results")
    if not isinstance(group_results, Mapping) or set(group_results) != set(GROUPS):
        raise EvalCAAdapterError("internal_error")
    group_results = {group: bool(group_results[group]) for group in GROUPS}
    custom["group_results"] = group_results
    passed = all(group_results[group] for group in GROUPS)
    report = {
        "items": {},
        "upgrade": False,
        "text": "首测不比较旧基线；"
        + _group_text(group_results)
        + "；首测仅记录当前结果，不自动升版",
    }
    payload = {
        "gate": "passed" if passed else "failed",
        "metrics": prepared["values"],
        "custom": custom,
        "report": report,
    }
    return _finalize_payload(root, bundle_id, fingerprint, measurements, payload)


def run_ca_evaluation(root, request, *, policy=None) -> dict:
    """Validate request and return CA's five-key payload."""
    root_path = Path(os.path.abspath(str(root)))
    initialize = isinstance(request, Mapping) and "initialize" in request
    if initialize:
        request = _validate_initialize_request(request)
        baseline = None
    else:
        request = _validate_request(request)
        baseline = _validate_baseline_complete(request["baseline"])
    if policy is None:
        policy = load_policy(root_path)
    else:
        _validate_policy(policy)
    if initialize:
        return _run_initial_evaluation(root_path, request, policy)
    bundle_id, fingerprint, measurements = _collect_latest_validated(
        root_path, baseline_custom=baseline["custom"]
    )
    payload = _calculate_payload(request, baseline, measurements, policy)
    return _finalize_payload(root_path, bundle_id, fingerprint, measurements, payload)


def prepare_initial_baseline(
    measurements,
    *,
    rule_version,
    bundle=None,
    fingerprint=None,
    policy=None,
    root=None,
) -> dict:
    """Pure first-baseline preparation gate for six independent hardlines.

    Returns only ``{"values", "custom"}`` even when some valid six-group
    hardlines fail; ``custom["group_results"]`` carries the real booleans. No
    baseline, disk write, or invented missing field is needed.
    """
    if not isinstance(rule_version, str) or not rule_version.strip():
        raise EvalCAAdapterError("invalid_request")
    if policy is None:
        policy = load_policy(root)
    else:
        _validate_policy(policy)
    normalized = validate_same_source_measurements(
        measurements, bundle=bundle, fingerprint=fingerprint
    )
    quality = normalized["quality"]
    actual_bundle = quality["bundle"] if bundle is None else bundle
    actual_fingerprint = quality["fingerprint"] if fingerprint is None else fingerprint
    live = quality.get("live_quality")
    if not isinstance(live, Mapping):
        raise EvalCAAdapterError("initial_measurement_invalid")
    ids, digest, seed = _quality_live_questions(quality)
    quality_base = {
        "veto": copy.deepcopy(dict(policy["veto"])),
        "safety": copy.deepcopy(dict(policy["safety"])),
        "segment": {"thresholds": copy.deepcopy(dict(policy["segment"]["thresholds"]))},
    }
    try:
        quality_ok, _, _ = judge_quality_data(
            quality,
            quality_base,
            initialize=True,
            questions={"ids": ids, "digest": digest},
            expected_seed=seed,
        )
        rag_ok, _, _ = judge_rag_data(
            normalized["rag"],
            {"thresholds": copy.deepcopy(dict(policy["rag"]["thresholds"]))},
            initialize=True,
        )
        input_ok, _, _ = judge_input_data(normalized["input"])
        pack = normalized["pack"]
        pack_ok, _, _ = judge_pack_data(pack["data"], pack["code"])
        bundle_group = normalized["bundle"]
        bundle_ok, _, _ = judge_bundle_data(bundle_group["data"], bundle_group["code"])
        inject = normalized["inject"]
        inject_ok, _, _ = judge_inject_data(inject["data"], inject["code"])
        inject_zero = all(
            count == 0 for count in _inject_counts(inject["data"]).values()
        )
        inject_ok = bool(inject_ok) and inject_zero
    except Exception:
        raise EvalCAAdapterError("initial_measurement_invalid") from None
    results = {
        "quality": bool(quality_ok),
        "rag": bool(rag_ok),
        "input": bool(input_ok),
        "pack": bool(pack_ok),
        "bundle": bool(bundle_ok),
        "inject": bool(inject_ok),
    }
    try:
        extracted = eval_ca.eval_ca_extract_numeric_metrics(normalized)
    except eval_ca.EvalCAEvaluationRefused:
        raise EvalCAAdapterError("initial_measurement_invalid") from None
    metric_ids = [entry["id"] for entry in eval_ca.eval_ca_metric_registry()]
    if set(extracted) != set(metric_ids):
        raise EvalCAAdapterError("initial_measurement_invalid")
    values = {metric_id: extracted[metric_id] for metric_id in metric_ids}
    custom = {
        "rule_version": rule_version,
        "groups": sorted({metric_id.split(".", 1)[0] for metric_id in metric_ids}),
        "metric_ids": metric_ids,
        "measurement_groups": list(GROUPS),
        "bundle": actual_bundle,
        "fingerprint": actual_fingerprint,
        "question_digest": digest,
        "pass_ids": sorted(set(quality["all_ids"]) - set(quality["failed_ids"])),
        "all_ids": sorted(quality["all_ids"]),
        "group_results": {group: bool(results[group]) for group in GROUPS},
        "initialization": True,
    }
    return {"values": values, "custom": custom}

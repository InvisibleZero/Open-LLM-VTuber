"""纯内存的 quality/RAG 比较组合器；不执行模型、不持久化基线、不联网。"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Mapping, Sequence

from scripts.eval_quality import judge_quality_data
from scripts.eval_rag import judge_rag_data

_GROUP_JUDGES = {"quality": judge_quality_data, "rag": judge_rag_data}
_ALLOWED_SPEC_KEYS = {"data", "baseline"}


def _number(value, *, maximum=None, name="数值"):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} 必须是有限非负数且不能是 bool")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} 超出允许范围")
    return value


def _version(name, value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} 必须显式提供非空版本字符串")
    return value


def _percent_change(current, baseline):
    if baseline == 0:
        return None, "not_comparable"
    raw_change = (current - baseline) / baseline * 100
    if not math.isfinite(raw_change):
        raise ValueError("百分比变化必须是有限结果")
    change = round(raw_change, 2)
    if raw_change > 0:
        return change, "up"
    if raw_change < 0:
        return change, "down"
    return change, "unchanged"


def _validate_quality(data, base):
    for key in ("value", "A_fail", "lead_p90", "lead_max"):
        _number(data.get(key), name=f"quality.data.{key}")
    _number(data["value"], maximum=100, name="quality.data.value")
    _number(
        base.get("headline", {}).get("value"),
        maximum=100,
        name="quality.baseline.headline.value",
    )
    veto = base.get("veto")
    segment = base.get("segment")
    metrics = base.get("metrics")
    if not isinstance(veto, Mapping) or "A_identity_fail" not in veto:
        raise ValueError("quality.baseline 缺少 veto.A_identity_fail")
    _number(veto["A_identity_fail"], name="quality.baseline.veto.A_identity_fail")
    if not isinstance(segment, Mapping) or not isinstance(
        segment.get("thresholds"), Mapping
    ):
        raise ValueError("quality.baseline 缺少 segment.thresholds")
    _number(
        segment["thresholds"].get("lead_max"),
        name="quality.baseline.thresholds.lead_max",
    )
    _number(
        segment["thresholds"].get("lead_p90_rise"),
        name="quality.baseline.thresholds.lead_p90_rise",
    )
    measured = segment.get("measured")
    if not isinstance(measured, Mapping):
        raise ValueError("quality.baseline 缺少 segment.measured")
    _number(
        measured.get("lead_p90"),
        name="quality.baseline.segment.measured.lead_p90",
    )
    if not isinstance(metrics, Mapping) or not isinstance(
        metrics.get("pass_rate"), Mapping
    ):
        raise ValueError("quality.baseline 缺少 metrics.pass_rate")
    _number(
        metrics["pass_rate"].get("value"),
        maximum=100,
        name="quality.baseline.metrics.pass_rate.value",
    )


def _validate_rag(data, base):
    metrics = data.get("metrics")
    thresholds = base.get("thresholds")
    measured = base.get("measured")
    if not isinstance(metrics, Mapping):
        raise ValueError("rag.data 缺少 metrics")
    for key in ("recall@3", "p50_ms", "neg_empty"):
        _number(metrics.get(key), name=f"rag.data.metrics.{key}")
    _number(metrics["recall@3"], maximum=1, name="rag.data.metrics.recall@3")
    _number(metrics["neg_empty"], maximum=1, name="rag.data.metrics.neg_empty")
    if not isinstance(thresholds, Mapping):
        raise ValueError("rag.baseline 缺少 thresholds")
    _number(thresholds.get("p50_ms"), name="rag.baseline.thresholds.p50_ms")
    for key in ("recall3_drop", "neg_empty_drop"):
        _number(thresholds.get(key), maximum=1, name=f"rag.baseline.thresholds.{key}")
    if not isinstance(measured, Mapping):
        raise ValueError("rag.baseline 缺少 measured")
    _number(measured.get("recall@3"), maximum=1, name="rag.baseline.measured.recall@3")
    _number(
        measured.get("neg_empty"), maximum=1, name="rag.baseline.measured.neg_empty"
    )


def _headline(kind, data, base):
    if kind == "quality":
        current = data["value"]
        reference = base["metrics"]["pass_rate"]["value"]
        label, unit = "通过率", "%"
    else:
        current = data["metrics"]["recall@3"]
        reference = base["measured"]["recall@3"]
        label, unit = "recall@3", "%"
    percentage, direction = _percent_change(current, reference)
    change = (
        "不可比较"
        if percentage is None
        else (
            "改善" if direction == "up" else "退化" if direction == "down" else "持平"
        )
    )
    current_pct = current if kind == "quality" else current * 100
    baseline_pct = reference if kind == "quality" else reference * 100
    if percentage is None:
        text = f"{label} {current_pct:.1f}{unit}（基线 {baseline_pct:.1f}{unit}，不可比较：零分母）"
    else:
        text = f"{label} {current_pct:.1f}{unit}（基线 {baseline_pct:.1f}{unit}，{percentage:+.2f}%/{direction}，{change}）"
    return {
        "current": current,
        "baseline": reference,
        "percentage": percentage,
        "direction": direction,
        "change": change,
        "text": text,
    }


def compare_groups(
    groups: Mapping[str, Mapping],
    *,
    required_groups: Sequence[str],
    baseline_version: str,
    rule_version: str,
    decision: Callable,
):
    """比较显式 required_groups（仅 quality/RAG），由 decision 决定整体结果。"""
    _version("baseline_version", baseline_version)
    _version("rule_version", rule_version)
    if not callable(decision):
        raise ValueError("decision 必须是 callable")
    if (
        isinstance(required_groups, (str, bytes))
        or not isinstance(required_groups, Sequence)
        or not required_groups
    ):
        raise ValueError("required_groups 必须是非空独立序列")
    try:
        unique_groups = set(required_groups)
    except TypeError as exc:
        raise ValueError("required_groups 必须是可哈希组名序列") from exc
    if len(unique_groups) != len(required_groups) or any(
        g not in _GROUP_JUDGES for g in required_groups
    ):
        raise ValueError("required_groups 只能唯一包含 quality/rag")
    if not isinstance(groups, Mapping) or set(groups) != set(required_groups):
        raise ValueError("groups 键集合必须严格等于 required_groups")

    result = {
        "baseline_version": baseline_version,
        "rule_version": rule_version,
        "coverage": {"scope": "quality/RAG", "required_groups": list(required_groups)},
        "groups": {},
        "combination_only": True,
    }
    for kind in required_groups:
        spec = groups[kind]
        if not isinstance(spec, Mapping) or set(spec) != _ALLOWED_SPEC_KEYS:
            raise ValueError(f"{kind} spec 只能包含 data 和 baseline")
        data, base = spec["data"], spec["baseline"]
        if not isinstance(data, Mapping) or not isinstance(base, Mapping):
            raise ValueError(f"{kind} 的 data 和 baseline 必须是 Mapping")
        data, base = copy.deepcopy(data), copy.deepcopy(base)
        if kind == "quality":
            _validate_quality(data, base)
        else:
            _validate_rag(data, base)
        passed, judge_text, judged = _GROUP_JUDGES[kind](data, base)
        headline = _headline(kind, data, base)
        result["groups"][kind] = {
            "coverage": kind,
            "passed": passed,
            "text": f"{judge_text}；{headline['text']}",
            "judge_text": judge_text,
            **{
                k: headline[k]
                for k in ("percentage", "direction", "change", "current", "baseline")
            },
            "data": judged,
        }

    decision_result = decision(copy.deepcopy(result))
    if not isinstance(decision_result, Mapping):
        raise ValueError("decision 必须返回 mapping")
    if set(decision_result) - {"passed", "upgrade", "text", "overall_percentage"}:
        raise ValueError("decision 返回包含多余字段")
    if (
        type(decision_result.get("passed")) is not bool
        or type(decision_result.get("upgrade")) is not bool
        or not isinstance(decision_result.get("text"), str)
    ):
        raise ValueError("decision 必须返回精确的 bool passed/upgrade 与字符串 text")
    if "overall_percentage" in decision_result:
        overall = decision_result["overall_percentage"]
        if type(overall) not in (int, float) or not math.isfinite(overall):
            raise ValueError("overall_percentage 必须是有限数且不能是 bool")
    result.update(decision_result)
    return result

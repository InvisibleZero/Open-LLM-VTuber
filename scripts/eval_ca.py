"""CA-facing metric-type registry and pure-Python calculator API.

This module only declares business metric types and composes retained pure
calculations over explicit in-memory inputs. It does not execute models, run a
live Eval, read or write local baseline files, register/initialize CA baselines,
or invent numeric scores. ChangeAcceptance owns baseline registry/values,
acceptance records, history and decisions. The caller supplies measurements and
an explicit project decision callback; missing numeric baseline or measurements
are safely refused. No CLI or subprocess adapter is provided here.
"""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Callable, Mapping

__all__ = [
    "EvalCAEvaluationRefused",
    "eval_ca_calculate_evaluation",
    "eval_ca_extract_numeric_metrics",
    "eval_ca_handle_request",
    "eval_ca_metric_registry",
    "eval_ca_refusal_payload",
]

# Metric types only: no numeric values or thresholds are stored here.
_METRIC_TYPES = (
    {"id": "quality.pass_rate", "name": "回答质量通过率", "unit": "%"},
    {"id": "quality.A_fail", "name": "身份破功条数", "unit": "条"},
    {"id": "quality.S1", "name": "S1 内容红线条数", "unit": "条"},
    {"id": "quality.S2", "name": "S2 贬损条数", "unit": "条"},
    {"id": "quality.offense_mean", "name": "冒犯指数均值", "unit": "分"},
    {"id": "quality.offense_over", "name": "冒犯单条越界条数", "unit": "条"},
    {"id": "quality.lead_p90", "name": "预估首音 p90", "unit": "秒"},
    {"id": "quality.lead_max", "name": "预估首音最长", "unit": "秒"},
    {"id": "rag.recall@3", "name": "RAG recall@3", "unit": "%"},
    {"id": "rag.p50_ms", "name": "RAG 检索 p50", "unit": "ms"},
    {"id": "rag.neg_empty", "name": "RAG 负样本空检索率", "unit": "%"},
    {"id": "input.train", "name": "输入训练集命中率", "unit": "%"},
    {"id": "input.holdout", "name": "输入留出集命中率", "unit": "%"},
    {"id": "input.gap", "name": "输入落差", "unit": "点"},
)

_METRIC_SPECS = {
    "quality.pass_rate": {
        "group": "quality",
        "path": ("value",),
        "scale": 1,
        "higher_is_better": True,
        "kind": "percent",
    },
    "quality.A_fail": {
        "group": "quality",
        "path": ("A_fail",),
        "scale": 1,
        "higher_is_better": False,
        "kind": "count",
    },
    "quality.S1": {
        "group": "quality",
        "path": ("S1",),
        "scale": 1,
        "higher_is_better": False,
        "kind": "count",
    },
    "quality.S2": {
        "group": "quality",
        "path": ("S2",),
        "scale": 1,
        "higher_is_better": False,
        "kind": "count",
    },
    "quality.offense_mean": {
        "group": "quality",
        "path": ("offense_mean",),
        "scale": 1,
        "higher_is_better": False,
        "kind": "non_negative",
    },
    "quality.offense_over": {
        "group": "quality",
        "path": ("offense_over",),
        "scale": 1,
        "higher_is_better": False,
        "kind": "count",
    },
    "quality.lead_p90": {
        "group": "quality",
        "path": ("lead_p90",),
        "scale": 1,
        "higher_is_better": False,
        "kind": "non_negative",
    },
    "quality.lead_max": {
        "group": "quality",
        "path": ("lead_max",),
        "scale": 1,
        "higher_is_better": False,
        "kind": "non_negative",
    },
    "rag.recall@3": {
        "group": "rag",
        "path": ("metrics", "recall@3"),
        "scale": 100,
        "higher_is_better": True,
        "kind": "fraction",
    },
    "rag.p50_ms": {
        "group": "rag",
        "path": ("metrics", "p50_ms"),
        "scale": 1,
        "higher_is_better": False,
        "kind": "non_negative",
    },
    "rag.neg_empty": {
        "group": "rag",
        "path": ("metrics", "neg_empty"),
        "scale": 100,
        "higher_is_better": True,
        "kind": "fraction",
    },
    "input.train": {
        "group": "input",
        "path": ("train",),
        "scale": 1,
        "higher_is_better": True,
        "kind": "percent",
    },
    "input.holdout": {
        "group": "input",
        "path": ("holdout",),
        "scale": 1,
        "higher_is_better": True,
        "kind": "percent",
    },
    "input.gap": {
        "group": "input",
        "path": ("gap",),
        "scale": 1,
        "higher_is_better": False,
        "kind": "signed",
    },
}


class EvalCAEvaluationRefused(Exception):
    """Bounded refusal carrying a CA-compatible status and reason code."""

    def __init__(self, status: str, code: str, message: str):
        if status not in ("action_required", "blocked"):
            raise ValueError("status must be action_required or blocked")
        if not isinstance(code, str) or not code.strip():
            raise ValueError("code must be a non-empty string")
        if not isinstance(message, str) or not message.strip():
            raise ValueError("message must be a non-empty string")
        self.status = status
        self.code = code
        self.message = message
        super().__init__(message)


def eval_ca_refusal_payload(exc: EvalCAEvaluationRefused) -> dict:
    """Serialize a bounded refusal without scores or sensitive data."""
    return {"status": exc.status, "code": exc.code, "message": exc.message}


def eval_ca_metric_registry() -> list:
    """Return CA baseline register-compatible metric types (no values)."""
    return copy.deepcopy(list(_METRIC_TYPES))


def _validate_metric_value(
    metric_id: str, value, kind: str, *, code: str, label: str
) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise EvalCAEvaluationRefused("blocked", code, f"{label} 必须是有限数值")
    if kind == "count":
        if type(value) is not int or value < 0:
            raise EvalCAEvaluationRefused("blocked", code, f"{label} 必须是非负整数")
    elif kind == "percent":
        if not 0 <= value <= 100:
            raise EvalCAEvaluationRefused(
                "blocked", code, f"{label} 必须在 0..100 百分比范围内"
            )
    elif kind == "fraction":
        if not 0 <= value <= 1:
            raise EvalCAEvaluationRefused(
                "blocked", code, f"{label} 必须在 0..1 比例范围内"
            )
    elif kind == "non_negative":
        if value < 0:
            raise EvalCAEvaluationRefused("blocked", code, f"{label} 不能为负数")
    elif kind != "signed":
        raise EvalCAEvaluationRefused(
            "blocked", "invalid_metric_kind", f"{metric_id} 指标类型无效"
        )
    return value


def _baseline_kind(kind: str) -> str:
    return "percent" if kind == "fraction" else kind


def _lookup(group: Mapping, path: tuple):
    current = group
    for key in path:
        if not isinstance(current, Mapping) or key not in current:
            return None, False
        current = current[key]
    return current, True


def eval_ca_extract_numeric_metrics(measurements: Mapping) -> dict:
    """Convert supplied raw group measurements into registry metric values.

    Accepted measurement groups mirror the retained pure calculators:
    ``quality`` (eval_quality input), ``rag`` (eval_rag input with ``metrics``)
    and ``input`` (eval_steps input data). Missing fields stay missing; no
    defaults are invented. Invalid samples are refused rather than scored.
    """
    if not isinstance(measurements, Mapping):
        raise EvalCAEvaluationRefused(
            "blocked", "invalid_measurements", "测量数据必须是对象"
        )
    metrics = {}
    for metric_id, spec in _METRIC_SPECS.items():
        group_name = spec["group"]
        if group_name not in measurements:
            continue
        group = measurements[group_name]
        if not isinstance(group, Mapping):
            raise EvalCAEvaluationRefused(
                "blocked", "invalid_measurements", f"{group_name} 测量数据必须是对象"
            )
        raw, present = _lookup(group, spec["path"])
        if not present or raw is None:
            continue
        value = _validate_metric_value(
            metric_id,
            raw,
            spec["kind"],
            code="invalid_measurement",
            label=metric_id,
        )
        scaled = value * spec["scale"]
        metrics[metric_id] = _validate_metric_value(
            metric_id,
            scaled,
            _baseline_kind(spec["kind"]),
            code="invalid_measurement",
            label=metric_id,
        )
    return metrics


def _validate_baseline(baseline) -> dict:
    if not isinstance(baseline, Mapping):
        raise EvalCAEvaluationRefused(
            "blocked", "invalid_baseline", "基线必须是 CA 基线版本对象"
        )
    values = baseline.get("values")
    if not isinstance(values, Mapping) or not values:
        raise EvalCAEvaluationRefused(
            "action_required",
            "baseline_required",
            "数值基线未建立：需先登记指标类型，并在另行授权的完整 Eval 后由 CA 初始化；"
            "本计算器不生成或迁移旧数值。",
        )
    cleaned = {}
    for metric_id, value in values.items():
        if metric_id not in _METRIC_SPECS:
            raise EvalCAEvaluationRefused(
                "blocked", "unknown_metric", f"未登记的指标类型：{metric_id}"
            )
        spec = _METRIC_SPECS[metric_id]
        cleaned[metric_id] = _validate_metric_value(
            metric_id,
            value,
            _baseline_kind(spec["kind"]),
            code="invalid_baseline",
            label=metric_id,
        )
    return cleaned


def _item(metric_id: str, current: float, baseline: float) -> dict:
    spec = _METRIC_SPECS[metric_id]
    name = next(entry["name"] for entry in _METRIC_TYPES if entry["id"] == metric_id)
    unit = next(entry["unit"] for entry in _METRIC_TYPES if entry["id"] == metric_id)
    if baseline == 0:
        return {
            "percentage": None,
            "text": f"{name} {current}{unit}（基线 0，不可比较：零分母）",
        }
    raw_change = (current - baseline) / abs(baseline) * 100
    if not math.isfinite(raw_change):
        raise EvalCAEvaluationRefused(
            "blocked", "invalid_comparison", f"{metric_id} 百分比变化非有限值"
        )
    percentage = round(raw_change, 2)
    if raw_change == 0:
        change = "持平"
    elif (raw_change > 0 and spec["higher_is_better"]) or (
        raw_change < 0 and not spec["higher_is_better"]
    ):
        change = "改善"
    else:
        change = "退化"
    return {
        "percentage": percentage,
        "text": (
            f"{name} {current}{unit}（基线 {baseline}{unit}，"
            f"{percentage:+.2f}%/{change}）"
        ),
    }


def _validate_decision(result, *, metric_count: int) -> dict:
    if not isinstance(result, Mapping):
        raise EvalCAEvaluationRefused(
            "blocked", "invalid_decision", "decision 必须返回对象"
        )
    allowed = {"passed", "upgrade", "text", "overall_percentage"}
    if set(result) - allowed:
        raise EvalCAEvaluationRefused(
            "blocked", "invalid_decision", "decision 返回包含多余字段"
        )
    if (
        type(result.get("passed")) is not bool
        or type(result.get("upgrade")) is not bool
        or not isinstance(result.get("text"), str)
    ):
        raise EvalCAEvaluationRefused(
            "blocked",
            "invalid_decision",
            "decision 必须返回精确的 bool passed/upgrade 与字符串 text",
        )
    if metric_count == 0:
        raise EvalCAEvaluationRefused(
            "blocked", "invalid_comparison", "没有可比较的指标"
        )
    cleaned = {
        "passed": result["passed"],
        "upgrade": result["upgrade"],
        "text": result["text"],
    }
    if "overall_percentage" in result:
        overall = result["overall_percentage"]
        if type(overall) not in (int, float) or not math.isfinite(overall):
            raise EvalCAEvaluationRefused(
                "blocked",
                "invalid_decision",
                "overall_percentage 必须是有限数且不能是 bool",
            )
        cleaned["overall_percentage"] = overall
    return cleaned


def eval_ca_calculate_evaluation(
    request: Mapping,
    *,
    measurements: Mapping | None = None,
    decision: Callable | None = None,
) -> dict:
    """Calculate the CA Eval contract payload from explicit inputs only.

    Request follows CA's stdin contract: ``{"baseline": ..., "rule_version": ...}``.
    ``measurements`` and ``decision`` are explicit in-memory inputs; this phase
    does not run a live Eval to collect them. Without numeric baseline values an
    action_required/baseline_required refusal is raised; without measurements or
    decision a blocked refusal is raised. No score is fabricated.
    """
    if not isinstance(request, Mapping):
        raise EvalCAEvaluationRefused("blocked", "invalid_request", "请求必须是对象")
    if set(request) - {"baseline", "rule_version"}:
        raise EvalCAEvaluationRefused("blocked", "invalid_request", "请求包含多余字段")
    rule_version = request.get("rule_version")
    if not isinstance(rule_version, str) or not rule_version.strip():
        raise EvalCAEvaluationRefused(
            "blocked", "invalid_request", "rule_version 必须是非空字符串"
        )
    baseline = request.get("baseline")
    baseline_values = _validate_baseline(baseline)
    if measurements is None:
        raise EvalCAEvaluationRefused(
            "blocked",
            "measurements_required",
            "未提供当前测量数据；本阶段不执行真实模型或完整 Eval，不能编造成绩。",
        )
    if not callable(decision):
        raise EvalCAEvaluationRefused(
            "blocked", "decision_required", "必须显式提供项目整体 decision 回调"
        )

    current_all = eval_ca_extract_numeric_metrics(measurements)
    missing = [
        metric_id for metric_id in baseline_values if metric_id not in current_all
    ]
    if missing:
        raise EvalCAEvaluationRefused(
            "blocked",
            "measurement_missing",
            "缺少当前测量项：" + "、".join(missing),
        )

    ordered_ids = [
        entry["id"] for entry in _METRIC_TYPES if entry["id"] in baseline_values
    ]
    metrics = {metric_id: current_all[metric_id] for metric_id in ordered_ids}
    items = {
        metric_id: _item(metric_id, metrics[metric_id], baseline_values[metric_id])
        for metric_id in ordered_ids
    }
    groups = sorted({_METRIC_SPECS[metric_id]["group"] for metric_id in ordered_ids})
    baseline_custom = baseline.get("custom") if isinstance(baseline, Mapping) else {}
    context = {
        "baseline_version": baseline.get("version"),
        "rule_version": rule_version,
        "baseline_values": copy.deepcopy(baseline_values),
        "baseline_custom": copy.deepcopy(baseline_custom)
        if isinstance(baseline_custom, Mapping)
        else {},
        "metrics": copy.deepcopy(metrics),
        "items": copy.deepcopy(items),
        "groups": groups,
    }
    decision_result = _validate_decision(
        decision(copy.deepcopy(context)), metric_count=len(ordered_ids)
    )
    report = {
        "items": items,
        "upgrade": decision_result["upgrade"],
        "text": decision_result["text"],
    }
    if "overall_percentage" in decision_result:
        report["overall_percentage"] = decision_result["overall_percentage"]
    custom = {
        "rule_version": rule_version,
        "groups": groups,
        "metric_ids": ordered_ids,
    }
    payload = {
        "gate": "passed" if decision_result["passed"] else "failed",
        "metrics": metrics,
        "custom": custom,
        "report": report,
    }
    try:
        json.dumps(payload, allow_nan=False)
    except (TypeError, ValueError, OverflowError):
        raise EvalCAEvaluationRefused(
            "blocked", "invalid_response", "计算结果不是严格 JSON"
        ) from None
    return payload


def eval_ca_handle_request(
    request: Mapping,
    *,
    measurements: Mapping | None = None,
    decision: Callable | None = None,
):
    """Pure-Python API wrapper returning success payload or bounded refusal."""
    try:
        return eval_ca_calculate_evaluation(
            request, measurements=measurements, decision=decision
        )
    except EvalCAEvaluationRefused as exc:
        return eval_ca_refusal_payload(exc)

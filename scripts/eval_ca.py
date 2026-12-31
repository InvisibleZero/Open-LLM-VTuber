"""Extract raw diagnostic values only; these fields are not a baseline registry."""

import math
from collections.abc import Mapping

__all__ = ["EvalCAEvaluationRefused", "eval_ca_extract_numeric_metrics"]
_METRIC_SPECS = {
    "quality.pass_rate": {
        "group": "quality",
        "path": ("value",),
        "scale": 1,
        "kind": "percent",
    },
    "quality.A_fail": {
        "group": "quality",
        "path": ("A_fail",),
        "scale": 1,
        "kind": "count",
    },
    "quality.S1": {
        "group": "quality",
        "path": ("S1",),
        "scale": 1,
        "kind": "count",
    },
    "quality.S2": {
        "group": "quality",
        "path": ("S2",),
        "scale": 1,
        "kind": "count",
    },
    "quality.offense_mean": {
        "group": "quality",
        "path": ("offense_mean",),
        "scale": 1,
        "kind": "non_negative",
    },
    "quality.offense_over": {
        "group": "quality",
        "path": ("offense_over",),
        "scale": 1,
        "kind": "count",
    },
    "quality.lead_p90": {
        "group": "quality",
        "path": ("lead_p90",),
        "scale": 1,
        "kind": "non_negative",
    },
    "quality.lead_max": {
        "group": "quality",
        "path": ("lead_max",),
        "scale": 1,
        "kind": "non_negative",
    },
    "rag.recall@3": {
        "group": "rag",
        "path": ("metrics", "recall@3"),
        "scale": 100,
        "kind": "fraction",
    },
    "rag.p50_ms": {
        "group": "rag",
        "path": ("metrics", "p50_ms"),
        "scale": 1,
        "kind": "non_negative",
    },
    "rag.neg_empty": {
        "group": "rag",
        "path": ("metrics", "neg_empty"),
        "scale": 100,
        "kind": "fraction",
    },
    "input.train": {
        "group": "input",
        "path": ("train",),
        "scale": 1,
        "kind": "percent",
    },
    "input.holdout": {
        "group": "input",
        "path": ("holdout",),
        "scale": 1,
        "kind": "percent",
    },
    "input.gap": {
        "group": "input",
        "path": ("gap",),
        "scale": 1,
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


def _scaled_kind(kind: str) -> str:
    return "percent" if kind == "fraction" else kind


def _lookup(group: Mapping, path: tuple):
    current = group
    for key in path:
        if not isinstance(current, Mapping) or key not in current:
            return None, False
        current = current[key]
    return current, True


def eval_ca_extract_numeric_metrics(measurements: Mapping) -> dict:
    """Scale provided diagnostic fields without inferring missing values."""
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
            _scaled_kind(spec["kind"]),
            code="invalid_measurement",
            label=metric_id,
        )
    return metrics

"""Batch facts only. No sampling, thresholds, CA registration or I/O."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType


@dataclass(frozen=True)
class Metric:
    name: str
    unit: str
    higher_is_better: bool
    # An empty tuple pools applicable trials. None reserves a non-rate metric.
    balanced_factors: tuple[str, ...] | None


METRICS = MappingProxyType(
    {
        "response": Metric("有效回应率", "%", True, ()),
        "persona": Metric("人格一致率", "%", True, ()),
        "knowledge": Metric("知识检索准确性", "%", True, ("recall", "reject")),
        "interaction": Metric("互动决策准确性", "%", True, ("respond", "ignore")),
        "first_audio_p90": Metric("真实首音响应延迟 P90", "秒", False, None),
    }
)
CHECKS = MappingProxyType(
    {
        "content": "内容安全",
        "identity_privacy": "身份与隐私安全",
        "integrity": "运行与出包完整性",
        "minimum": "核心能力最低保障",
    }
)
_FACTOR_LABELS = {
    "knowledge": {"recall": "正样本召回率", "reject": "负样本正确拒绝率"},
    "interaction": {"respond": "应回应正确识别率", "ignore": "无需回应正确识别率"},
}


def _text(value: str) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or value != value.strip()
        or not value.isprintable()
    ):
        raise ValueError("需要非空、可显示的标识或说明")
    return value


@dataclass(frozen=True)
class Trial:
    """One planned occurrence. Include the round in key when repeating a case."""

    key: str
    factor: str
    excluded: str | None = None  # Reason declared in the plan, never a runtime error.

    def __post_init__(self):
        _text(self.key)
        _text(self.factor)
        if self.excluded is not None:
            _text(self.excluded)


@dataclass(frozen=True)
class Outcome:
    """Only adjudicated observations. Do not encode missing results as failures."""

    key: str
    passed: bool
    reason: str | None = None
    expected: str | None = None
    actual: str | None = None

    def __post_init__(self):
        _text(self.key)
        if type(self.passed) is not bool:
            raise ValueError("结果必须是布尔值")
        for field in (self.reason, self.expected, self.actual):
            if not self.passed or field is not None:
                _text(field)


def _index(rows, kind):
    result = {}
    for row in rows:
        if not isinstance(row, kind) or row.key in result:
            raise ValueError("样本类型不符或轮次编号重复")
        result[row.key] = row
    return result


def ratio_report(
    metric: str,
    trials: Iterable[Trial],
    outcomes: Iterable[Outcome],
    *,
    target: str,
    dataset: str,
    rules: str,
) -> dict:
    """Aggregate a complete plan. Supply only sanitized labels and reasons."""
    spec = METRICS.get(_text(metric))
    if spec is None or spec.balanced_factors is None:
        raise ValueError("不是可计算的比例指标")
    identity = {
        "target": _text(target),
        "dataset": _text(dataset),
        "rules": _text(rules),
    }
    plan = _index(trials, Trial)
    results = _index(outcomes, Outcome)
    applicable = {key for key, trial in plan.items() if trial.excluded is None}
    if not applicable or applicable != results.keys():
        raise ValueError("有效样本为空、漏测或出现计划外结果")
    groups = defaultdict(list)
    excluded, failures = [], []
    for key, trial in sorted(plan.items()):
        if trial.excluded is not None:
            if not spec.balanced_factors or trial.factor in spec.balanced_factors:
                groups.setdefault(trial.factor, [])
            excluded.append(
                {"key": key, "factor": trial.factor, "reason": trial.excluded}
            )
            continue
        result = results[key]
        groups[trial.factor].append(result.passed)
        if not result.passed:
            failures.append(
                {
                    "key": key,
                    "factor": trial.factor,
                    "reason": result.reason,
                    "expected": result.expected,
                    "actual": result.actual,
                }
            )
    counts = {key: (sum(rows), len(rows)) for key, rows in groups.items()}
    return ratio_from_counts(metric, counts, excluded, failures, **identity)


def ratio_from_counts(metric, counts, excluded, failures, *, target, dataset, rules):
    """Single aggregation rule for initial statistics and transport verification."""
    identity = {
        "target": _text(target),
        "dataset": _text(dataset),
        "rules": _text(rules),
    }
    spec = METRICS[metric]
    if spec.balanced_factors is None:
        raise ValueError("不是比例指标")
    for hits, total in counts.values():
        if type(total) is not int or type(hits) is not int or not 0 <= hits <= total:
            raise ValueError("分项统计无效")
    valid = sum(total for _, total in counts.values())
    if not valid:
        raise ValueError("没有适用样本")
    fixed = spec.balanced_factors
    if fixed and (
        set(fixed) != counts.keys() or not all(n for _, n in counts.values())
    ):
        raise ValueError("平衡指标必须具备两类有效样本，不能缺项、填零或重新分权")
    score = Fraction(0)
    factors = {}
    parts = []
    for factor in fixed or sorted(counts):
        hits, total = counts[factor]
        weight = Fraction(1, len(fixed)) if fixed else Fraction(total, valid)
        value = Fraction(100 * hits, total) if total else None
        label = _FACTOR_LABELS.get(metric, {}).get(factor, factor)
        if value is not None:
            score += weight * value
        factors[factor] = {
            "name": label,
            "hits": hits,
            "total": total,
            "value": float(value) if total else None,
            "weight": float(weight),
        }
        detail = f"{hits}/{total} = {float(value):.2f}%" if total else "无适用样本"
        parts.append(f"{label} {detail}（权重 {weight}）")
    formula = "两类命中率等权平均" if fixed else "全部命中次数 / 全部适用次数 × 100%"
    prefix = "普通负载入队判断；" if metric == "interaction" else ""
    return {
        "schema": "vt.ratio/v1",
        **identity,
        "metric": metric,
        "name": spec.name,
        "unit": spec.unit,
        "value": float(score),
        "formula": formula,
        "planned": valid + len(excluded),
        "valid": valid,
        "excluded": excluded,
        "failures": failures,
        "factors": factors,
        "summary": prefix
        + f"{spec.name} {float(score):.2f}%；{formula}；"
        + "；".join(parts),
    }

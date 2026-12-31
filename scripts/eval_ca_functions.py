"""CA functions/v1: authorized live measurement and pure comparison."""

import math
from scripts.eval_contract import METRICS

__all__ = ["compare", "measure"]


def measure():
    """Stay inside the original CA call while the development AI scores."""
    from pathlib import Path
    from scripts.eval_handoff import measure as handoff

    config = Path.cwd() / ".change-acceptance/eval/current_ai.json"
    if not config.is_file():
        raise RuntimeError("未配置当前研发 AI 评分上下文；未启动采集")
    return handoff(Path.cwd())


def _facts(side):
    if not isinstance(side, dict) or set(side) != {"metrics", "custom"}:
        raise ValueError("需要已有成绩和测量上下文")
    values, context = side["metrics"], side["custom"]
    if (
        not isinstance(values, dict)
        or not values
        or not isinstance(context, dict)
        or context.get("schema") != "vt.evaluation/v1"
    ):
        raise ValueError("缺少新版测量或上下文")
    indicators = context.get("indicators")
    if not isinstance(indicators, dict):
        raise ValueError("缺少指标明细")
    for key, value in values.items():
        spec = METRICS.get(key)
        if spec is None or spec.balanced_factors is None:
            raise ValueError("指标未知或尚不具备真实测量能力")
        fact = indicators.get(key)
        if (
            type(value) not in (float, int)
            or not 0 <= value <= 100
            or not isinstance(fact, dict)
            or fact.get("schema") != "vt.ratio/v1"
            or fact.get("report_id") != key
            or type(fact.get("value")) not in (int, float)
            or fact["value"] != value
            or fact.get("unit") != spec.unit
            or any(
                not isinstance(fact.get(k), str) or not fact[k].strip()
                for k in ("dataset", "rules", "formula", "target")
            )
        ):
            raise ValueError("分项身份、单位或成绩不一致")
    return values, indicators


def compare(reference, candidate):
    """Compare the paired subset only; factor changes are not separate policy terms."""
    old, a = _facts(reference)
    new, b = _facts(candidate)
    if old.keys() != new.keys():
        raise ValueError("两端指标不匹配")
    changes = {}
    for key, x in old.items():
        y = new[key]
        spec = METRICS[key]
        pct = None
        if any(a[key][k] != b[key][k] for k in ("dataset", "rules", "formula")):
            status, reason = "incomparable", "样本集、规则或统计口径已变更"
        elif x == 0 and y != 0:
            status, reason = "zero_baseline", "基准为零，不能计算相对百分比"
        else:
            status = "comparable"
            pct = (
                0.0
                if x == y
                else (y - x) / abs(x) * 100 * (1 if spec.higher_is_better else -1)
            )
            if not math.isfinite(pct):
                raise ValueError("相对变化超出有限数值范围")
            reason = "改善" if pct > 0 else "退化" if pct < 0 else "持平"
        changes[key] = dict(
            status=status,
            change_pct=pct,
            text=f"{spec.name}：{x}% → {y}%，差 {y - x:+.4g} 个百分点；{reason}",
        )
    return {"metrics": changes}

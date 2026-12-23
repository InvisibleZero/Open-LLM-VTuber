"""只读汇总三条优化诊断经历。"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable

from scripts.optimization_review import optimization_review_run

ROOT = Path(__file__).resolve().parents[1]

PROJECTION_BASELINE: list[dict[str, Any]] = [
    {
        "run_id": "20261221_150115_500f7043",
        "status": "rejected",
        "special_stats": {
            "child_memory_qualified": 2,
            "child_qualified": 2,
            "child_unfounded_fail": 6,
            "memory_gate": "pass",
            "memory_total": 2,
            "parent_memory_qualified": 2,
            "parent_qualified": 2,
            "parent_unfounded_fail": 6,
            "unfounded_gate": "fail",
            "unfounded_total": 6,
        },
    },
    {
        "run_id": "1e92b65e534c40139ae5ff2accfb1b8e",
        "status": "support",
        "parent": {"case3_qualified": 2, "failures": 6},
        "child": {"case3_qualified": 2, "failures": 3},
        "metrics_guide": {
            "case3_qualified": "记忆合格数，满分2；2代表全对",
            "无据failures": "无据失败数，分母为6，越低越好",
        },
        "warnings": ["regression_status_blocked"],
    },
    {
        "run_id": "position_873da7",
        "status": "control_invalid",
        "a_failures": 5,
        "b_failures": 6,
        "a_failure_denominator": 6,
        "b_failure_denominator": 6,
        "memory_qualified": {"A": 2, "B": 2},
        "memory_denominator": 2,
    },
]

NARRATIVES: dict[str, dict[str, str]] = {
    "20261221_150115_500f7043": {
        "intervention": "追加人设事实边界",
        "conclusion_boundary": "本轮无收益",
        "next_step": "不原样重复，回诊断",
    },
    "1e92b65e534c40139ae5ff2accfb1b8e": {
        "intervention": "原问改问",
        "conclusion_boundary": "仅措辞敏感，非模型改善",
        "next_step": "设计主播侧干预",
    },
    "position_873da7": {
        "intervention": "位置实验",
        "conclusion_boundary": "对照无效",
        "next_step": "回查A，不重抽，不改判据",
    },
}


def _diff(expected: Any, actual: Any, path: str = "$") -> list[str]:
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return [f"{path}: 需要 object，实际为 {type(actual).__name__}"]
        errors: list[str] = []
        for key, value in expected.items():
            child = f"{path}.{key}"
            if key not in actual:
                errors.append(f"{child}: 缺少字段")
            else:
                errors.extend(_diff(value, actual[key], child))
        return errors
    if isinstance(expected, list):
        if not isinstance(actual, list):
            return [f"{path}: 需要 array，实际为 {type(actual).__name__}"]
        errors = []
        if len(actual) < len(expected):
            errors.append(
                f"{path}: 长度不足，期望至少 {len(expected)}，实际 {len(actual)}"
            )
        for index, value in enumerate(expected[: len(actual)]):
            errors.extend(_diff(value, actual[index], f"{path}[{index}]"))
        return errors
    if type(expected) is not type(actual):
        return [
            f"{path}: 类型漂移，期望 {type(expected).__name__}，实际 {type(actual).__name__}"
        ]
    if expected != actual:
        return [f"{path}: 值漂移，期望类型 {type(expected).__name__}，实际类型 {type(actual).__name__}"]
    return []


def validate_projection(expected: dict[str, Any], actual: Any) -> list[str]:
    return _diff(expected, actual)


def _project(baseline, actual):
    # 按 baseline 的键裁剪 actual，未核字段不进入结果；列表（如 warnings）经严格校验后整列保留
    if isinstance(baseline, dict):
        return {key: _project(value, actual[key]) for key, value in baseline.items()}
    if isinstance(baseline, list):
        return list(actual)
    return actual


def collect_history(
    fetch: Callable[[Path, str], Any] | None = None,
    root: Path | None = None,
) -> tuple[list[dict[str, Any]], int]:
    fetcher = optimization_review_run if fetch is None else fetch
    base = ROOT if root is None else root
    entries: list[dict[str, Any]] = []
    has_blocked = False

    for baseline in PROJECTION_BASELINE:
        run_id = baseline["run_id"]
        try:
            actual = fetcher(base, run_id)
        except Exception as exc:
            has_blocked = True
            entries.append(
                {
                    "run_id": run_id,
                    "status": "blocked",
                    "reason": f"异常: {type(exc).__name__}",
                }
            )
            continue

        errors = validate_projection(baseline, actual)
        if errors:
            has_blocked = True
            entries.append(
                {
                    "run_id": run_id,
                    "status": "blocked",
                    "reason": "; ".join(errors),
                }
            )
            continue

        entry = _project(baseline, actual)
        entry.update(NARRATIVES[run_id])
        entries.append(entry)

    return entries, 2 if has_blocked else 0


def main() -> int:
    entries, code = collect_history()
    print(json.dumps(entries, ensure_ascii=False, indent=2))
    return code


if __name__ == "__main__":
    sys.exit(main())

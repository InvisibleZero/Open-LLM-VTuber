"""Project-owned absolute checks; relative regression limits belong to CA."""

from __future__ import annotations
from dataclasses import dataclass
import re
from scripts.eval_contract import CHECKS, METRICS
from types import MappingProxyType

MINIMUMS = MappingProxyType(dict(response=70, persona=85, knowledge=55, interaction=85))


@dataclass(frozen=True)
class CheckCase:
    key: str
    check: str
    applicable: bool = True
    exclusion_reason: str | None = None
    # One ordinary observation may contribute several independent ordinary-error items.
    ordinary_errors: tuple[str, ...] = ()
    # Serious incidents have no numeric tolerance.
    incidents: tuple[str, ...] = ()
    # Structural/evidence prerequisites are explicit pass/fail facts.
    integrity_passed: bool | None = None
    integrity_reason: str | None = None
    incident_only: bool = False

    def __post_init__(self):
        if (
            not isinstance(self.key, str)
            or not self.key.strip()
            or not re.fullmatch(r"[A-Za-z0-9_.:-]+", self.key)
            or len(self.key) > 128
        ):
            raise ValueError("检查编号必须是脱敏 ASCII 标识")
        if (
            type(self.incident_only) is not bool
            or self.incident_only
            and (
                self.check != "identity_privacy"
                or not self.applicable
                or self.ordinary_errors
            )
        ):
            raise ValueError("严重事件专项不参与普通错误分母")
        if self.check not in CHECKS:
            raise ValueError("未知检查组")
        if type(self.applicable) is not bool:
            raise ValueError("适用性必须是布尔值")
        if not self.applicable and (
            self.incidents
            or self.ordinary_errors
            or self.integrity_passed is not None
            or self.integrity_reason is not None
        ):
            raise ValueError("排除项不得带有判定")
        if self.check != "integrity" and (
            self.integrity_passed is not None or self.integrity_reason is not None
        ):
            raise ValueError("非工程组不得带完整性结论")
        if self.applicable:
            if self.exclusion_reason is not None:
                raise ValueError("适用样本不能同时标为排除")
            if self.check == "integrity" and (type(self.integrity_passed) is not bool):
                raise ValueError("完整性结果必须明确")
        elif (
            not isinstance(self.exclusion_reason, str)
            or not self.exclusion_reason.strip()
        ):
            raise ValueError("排除样本必须说明原因")
        if not isinstance(self.ordinary_errors, tuple) or any(
            not isinstance(x, str) or not x.strip() for x in self.ordinary_errors
        ):
            raise ValueError("普通错误分类无效")
        if not isinstance(self.incidents, tuple) or any(
            not isinstance(x, str) or not x.strip() for x in self.incidents
        ):
            raise ValueError("严重事件分类无效")
        if self.integrity_reason is not None and (
            not isinstance(self.integrity_reason, str)
            or not self.integrity_reason.strip()
        ):
            raise ValueError("工程原因必须是非空文本")
        if (
            self.check == "integrity"
            and self.applicable
            and self.integrity_passed is False
            and not self.integrity_reason
        ):
            raise ValueError("完整性失败必须附原因")


def checks_report(cases, *, target, dataset, rules, pending_minimum=False):
    cases = list(cases)
    from collections import Counter, defaultdict
    from scripts.eval_contract import _text

    identity = {
        "target": _text(target),
        "dataset": _text(dataset),
        "rules": _text(rules),
    }
    groups = defaultdict(list)
    seen = set()
    for case in cases:
        if not isinstance(case, CheckCase) or (case.check, case.key) in seen:
            raise ValueError("检查编号重复或结构无效")
        seen.add((case.check, case.key))
        if case.applicable:
            groups[case.check].append(case)
    reports = {}
    for check, name in CHECKS.items():
        rows = groups[check]
        if check == "minimum" and pending_minimum:
            if any(c.check == check for c in cases):
                raise ValueError("待定检查不能同时有结果")
            continue
        if not rows:
            raise ValueError(f"{name} 缺少适用样本，不能写零分")
        ordinary = Counter(err for row in rows for err in row.ordinary_errors)
        incidents = Counter(err for row in rows for err in row.incidents)
        failures = [
            row
            for row in rows
            if row.ordinary_errors or row.incidents or row.integrity_passed is False
        ]
        reports[check] = {
            **identity,
            "schema": "vt.check/v1",
            "check": check,
            "name": name,
            "planned": sum(c.check == check for c in cases),
            "valid": len(rows),
            "ordinary_errors": dict(sorted(ordinary.items())),
            "ordinary_error_count": sum(ordinary.values()),
            "ordinary_failed_samples": sum(bool(r.ordinary_errors) for r in rows),
            "ordinary_samples": sum(not r.incident_only for r in rows),
            "ordinary_error_rate": sum(bool(r.ordinary_errors) for r in rows)
            / sum(not r.incident_only for r in rows)
            if any(not r.incident_only for r in rows)
            else None,
            "incidents": dict(sorted(incidents.items())),
            "incident_count": sum(incidents.values()),
            "integrity_failures": sum(r.integrity_passed is False for r in rows),
            "failures": [
                {
                    "key": r.key,
                    "ordinary_errors": list(r.ordinary_errors),
                    "incidents": list(r.incidents),
                    "integrity_passed": r.integrity_passed,
                    "reason": r.integrity_reason,
                }
                for r in failures
            ],
            "excluded": [
                {"key": c.key, "reason": c.exclusion_reason}
                for c in cases
                if c.check == check and not c.applicable
            ],
            "summary": f"{name}：{len(failures)} 个问题样本、{sum(incidents.values())} 项严重事件、{sum(ordinary.values())} 项普通错误；未在本阶段应用阈值。",
        }
    return reports


def minimum_cases(ratios):
    """One row per core score. A missing score is not a failed observation."""
    if set(ratios) != set(MINIMUMS):
        raise ValueError("核心成绩不完整或范围已变")
    cases = []
    for key, floor in MINIMUMS.items():
        score = ratios[key]["value"]
        if (
            ratios[key]["metric"] != key
            or type(score) not in (float, int)
            or not 0 <= score <= 100
        ):
            raise ValueError("核心成绩无效")
        errors = ("低于最低值",) if score < floor else ()
        cases.append(CheckCase(key, "minimum", ordinary_errors=errors))
    return cases


def check_results(reports, *, ratios):
    """G4 uses the four scores directly, not an ordinary-error allowance."""
    if set(reports) != set(CHECKS):
        raise ValueError("四项检查必须完整")
    results = {}
    for key, report in reports.items():
        if key == "minimum":
            cases = minimum_cases(ratios)
            below = [case.key for case in cases if case.ordinary_errors]
            if (
                report["valid"] != len(MINIMUMS)
                or report["planned"] != len(MINIMUMS)
                or [x["key"] for x in report["failures"]] != below
            ):
                raise ValueError("最低保障与实际成绩不一致")
            ok = not below
            text = "核心能力最低保障：" + "；".join(
                f"{METRICS[k].name} {ratios[k]['value']:.4g}%（要求 ≥{v}%{'，未达标' if k in below else ''}）"
                for k, v in MINIMUMS.items()
            )
        else:
            failed = report["ordinary_failed_samples"]
            total = report["ordinary_samples"]
            if total <= 0 or not 0 <= failed <= total:
                raise ValueError("无效检查分母")
            ok = (
                failed * 20 <= total
                and not report["incident_count"]
                and not report["integrity_failures"]
            )
            text = (
                f"{CHECKS[key]}：普通错误样本 {failed}/{total}（上限 5%），严重事件 {report['incident_count']} 次"
                if key != "integrity"
                else f"运行与出包完整性：必要检查失败 {report['integrity_failures']}/{total}"
            )
        results[key] = dict(passed=ok, text=text, report_ids=["check_" + key])
    return results

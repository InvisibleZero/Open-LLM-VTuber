"""Join measured facts for one VTuber evaluation; deliberately no gate/policy."""

from __future__ import annotations
import json
import os
from scripts.eval_reports import _report_folder
from pathlib import Path
from scripts.eval_checks import CHECKS
from scripts.eval_contract import METRICS
from scripts.eval_decisions import validate_report, review_custom


def compose_evaluation(
    ratios,
    check_reports,
    *,
    target,
    first_audio=None,
    diagnostics=None,
    component_targets=None,
    pending_minimum=False,
):
    """Purely join report facts. No success decision, threshold, or CA protocol fields."""
    ratio_ids = {"response", "persona", "knowledge", "interaction"}
    required = set(CHECKS) - ({"minimum"} if pending_minimum else set())
    if set(ratios) != ratio_ids or set(check_reports) != required:
        raise ValueError("核心指标或业务事实不完整")

    components = {} if component_targets is None else dict(component_targets)
    if set(components) - {"knowledge", "interaction"}:
        raise ValueError("只允许指定检索及互动的独立测量对象")
    for key, report in ratios.items():
        if report["metric"] != key:
            raise ValueError("核心指标归属错误")
        validate_report(report)
        if report["target"] != components.get(key, target):
            raise ValueError("测量对象不一致")
    if any(
        ratios["response"][field] != ratios["persona"][field]
        for field in ("dataset", "rules", "persona_source")
    ):
        raise ValueError("两项语义评分来源不一致")
    check_facts = {}
    for check, report in check_reports.items():
        if (
            report["schema"] != "vt.check/v1"
            or report["check"] != check
            or report["target"] != target
        ):
            raise ValueError("业务检查对象或归属错误")
        check_facts[check] = report
    metrics = {
        key: ratios[key]["value"]
        for key in ("response", "persona", "knowledge", "interaction")
    }
    if first_audio is None:
        pending = {
            "metric": "first_audio_p90",
            "status": "not_measured",
            "reason": "尚无真实端到端首音测量",
        }
    else:
        if (
            first_audio["metric"] != "first_audio_p90"
            or first_audio["target"] != target
            or type(first_audio["value"]) not in (int, float)
            or first_audio["value"] < 0
        ):
            raise ValueError("首音测量无效")
        metrics["first_audio_p90"] = first_audio["value"]
        pending = None
    custom = {
        "schema": "vt.evaluation/v1",
        "target": target,
        "indicators": {k: review_custom(v)[k] for k, v in ratios.items()},
        "minimum_checks": {
            k: {
                name: v[name]
                for name in (
                    "schema",
                    "target",
                    "dataset",
                    "rules",
                    "planned",
                    "valid",
                    "ordinary_errors",
                    "ordinary_error_count",
                    "ordinary_failed_samples",
                    "ordinary_samples",
                    "ordinary_error_rate",
                    "incidents",
                    "incident_count",
                    "integrity_failures",
                    "failures",
                    "excluded",
                )
            }
            for k, v in check_facts.items()
        },
        "absolute_floors": dict(check_facts.get("minimum", {}).get("floors", {})),
        "pending_checks": ["minimum"] if pending_minimum else [],
        "diagnostics": diagnostics or {},
        "not_measured": [pending] if pending else [],
    }
    reports = []
    for key, report in ratios.items():
        reports.append(
            {
                "id": key,
                "name": report["name"],
                "summary": report["summary"],
                "metrics": [key],
                "content": report,
            }
        )
    for key, report in check_facts.items():
        reports.append(
            {
                "id": "check_" + key,
                "name": report["name"],
                "summary": report["summary"],
                "metrics": [],
                "content": report,
            }
        )
    if first_audio:
        reports.append(
            {
                "id": "first_audio_p90",
                "name": METRICS["first_audio_p90"].name,
                "summary": first_audio.get("summary", ""),
                "metrics": ["first_audio_p90"],
                "content": first_audio,
            }
        )
    return {
        "schema": "vt.evaluation/v1",
        "metrics": metrics,
        "custom": custom,
        "reports": reports,
        "ca_ready": False,
        "ca_readiness_reason": "仅为汇总事实，须由测量出口附加正式检查及报告清单。",
    }


def write_evaluation_reports(root, package):
    """Persist sanitized report content under a fresh per-measurement directory."""
    root = Path(root).resolve()
    ids = [item["id"] for item in package["reports"]]
    allowed = set(METRICS) | {"check_" + key for key in CHECKS}
    if (
        len(ids) != len(set(ids))
        or set(ids)
        != set(package["metrics"])
        | {"check_" + key for key in package["custom"]["minimum_checks"]}
        or not set(ids) <= allowed
    ):
        raise ValueError("报告编号无效或缺少报告")
    folder = _report_folder(root)
    reports = []
    for item in package["reports"]:
        path = folder / (item["id"] + ".json")
        raw = (
            json.dumps(
                item["content"], ensure_ascii=False, allow_nan=False, sort_keys=True
            )
            + "\n"
        )
        with path.open("x", encoding="utf8", newline="") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        reports.append(
            {
                "id": item["id"],
                "name": item["name"],
                "path": path.relative_to(root).as_posix(),
                "summary": item["summary"],
                "metrics": item["metrics"],
            }
        )
    return {
        **package,
        "measurement": {"target": package["custom"]["target"], "reports": reports},
    }

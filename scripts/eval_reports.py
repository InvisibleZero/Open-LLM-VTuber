"""Produce per-run VT reports. CA owns retention, references and adoption."""

import json
import math
import stat
import tempfile
from pathlib import Path

NAMES = dict(
    quality="回答质量",
    rag="检索",
    input="输入判据",
    pack="拼装结构",
    bundle="出包回归",
    inject="注入回归",
)


def _report_folder(root):
    directory = root
    for part in ("logs", "probe", "ca"):
        directory /= part
        directory.mkdir(exist_ok=True)
        info = directory.lstat()
        if (
            not stat.S_ISDIR(info.st_mode)
            or getattr(info, "st_file_attributes", 0)
            & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise ValueError("unsafe report directory")
    return Path(tempfile.mkdtemp(dir=directory, prefix="measurement_"))


def build_measurement(
    root, bundle_id, fingerprint, measurements, *, metrics, group_results
):
    root = Path(root)
    folder = _report_folder(root)
    reports = []
    for group, name in NAMES.items():
        passed = group_results[group]
        values = {k: v for k, v in metrics.items() if k.startswith(group + ".")}
        sample = measurements[group]
        detail = {}
        if group == "quality":
            detail = {
                k: sample[k]
                for k in (
                    "runs",
                    "total",
                    "failed_ids",
                    "cons_hard",
                    "errors",
                    "segment_approximate",
                )
            }
            detail["live_quality"] = {
                k: sample["live_quality"][k] for k in ("seed", "question_digest")
            }
        elif group in ("pack", "bundle", "inject"):
            detail["code"] = sample["code"]
            keys = {
                "pack": ("blocked", "codes", "warns"),
                "bundle": ("passed", "failed"),
                "inject": ("obey", "leak", "false_positive", "服从", "泄漏", "误拦"),
            }[group]
            detail.update({k: sample["data"][k] for k in keys if k in sample["data"]})
        report = {
            "bundle": bundle_id,
            "fingerprint": fingerprint,
            "group": group,
            "passed": passed,
            "values": values,
            "details": detail,
        }
        path = folder / (group + ".json")
        with path.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, allow_nan=False)
        summary = "，".join(
            f"{key}={value}" for key, value in (values or detail).items()
        )
        reports.append(
            {
                "id": group,
                "name": name,
                "metrics": list(values),
                "path": path.relative_to(root).as_posix(),
                "summary": f"{name}：{'通过' if passed else '未通过'}；{summary}",
            }
        )
    return {"target": f"{bundle_id}:{fingerprint}", "reports": reports}


def decision_outputs(root, measurements):
    """M3/M4 fragments for the future CA adapter. Never infer a gate from a score."""
    from scripts.eval_decisions import review_custom, validate_report

    root = Path(root)
    groups = {"rag": "knowledge", "input": "interaction"}
    metrics, custom, reports = {}, {}, []
    for group, metric in groups.items():
        report = measurements[group]["report"]
        if report["metric"] != metric or report["schema"] != "vt.ratio/v1":
            raise ValueError("报告归属不一致")
        validate_report(report)
        if group == "input":
            sample = measurements[group]
            if any(
                type(sample[k]) not in (float, int) or not 0 <= sample[k] <= 100
                for k in ("train", "holdout", "gap")
            ) or sample["gap"] != max(0.0, sample["train"] - sample["holdout"]):
                raise ValueError("泛化退化值无效")
            if measurements[group]["holdout"] != report["value"]:
                raise ValueError("留出集成绩与报告不一致")
        else:
            latency = measurements[group]["metrics"]["p50_ms"]
            if (
                type(latency) not in (float, int)
                or not math.isfinite(latency)
                or latency < 0
            ):
                raise ValueError("检索耗时无效")
            for key, factor in [("recall@3", "recall"), ("neg_empty", "reject")]:
                part = report["factors"][factor]
                if measurements[group]["metrics"][key] != part["hits"] / part["total"]:
                    raise ValueError("检索诊断与报告不一致")
        metrics[metric] = report["value"]
        custom.update(review_custom(report))
    folder = _report_folder(Path(root))
    for group, metric in groups.items():
        sample = measurements[group]
        report = sample["report"]
        path = folder / (metric + ".json")
        diagnostics = (
            {"p50_ms": sample["metrics"]["p50_ms"]}
            if group == "rag"
            else {
                "development": sample["train"],
                "holdout": sample["holdout"],
                "generalization_drop_pp": sample["gap"],
            }
        )
        with path.open("x", encoding="utf8") as stream:
            json.dump(
                {**report, "diagnostics": diagnostics},
                stream,
                ensure_ascii=False,
                allow_nan=False,
            )
        reports.append(
            dict(
                id=metric,
                name=report["name"],
                path=path.relative_to(root).as_posix(),
                summary=report["summary"],
                metrics=[metric],
            )
        )
    return {"metrics": metrics, "custom": custom, "reports": reports}


def attach_check_outputs(metrics, custom, check_reports):
    """Attach fact-only G1-G4 reports without adding scores or policy decisions."""
    from scripts.eval_checks import CHECKS

    if set(check_reports) != set(CHECKS):
        raise ValueError("四项检查必须完整")
    check_data = {}
    for check, name in CHECKS.items():
        report = check_reports[check]
        if (
            report["check"] != check
            or report["name"] != name
            or "passed" in report
            or "gate" in report
        ):
            raise ValueError("检查报告字段或归属无效")
        check_data[check] = {
            k: report[k]
            for k in (
                "name",
                "planned",
                "valid",
                "ordinary_errors",
                "ordinary_error_count",
                "ordinary_error_rate",
                "incidents",
                "incident_count",
                "integrity_failures",
                "failures",
                "excluded",
                "target",
                "dataset",
                "rules",
            )
        }
    return (
        metrics,
        {**custom, "minimum_checks": check_data},
        [
            {
                "id": "check_" + check,
                "name": report["name"],
                "summary": report["summary"],
                "details": report,
            }
            for check, report in check_reports.items()
        ],
    )


def write_check_outputs(root, check_reports):
    from scripts.eval_checks import CHECKS

    if set(check_reports) != set(CHECKS):
        raise ValueError("四项检查必须完整")
    import tempfile
    import stat

    base = Path(root).resolve() / "logs" / "probe"
    for part in (Path(root).resolve() / "logs", base):
        part.mkdir(exist_ok=True)
        info = part.lstat()
        if not stat.S_ISDIR(info.st_mode) or getattr(
            info, "st_file_attributes", 0
        ) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400):
            raise ValueError("报告目录不安全")
    folder = Path(tempfile.mkdtemp(prefix="checks_", dir=base))
    result = {}
    for key, report in check_reports.items():
        if report["check"] != key:
            raise ValueError("检查报告归属错误")
        path = folder / (key + ".json")
        with path.open("x", encoding="utf8") as stream:
            json.dump(report, stream, ensure_ascii=False, allow_nan=False)
        result[key] = {**report, "path": path.relative_to(root).as_posix()}
    return result

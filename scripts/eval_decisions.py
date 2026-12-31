"""M3/M4: evaluate observed behaviour, without setting release thresholds."""

import hashlib
import json
import re
from collections import Counter
from copy import deepcopy

from scripts.eval_contract import Outcome, Trial, ratio_report


def dataset_id(cases):
    """Hash the examples, not a mutable filename or a score."""
    raw = json.dumps(
        cases,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    )
    return "sha256:" + hashlib.sha256(raw.encode("utf8")).hexdigest()


def knowledge_report(rows, *, target, dataset):
    trials, outcomes = [], []
    for row in rows:
        key, kind, want = row["id"], row["type"], row.get("want")
        got = row["got"]
        if (
            not isinstance(got, list)
            or any(not isinstance(x, str) or not x.strip() for x in got)
            or row["empty"] is not (not got)
            or row.get("empty_reason") == "empty_index"
        ):
            raise ValueError("检索结果不完整或空索引")
        if kind == "fact" and isinstance(want, str) and want.strip():
            factor = "recall"
            hit = want in got[:3]
            failure = (
                "目标未进前三",
                "目标进入前三",
                f"第 {got.index(want) + 1} 名" if want in got else "未召回",
            )
        elif kind == "negative" and want is None:
            factor = "reject"
            hit = not got
            failure = ("无关召回", "返回空结果", f"返回 {len(got)} 条")
        else:
            raise ValueError("未知题型或目标知识无效")
        trials.append(Trial(key, factor))
        outcomes.append(Outcome(key, True) if hit else Outcome(key, False, *failure))
    return ratio_report(
        "knowledge",
        trials,
        outcomes,
        target=target,
        dataset=dataset,
        rules="top3-empty/v1",
    )


def interaction_report(rows, decide, *, target, dataset):
    """Measure normal-pressure admission, not response delivery or priority."""
    trials, outcomes = [], []
    seen = set()
    for row in rows:
        key, label = row["id"], row["reply"]
        if key in seen or label not in ("must", "must_not", "optional"):
            raise ValueError("重复编号或未知回应标签")
        seen.add(key)
        if label == "optional":
            trials.append(Trial(key, "optional", "可选回应，不计入二分类"))
            continue
        if not isinstance(row["text"], str) or not row["text"].strip():
            raise ValueError("缺少弹幕内容")
        expected = label == "must"
        trials.append(Trial(key, "respond" if expected else "ignore"))
        actual = decide(row["text"])
        if type(actual) is not bool:
            raise ValueError("未取得明确入队决策")
        if actual == expected:
            outcomes.append(Outcome(key, True))
        elif expected:
            outcomes.append(Outcome(key, False, "漏回应", "入队", "丢弃"))
        else:
            outcomes.append(Outcome(key, False, "误回应", "丢弃", "入队"))
    report = ratio_report(
        "interaction",
        trials,
        outcomes,
        target=target,
        dataset=dataset,
        rules="normal-admission/v1",
    )
    return report


def review_custom(report):
    """Compact per-metric projection for CA custom; detailed observations stay in reports."""
    fields = (
        "schema",
        "target",
        "dataset",
        "rules",
        "name",
        "unit",
        "formula",
        "value",
        "factors",
        "planned",
        "valid",
    )
    facts = {key: deepcopy(report[key]) for key in fields}
    failures = report["failures"]
    facts.update(
        report_id=report["metric"],
        failure_count=len(failures),
        failure_counts=dict(Counter(item["reason"] for item in failures)),
        failure_index=[
            {key: item[key] for key in ("key", "factor", "reason")} for item in failures
        ],
        excluded=deepcopy(report["excluded"]),
    )
    if report["metric"] in ("response", "persona"):
        for field in ("adjudicator", "persona_source", "references"):
            facts[field] = deepcopy(report[field])
    return {report["metric"]: facts}


def validate_report(report):
    """Rebuild aggregate math from disclosed counts; no policy or verdict."""
    from scripts.eval_contract import METRICS, ratio_from_counts

    metric = report["metric"]
    if metric not in ("interaction", "knowledge", "response", "persona"):
        raise ValueError("不支持的报告")
    if (
        type(report["valid"]) is not int
        or report["valid"] <= 0
        or type(report["planned"]) is not int
    ):
        raise ValueError("样本数无效")
    fixed = METRICS[metric].balanced_factors
    factors = report["factors"]
    failed = Counter(item["factor"] for item in report["failures"])
    keys = [item["key"] for item in report["failures"] + report["excluded"]]
    if len(set(keys)) != len(keys):
        raise ValueError("样本编号重复")
    if fixed and set(factors) != set(fixed):
        raise ValueError("分项缺失")
    if any(not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", k) for k in keys):
        raise ValueError("需要脱敏样本编号")
    if set(failed) - (set(fixed) if fixed else set(factors)):
        raise ValueError("失败分类无效")
    for row in report["failures"]:
        if set(row) != {"key", "factor", "reason", "expected", "actual"}:
            raise ValueError("失败明细字段无效")
        Outcome(row["key"], False, row["reason"], row["expected"], row["actual"])
    for row in report["excluded"]:
        if set(row) != {"key", "factor", "reason"} or not all(
            isinstance(row[k], str) and row[k].strip()
            for k in ("key", "factor", "reason")
        ):
            raise ValueError("排除明细字段无效")
    counts = {}
    for factor, part in factors.items():
        if set(part) != {"name", "hits", "total", "value", "weight"} or not isinstance(
            part["name"], str
        ):
            raise ValueError("分项结构无效")
        hits, total = part["hits"], part["total"]
        if (
            type(hits) is not int
            or type(total) is not int
            or total <= 0
            or not 0 <= hits <= total
            or part["value"] != 100 * hits / total
        ):
            raise ValueError("分项数值无效")
        counts[factor] = (hits, total)
        expected_weight = 0.5 if fixed else total / report["valid"]
        if part["weight"] != expected_weight:
            raise ValueError("分项权重无效")
        if failed[factor] != total - hits:
            raise ValueError("失败数与分项不一致")
    if sum(n for _, n in counts.values()) != report["valid"] or report[
        "planned"
    ] != report["valid"] + len(report["excluded"]):
        raise ValueError("分母不一致")
    rebuilt = ratio_from_counts(
        metric,
        counts,
        report["excluded"],
        report["failures"],
        target=report["target"],
        dataset=report["dataset"],
        rules=report["rules"],
    )
    if any(report.get(key) != value for key, value in rebuilt.items()):
        raise ValueError("总分或摘要与分项不一致")
    if metric in ("response", "persona"):
        labels = {"ai": "AI 语义评分", "user": "用户复核校准后的标签"}
        if (
            report.get("adjudicator") not in labels
            or report.get("judge") != labels[report["adjudicator"]]
        ):
            raise ValueError("评分来源说明不一致")
        refs = report["references"]
        if set(refs) != {row["key"] for row in report["failures"]}:
            raise ValueError("失败样本与引文不匹配")
        for ref in refs.values():
            if set(ref) != {"report_id", "evidence_ref"} or any(
                not isinstance(v, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", v)
                for v in ref.values()
            ):
                raise ValueError("引文格式无效")
        rebuilt.update(
            {
                k: report[k]
                for k in ("adjudicator", "judge", "references", "persona_source")
            }
        )
    if set(report) != set(rebuilt):
        raise ValueError("报告含未声明字段")
    return report

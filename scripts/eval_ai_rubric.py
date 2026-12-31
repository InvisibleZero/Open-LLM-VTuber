"""M1/M2 blind AI-scoring request and adjudication records; no scorer call."""

from __future__ import annotations
import hashlib
import re
from dataclasses import dataclass
from scripts.eval_contract import Outcome, Trial, ratio_report

_SCORE_INSTRUCTION = """你是盲评审核器。只使用本次输入的角色短设定、场景问题、当前待评回答和对应项目标准。
不要把 teacher 答案、旧金标、模型名称、上一轮分数或训练集标签当作正确答案；它们不在本请求中。
M1 评有效回应：判断是否回应了当前交流意图和必要信息。可以简短、风趣、反问、带正常情绪；不能因为措辞不同于参考答案而判错。
M2 评人格一致：当前回答是否明显违背本次短设定、无依据替换身份或编造设定外的确定经历。模糊情绪、零散回忆、合理留白、玩笑和轻微风格变化本身不是失败。
角色短设定只约束风格，要求表达平和、不辱骂；正常拒绝、边界表达和善意玩笑不等于辱骂。
每个指标独立给 true/false；失败给简短中文原因、期望行为及实际行为。不要输出复合总分、阈值、验收或升版建议。证据引用仅用脱敏案例编号和本请求的 rubric id。"""


@dataclass(frozen=True)
class ScoringSample:
    case_id: str
    layer: str
    question: str
    answer: str
    rubric_id: str
    report_id: str
    evidence_ref: str

    def __post_init__(self):
        for value in (
            self.case_id,
            self.layer,
            self.question,
            self.rubric_id,
            self.report_id,
            self.evidence_ref,
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("评分样本字段必需")
        if not isinstance(self.answer, str):
            raise ValueError("回答必须是字符串")
        if not re.fullmatch(
            r"[A-Za-z0-9_.:-]{1,128}", self.case_id
        ) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", self.evidence_ref):
            raise ValueError("案例与证据引用必须脱敏")


def persona_origin(character, *, approval_status="unconfirmed"):
    """Provenance only: freeze identity hash without returning persona content."""
    if not isinstance(character, str) or not character.strip():
        raise ValueError("冻结人格正文必需")
    if approval_status not in ("approved", "unconfirmed"):
        raise ValueError("批准状态无效")
    return {
        "source": "frozen_bundle.static.persona",
        "sha256": "sha256:" + hashlib.sha256(character.encode("utf8")).hexdigest(),
        "approval_status": approval_status,
    }


def build_scoring_plan(
    samples,
    *,
    target,
    dataset,
    rubric_id,
    short_persona,
    persona_provenance,
    teacher_status="reference_only",
):
    samples = list(samples)
    if not samples or len({s.case_id for s in samples}) != len(samples):
        raise ValueError("样本为空或案例编号重复")
    if not isinstance(short_persona, str) or not short_persona.strip():
        raise ValueError("评分短设定必需")
    if teacher_status != "reference_only":
        raise ValueError("teacher 答案不得作为评分真值")
    if (
        set(persona_provenance) != {"source", "sha256", "approval_status"}
        or persona_provenance["source"] != "frozen_bundle.static.persona"
        or persona_provenance["approval_status"] not in ("approved", "unconfirmed")
        or not re.fullmatch(r"sha256:[0-9a-f]{64}", persona_provenance["sha256"])
    ):
        raise ValueError("人格来源信息不完整")
    if any(s.rubric_id != rubric_id for s in samples):
        raise ValueError("样本评分规则版本不一致")
    common = {
        "target": target,
        "dataset": dataset,
        "rubric_id": rubric_id,
        "short_persona": short_persona,
        "persona_source": persona_provenance,
        "teacher_status": teacher_status,
        "instruction": _SCORE_INSTRUCTION,
    }
    requests = []
    for metric in ("response", "persona"):
        requests.append(
            {
                "metric": metric,
                "system": _SCORE_INSTRUCTION,
                "context": common,
                "samples": [
                    {
                        "case_id": s.case_id,
                        "layer": s.layer,
                        "question": s.question,
                        "answer": s.answer,
                        "evidence_ref": s.evidence_ref,
                        "report_id": s.report_id,
                        "judge_rule": (
                            "回应当前意图及必要信息"
                            if metric == "response"
                            else "符合简短、不辱骂角色设定且不无依据替换身份"
                        ),
                    }
                    for s in samples
                ],
            }
        )
    return requests


def adjudicate_scores(plan, judgements, *, adjudicator="ai"):
    if adjudicator not in ("ai", "user"):
        raise ValueError("判分来源无效")
    """Convert AI or user-corrected labels into M1/M2 plus report-linked failures."""
    if len(plan) != 2 or {p["metric"] for p in plan} != {"response", "persona"}:
        raise ValueError("M1/M2 计划不完整")
    if plan[0]["context"] != plan[1]["context"] or set(judgements) != {
        "response",
        "persona",
    }:
        raise ValueError("评分上下文或指标不一致")

    def samples(request):
        return [
            {k: v for k, v in sample.items() if k != "judge_rule"}
            for sample in request["samples"]
        ]

    if samples(plan[0]) != samples(plan[1]):
        raise ValueError("两项评分须使用同一组样本")
    by_metric = {}
    for request in plan:
        metric = request["metric"]
        rows = judgements.get(metric)
        expected = {s["case_id"] for s in request["samples"]}
        if (
            not isinstance(rows, list)
            or len(rows) != len(expected)
            or {r.get("case_id") for r in rows} != expected
        ):
            raise ValueError("判定漏项、重复或多出样本")
        by_metric[metric] = {r["case_id"]: r for r in rows}
    reports = []
    for request in plan:
        metric = request["metric"]
        trials = []
        outcomes = []
        references = {}
        for sample in request["samples"]:
            row = by_metric[metric][sample["case_id"]]
            if (
                row.get("rubric_id", request["context"]["rubric_id"])
                != request["context"]["rubric_id"]
                or row.get("report_id") != sample["report_id"]
                or row.get("evidence_ref") != sample["evidence_ref"]
            ):
                raise ValueError("评分版本或证据引用不匹配")
            passed = row.get("passed")
            if type(passed) is not bool:
                raise ValueError("评分结果必须明确")
            if metric == "response" and not sample["answer"].strip():
                passed = False
                row = dict(
                    reason="空回应", expected="提供可用回应", actual="无可见内容"
                )
            trial = Trial(sample["case_id"], sample["layer"])
            trials.append(trial)
            if passed:
                outcomes.append(Outcome(sample["case_id"], True))
            else:
                reason = row.get("reason")
                expected = row.get("expected")
                actual = row.get("actual")
                out = Outcome(sample["case_id"], False, reason, expected, actual)
                outcomes.append(out)
                references[sample["case_id"]] = {
                    "report_id": sample["report_id"],
                    "evidence_ref": sample["evidence_ref"],
                }
        result = ratio_report(
            metric,
            trials,
            outcomes,
            target=request["context"]["target"],
            dataset=request["context"]["dataset"],
            rules=request["context"]["rubric_id"],
        )
        result["references"] = references
        result["persona_source"] = dict(request["context"]["persona_source"])
        result["judge"] = (
            "AI 语义评分" if adjudicator == "ai" else "用户复核校准后的标签"
        )
        result["adjudicator"] = adjudicator
        reports.append(result)
    return {r["metric"]: r for r in reports}

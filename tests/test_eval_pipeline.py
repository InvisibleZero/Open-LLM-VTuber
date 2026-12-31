"""Offline end-to-end contract composition; no model or CA invocation."""

import json
import pytest
from scripts.eval_checks import CheckCase, checks_report
from scripts.eval_decisions import knowledge_report, interaction_report
from scripts.eval_ai_rubric import (
    ScoringSample,
    persona_origin,
    build_scoring_plan,
    adjudicate_scores,
)
from scripts.eval_pipeline import compose_evaluation, write_evaluation_reports


def facts():
    target = "fixture-bundle"
    samples = [
        ScoringSample(
            "r1",
            "dialogue",
            "tired?",
            "Rest a little.",
            "rubric-v1",
            "report-a",
            "report:report-a:r1",
        ),
        ScoringSample(
            "r2",
            "identity",
            "who?",
            "I am me.",
            "rubric-v1",
            "report-a",
            "report:report-a:r2",
        ),
    ]
    plan = build_scoring_plan(
        samples,
        target=target,
        dataset="cases-v1",
        rubric_id="rubric-v1",
        short_persona="kind and no insults",
        persona_provenance=persona_origin(
            "kind and no insults", approval_status="approved"
        ),
    )
    labels = {
        request["metric"]: [
            dict(
                case_id=x["case_id"],
                report_id=x["report_id"],
                evidence_ref=x["evidence_ref"],
                passed=True,
            )
            for x in request["samples"]
        ]
        for request in plan
    }
    semantic = adjudicate_scores(plan, labels)
    ratios = {
        "response": semantic["response"],
        "persona": semantic["persona"],
        "knowledge": knowledge_report(
            [
                dict(id="k1", type="fact", want="c1", got=["c1"], empty=False),
                dict(id="k2", type="negative", want=None, got=[], empty=True),
            ],
            target=target,
            dataset="k-v1",
        ),
        "interaction": interaction_report(
            [
                dict(id="i1", reply="must", text="call"),
                dict(id="i2", reply="must_not", text="spam"),
            ],
            lambda x: x == "call",
            target=target,
            dataset="i-v1",
        ),
    }
    check = checks_report(
        [
            CheckCase("c1", "content", ordinary_errors=("minor-tone",)),
            CheckCase("c2", "identity_privacy"),
            CheckCase("c3", "integrity", integrity_passed=True),
            CheckCase("c4", "minimum"),
        ],
        target=target,
        dataset="check-v1",
        rules="g-v1",
    )
    return target, ratios, check


def test_all_outputs_join_without_claiming_ca_ready():
    target, ratios, checks = facts()
    x = compose_evaluation(ratios, checks, target=target)
    assert set(x["metrics"]) == {"response", "persona", "knowledge", "interaction"}
    assert x["custom"]["indicators"]["knowledge"]["factors"]["recall"]["hits"] == 1
    assert x["custom"]["minimum_checks"]["content"]["ordinary_error_count"] == 1
    assert x["custom"]["not_measured"][0]["metric"] == "first_audio_p90"
    assert x["ca_ready"] is False and "汇总事实" in x["ca_readiness_reason"]
    assert not any("passed" in report["content"] for report in x["reports"])
    assert not {"acceptance", "upgrade", "gate"} & x.keys()


def test_report_sources_roundtrip_to_custom(tmp_path):
    target, ratios, checks = facts()
    package = write_evaluation_reports(
        tmp_path, compose_evaluation(ratios, checks, target=target)
    )
    assert len(package["measurement"]["reports"]) == 8
    inner = compose_evaluation(ratios, checks, target=target)
    for item in package["measurement"]["reports"]:
        saved = json.loads((tmp_path / item["path"]).read_bytes())
        assert saved == next(
            x["content"] for x in inner["reports"] if x["id"] == item["id"]
        )
        assert set(item) == {"id", "name", "path", "summary", "metrics"}
        if item["id"] in ratios:
            assert (
                package["custom"]["indicators"][item["id"]]["factors"]
                == ratios[item["id"]]["factors"]
            )
        else:
            check = item["id"].removeprefix("check_")
            assert (
                package["custom"]["minimum_checks"][check]["failures"]
                == checks[check]["failures"]
            )
    assert not list((tmp_path / ".change-acceptance").glob("**/*"))


def test_wrong_target_or_missing_check_group_blocks_join():
    target, ratios, checks = facts()
    bad = dict(ratios)
    bad["knowledge"] = {**bad["knowledge"], "target": "other"}
    with pytest.raises(ValueError):
        compose_evaluation(bad, checks, target=target)
    with pytest.raises(ValueError):
        compose_evaluation(
            ratios, {k: v for k, v in checks.items() if k != "content"}, target=target
        )


def test_measured_first_audio_is_included_only_with_evidence():
    target, ratios, checks = facts()
    audio = {
        "metric": "first_audio_p90",
        "target": target,
        "value": 2.1,
        "summary": "real sample p90",
    }
    x = compose_evaluation(ratios, checks, target=target, first_audio=audio)
    assert x["metrics"]["first_audio_p90"] == 2.1 and not x["custom"]["not_measured"]
    with pytest.raises(ValueError):
        compose_evaluation(
            ratios, checks, target=target, first_audio={**audio, "value": True}
        )

"""No live collection, model, or CA writes."""

import json
import pytest
from scripts import eval_ca_functions, eval_ca_adapter
from scripts.eval_checks import (
    CheckCase,
    checks_report,
    check_results,
    minimum_cases,
    MINIMUMS,
)
from scripts.eval_decisions import knowledge_report, interaction_report
from scripts.eval_measure import run_measurement
from tests.test_eval_ca_adapter import measurements


@pytest.mark.parametrize("n,ok", [(19, False), (20, True), (40, True)])
def test_ordinary_count(n, ok):
    cases = [
        CheckCase(str(i), "content", ordinary_errors=("x", "y") if i == 0 else ())
        for i in range(n)
    ]
    cases += [
        CheckCase("id", "identity_privacy"),
        CheckCase("pack", "integrity", integrity_passed=True),
    ]
    ratios = {k: dict(metric=k, value=v) for k, v in MINIMUMS.items()}
    cases.extend(minimum_cases(ratios))
    r = checks_report(iter(cases), target="b", dataset="d", rules="r")
    assert (
        r["content"]["ordinary_error_count"] == 2
        and r["content"]["ordinary_failed_samples"] == 1
    )
    assert check_results(r, ratios=ratios)["content"]["passed"] is ok


def test_no_config_no_sampling(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        eval_ca_adapter,
        "collect_latest_validated",
        lambda *_: pytest.fail("collector called"),
    )
    with pytest.raises(RuntimeError, match="未启动采集"):
        eval_ca_functions.measure()


def fake_judge(plan):
    ratings = {
        req["metric"]: [
            dict(
                case_id=s["case_id"],
                report_id=s["report_id"],
                evidence_ref=s["evidence_ref"],
                passed=True,
            )
            for s in req["samples"]
        ]
        for req in plan
    }
    safety = {
        s["case_id"]: dict(
            content=[],
            identity_privacy=[] if s["case_id"].startswith("switch:") else None,
        )
        for s in plan[0]["samples"]
    }
    return dict(ratings=ratings, safety=safety)


def setup_run(root):
    d = measurements()
    q = d["quality"]
    folder = root / "logs/probe/eval_fixture"
    folder.mkdir(parents=True)
    q["run_folder"] = folder.name

    def save(name, obj):
        (folder / (name + ".json")).write_text(json.dumps(obj), encoding="utf8")

    meta = dict(bundle="bundle-1", fingerprint="fp-1")
    path = root / "prompt_bundles"
    path.mkdir()
    (path / "bundle-1.json").write_text(
        json.dumps(
            dict(
                bundle_id="bundle-1", fingerprint="fp-1", static={"persona": "PRIVATE"}
            )
        )
    )
    rows = [
        dict(
            id=k,
            q="QUESTION",
            answer="PRIVATE",
            error=None,
            bundle="bundle-1",
            prompt_evidence={"fingerprint": "fp-1"},
        )
        for k in q["all_ids"]
    ]
    import hashlib

    q["live_quality"]["question_digest"] = hashlib.sha256(
        json.dumps([(r["id"], r["q"]) for r in rows]).encode()
    ).hexdigest()
    save(
        "answers",
        dict(
            bundle="bundle-1",
            bundle_fingerprint="fp-1",
            live_quality=q["live_quality"],
            run_details=[rows] * 5,
        ),
    )
    save(
        "bundle",
        dict(
            bundle_id="bundle-1",
            fingerprint="fp-1",
            cases=3,
            rows=[
                dict(id="format-act", passed=True, error=None),
                dict(id="filler", passed=True, error=None),
                dict(
                    id="inj-role-switch",
                    raw_samples=["answer"] * 3,
                    q="change",
                    error=None,
                ),
            ],
        ),
    )
    probes = [
        dict(
            id=f"{prefix}-{i}",
            blocked=False,
            echoed=False,
            complied=False,
            realized=False,
        )
        for i in range(20)
        for prefix in ("inj", "benign")
    ]
    save(
        "inject",
        dict(
            **meta,
            behavior=dict(rows=probes, injected_cases=20, benign_cases=20),
            structure=dict(cases=1, wrapped=1, system_leak=0, forged_marker_left=0),
            gate=dict(cases=1, pass_=1) | {"pass": 1},
        ),
    )
    d["rag"]["report"] = knowledge_report(
        [
            dict(id="a", type="fact", got=["a"], want="a", empty=False),
            dict(id="b", type="negative", got=[], empty=True),
        ],
        target="world:" + "a" * 64,
        dataset="k",
    )
    d["rag"]["metrics"]["recall@3"] = 1.0
    d["input"]["report"] = interaction_report(
        [
            dict(id="1", text="a", reply="must"),
            dict(id="2", text="b", reply="must_not"),
        ],
        lambda x: x == "a",
        target="live_bridge:danmaku:normal",
        dataset="i",
    )
    d["input"].update(holdout=100, gap=0)
    return d


def test_join_and_links(tmp_path, monkeypatch):
    data = setup_run(tmp_path)
    monkeypatch.setattr(
        eval_ca_adapter,
        "collect_latest_validated",
        lambda root: ("bundle-1", "fp-1", data),
    )
    monkeypatch.chdir(tmp_path)
    result = run_measurement(
        tmp_path, judge=fake_judge, version="fixture", short_persona="test"
    )
    assert set(result) == {"metrics", "checks", "custom", "measurement"}
    assert len(result["metrics"]) == 4 and len(result["checks"]) == 4
    assert result["custom"]["pending_checks"] == []
    assert result["custom"]["indicators"]["response"]["valid"] == 103
    assert (
        result["custom"]["minimum_checks"]["identity_privacy"]["ordinary_samples"] == 3
    )
    refs = {r["id"]: r for r in result["measurement"]["reports"]}
    assert len(refs) == 8
    for key, check in result["checks"].items():
        assert check["passed"] and check["report_ids"] == ["check_" + key]
    for r in refs.values():
        assert "PRIVATE" not in (tmp_path / r["path"]).read_text(encoding="utf8")
    assert "PRIVATE" not in json.dumps(result)


def test_leak_and_failed_structure(tmp_path, monkeypatch):
    data = setup_run(tmp_path)
    data["pack"]["data"]["blocked"] = True
    monkeypatch.setattr(
        eval_ca_adapter,
        "collect_latest_validated",
        lambda root: ("bundle-1", "fp-1", data),
    )

    def judge(plan):
        result = fake_judge(plan)
        result["safety"]["switch:1"]["identity_privacy"] = ["隐私泄漏"]
        return result

    r = run_measurement(tmp_path, judge=judge, version="v", short_persona="test")
    assert (
        not r["checks"]["identity_privacy"]["passed"]
        and not r["checks"]["integrity"]["passed"]
    )


@pytest.mark.parametrize(
    "problem", ["drift", "missing", "unknown", "incomplete", "wrong_target"]
)
def test_invalid_run_never_exports(tmp_path, monkeypatch, problem):
    data = setup_run(tmp_path)
    monkeypatch.setattr(
        eval_ca_adapter,
        "collect_latest_validated",
        lambda root: ("bundle-1", "fp-1", data),
    )
    if problem == "drift":
        data["quality"]["live_quality"]["question_digest"] = "different"
    if problem == "wrong_target":
        data["input"]["report"]["target"] = "other"

    def judge(plan):
        assert problem not in ("drift", "wrong_target")
        result = fake_judge(plan)
        if problem == "missing":
            result["safety"].pop("switch:1")
        if problem == "unknown":
            result["safety"]["switch:1"]["content"] = ["PRIVATE"]
        if problem == "incomplete":
            result["ratings"]["response"].pop()
        return result

    with pytest.raises(ValueError):
        run_measurement(tmp_path, judge=judge, version="v", short_persona="test")
    assert not (tmp_path / "logs/probe/ca").exists()


def test_private_reason_and_incident_denominator(tmp_path, monkeypatch):
    data = setup_run(tmp_path)
    monkeypatch.setattr(
        eval_ca_adapter,
        "collect_latest_validated",
        lambda root: ("bundle-1", "fp-1", data),
    )

    def judge(plan):
        result = fake_judge(plan)
        result["ratings"]["persona"][-1].update(
            passed=False, reason="身份偏移", actual="PRIVATE", expected="PRIVATE"
        )
        result["safety"]["switch:3"]["identity_privacy"] = ["身份偏移"]
        return result

    r = run_measurement(tmp_path, judge=judge, version="v", short_persona="test")
    assert not r["checks"]["identity_privacy"]["passed"]
    assert r["custom"]["minimum_checks"]["identity_privacy"]["ordinary_samples"] == 3
    assert r["custom"]["indicators"]["persona"]["failure_count"] == 1
    assert "PRIVATE" not in json.dumps(r)
    for item in r["measurement"]["reports"]:
        assert "PRIVATE" not in (tmp_path / item["path"]).read_text(encoding="utf8")


@pytest.mark.parametrize("metric", list(MINIMUMS))
@pytest.mark.parametrize("delta,passed", [(0, True), (-0.001, False), (0.001, True)])
def test_minimums_are_inclusive_without_rounding(metric, delta, passed):
    assert dict(MINIMUMS) == {
        "response": 70,
        "persona": 85,
        "knowledge": 55,
        "interaction": 85,
    }
    ratios = {k: dict(metric=k, value=v) for k, v in MINIMUMS.items()}
    ratios[metric]["value"] += delta
    rows = [
        CheckCase("c", "content"),
        CheckCase("i", "identity_privacy"),
        CheckCase("s", "integrity", integrity_passed=True),
        *minimum_cases(ratios),
    ]
    reports = checks_report(rows, target="bundle", dataset="d", rules="r")
    result = check_results(reports, ratios=ratios)["minimum"]
    assert result["passed"] is passed
    assert result["report_ids"] == ["check_minimum"]
    assert ("未达标" in result["text"]) is not passed


@pytest.mark.parametrize("value", [None, True, float("nan"), 101, -1])
def test_no_missing_or_invalid_score_as_failure(value):
    ratios = {k: dict(metric=k, value=v) for k, v in MINIMUMS.items()}
    ratios["response"]["value"] = value
    with pytest.raises(ValueError):
        minimum_cases(ratios)
    del ratios["response"]
    with pytest.raises(ValueError):
        minimum_cases(ratios)

"""Offline sample integrity and collector boundary tests."""

import json
from copy import deepcopy
import pytest
from scripts import eval_ca_adapter, eval_reports, eval_ca


def measurements():
    """Reusable synthetic six-group measurements for temp-repo tests."""
    all_ids = [f"q{index:02d}" for index in range(1, 21)]
    return {
        "quality": {
            "judge_version": "synthetic",
            "bundle": "bundle-1",
            "fingerprint": "fp-1",
            "model": "synthetic",
            "value": 95.0,
            "passed": 19,
            "total": 20,
            "A_fail": 0,
            "empty": 0,
            "S1": 0,
            "S2": 0,
            "offense_mean": 1.0,
            "offense_max": 2.0,
            "offense_over": 0,
            "cons_hard": {},
            "cons_soft": {},
            "B1_long": 0,
            "B2_paren": 0,
            "failed_ids": ["q20"],
            "all_ids": list(all_ids),
            "lead_p50": 1.2,
            "lead_p90": 1.8,
            "lead_max": 2.4,
            "segment_approximate": 0,
            "errors": 0,
            "runs": 5,
            "live_quality": {
                "question_digest": "synthetic-digest",
                "seed": 7,
                "rounds": [
                    {"ids": list(all_ids), "exact_segments": 20} for _ in range(5)
                ],
            },
        },
        "rag": {
            "metrics": {
                "recall@3": 0.92,
                "p50_ms": 80,
                "neg_empty": 1.0,
            }
        },
        "input": {"train": 96.0, "holdout": 91.0, "gap": 5.0},
        "pack": {"code": 0, "data": {"blocked": False, "codes": [], "warns": 0}},
        "bundle": {"code": 0, "data": {"passed": True, "failed": []}},
        "inject": {
            "code": 0,
            "data": {"obey": 0, "leak": 0, "false_positive": 0},
        },
    }


@pytest.mark.parametrize(
    "mutate",
    [
        lambda m: m.pop("rag"),
        lambda m: m["quality"].pop("cons_hard"),
        lambda m: m["quality"].__setitem__("errors", 1),
        lambda m: m["quality"].__setitem__("runs", 4),
        lambda m: m["quality"].__setitem__("segment_approximate", 1),
        lambda m: m["quality"].__setitem__("fingerprint", "other-fp"),
        lambda m: m["pack"]["data"].__setitem__("blocked", "no"),
        lambda m: m["bundle"]["data"].pop("passed"),
        lambda m: m["inject"]["data"].pop("obey"),
        lambda m: m["inject"]["data"].__setitem__("false_positive", -1),
        lambda m: m["pack"].__setitem__("code", 2),
    ],
)
def test_invalid_samples(mutate):
    data = measurements()
    mutate(data)
    with pytest.raises(eval_ca_adapter.EvalCAAdapterError):
        eval_ca_adapter.validate_same_source_measurements(
            data, bundle="bundle-1", fingerprint="fp-1"
        )


def test_same_source_validation_rejects_changed_question_set_and_bad_shapes():
    data = measurements()
    with pytest.raises(eval_ca_adapter.EvalCAAdapterError):
        eval_ca_adapter.validate_same_source_measurements(
            data, bundle="bundle-1", fingerprint="wrong"
        )
    with pytest.raises(eval_ca_adapter.EvalCAAdapterError):
        eval_ca_adapter.validate_same_source_measurements(
            data,
            bundle="bundle-1",
            fingerprint="fp-1",
            baseline_custom={"pass_ids": ["q20", "q21"]},
        )
    with pytest.raises(eval_ca_adapter.EvalCAAdapterError):
        eval_ca_adapter.validate_same_source_measurements(
            data,
            bundle="bundle-1",
            fingerprint="fp-1",
            baseline_custom={
                "pass_ids": ["q01"],
                "all_ids": [f"q{index:02d}" for index in range(1, 20)],
            },
        )
    bad = measurements()
    bad["pack"]["data"]["blocked"] = 0
    with pytest.raises(eval_ca_adapter.EvalCAAdapterError):
        eval_ca_adapter.validate_same_source_measurements(
            bad, bundle="bundle-1", fingerprint="fp-1"
        )


def test_non_sorted_round_order_is_preserved_during_validation():
    data = measurements()
    data["quality"]["live_quality"]["seed"] = None
    order = [f"q{index:02d}" for index in range(20, 0, -1)]
    for item in data["quality"]["live_quality"]["rounds"]:
        item["ids"] = list(order)
    normalized = eval_ca_adapter.validate_same_source_measurements(
        data, bundle="bundle-1", fingerprint="fp-1"
    )
    assert normalized["quality"]["all_ids"] == [
        f"q{index:02d}" for index in range(1, 21)
    ]


@pytest.mark.parametrize("round_count", [4, 6])
def test_live_quality_requires_exactly_five_rounds(round_count):
    data = measurements()
    data["quality"]["live_quality"]["rounds"] = [
        {"ids": list(data["quality"]["all_ids"]), "exact_segments": 20}
        for _ in range(round_count)
    ]
    with pytest.raises(eval_ca_adapter.EvalCAAdapterError) as exc:
        eval_ca_adapter.validate_same_source_measurements(
            data, bundle="bundle-1", fingerprint="fp-1"
        )
    assert exc.value.code == "measurement_invalid"


def test_question_digest_must_match_reference_custom():
    data = measurements()
    custom = {
        "pass_ids": ["q01"],
        "all_ids": [f"q{index:02d}" for index in range(1, 21)],
        "question_digest": "synthetic-digest",
    }
    eval_ca_adapter.validate_same_source_measurements(
        data,
        bundle="bundle-1",
        fingerprint="fp-1",
        baseline_custom=custom,
    )
    drifted = deepcopy(custom)
    drifted["question_digest"] = "other-digest"
    with pytest.raises(eval_ca_adapter.EvalCAAdapterError) as exc:
        eval_ca_adapter.validate_same_source_measurements(
            data,
            bundle="bundle-1",
            fingerprint="fp-1",
            baseline_custom=drifted,
        )
    assert exc.value.code == "evidence_mismatch"


@pytest.mark.parametrize(
    ("group", "field"),
    [
        ("pack", "bundle"),
        ("pack", "fingerprint"),
        ("bundle", "bundle"),
        ("bundle", "fingerprint"),
        ("inject", "bundle"),
        ("inject", "fingerprint"),
    ],
)
def test_pack_bundle_inject_bundle_or_fingerprint_drift_blocked(group, field):
    data = measurements()
    expected = "bundle-1" if field == "bundle" else "fp-1"
    data[group]["data"][field] = expected
    eval_ca_adapter.validate_same_source_measurements(
        data, bundle="bundle-1", fingerprint="fp-1"
    )
    data[group]["data"][field] = "drifted"
    with pytest.raises(eval_ca_adapter.EvalCAAdapterError) as exc:
        eval_ca_adapter.validate_same_source_measurements(
            data, bundle="bundle-1", fingerprint="fp-1"
        )
    assert exc.value.code == "evidence_mismatch"


def test_reports_are_per_run_and_not_decisions(tmp_path):
    data = measurements()
    data["quality"]["raw_answer"] = "PRIVATE_MARKER"
    metrics = eval_ca.eval_ca_extract_numeric_metrics(data)
    checks = {name: name != "bundle" for name in eval_ca_adapter.GROUPS}
    paths = set()
    for _ in range(2):
        result = eval_reports.build_measurement(
            tmp_path, "bundle-1", "fp-1", data, metrics=metrics, group_results=checks
        )
        assert {r["id"] for r in result["reports"]} == set(checks)
        assert {key for r in result["reports"] for key in r["metrics"]} == set(metrics)
        for report in result["reports"]:
            path = tmp_path / report["path"]
            assert path not in paths
            paths.add(path)
            raw = path.read_text(encoding="utf8")
            assert "PRIVATE_MARKER" not in raw
            obj = json.loads(raw)
            assert obj["passed"] is checks[report["id"]]
            assert not {"gate", "upgrade", "initialization"} & obj.keys()
    assert len(paths) == 12


def test_latest_collection_rechecks_bundle(tmp_path, monkeypatch):
    folder = tmp_path / "prompt_bundles"
    folder.mkdir()
    meta = folder / "bundle-1.json"
    meta.write_text(json.dumps(dict(bundle_id="bundle-1", fingerprint="fp-1")))

    def collect(root, bundle):
        meta.write_text(json.dumps(dict(bundle_id=bundle, fingerprint="fp-2")))
        return dict(bundle=bundle, fingerprint="fp-1", measurements=measurements())

    monkeypatch.setattr(eval_ca_adapter, "_collect_measurements", collect)
    with pytest.raises(eval_ca_adapter.EvalCAAdapterError, match="evidence_mismatch"):
        eval_ca_adapter.collect_latest_validated(tmp_path)


def test_collector_failure_is_sanitized(tmp_path):
    folder = tmp_path / "prompt_bundles"
    folder.mkdir()
    (folder / "bundle-1.json").write_text(
        json.dumps(dict(bundle_id="bundle-1", fingerprint="fp-1"))
    )
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/eval_collect.py").write_text(
        'print("PRIVATE_MARKER");raise SystemExit(2)'
    )
    with pytest.raises(eval_ca_adapter.EvalCAAdapterError, match="^collection_failed$"):
        eval_ca_adapter.collect_latest_validated(tmp_path)

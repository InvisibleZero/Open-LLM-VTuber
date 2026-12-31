from copy import deepcopy
import json
import pytest
from scripts.eval_ca_functions import compare
from scripts.eval_pipeline import compose_evaluation, write_evaluation_reports
from scripts.eval_ai_rubric import adjudicate_scores
from tests.test_eval_ai_rubric import inputs, judgements
from tests.test_eval_pipeline import facts


def side():
    target, ratios, checks = facts()
    package = compose_evaluation(ratios, checks, target=target)
    return {k: package[k] for k in ("metrics", "custom")}


def test_existing_scores_no_mutation():
    old = side()
    before = deepcopy(old)
    result = compare(old, deepcopy(old))["metrics"]
    assert len(result) == 4 and all(x["change_pct"] == 0 for x in result.values())
    assert old == before


@pytest.mark.parametrize(
    "a,b,status,pct",
    [
        (80, 88, "comparable", 10),
        (100, 95, "comparable", -5),
        (0, 0, "comparable", 0),
        (0, 25, "zero_baseline", None),
    ],
)
def test_paired_subset(a, b, status, pct):
    old, new = side(), side()
    for x, n in [(old, a), (new, b)]:
        x["metrics"] = {"knowledge": n}
        x["custom"]["indicators"]["knowledge"]["value"] = n
    change = compare(old, new)["metrics"]["knowledge"]
    assert (change["status"], change["change_pct"]) == (status, pct)


@pytest.mark.parametrize("key", ["rules", "dataset", "formula"])
def test_changed_basis(key):
    a = side()
    b = deepcopy(a)
    b["custom"]["indicators"]["interaction"][key] = "v2"
    result = compare(a, b)["metrics"]["interaction"]
    assert result["status"] == "incomparable" and result["change_pct"] is None


def test_missing_and_unavailable_metrics_block():
    a = side()
    b = deepcopy(a)
    b["metrics"]["response"] = False
    with pytest.raises(ValueError):
        compare(a, b)
    with pytest.raises(ValueError):
        compare(a, dict(metrics=a["metrics"], custom={}))
    a["metrics"]["first_audio_p90"] = 2.1
    with pytest.raises(ValueError):
        compare(a, a)


@pytest.mark.parametrize("source", ["ai", "user"])
def test_actual_failure_schema_roundtrip(tmp_path, source):
    target, ratios, checks = facts()
    plan = inputs()
    for request in plan:
        request["context"]["target"] = target
    ratios.update(adjudicate_scores(plan, judgements(plan), adjudicator=source))
    package = compose_evaluation(ratios, checks, target=target)
    out = write_evaluation_reports(tmp_path, package)
    fact = out["custom"]["indicators"]["persona"]
    key = fact["failure_index"][0]["key"]
    assert fact["adjudicator"] == source and fact["failure_count"] == 1
    meta = next(i for i in out["measurement"]["reports"] if i["id"] == "persona")
    assert meta["path"].startswith("logs/probe/ca/")
    detail = json.loads((tmp_path / meta["path"]).read_bytes())
    assert detail["references"][key] == fact["references"][key]
    assert detail["failures"][0]["actual"] == "切换角色"
    assert "short_persona" not in json.dumps(out)
    ratios["persona"]["failures"] = []
    ratios["persona"]["references"] = {}
    with pytest.raises(ValueError):
        compose_evaluation(ratios, checks, target=target)


def test_component_target_must_match_explicit_plan():
    target, ratios, checks = facts()
    plan = {"knowledge": "world:index", "interaction": "live_bridge:danmaku:normal"}
    for key, value in plan.items():
        ratios[key]["target"] = value
    with pytest.raises(ValueError):
        compose_evaluation(ratios, checks, target=target)
    out = compose_evaluation(ratios, checks, target=target, component_targets=plan)
    for k, v in plan.items():
        assert out["custom"]["indicators"][k]["target"] == v

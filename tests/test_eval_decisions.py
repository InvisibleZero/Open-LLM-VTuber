"""Only synthetic behaviour and observations. No network, index or model."""

import json
import sys
from types import SimpleNamespace
import pytest
from scripts import eval_collect, eval_overfit_check, eval_reports, rag_eval
from scripts.eval_decisions import interaction_report, knowledge_report, review_custom

IDENTITY = dict(target="fixture", dataset="v1")


def knowledge():
    return [
        dict(id="hit3", type="fact", want="A", got=["x", "y", "A"], empty=False),
        dict(id="miss4", type="fact", want="A", got=["x", "y", "z", "A"], empty=False),
        dict(id="n", type="negative", got=[], empty=True),
    ]


def messages():
    return [
        dict(id="m", reply="must", text="PRIVATE"),
        dict(id="n", reply="must_not", text="no"),
        dict(id="o", reply="optional", text="maybe"),
    ]


def samples():
    rag = knowledge_report(knowledge(), **IDENTITY)
    inp = interaction_report(messages(), lambda t: False, **IDENTITY)
    return {
        "rag": eval_collect._project_rag(
            dict(report=rag, metrics={"recall@3": 0.5, "neg_empty": 1.0, "p50_ms": 5})
        ),
        "input": eval_collect._project_input(
            dict(report=inp, train=99, holdout=50, gap=49)
        ),
    }


def test_rank_and_optional():
    r = knowledge_report(knowledge(), **IDENTITY)
    assert r["value"] == 75 and r["failures"][0]["key"] == "miss4"
    assert r["failures"][0]["actual"] == "第 4 名"
    seen = []
    i = interaction_report(
        messages(), lambda t: seen.append(t) or t == "PRIVATE", **IDENTITY
    )
    assert (
        i["valid"] == 2 and i["planned"] == 3 and i["value"] == 100 and len(seen) == 2
    )
    assert "PRIVATE" not in json.dumps(i)


@pytest.mark.parametrize(
    "change",
    [
        dict(empty=True),
        dict(empty_reason="empty_index"),
        dict(type="bad"),
        dict(want=None),
        dict(got=["", None]),
    ],
)
def test_reject_invalid_query(change):
    rows = knowledge()
    rows[0].update(change)
    with pytest.raises(ValueError):
        knowledge_report(rows, **IDENTITY)


def test_invalid_admission_is_not_a_no():
    with pytest.raises(ValueError):
        interaction_report(messages(), lambda t: None, **IDENTITY)


def test_diagnostics_use_normal_queue_and_correct_gap():
    class Bridge:
        def _classify_priority(self, p):
            return 2

        def _should_drop(self, p, pressure):
            assert pressure == "normal" and p["prio"] == 2
            return p["text"] == "no"

    holdout = messages()
    holdout[0]["text"] = "no"
    r = eval_overfit_check.evaluate(Bridge(), messages(), holdout)
    assert (r["train"], r["holdout"], r["gap"]) == (100, 50, 50)
    assert eval_overfit_check.evaluate(Bridge(), holdout, messages())["gap"] == 0


def test_compact_and_full_outputs_agree(tmp_path):
    data = samples()
    result = eval_reports.decision_outputs(tmp_path, data)
    assert result["metrics"] == {"knowledge": 75, "interaction": 50}
    for item in result["reports"]:
        metric = item["id"]
        full = json.loads((tmp_path / item["path"]).read_bytes())
        facts = result["custom"][metric]
        assert facts == review_custom(full)[metric]
        assert (
            facts["failure_count"] == 1
            and facts["failure_index"][0]["key"] == full["failures"][0]["key"]
        )
        assert (
            "expected" in full["failures"][0]
            and "expected" not in facts["failure_index"][0]
        )
        assert facts["report_id"] == metric and item["metrics"] == [metric]
        assert "PRIVATE" not in json.dumps([result, full])
        assert all(
            str(x["hits"]) + "/" + str(x["total"]) in item["summary"]
            for x in facts["factors"].values()
        )


@pytest.mark.parametrize(
    "field,value", [("valid", 8), ("planned", 8), ("failures", []), ("value", 100)]
)
def test_no_output_on_inconsistent_facts(tmp_path, field, value):
    data = samples()
    data["input"]["report"][field] = value
    with pytest.raises(ValueError):
        eval_reports.decision_outputs(tmp_path, data)
    assert not list(tmp_path.iterdir())


def test_rag_command_measures_without_old_verdict(tmp_path, monkeypatch):
    rows = knowledge()
    db = tmp_path / "world"
    db.write_bytes(b"fixture")
    cases = tmp_path / "cases"
    out = tmp_path / "out"
    cases.write_text(
        chr(10).join(json.dumps(dict(row, q=row["id"], chapter=1)) for row in rows)
    )

    def search(q, *args, **kw):
        row = next(x for x in rows if x["id"] == q)
        return dict(
            results=[dict(chunk_id=x) for x in row["got"]],
            empty=row["empty"],
            latency={"stage": 120},
        )

    monkeypatch.setitem(
        sys.modules, "rag.rag_world", SimpleNamespace(rag_world_search=search)
    )
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(
        sys,
        "argv",
        ["rag_eval.py", "--cases", str(cases), "--json", str(out), "--db", str(db)],
    )
    assert rag_eval.main() == 0
    result = json.loads(out.read_bytes())
    assert "pass" not in result and result["report"]["value"] == 75


@pytest.mark.parametrize("problem", ["raw", "gap", "latency", "factor", "summary"])
def test_projection_rejects_bad_evidence(tmp_path, problem):
    data = samples()
    r = data["input"]["report"]
    if problem == "raw":
        r["failures"][0]["text"] = "PRIVATE"
    if problem == "gap":
        data["input"]["gap"] = -49
    if problem == "latency":
        data["rag"]["metrics"]["p50_ms"] = float("nan")
    if problem == "factor":
        r["factors"]["respond"]["weight"] = 0.9
    if problem == "summary":
        r["summary"] = "stale"
    with pytest.raises(ValueError):
        eval_reports.decision_outputs(tmp_path, data)
    assert not list(tmp_path.iterdir())

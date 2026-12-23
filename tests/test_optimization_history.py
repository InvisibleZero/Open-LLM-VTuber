import copy
import json

import pytest

from scripts import optimization_history as history


def _make_fetcher(actuals):
    by_id = {item["run_id"]: item for item in actuals}

    def fetch(root, run_id):
        assert root == history.ROOT
        return copy.deepcopy(by_id[run_id])

    return fetch


def test_normal_projection_outputs_actual_fields_with_narrative():
    actuals = copy.deepcopy(history.PROJECTION_BASELINE)
    actuals[0]["extra_evidence"] = {"source": "actual"}
    actuals[1]["warnings"].append("extra_warning")

    entries, code = history.collect_history(fetch=_make_fetcher(actuals))

    assert code == 0
    assert [entry["run_id"] for entry in entries] == [
        item["run_id"] for item in history.PROJECTION_BASELINE
    ]
    assert "extra_evidence" not in entries[0]
    assert entries[1]["warnings"] == ["regression_status_blocked", "extra_warning"]

    for entry, baseline in zip(entries, history.PROJECTION_BASELINE):
        assert entry["status"] == baseline["status"]
        assert entry["intervention"]
        assert entry["conclusion_boundary"]
        assert entry["next_step"]

    json.dumps(entries, ensure_ascii=False)


def _mutate_missing_nested(actuals):
    del actuals[0]["special_stats"]["memory_gate"]


def _mutate_missing_top(actuals):
    del actuals[2]["a_failures"]


def _mutate_value_drift(actuals):
    actuals[1]["child"]["failures"] = 4


def _mutate_type_drift(actuals):
    actuals[2]["a_failures"] = "5"


def _mutate_bool_type(actuals):
    actuals[0]["special_stats"]["memory_total"] = True


def _mutate_list_item(actuals):
    actuals[1]["warnings"][0] = "changed"


@pytest.mark.parametrize(
    ("mutate", "bad_index"),
    [
        (_mutate_missing_nested, 0),
        (_mutate_missing_top, 2),
        (_mutate_value_drift, 1),
        (_mutate_type_drift, 2),
        (_mutate_bool_type, 0),
        (_mutate_list_item, 1),
    ],
    ids=[
        "missing-nested",
        "missing-top",
        "value-drift",
        "type-drift",
        "bool-int-strict",
        "list-item-drift",
    ],
)
def test_mutation_blocks_only_affected_item(mutate, bad_index):
    actuals = copy.deepcopy(history.PROJECTION_BASELINE)
    mutate(actuals)

    entries, code = history.collect_history(fetch=_make_fetcher(actuals))

    assert code == 2
    assert len(entries) == 3

    blocked = entries[bad_index]
    assert blocked["run_id"] == history.PROJECTION_BASELINE[bad_index]["run_id"]
    assert blocked["status"] == "blocked"
    assert blocked["reason"]
    assert "conclusion_boundary" not in blocked
    assert "next_step" not in blocked
    assert "intervention" not in blocked

    for index, entry in enumerate(entries):
        if index == bad_index:
            continue
        assert entry["status"] == history.PROJECTION_BASELINE[index]["status"]
        assert entry["conclusion_boundary"]


def test_exception_blocks_only_failed_item():
    actuals = copy.deepcopy(history.PROJECTION_BASELINE)
    by_id = {item["run_id"]: item for item in actuals}

    def fetch(root, run_id):
        if run_id == "1e92b65e534c40139ae5ff2accfb1b8e":
            raise RuntimeError("review unavailable")
        return copy.deepcopy(by_id[run_id])

    entries, code = history.collect_history(fetch=fetch)

    assert code == 2
    assert entries[1]["status"] == "blocked"
    assert "RuntimeError" in entries[1]["reason"]
    assert entries[0]["status"] == "rejected"
    assert entries[2]["status"] == "control_invalid"


def test_strict_types_reject_bool_for_int():
    errors = history.validate_projection({"count": 1}, {"count": True})
    assert errors


def test_main_returns_zero_and_prints_json(monkeypatch, capsys):
    actuals = copy.deepcopy(history.PROJECTION_BASELINE)
    monkeypatch.setattr(history, "optimization_review_run", _make_fetcher(actuals))

    code = history.main()

    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert [item["run_id"] for item in payload] == [
        item["run_id"] for item in history.PROJECTION_BASELINE
    ]

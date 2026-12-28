"""Fixed-data RAG comparison without model execution or baseline files."""

import copy

import pytest

from scripts.eval_rag import judge_rag_data


def reference():
    return {
        "thresholds": {"p50_ms": 100, "recall3_drop": 0.1, "neg_empty_drop": 0.4},
        "measured": {"recall@3": 0.8, "neg_empty": 1.0},
    }


@pytest.mark.parametrize(
    "recall,latency,expected",
    [(0.8, 80, True), (0.6, 80, False), (0.9, 101, False)],
)
def test_explicit_data_only(monkeypatch, recall, latency, expected):
    import builtins
    import subprocess

    data = {"metrics": {"recall@3": recall, "p50_ms": latency, "neg_empty": 1.0}}
    base = reference()
    before = copy.deepcopy((data, base))

    def reject(*args, **kwargs):
        raise AssertionError("comparison attempted external access")

    with monkeypatch.context() as patch:
        patch.setattr(builtins, "open", reject)
        patch.setattr(subprocess, "run", reject)
        result = judge_rag_data(data, base)
    assert result[0] is expected
    assert (data, base) == before


def test_missing_measurement_is_not_passed():
    assert judge_rag_data({"metrics": {}}, reference())[0] is False


def test_negative_sample_drop_remains_warning():
    data = {"metrics": {"recall@3": 0.8, "p50_ms": 80, "neg_empty": 0.4}}
    passed, message, _ = judge_rag_data(data, reference())
    assert passed is True
    assert "只记不拦" in message


def test_initialization_uses_only_supplied_absolute_policy():
    base = reference()
    del base["measured"]
    data = {"metrics": {"recall@3": 0.1, "p50_ms": 80, "neg_empty": 0.0}}
    assert judge_rag_data(data, base, initialize=True)[0] is True

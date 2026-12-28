import copy

from scripts.eval_quality import judge_quality_data


def test_judge_quality_data_passes_without_mutating_inputs():
    d = {
        "value": 90,
        "A_fail": 0,
        "lead_p90": 1,
        "lead_max": 2,
        "failed_ids": [],
    }
    base = {
        "headline": {"value": 85},
        "veto": {"A_identity_fail": 0},
        "metrics": {
            "pass_rate": {
                "value": 85,
                "higher_is_better": True,
                "tolerance": 10,
                "field": "value",
            },
        },
        "pass_ids": [],
    }

    d_before = copy.deepcopy(d)
    base_before = copy.deepcopy(base)

    result = judge_quality_data(d, base)

    assert result[0] is True
    assert d == d_before
    assert base == base_before


def test_eval_gate_exports_same_judge_quality_data():
    from scripts import eval_gate
    from scripts import eval_quality as quality

    assert eval_gate.judge_quality_data is quality.judge_quality_data

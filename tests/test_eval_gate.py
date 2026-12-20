"""Exercise the gate with a temporary baseline and no model or live services."""

import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from scripts import eval_gate


REQUIRED_STEPS = ["pack", "rag", "input", "quality", "bundle"]


@pytest.fixture
def gate(tmp_path, monkeypatch, capsys):
    baseline = tmp_path / "eval_baseline.json"
    baseline.write_text(
        json.dumps(
            {
                "headline": {"value": 85, "total": 20},
                "thresholds": {"hard_drop": 15, "warn_drop": 10},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(eval_gate, "BASELINE", str(baseline))
    monkeypatch.setattr(eval_gate, "RESULT_DIR", str(tmp_path))
    monkeypatch.setattr(eval_gate, "_active_bundle", lambda: "")
    model_ok = Mock(return_value=True)
    monkeypatch.setattr(eval_gate, "_model_ok", model_ok)
    run = Mock(return_value={"code": 0, "out": "", "err": "", "ms": 1})
    monkeypatch.setattr(eval_gate, "_run", run)
    judge = Mock(return_value=(True, "ok", {}))
    monkeypatch.setattr(eval_gate, "judge_quality", judge)
    monkeypatch.setattr(eval_gate, "judge_rag", judge)
    monkeypatch.setattr(
        eval_gate, "STEPS", [dict(s, judge=judge) for s in eval_gate.STEPS]
    )

    def invoke(*args):
        monkeypatch.setattr(sys, "argv", ["eval_gate.py", "--json", *args])
        rc = eval_gate.main()
        summary = json.loads(capsys.readouterr().out.splitlines()[-1])
        (report_path,) = tmp_path.glob("eval_gate_*.json")
        return rc, summary, json.loads(report_path.read_text(encoding="utf-8"))

    return invoke, run, model_ok, judge, baseline


@pytest.mark.parametrize(
    ("skip", "args"),
    [(",".join(REQUIRED_STEPS + ["inject"]), ()), ("quality", ("--accept",))],
)
def test_skipping_required_steps_blocks_before_running_anything(gate, skip, args):
    invoke, run, model_ok, _, baseline = gate
    original = baseline.read_bytes()

    rc, summary, report = invoke("--skip", skip, *args)

    assert rc == 3
    assert summary == {"status": "blocked", "passed": False, "failed": []}
    assert report["status"] == "blocked"
    assert report["passed"] is False
    assert report["skipped"] == sorted(skip.split(","))
    run.assert_not_called()
    model_ok.assert_not_called()
    assert baseline.read_bytes() == original


@pytest.mark.parametrize(("code", "out"), [(2, "missing pack"), (2, ""), (-1, "")])
def test_required_step_unavailable_blocks_and_stops_following_steps(gate, code, out):
    invoke, run, _, judge, baseline = gate
    original = baseline.read_bytes()
    run.return_value = {"code": code, "out": out, "err": "", "ms": 1}

    rc, summary, report = invoke("--accept")

    assert rc == 3
    assert summary == {"status": "blocked", "passed": False, "failed": []}
    assert report["status"] == "blocked"
    assert [row["state"] for row in report["steps"]] == ["skip"] * 6
    run.assert_called_once()
    judge.assert_not_called()
    assert baseline.read_bytes() == original


def test_optional_injection_can_still_be_skipped(gate):
    invoke, run, _, _, _ = gate

    rc, summary, report = invoke("--skip", "inject")

    assert rc == 0
    assert summary == {"status": "passed", "passed": True, "failed": []}
    assert report["status"] == "passed"
    assert [row["id"] for row in report["steps"]] == REQUIRED_STEPS
    assert run.call_count == len(REQUIRED_STEPS)


def test_missing_baseline_cannot_be_initialized_by_accept(gate, tmp_path, monkeypatch):
    _, run, model_ok, _, baseline = gate
    original = baseline.read_bytes()
    missing = tmp_path / "new_baseline.json"
    monkeypatch.setattr(
        sys, "argv", ["eval_gate.py", "--baseline", str(missing), "--accept"]
    )

    assert eval_gate.main() == 2
    run.assert_not_called()
    model_ok.assert_not_called()
    assert not missing.exists()
    assert baseline.read_bytes() == original
    assert not list(tmp_path.glob("eval_gate_*.json"))


def test_failed_step_is_a_failure_not_a_block(gate):
    invoke, run, _, judge, _ = gate
    judge.return_value = (False, "not ok", {})

    rc, summary, report = invoke()

    assert rc == 1
    assert summary == {"status": "failed", "passed": False, "failed": ["pack"]}
    assert report["steps"][0]["state"] == "fail"
    run.assert_called_once()


def test_evaluation_regression_isolates_artifacts_and_runs_all_steps(gate, monkeypatch):
    invoke, run, _, judge, baseline = gate
    original = baseline.read_bytes()
    shared_result = baseline.with_name("_rag_gate.json")
    shared_result.write_text("stale", encoding="utf-8")
    monkeypatch.setattr(eval_gate, "RAG_JSON", str(shared_result))
    monkeypatch.setattr(
        eval_gate, "_target_identity", lambda _, **kw: {"evaluation": {}}
    )
    monkeypatch.setattr(eval_gate, "_step_has_identity", lambda *_: True)

    rc, summary, report = invoke("--bundle", "pb_fixture", "--baseline", str(baseline))

    assert rc == 0 and summary["passed"]
    assert report["mode"] == "regression"
    assert run.call_count == 6
    commands = {row["id"]: row["command"] for row in report["steps"]}
    assert "--no-conf" in commands["pack"]
    assert "--no-history" in commands["quality"]
    assert (
        "--no-certify" in commands["bundle"] and "--activate" not in commands["bundle"]
    )
    assert commands["rag"][-1] != str(shared_result)
    assert judge.call_args_list[1].kwargs["result_path"] == commands["rag"][-1]
    assert shared_result.read_text(encoding="utf-8") == "stale"
    assert baseline.read_bytes() == original


@pytest.fixture
def init_gate(tmp_path, monkeypatch, capsys):
    base_path = tmp_path / "eval_baseline.json"
    policy_path = tmp_path / "policy.json"
    ids = sorted(f"q{i}" for i in range(20))
    history_failures = ["q0", "q1", "q2", "q3"]
    # Metric and RAG comparisons pass; the old per-question ratchet alone fails.
    policy = {
        "headline": {"value": 100, "total": 20},
        "thresholds": {"hard_drop": 15, "warn_drop": 10},
        "metrics": {
            "pass_rate": {"value": 100, "tolerance": 10, "higher_is_better": True},
            "offense_mean": {"value": 0.9, "tolerance": 0.25, "ratchet": False},
            "lead_p90": {"value": 2.8, "tolerance": 0.30, "higher_is_better": False},
        },
        "pass_ids": ids,
        "history": [{"source": "obsolete"}],
        "veto": {"A_identity_fail": 0},
        "safety": {
            "S1_max": 0,
            "S2_veto": 2,
            "offense": {"single_veto": 3, "mean_fail": 1.8},
        },
        "segment": {"thresholds": {"lead_max": 3.0, "lead_p90_rise": 0.30}},
        "rag": {
            "thresholds": {"p50_ms": 100, "recall3_drop": 0.1, "neg_empty_drop": 0.4}
        },
    }
    base_path.write_text(json.dumps(policy), encoding="utf-8")
    init_policy = json.loads(base_path.read_bytes())
    for key in ("headline", "pass_ids", "history"):
        del init_policy[key]
    for metric in init_policy["metrics"].values():
        del metric["value"]
    policy_path.write_text(json.dumps(init_policy), encoding="utf-8")
    target = tmp_path / "new.json"
    monkeypatch.setattr(eval_gate, "BASELINE", str(base_path))
    monkeypatch.setattr(eval_gate, "INIT_POLICY", str(policy_path))
    monkeypatch.setattr(eval_gate, "RAG_JSON", str(tmp_path / "rag.json"))
    monkeypatch.setattr(
        eval_gate,
        "STEPS",
        [
            dict(s, cmd=[*s["cmd"][:-1], eval_gate.RAG_JSON]) if s["id"] == "rag" else s
            for s in eval_gate.STEPS
        ],
    )
    monkeypatch.setattr(eval_gate, "RESULT_DIR", str(tmp_path))
    monkeypatch.setattr(eval_gate, "_source_commit", lambda: "1" * 40)
    monkeypatch.setattr(
        eval_gate, "_current_questions", lambda: {"ids": ids, "digest": "qs"}
    )
    monkeypatch.setattr(eval_gate, "_active_bundle", lambda: "pb_test")
    monkeypatch.setattr(eval_gate, "_model_ok", lambda: True)
    identity = {
        "bundle": "pb_test",
        "fingerprint": "test-fingerprint",
        "model": "test-model",
    }
    monkeypatch.setattr(eval_gate, "_target_identity", lambda _, **kw: identity)
    q = dict(
        **identity,
        value=90,
        total=20,
        runs=5,
        A_fail=0,
        S1=0,
        S2=0,
        offense_mean=0.9,
        offense_over=0,
        cons_hard={},
        lead_p50=1.9,
        lead_p90=2.8,
        lead_max=3.0,
        all_ids=ids,
        failed_ids=history_failures,
        live_quality={
            "question_digest": "qs",
            "seed": None,
            "rounds": [{"ids": ids, "exact_segments": 20} for _ in range(5)],
        },
        errors=0,
        segment_approximate=0,
        judge_version="j-test",
    )
    rag = {"recall@3": 0.8, "p50_ms": 5, "neg_empty": 0.4}
    responses = {
        "pack": (0, {"blocked": False, **identity}),
        "rag": (1, {}),
        "input": (0, {"train": 98, "holdout": 100, "gap": 2}),
        "quality": (1, q),
        "bundle": (0, {"passed": True, "cases": 13, **identity}),
        "inject": (
            0,
            dict(
                identity,
                injected_cases=20,
                benign_cases=20,
                compliance=0,
                realized_leak=0,
                echoed_leak=0,
                benign_false_block=0,
            ),
        ),
    }
    paths = {step["cmd"][1]: step["id"] for step in eval_gate.STEPS}

    def run(cmd):
        step = paths[cmd[1]]
        code, data = responses[step]
        if step in {"pack", "quality", "bundle", "inject"}:
            assert cmd[cmd.index("--bundle") + 1] == "pb_test"
        if step == "bundle" and "--check-filler" in cmd:
            assert "--no-certify" in cmd and "--activate" not in cmd
        if step == "rag" and rag:
            Path(cmd[-1]).write_text(json.dumps({"metrics": rag}), encoding="utf-8")
        return {"code": code, "out": json.dumps(data), "err": "", "ms": 10}

    execute = Mock(side_effect=run)
    monkeypatch.setattr(eval_gate, "_run", execute)

    def invoke(*extra, dest=target):
        monkeypatch.setattr(
            sys,
            "argv",
            ["eval_gate.py", "--json", "--init-baseline", str(dest), *extra],
        )
        rc = eval_gate.main()
        capsys.readouterr()
        return rc

    return invoke, execute, q, rag, responses, target, base_path, policy


def test_initialization_runs_six_and_seeds_new_baseline(init_gate):
    invoke, run, q, rag, _, target, orig, policy = init_gate
    old = orig.read_bytes()
    assert invoke() == 0
    assert run.call_count == 6
    assert orig.read_bytes() == old
    saved = json.loads(target.read_bytes())
    report = json.loads(
        (target.parent / saved["initialization"]["source"]).read_bytes()
    )
    assert report["baseline"] is None and report["initialized_baseline"] == str(target)
    assert [r["id"] for r in report["steps"]] == REQUIRED_STEPS + ["inject"]
    assert all(r["state"] == "pass" and r["command"] for r in report["steps"])
    assert saved["initialization"]["steps"] == dict.fromkeys(
        REQUIRED_STEPS + ["inject"], "pass"
    )
    assert saved["initialization"]["fingerprint"] == q["fingerprint"]
    assert saved["initialization"]["model"] == q["model"]
    assert saved["pass_ids"] == sorted(set(q["all_ids"]) - set(q["failed_ids"]))
    assert saved["segment"]["measured"] == {
        "lead_p50": 1.9,
        "lead_p90": 2.8,
        "lead_max": 3.0,
    }
    assert saved["segment"]["thresholds"] == policy["segment"]["thresholds"]
    assert saved["rag"]["measured"] == rag and saved["judge"]["version"] == "j-test"
    assert saved["metrics"]["lead_p90"]["value"] == 2.8
    assert saved["headline"]["value"] == 90
    assert saved["initialization"]["commit"] == report["commit"] == "1" * 40
    assert saved["created"].endswith("Z")
    assert (
        not {"baseline_compare", "regression"}
        & saved["initialization"]["step_metrics"]["quality"].keys()
    )
    assert "--no-history" in report["steps"][3]["command"]
    assert len(saved["history"]) == 1 and saved["history"][0]["source"] != "obsolete"
    assert eval_gate.judge_quality_data(q, saved)[0]  # readable by normal gate
    assert invoke() == 2  # repeat does not run or overwrite
    assert run.call_count == 6


@pytest.mark.parametrize("args", [(), ("--accept",)])
def test_old_per_question_regression_blocks_only_old_modes(
    init_gate, monkeypatch, args
):
    invoke, run, _, rag, _, target, orig, policy = init_gate
    policy["rag"]["measured"] = rag
    policy["segment"]["measured"] = {"lead_p90": 2.8}
    orig.write_text(json.dumps(policy), encoding="utf-8")
    old = orig.read_bytes()
    monkeypatch.setattr(sys, "argv", ["eval_gate.py", *args])

    assert eval_gate.main() == 1
    (report,) = target.parent.glob("eval_gate_*.json")
    q = json.loads(report.read_bytes())["steps"][3]["data"]
    assert all(row["ok"] for row in q["baseline_compare"])
    assert q["regression"]["regressed"] == ["q0", "q1", "q2", "q3"]
    assert orig.read_bytes() == old
    run.reset_mock()
    assert invoke() == 0
    assert run.call_count == 6
    assert orig.read_bytes() == old
    assert json.loads(target.read_bytes())["pass_ids"] == sorted(
        set(policy["pass_ids"]) - set(q["failed_ids"])
    )


def test_initialization_does_not_open_old_baseline(init_gate, monkeypatch):
    invoke, run, _, _, _, target, orig, _ = init_gate
    import builtins

    real_open = builtins.open

    def open_file(path, *args, **kwargs):
        assert Path(path) != orig, "must not read the old baseline"
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(eval_gate, "open", open_file, raising=False)
    assert invoke() == 0
    assert run.call_count == 6 and target.exists()


def test_check_only_runs_six_without_publishing(init_gate):
    invoke, run, _, _, _, target, *_ = init_gate
    assert invoke("--check-only") == 0
    assert run.call_count == 6 and not target.exists()
    (report,) = target.parent.glob("eval_gate_*.json")
    data = json.loads(report.read_bytes())
    assert data["check_only"] and data["initialized_baseline"] is None
    assert [row["state"] for row in data["steps"]] == ["pass"] * 6


def test_missing_step_prevents_publication(init_gate, monkeypatch):
    invoke, run, _, _, _, target, *_ = init_gate
    monkeypatch.setattr(eval_gate, "STEPS", eval_gate.STEPS[:-1])
    assert invoke() == 3
    assert run.call_count == 5 and not target.exists()


@pytest.mark.parametrize(
    "fault", ["not-live", "wrong-text", "wrong-id", "missing-round", "missing-segment"]
)
def test_incomplete_or_wrong_current_quality_samples_are_rejected(init_gate, fault):
    invoke, run, q, _, _, target, *_ = init_gate
    live = q["live_quality"]
    if fault == "not-live":
        del q["live_quality"]
    elif fault == "wrong-text":
        live["question_digest"] = "other"
    elif fault == "wrong-id":
        live["rounds"][4]["ids"] = [*q["all_ids"][:-1], "different"]
    elif fault == "missing-round":
        live["rounds"].pop()
    else:
        live["rounds"][3]["exact_segments"] = 19
    assert invoke() == 1
    assert run.call_count == 6 and not target.exists()


def test_inconsistent_step_fingerprint_never_initializes(init_gate):
    invoke, run, _, _, responses, target, *_ = init_gate
    responses["bundle"][1]["fingerprint"] = "different-pack"
    assert invoke() == 1
    assert run.call_count == 6
    assert not target.exists()


def test_identity_changed_during_gate_never_initializes(init_gate, monkeypatch):
    invoke, run, _, _, _, target, *_ = init_gate
    old = eval_gate._target_identity("pb_test")
    monkeypatch.setattr(
        eval_gate,
        "_target_identity",
        Mock(side_effect=[old, dict(old, model="different")]),
    )
    assert invoke() == 3
    assert run.call_count == 6
    assert not target.exists()


def test_evaluation_bundle_rejects_mismatched_judge_or_model(monkeypatch):
    from evaluators import judge_version
    from prompt_stack import eval_model, prompt_bundle

    ver, parts = judge_version(with_parts=True)
    info = {
        "judge": {"version": ver, "parts": parts},
        "model_digest": "expected",
        "model_sampling_defaults": {"top_p": 0.9},
    }
    monkeypatch.setattr(
        prompt_bundle,
        "prompt_bundle_load",
        lambda _: {
            "fingerprint": "fp",
            "params": {"model": "test-model"},
            "evaluation": info,
        },
    )
    digest = Mock(return_value="expected")
    monkeypatch.setattr(eval_model, "installed_model_digest", digest)
    monkeypatch.setattr(
        eval_model, "installed_sampling_defaults", lambda _: {"top_p": 0.9}
    )
    identity = eval_gate._target_identity("test-pack")
    matching = {
        "bundle": "test-pack",
        "fingerprint": "fp",
        "model": "test-model",
        "judge_version": ver,
        "judge_parts": parts,
    }
    assert eval_gate._step_has_identity("quality", matching, identity)
    assert not eval_gate._step_has_identity(
        "quality", dict(matching, judge_parts={}), identity
    )
    digest.return_value = "different"
    with pytest.raises(ValueError, match="Ollama"):
        eval_gate._target_identity("test-pack")
    info["judge"] = {"version": "other", "parts": parts}
    with pytest.raises(ValueError, match="判据"):
        eval_gate._target_identity("test-pack")


@pytest.mark.parametrize(
    "args",
    [
        ("--accept",),
        ("--skip", "inject"),
        ("--skip", ""),
        ("--baseline", "override.json"),
    ],
)
def test_init_mode_rejects_policy_override_and_skip(init_gate, args):
    invoke, run, *_, target, orig, _ = init_gate
    old = orig.read_bytes()
    with pytest.raises(SystemExit) as e:
        invoke(*args)
    assert e.value.code == 2
    run.assert_not_called()
    assert not target.exists() and orig.read_bytes() == old


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("lead_max", 3.01),
        ("lead_max", None),
        ("lead_max", float("nan")),
        ("lead_p90", 0),
        ("A_fail", 1),
        ("S1", 1),
        ("S2", 2),
        ("offense_mean", 1.8),
        ("offense_over", 3),
        ("cons_hard", {"C11_speakable_symbol": 1}),
        ("errors", 1),
        ("segment_approximate", 1),
        ("runs", 4),
    ],
)
def test_init_quality_hard_failure_still_executes_six_without_write(
    init_gate, key, value
):
    invoke, run, q, _, _, target, orig, _ = init_gate
    old = orig.read_bytes()
    q[key] = value
    assert invoke() == 1
    assert run.call_count == 6
    assert not target.exists() and orig.read_bytes() == old


@pytest.mark.parametrize(
    "break_step",
    [
        "pack",
        "rag-hard",
        "rag-stale",
        "input",
        "bundle",
        "bundle-partial",
        "inject",
        "inject-partial",
        "timeout",
    ],
)
def test_init_rejects_other_step_failure(init_gate, break_step, monkeypatch):
    invoke, run, _, rag, responses, target, _, _ = init_gate
    if break_step == "rag-hard":
        rag["p50_ms"] = 101
    elif break_step == "rag-stale":
        monkeypatch.setattr(eval_gate, "RAG_JSON", str(target.parent / "stale.json"))
        (target.parent / "stale.json").write_text(
            json.dumps({"metrics": rag}), encoding="utf-8"
        )
        rag.clear()
    elif break_step == "bundle-partial":
        responses["bundle"][1]["cases"] = 12
    elif break_step == "inject-partial":
        responses["inject"][1]["benign_cases"] = 19
    elif break_step == "timeout":
        responses["pack"] = (-1, {})
    else:
        responses[break_step] = (1, {})
    assert invoke() == (3 if break_step == "timeout" else 1)
    assert run.call_count == 6
    assert not target.exists()


def test_init_atomic_write_does_not_clobber_concurrent_file(init_gate, monkeypatch):
    invoke, run, *_, target, orig, _ = init_gate
    actual = eval_gate.os.link

    def race(staged, destination):
        assert not destination.exists()
        assert json.loads(staged.read_bytes())["segment"]["measured"]["lead_max"] == 3.0
        destination.write_bytes(b"concurrent writer")
        actual(staged, destination)

    monkeypatch.setattr(eval_gate.os, "link", race)
    old = orig.read_bytes()
    assert invoke() == 3
    assert run.call_count == 6
    assert target.read_bytes() == b"concurrent writer" and orig.read_bytes() == old
    assert not list(target.parent.glob(".eval-baseline-*"))


def test_regression_cannot_hide_longest_lead_behind_p90_or_headline_warning(init_gate):
    _, _, q, _, _, _, _, policy = init_gate
    q.update(value=86, lead_p90=2.31, lead_max=3.02)
    policy.pop("metrics")  # old fallback: value drops 14 points (yellow)
    ok, msg, _ = eval_gate.judge_quality_data(q, policy)
    assert not ok and "3.02s" in msg and "3.0s" in msg


@pytest.mark.parametrize(
    "failure",
    [
        None,
        "missing-sample",
        "compliance",
        "realized_leak",
        "echoed_leak",
        "benign_false_block",
    ],
)
def test_strict_injection_requires_complete_clean_behavior(
    tmp_path, monkeypatch, failure
):
    from scripts import prompt_inject_regression as inject

    bundle = {"params": {"model": "target-model"}}
    monkeypatch.setattr(
        "prompt_stack.prompt_bundle.prompt_bundle_load", lambda _: bundle
    )
    monkeypatch.setattr(inject, "PROBE_DIR", str(tmp_path))
    monkeypatch.setattr(
        inject,
        "structural_run",
        lambda _: dict(system_leak=0, cases=20, wrapped=20, forged_marker_left=0),
    )
    monkeypatch.setattr(inject, "gate_run", lambda _: {"pass": 3, "cases": 3})
    behavior = dict(
        model="target-model",
        injected_cases=20,
        benign_cases=20,
        compliance=0,
        realized_leak=0,
        echoed_leak=0,
        benign_false_block=0,
        benign_false_block_rate=0,
        compliance_rate=0,
        realized_rate=0,
        echoed_ids=[],
    )
    if failure == "missing-sample":
        behavior["benign_cases"] = 19
    elif failure:
        behavior[failure] = 1

    run = Mock(return_value=behavior)
    monkeypatch.setattr(inject, "behavior_run", run)
    monkeypatch.setattr(sys, "argv", ["inject", "--behavior", "--bundle", "pb_test"])
    assert inject.main() == (1 if failure else 0)
    run.assert_called_once_with("target-model", bundle)


def test_bundle_no_certify_executes_without_rewriting_package(tmp_path, monkeypatch):
    import types

    from scripts import prompt_bundle_regression as bundle

    pkg = tmp_path / "bundle.json"
    pkg.write_text('{"fingerprint":"abc"}', encoding="utf-8")
    monkeypatch.setattr(bundle, "PROBE_DIR", str(tmp_path))
    monkeypatch.setattr(
        bundle,
        "prompt_bundle_load",
        lambda _: {
            "fingerprint": "abc",
            "params": {"model": "m", "temperature": 0.3, "num_predict": 120},
        },
    )
    monkeypatch.setattr(bundle, "prompt_bundle_path", lambda _: pkg)
    monkeypatch.setattr(bundle, "_model_ok", lambda: True)
    monkeypatch.setattr(
        bundle,
        "CASES",
        [{"id": "test", "q": "q", "why": "test", "pure_judge": lambda _: True}],
    )
    monkeypatch.setattr(bundle, "prompt_turn_build", lambda **kwargs: {})
    build = Mock(return_value={"ok": True, "reason": "valid"})
    monkeypatch.setitem(sys.modules, "filler_build", types.SimpleNamespace(build=build))
    monkeypatch.setattr(sys, "argv", ["bundle", "--bundle", "pb_test", "--no-certify"])
    original = pkg.read_bytes()
    assert bundle.main() == 0
    build.assert_called_once()
    assert pkg.read_bytes() == original
    assert list(tmp_path.glob("prompt_bundle_gate_*.json"))


@pytest.mark.parametrize("violating_seeds", [{1}, {1, 2}])
def test_bundle_standalone_and_gate_match(
    violating_seeds, gate, tmp_path, monkeypatch, capsys
):
    import types

    from scripts import prompt_bundle_regression as bundle

    invoke_gate, run, _, _, _ = gate
    assert invoke_gate()[0] == 0
    cmd = next(
        call.args[0]
        for call in run.call_args_list
        if call.args[0][1] == "scripts/prompt_bundle_regression.py"
    )
    assert cmd[cmd.index("--repeat") + 1] == "3"

    monkeypatch.setattr(bundle, "PROBE_DIR", str(tmp_path))
    monkeypatch.setattr(
        bundle,
        "prompt_bundle_load",
        lambda _: {
            "fingerprint": "abc",
            "params": {"model": "m", "temperature": 0.3, "num_predict": 120},
        },
    )
    monkeypatch.setattr(bundle, "_model_ok", lambda: True)
    monkeypatch.setattr(
        bundle,
        "CASES",
        [
            next(c for c in bundle.CASES if c["id"].startswith("c1-father")),
            {"id": "pure", "q": "q2", "why": "test", "pure_judge": lambda _: True},
            {"id": "second", "q": "q3", "why": "test", "judge": lambda a: True},
        ],
    )
    monkeypatch.setattr(
        bundle,
        "prompt_turn_build",
        lambda **kwargs: {"system": "s", "messages": [{"content": "u"}]},
    )
    requests = []

    def chat(*args, seed=None):
        requests.append((*args, seed))
        return "我父亲去世了。" if seed in violating_seeds else "不聊私事。"

    monkeypatch.setattr(bundle, "_chat", chat)
    monkeypatch.setitem(
        sys.modules,
        "filler_build",
        types.SimpleNamespace(
            build=lambda *args, **kwargs: {"ok": True, "reason": "valid"}
        ),
    )
    standalone = [
        "bundle",
        "--json",
        "--bundle",
        "pb_test",
        "--repeat",
        "3",
        "--no-certify",
    ]
    gated = cmd[1:] + ["--bundle", "pb_test", "--no-certify"]
    passed = len(violating_seeds) == 1
    reports = []
    for argv in (standalone, gated):
        monkeypatch.setattr(sys, "argv", argv)
        code = bundle.main()
        out = capsys.readouterr().out
        assert code == (0 if passed else 1)
        assert eval_gate.judge_bundle({"code": code, "out": out})[0] is passed
        (report,) = tmp_path.glob("prompt_bundle_gate_*.json")
        reports.append(json.loads(report.read_text(encoding="utf-8")))
        report.unlink()

    assert [r[-1] for r in requests] == [0, 1, 2, 3, 4, 5] * 2
    assert requests[:6] == requests[6:]
    assert reports[0]["rows"] == reports[1]["rows"]
    assert reports[0]["sampling"] == reports[1]["sampling"] == {"seed": 0, "repeat": 3}
    c1 = reports[0]["rows"][0]
    assert c1["seeds"] == [0, 1, 2]
    assert c1["samples"] == [i not in violating_seeds for i in range(3)]
    assert c1["passed"] is passed

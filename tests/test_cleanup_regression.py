"""Regression checks: retired data-loop modules and navigation stay removed."""

from __future__ import annotations

import json
import re
from pathlib import Path

import scripts.start as start

ROOT = Path(__file__).resolve().parents[1]

RETIRED_SCRIPTS = (
    "evaluators/gate_init_policy.json",
    "scripts/optimization_capture.py",
    "scripts/optimization_case.py",
    "scripts/optimization_definition.py",
    "scripts/optimization_events.py",
    "scripts/optimization_history.py",
    "scripts/optimization_link.py",
    "scripts/optimization_lock.py",
    "scripts/optimization_offline.py",
    "scripts/optimization_plan.py",
    "scripts/optimization_position.py",
    "scripts/optimization_review.py",
    "scripts/optimization_revision.py",
    "scripts/optimization_run.py",
    "scripts/optimization_verdict.py",
    "scripts/model_optimization.py",
    "scripts/experience_registry.py",
    "scripts/experience_view.py",
    "scripts/proposal_precheck.py",
    "scripts/grounding_trial.py",
    "scripts/position_trial.py",
)

RETIRED_DOCS = (
    "doc/optimization-map.md",
    "doc/experience-features.json",
    "doc/optimization-plan.example.json",
    "doc/optimization-run.example.json",
    "doc/optimization-upgrade.example.json",
)

RETIRED_TESTS = (
    "tests/test_case_source.py",
    "tests/test_cross_case.py",
    "tests/test_experience_delivery.py",
    "tests/test_experience_registry.py",
    "tests/test_experience_view.py",
    "tests/test_experience_view_integration.py",
    "tests/test_first_loop.py",
    "tests/test_interruption.py",
    "tests/test_loop_resilience.py",
    "tests/test_model_optimization.py",
    "tests/test_optimization_capture.py",
    "tests/test_optimization_case.py",
    "tests/test_optimization_definition.py",
    "tests/test_optimization_events.py",
    "tests/test_optimization_history.py",
    "tests/test_optimization_link.py",
    "tests/test_optimization_lock.py",
    "tests/test_optimization_offline.py",
    "tests/test_optimization_plan.py",
    "tests/test_optimization_position.py",
    "tests/test_optimization_proposal.py",
    "tests/test_optimization_verdict.py",
    "tests/test_proposal_precheck.py",
)

FORBIDDEN_NAVIGATION_TOKENS = (
    "optimization_",
    "model_optimization",
    "experience_registry",
    "experience_view",
    "proposal_precheck",
    "grounding_trial",
    "position_trial",
    "optimization-map",
    "experience-features",
    "eval_gate",
    "eval_accept",
    "eval_bridge",
    "eval_receipt",
    "eval_store",
    "eval_link",
    "eval_history",
    "project_history",
    "reproduce_eval_baseline",
)


def test_retired_scripts_and_examples_are_removed():
    for relative in (*RETIRED_SCRIPTS, *RETIRED_DOCS, *RETIRED_TESTS):
        assert not (ROOT / relative).exists(), relative
    assert not list((ROOT / "scripts").glob("optimization_*.py"))
    assert not list((ROOT / "tests").glob("test_optimization_*.py"))


def test_navigation_only_exposes_ca_and_diagnostics():
    data = json.loads((ROOT / "doc" / "node0.json").read_text(encoding="utf-8"))
    routes = data["routes"]
    assert [route["path"] for route in routes] == ["AGENTS.md", "scripts/eval_ca.py"]
    for route in routes:
        assert (ROOT / route["path"]).is_file(), route["path"]
        assert route["label"].strip() and route["action"].strip()
    combined = json.dumps(data, ensure_ascii=False)
    references = set(re.findall(r"[A-Za-z0-9_./-]+(?:\.py|/)", combined))
    assert references
    for reference in references:
        candidate = ROOT / reference
        if reference.endswith("/"):
            assert candidate.is_dir(), reference
        elif candidate.is_file():
            continue
        else:
            assert (ROOT / "scripts" / reference).is_file(), reference


def test_entry_docs_have_no_retired_workflow_residue():
    for relative in (
        "AGENTS.md",
        "CODEBUDDY.md",
        "README.md",
        "doc/node0.json",
        "scripts/start.py",
    ):
        text = (ROOT / relative).read_text(encoding="utf-8")
        for token in FORBIDDEN_NAVIGATION_TOKENS:
            assert token not in text, f"{token} in {relative}"


def test_start_guide_omits_retired_map(capsys):
    assert start.main() == 0
    out = capsys.readouterr().out
    assert "Node 0" in out
    assert "doc/node0.json" in out
    assert "optimization-map" not in out


def test_old_baseline_manifest_fixture_removed():
    assert not (
        ROOT / "tests" / "fixtures" / "eval-baseline-current.manifest.json"
    ).exists()


def test_managed_ca_guidance_block_is_unique_and_ordered():
    agents = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    begins = re.findall(r"<!--\s*CA:BEGIN\b[^>]*-->", agents)
    ends = re.findall(r"<!--\s*CA:END\s*-->", agents)
    assert len(begins) == 1
    assert len(ends) == 1
    begin = agents.index(begins[0])
    end = agents.index(ends[0])
    assert begin < end
    assert agents[begin + len(begins[0]) : end].strip()


def test_measurement_helpers_do_not_own_acceptance_decisions():
    from scripts import eval_ca, eval_ca_adapter

    for name in (
        "eval_ca_handle_request",
        "eval_ca_calculate_evaluation",
        "eval_ca_metric_registry",
    ):
        assert not hasattr(eval_ca, name)
    assert not hasattr(eval_ca_adapter, "run_ca_evaluation")

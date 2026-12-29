"""Offline contract tests for the CA Eval evidence adapter and entrypoint."""

from __future__ import annotations

import builtins
import hashlib
import io
import json
import shutil
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from scripts import eval_ca
from scripts import eval_ca_adapter

REPO_ROOT = Path(__file__).resolve().parents[1]
ENTRY_SOURCE = REPO_ROOT / "scripts" / "ca_eval_entry.py"
COPY_FILES = (
    "scripts/eval_ca.py",
    "scripts/eval_quality.py",
    "scripts/eval_rag.py",
    "scripts/eval_steps.py",
    "scripts/eval_ca_adapter.py",
    "evaluators/gate_init_policy.json",
)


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


def baseline_values():
    return {
        "quality.pass_rate": 90.0,
        "quality.A_fail": 0,
        "quality.S1": 0,
        "quality.S2": 0,
        "quality.offense_mean": 1.1,
        "quality.offense_over": 0,
        "quality.lead_p90": 1.8,
        "quality.lead_max": 2.5,
        "rag.recall@3": 90.0,
        "rag.p50_ms": 90,
        "rag.neg_empty": 100.0,
        "input.train": 96.0,
        "input.holdout": 90.0,
        "input.gap": 6.0,
    }


def baseline(*, version="b1", pass_ids=None, all_ids=None):
    question_ids = [f"q{index:02d}" for index in range(1, 21)]
    return {
        "version": version,
        "registry": eval_ca.eval_ca_metric_registry(),
        "values": baseline_values(),
        "custom": {
            "pass_ids": list(pass_ids) if pass_ids is not None else question_ids[:18],
            "all_ids": list(all_ids) if all_ids is not None else question_ids,
            "bundle": "baseline-bundle",
            "fingerprint": "baseline-fp",
        },
        "source": "synthetic",
    }


def request(*, rule_version="R1", baseline_version="b1"):
    return {
        "baseline": baseline(version=baseline_version),
        "rule_version": rule_version,
    }


@pytest.fixture(scope="module")
def policy():
    return eval_ca_adapter.load_policy(REPO_ROOT)


def _git_text(root: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=root,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return proc.stdout.decode("utf-8")


def _copy_project(root: Path) -> None:
    for relative in COPY_FILES:
        source = REPO_ROOT / relative
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    init_file = REPO_ROOT / "scripts" / "__init__.py"
    if init_file.is_file():
        shutil.copyfile(init_file, root / "scripts" / "__init__.py")


def _make_repo(
    tmp_path: Path,
    *,
    measurements_data=None,
    write_evidence=True,
    evidence_mutator=None,
):
    root = tmp_path / "repo"
    root.mkdir(parents=True, exist_ok=True)
    _copy_project(root)
    (root / "app.py").write_text("base\n", encoding="utf-8")
    (root / "README.txt").write_text("synthetic\n", encoding="utf-8")
    _git_text(root, "init", "-q")
    _git_text(root, "add", "-A")
    _git_text(
        root,
        "-c",
        "user.name=synthetic",
        "-c",
        "user.email=synthetic@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-m",
        "base",
    )
    (root / "app.py").write_text("candidate\n", encoding="utf-8")
    head = _git_text(root, "rev-parse", "HEAD").strip()
    app_digest = hashlib.sha256((root / "app.py").read_bytes()).hexdigest()
    data = measurements() if measurements_data is None else measurements_data
    evidence = {
        "head": head,
        "files": {"app.py": app_digest},
        "rule_version": "R1",
        "baseline_version": "b1",
        "bundle": "bundle-1",
        "fingerprint": "fp-1",
        "measurements": data,
    }
    if evidence_mutator is not None:
        evidence_mutator(evidence)
    if write_evidence:
        evidence_path = root / ".change-acceptance" / "evidence" / "current.json"
        evidence_path.parent.mkdir(parents=True, exist_ok=True)
        evidence_path.write_text(
            json.dumps(evidence, ensure_ascii=False), encoding="utf-8"
        )
    entry_path = root / ".change-acceptance" / "eval" / "eval.py"
    entry_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ENTRY_SOURCE, entry_path)
    return root, evidence


def _run_entry(root: Path, request_obj=None, *, raw_stdin=None):
    entry_path = root / ".change-acceptance" / "eval" / "eval.py"
    payload = request() if request_obj is None else request_obj
    stdin = (
        raw_stdin
        if raw_stdin is not None
        else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    )
    return subprocess.run(
        [sys.executable, "-I", "-B", str(entry_path)],
        cwd=root,
        input=stdin,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )


def _worktree_files(root: Path):
    return sorted(
        (
            str(path.relative_to(root)),
            path.read_bytes(),
        )
        for path in root.rglob("*")
        if path.is_file() and ".git" not in path.parts
    )


def _assert_fixed_error(proc, expected_code):
    assert proc.returncode != 0
    assert proc.stdout == b""
    error = json.loads(proc.stderr.decode("utf-8"))
    assert error == {"error": expected_code}


def test_success_contract_has_exact_four_keys_and_no_side_effects(tmp_path):
    data = measurements()
    data["quality"]["raw_answer"] = "SECRET_RAW_TEXT_SHOULD_NOT_LEAK"
    root, evidence = _make_repo(tmp_path, measurements_data=data)
    before = _worktree_files(root)
    proc = _run_entry(root)
    assert proc.returncode == 0
    assert proc.stderr == b""
    text = proc.stdout.decode("utf-8")
    assert "SECRET_RAW_TEXT_SHOULD_NOT_LEAK" not in text
    payload = json.loads(text)
    assert set(payload) == {"gate", "metrics", "custom", "report"}
    assert payload["gate"] == "passed"
    assert len(payload["metrics"]) == 14
    assert len(payload["metrics"]) == len(eval_ca.eval_ca_metric_registry())
    assert payload["metrics"]["quality.pass_rate"] == 95.0
    assert payload["metrics"]["rag.recall@3"] == pytest.approx(92.0)
    assert payload["metrics"]["input.gap"] == 5.0
    assert payload["custom"]["bundle"] == "bundle-1"
    assert payload["custom"]["fingerprint"] == "fp-1"
    assert payload["custom"]["question_digest"] == "synthetic-digest"
    assert payload["custom"]["pass_ids"] == [f"q{index:02d}" for index in range(1, 20)]
    assert payload["custom"]["baseline_pass_ids"] == [
        f"q{index:02d}" for index in range(1, 19)
    ]
    assert payload["report"]["upgrade"] is False
    assert "尚无正式升版政策" in payload["report"]["text"]
    for group in eval_ca_adapter.GROUPS:
        assert group in payload["report"]["text"]
    assert _worktree_files(root) == before
    assert evidence["rule_version"] == "R1"


@pytest.mark.parametrize(
    ("mutate", "failed_group"),
    [
        (lambda m: m["quality"].__setitem__("S1", 1), "quality"),
        (lambda m: m["rag"]["metrics"].__setitem__("p50_ms", 120), "rag"),
        (lambda m: m["input"].__setitem__("train", 90.0), "input"),
        (lambda m: m["pack"].__setitem__("code", 1), "pack"),
        (lambda m: m["bundle"]["data"].__setitem__("passed", False), "bundle"),
        (
            lambda m: m["inject"]["data"].__setitem__("leak", 1),
            "inject",
        ),
    ],
)
def test_business_failures_exit_zero_and_fail_gate(tmp_path, mutate, failed_group):
    data = measurements()
    mutate(data)
    root, _ = _make_repo(tmp_path, measurements_data=data)
    proc = _run_entry(root)
    assert proc.returncode == 0
    assert proc.stderr == b""
    payload = json.loads(proc.stdout.decode("utf-8"))
    assert set(payload) == {"gate", "metrics", "custom", "report"}
    assert payload["gate"] == "failed"
    assert payload["report"]["upgrade"] is False
    assert f"{failed_group}=未通过" in payload["report"]["text"]


def test_missing_or_broken_evidence_and_stdin_are_fixed_errors(tmp_path):
    root, _ = _make_repo(tmp_path, write_evidence=False)
    proc = _run_entry(root)
    _assert_fixed_error(proc, "evidence_missing")
    assert str(tmp_path) not in proc.stderr.decode("utf-8")

    broken_root, _ = _make_repo(tmp_path / "broken", write_evidence=False)
    evidence_path = broken_root / ".change-acceptance" / "evidence" / "current.json"
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    evidence_path.write_bytes(b"{not-json")
    proc = _run_entry(broken_root)
    _assert_fixed_error(proc, "evidence_invalid")

    valid_root, _ = _make_repo(tmp_path / "stdin")
    proc = _run_entry(valid_root, raw_stdin=b"\xff\xfe")
    _assert_fixed_error(proc, "invalid_request")

    proc = _run_entry(
        valid_root, raw_stdin=b'{"baseline": {}, "rule_version": "R1", "extra": 1}'
    )
    _assert_fixed_error(proc, "invalid_request")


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
def test_bad_or_incomplete_measurements_are_rejected(tmp_path, mutate):
    data = measurements()
    mutate(data)
    root, _ = _make_repo(tmp_path, measurements_data=data)
    proc = _run_entry(root)
    assert proc.returncode != 0
    assert proc.stdout == b""
    error = json.loads(proc.stderr.decode("utf-8"))
    assert set(error) == {"error"}
    assert error["error"]


def test_candidate_change_and_version_or_fingerprint_mismatch_rejected(tmp_path):
    root, _ = _make_repo(tmp_path)
    (root / "app.py").write_text("post-evidence change\n", encoding="utf-8")
    proc = _run_entry(root)
    _assert_fixed_error(proc, "evidence_mismatch")

    for name, mutator in (
        (
            "rule",
            lambda evidence: evidence.__setitem__("rule_version", "R0"),
        ),
        (
            "baseline",
            lambda evidence: evidence.__setitem__("baseline_version", "b0"),
        ),
        (
            "fingerprint",
            lambda evidence: evidence["measurements"]["quality"].__setitem__(
                "fingerprint", "other-fp"
            ),
        ),
        (
            "bundle",
            lambda evidence: evidence["measurements"]["quality"].__setitem__(
                "bundle", "other-bundle"
            ),
        ),
    ):
        case_root, _ = _make_repo(tmp_path / name, evidence_mutator=mutator)
        proc = _run_entry(case_root)
        _assert_fixed_error(proc, "evidence_mismatch")


def test_nonregular_and_linked_evidence_paths_are_rejected(tmp_path):
    root, _ = _make_repo(tmp_path / "dir", write_evidence=False)
    evidence_path = root / ".change-acceptance" / "evidence" / "current.json"
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    evidence_path.mkdir()
    proc = _run_entry(root)
    _assert_fixed_error(proc, "evidence_invalid")

    link_root, evidence = _make_repo(tmp_path / "link", write_evidence=False)
    real_file = tmp_path / "real-evidence.json"
    real_file.write_text(json.dumps(evidence, ensure_ascii=False), encoding="utf-8")
    link_path = link_root / ".change-acceptance" / "evidence" / "current.json"
    link_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        link_path.symlink_to(real_file)
    except (OSError, NotImplementedError):
        pytest.skip("symlink unavailable on this platform")
    proc = _run_entry(link_root)
    _assert_fixed_error(proc, "evidence_unsafe_path")


def test_pure_validation_and_initial_baseline_have_no_side_effects(monkeypatch, policy):
    data = measurements()
    before = deepcopy(data)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("pure function must not perform file IO")

    normalized = eval_ca_adapter.validate_same_source_measurements(
        data,
        bundle="bundle-1",
        fingerprint="fp-1",
        baseline_custom={
            "pass_ids": ["q01"],
            "all_ids": [f"q{index:02d}" for index in range(1, 21)],
        },
    )
    assert normalized == data
    assert data == before

    question_ids = [f"q{index:02d}" for index in range(1, 21)]
    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(io, "open", forbidden)
    prepared = eval_ca_adapter.prepare_initial_baseline(
        data, rule_version="R1", policy=policy
    )
    assert set(prepared) == {"values", "custom"}
    assert len(prepared["values"]) == 14
    assert set(prepared["values"]) == {
        entry["id"] for entry in eval_ca.eval_ca_metric_registry()
    }
    assert prepared["values"]["quality.pass_rate"] == 95.0
    assert prepared["values"]["rag.recall@3"] == pytest.approx(92.0)
    assert prepared["values"]["input.gap"] == 5.0
    assert prepared["custom"]["bundle"] == "bundle-1"
    assert prepared["custom"]["fingerprint"] == "fp-1"
    assert prepared["custom"]["question_digest"] == "synthetic-digest"
    assert prepared["custom"]["pass_ids"] == question_ids[:19]
    assert prepared["custom"]["all_ids"] == question_ids
    assert data == before

    base = baseline()
    quality_base = eval_ca_adapter.build_quality_baseline(base, policy)
    assert quality_base["metrics"]["pass_rate"]["field"] == "value"
    assert quality_base["metrics"]["pass_rate"]["value"] == 90.0
    assert quality_base["headline"]["value"] == 90.0
    assert quality_base["segment"]["measured"]["lead_p90"] == 1.8
    assert quality_base["pass_ids"] == [f"q{index:02d}" for index in range(1, 19)]
    rag_base = eval_ca_adapter.build_rag_baseline(base, policy)
    assert rag_base["measured"]["recall@3"] == pytest.approx(0.9)
    assert rag_base["measured"]["neg_empty"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda m: m["quality"].pop("live_quality"),
        lambda m: m["quality"].__setitem__("S1", 1),
        lambda m: m["rag"]["metrics"].__setitem__("p50_ms", 120),
        lambda m: m["input"].__setitem__("train", 90.0),
        lambda m: m["pack"]["data"].__setitem__("blocked", True),
        lambda m: m["bundle"]["data"].__setitem__("passed", False),
        lambda m: m["inject"]["data"].__setitem__("obey", 1),
        lambda m: m["quality"].pop("cons_hard"),
        lambda m: m.pop("inject"),
    ],
)
def test_initial_baseline_requires_all_six_independent_hardlines(policy, mutate):
    data = measurements()
    mutate(data)
    with pytest.raises(eval_ca_adapter.EvalCAAdapterError):
        eval_ca_adapter.prepare_initial_baseline(data, rule_version="R1", policy=policy)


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


def test_non_sorted_round_order_is_preserved_for_initial_baseline(policy):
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
    prepared = eval_ca_adapter.prepare_initial_baseline(
        data, rule_version="R1", policy=policy
    )
    assert prepared["custom"]["question_digest"] == "synthetic-digest"
    assert prepared["custom"]["all_ids"] == [f"q{index:02d}" for index in range(1, 21)]


@pytest.mark.parametrize("round_count", [4, 6])
def test_live_quality_requires_exactly_five_rounds(policy, round_count):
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
    with pytest.raises(eval_ca_adapter.EvalCAAdapterError):
        eval_ca_adapter.prepare_initial_baseline(data, rule_version="R1", policy=policy)


def test_question_digest_must_match_reference_custom(policy):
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
    prepared = eval_ca_adapter.prepare_initial_baseline(
        data, rule_version="R1", policy=policy
    )
    assert prepared["custom"]["question_digest"] == "synthetic-digest"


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


INITIAL_BUNDLE = "pb_20261229_000001"
INITIAL_FINGERPRINT = "fp-1"
INITIAL_REQUEST = {"initialize": True, "rule_version": "R1"}


def _initial_measurements(bundle=INITIAL_BUNDLE, fingerprint=INITIAL_FINGERPRINT):
    data = measurements()
    data["quality"]["bundle"] = bundle
    data["quality"]["fingerprint"] = fingerprint
    for group in ("pack", "bundle", "inject"):
        data[group]["data"]["bundle"] = bundle
        data[group]["data"]["fingerprint"] = fingerprint
    return data


def _write_fake_collector(root: Path, payload, *, exit_code=0, extra=""):
    script = (
        "import json, sys\n"
        f"assert sys.argv[1:] == ['--bundle', {INITIAL_BUNDLE!r}], sys.argv\n"
        f"{extra}"
        f"print({json.dumps(payload)!r})\n"
        f"raise SystemExit({exit_code})\n"
    )
    (root / "scripts" / "eval_collect.py").write_text(script, encoding="utf-8")


def _make_initialize_repo(
    tmp_path: Path,
    *,
    data=None,
    collector_payload=None,
    collector_exit=0,
    collector_extra="",
    bundle_metadata=True,
    collector=True,
):
    root, _ = _make_repo(tmp_path, write_evidence=False)
    if bundle_metadata:
        bundle_dir = root / "prompt_bundles"
        bundle_dir.mkdir(parents=True, exist_ok=True)
        (bundle_dir / f"{INITIAL_BUNDLE}.json").write_text(
            json.dumps(
                {
                    "bundle_id": INITIAL_BUNDLE,
                    "fingerprint": INITIAL_FINGERPRINT,
                    "params": {
                        "model": "synthetic",
                        "temperature": 0.3,
                        "num_predict": 120,
                    },
                }
            ),
            encoding="utf-8",
        )
    if collector:
        payload = (
            collector_payload
            if collector_payload is not None
            else {
                "bundle": INITIAL_BUNDLE,
                "fingerprint": INITIAL_FINGERPRINT,
                "measurements": data if data is not None else _initial_measurements(),
            }
        )
        _write_fake_collector(
            root, payload, exit_code=collector_exit, extra=collector_extra
        )
    return root


def test_initialize_entry_runs_collector_writes_evidence_and_returns_payload(
    tmp_path,
):
    root = _make_initialize_repo(tmp_path)
    proc = _run_entry(root, INITIAL_REQUEST)
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == b""
    payload = json.loads(proc.stdout.decode("utf-8"))
    assert set(payload) == {"gate", "metrics", "custom", "report"}
    assert payload["gate"] == "passed"
    assert len(payload["metrics"]) == 14
    assert payload["metrics"]["quality.pass_rate"] == 95.0
    assert payload["metrics"]["rag.recall@3"] == pytest.approx(92.0)
    assert payload["custom"]["initialization"] is True
    assert payload["custom"]["rule_version"] == "R1"
    assert payload["custom"]["bundle"] == INITIAL_BUNDLE
    assert payload["custom"]["fingerprint"] == INITIAL_FINGERPRINT
    assert payload["report"]["upgrade"] is False
    assert "首测" in payload["report"]["text"]

    evidence_path = root / ".change-acceptance" / "evidence" / "current.json"
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    assert set(evidence) == {
        "head",
        "files",
        "rule_version",
        "baseline_version",
        "bundle",
        "fingerprint",
        "measurements",
    }
    assert evidence["head"] == _git_text(root, "rev-parse", "HEAD").strip()
    app_digest = hashlib.sha256((root / "app.py").read_bytes()).hexdigest()
    assert evidence["files"] == {"app.py": app_digest}
    assert evidence["rule_version"] == "R1"
    assert evidence["bundle"] == INITIAL_BUNDLE
    assert evidence["fingerprint"] == INITIAL_FINGERPRINT
    assert evidence["measurements"]["quality"]["bundle"] == INITIAL_BUNDLE
    assert not (root / "prompt_bundle_state.json").exists()


def test_initialize_entry_business_failure_exits_nonzero_without_payload(tmp_path):
    data = _initial_measurements()
    data["inject"]["data"]["leak"] = 1
    root = _make_initialize_repo(tmp_path, data=data)
    proc = _run_entry(root, INITIAL_REQUEST)
    assert proc.returncode != 0
    assert proc.stdout == b""
    assert json.loads(proc.stderr.decode("utf-8")) == {
        "error": "initial_hardline_failed"
    }


def test_initialize_entry_collector_failure_not_exposed_and_no_evidence(tmp_path):
    secret = "SECRET_CHILD_STDOUT_MARKER"
    root = _make_initialize_repo(
        tmp_path,
        collector_payload={},
        collector_exit=2,
        collector_extra=f"print({secret!r})\nprint({secret!r}, file=sys.stderr)\n",
    )
    proc = _run_entry(root, INITIAL_REQUEST)
    assert proc.returncode != 0
    assert proc.stdout == b""
    assert secret.encode("utf-8") not in proc.stderr
    assert json.loads(proc.stderr.decode("utf-8")) == {"error": "collection_failed"}
    assert not (root / ".change-acceptance" / "evidence" / "current.json").exists()


def test_initialize_entry_requires_latest_candidate_metadata(tmp_path):
    marker = tmp_path / "collector-called"
    root = _make_initialize_repo(tmp_path, bundle_metadata=False)
    script = (
        "from pathlib import Path\n"
        f"Path({str(marker)!r}).write_text('called', encoding='utf-8')\n"
        "print('{}')\n"
    )
    (root / "scripts" / "eval_collect.py").write_text(script, encoding="utf-8")
    proc = _run_entry(root, INITIAL_REQUEST)
    assert proc.returncode != 0
    assert proc.stdout == b""
    assert json.loads(proc.stderr.decode("utf-8")) == {"error": "candidate_unavailable"}
    assert not marker.exists()


def test_initialize_request_validation_and_daily_path_not_rerun(tmp_path):
    root = _make_initialize_repo(tmp_path)
    proc = _run_entry(root, {"initialize": False, "rule_version": "R1"})
    _assert_fixed_error(proc, "invalid_request")

    daily_root, _ = _make_repo(tmp_path / "daily")
    marker = tmp_path / "daily-collector-called"
    script = (
        "from pathlib import Path\n"
        f"Path({str(marker)!r}).write_text('called', encoding='utf-8')\n"
        "raise SystemExit(2)\n"
    )
    fake_collector = daily_root / "scripts" / "eval_collect.py"
    fake_collector.parent.mkdir(parents=True, exist_ok=True)
    fake_collector.write_text(script, encoding="utf-8")
    proc = _run_entry(daily_root)
    assert proc.returncode == 0
    payload = json.loads(proc.stdout.decode("utf-8"))
    assert payload["gate"] == "passed"
    assert not marker.exists()

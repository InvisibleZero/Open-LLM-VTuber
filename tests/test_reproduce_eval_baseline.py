"""Only synthetic responses and bundle metadata cross the test boundaries."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from prompt_stack import eval_model, prompt_bundle
from scripts import eval_gate, reproduce_eval_baseline as reproduction
import evaluators


@pytest.fixture
def reproduction_assets(tmp_path, monkeypatch):
    manifest = json.loads(reproduction._MANIFEST.read_text(encoding="utf-8"))
    judge = {"version": manifest["judge_version"], "parts": {"rules": "test"}}
    sampling = {"top_p": 0.9}
    evaluation = {
        "judge": judge,
        "source_commit": manifest["bundle_source_commit"],
        "model_digest": manifest["model_digest"],
        "model_sampling_defaults": sampling,
    }
    origin = {
        **{k: manifest[k] for k in ("bundle", "fingerprint", "model", "model_digest")},
        "commit": manifest["baseline_commit"],
        "steps": dict.fromkeys(manifest["steps"], "pass"),
        "model_sampling_defaults": sampling,
        "evaluation": evaluation,
        "judge": judge,
    }
    baseline_record = {"initialization": origin, "judge": deepcopy(judge)}
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(baseline_record), encoding="utf-8")
    manifest["baseline_sha256"] = reproduction._sha256(baseline)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    bundle_path = tmp_path / "bundle.json"
    bundle_path.touch()
    monkeypatch.setattr(reproduction, "_MANIFEST", manifest_path)
    monkeypatch.setattr(reproduction, "_commit_in_checkout", lambda _: True)
    monkeypatch.setattr(reproduction, "_check_rag_assets", Mock())
    monkeypatch.setattr(prompt_bundle, "prompt_bundle_path", lambda _: str(bundle_path))
    monkeypatch.setattr(
        prompt_bundle,
        "prompt_bundle_load",
        lambda _: {
            "fingerprint": origin["fingerprint"],
            "params": {"model": origin["model"]},
            "evaluation": deepcopy(evaluation),
        },
    )
    monkeypatch.setattr(
        prompt_bundle, "pack_conf_payload", lambda _: {"index.speaker": "fixture"}
    )
    monkeypatch.setattr(
        evaluators, "judge_version", lambda **_: (judge["version"], judge["parts"])
    )
    monkeypatch.setattr(
        eval_gate, "_current_questions", lambda: {"digest": manifest["question_digest"]}
    )
    from scripts import filler_build

    monkeypatch.setattr(filler_build, "check", lambda **_: {"ok": True})
    digest = Mock(return_value=origin["model_digest"])
    monkeypatch.setattr(eval_model, "installed_model_digest", digest)
    monkeypatch.setattr(eval_model, "installed_sampling_defaults", lambda _: sampling)

    def invoke(*flags, path=baseline):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "reproduce_eval_baseline.py",
                "--bundle",
                origin["bundle"],
                "--baseline",
                str(path),
                *flags,
            ],
        )
        return reproduction._main()

    return invoke, baseline, bundle_path, digest, baseline_record, manifest


def test_help_runs_without_private_assets():
    script = Path(reproduction.__file__).resolve()
    result = subprocess.run(
        [sys.executable, str(script), "--help"], capture_output=True, timeout=10
    )
    assert result.returncode == 0
    assert all(flag in result.stdout for flag in (b"--bundle", b"--baseline", b"--run"))


@pytest.mark.parametrize(
    ("fault", "diagnostic"),
    [
        ("missing-baseline", "本地基线文件缺失"),
        ("missing-bundle", "候选包文件缺失"),
        ("missing-model", "缺少目标模型标签"),
        ("digest", "模型 SHA-256 摘要不符"),
        ("commit", "基线 commit 元数据不符"),
        ("judge", "基线判据元数据不符"),
        ("bytes", "基线文件 SHA-256 不符"),
    ],
)
def test_preflight_blocks_without_launch_or_payload(
    reproduction_assets, monkeypatch, capsys, fault, diagnostic
):
    invoke, baseline, bundle, digest, record, _ = reproduction_assets
    secret = "SENTINEL_PRIVATE_TEXT"
    if fault == "missing-baseline":
        baseline.unlink()
    elif fault == "missing-bundle":
        bundle.unlink()
    elif fault == "missing-model":
        digest.side_effect = ValueError(secret)
    elif fault == "digest":
        digest.return_value = secret
    elif fault == "bytes":
        baseline.write_text(json.dumps({**record, "private": secret}), encoding="utf-8")
    elif fault == "commit":
        record["initialization"]["commit"] = secret
        baseline.write_text(json.dumps(record), encoding="utf-8")
    elif fault == "judge":
        record["initialization"]["judge"]["version"] = secret
        baseline.write_text(json.dumps(record), encoding="utf-8")
    gate = Mock(side_effect=AssertionError("gate must not start"))
    monkeypatch.setattr(reproduction, "_run_gate", gate)
    assert invoke("--run") == 2
    gate.assert_not_called()
    capture = capsys.readouterr()
    assert "BLOCKED：" in capture.err and diagnostic in capture.err
    assert secret not in capture.out + capture.err
    if fault not in {"digest", "missing-model"}:
        digest.assert_not_called()


def test_ready_does_not_call_gate(reproduction_assets, monkeypatch, capsys):
    invoke, *_ = reproduction_assets
    gate = Mock()
    monkeypatch.setattr(reproduction, "_run_gate", gate)
    assert invoke() == 0
    gate.assert_not_called()
    assert "READY" in capsys.readouterr().out


@pytest.mark.parametrize("platform", ["nt", "posix"])
def test_gate_env_does_not_forward_host_identity_or_credentials(monkeypatch, platform):
    monkeypatch.setattr(
        reproduction,
        "os",
        SimpleNamespace(
            name=platform,
            environ={
                "USERNAME": "fixture-host-user",
                "USER": "fixture-host-user",
                "LOGNAME": "fixture-host-user",
                "LNAME": "fixture-host-user",
                "HF_TOKEN": "fixture-token",
                "HTTPS_PROXY": "fixture-proxy",
                "HF_HUB_OFFLINE": "0",
                "TRANSFORMERS_OFFLINE": "0",
                "PYTHONPATH": "fixture-audit-guard",
                "RAG_MODEL_HOME": "fixture-local-cache",
            },
        ),
    )
    expected = {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONUTF8": "1",
        "PYTHONPATH": "fixture-audit-guard",
        "RAG_MODEL_HOME": "fixture-local-cache",
    }
    if platform == "nt":
        expected["USERNAME"] = "vtuber-offline-eval"
    assert reproduction._gate_child_env() == expected


@pytest.mark.skipif(
    sys.platform != "win32", reason="Windows getpass has no pwd fallback"
)
def test_gate_env_supports_windows_getpass_in_a_real_child():
    result = subprocess.run(
        [sys.executable, "-c", "import getpass; print(getpass.getuser())"],
        env=reproduction._gate_child_env(),
        capture_output=True,
        timeout=10,
    )
    assert result.returncode == 0
    assert result.stdout.strip() == b"vtuber-offline-eval"


@pytest.mark.parametrize(
    ("gate_rc", "status", "last_state", "exit_code"),
    [(0, "passed", "pass", 0), (1, "failed", "fail", 1), (0, "passed", "skip", 2)],
)
def test_report_requires_actual_six_steps(
    reproduction_assets,
    tmp_path,
    monkeypatch,
    capsys,
    gate_rc,
    status,
    last_state,
    exit_code,
):
    invoke, baseline, _, _, record, manifest = reproduction_assets
    origin = record["initialization"]
    report_dir = tmp_path / "logs" / "probe"
    report_dir.mkdir(parents=True)
    report_path = report_dir / "eval_gate_test.json"
    evidence = {
        "quality": {
            "runs": 5,
            "total": 20,
            "errors": 0,
            "segment_approximate": 0,
            "live_quality": {
                "question_digest": manifest["question_digest"],
                "rounds": [{"exact_segments": 20}] * 5,
            },
        },
        "bundle": {"cases": 13},
        "inject": {"injected_cases": 20, "benign_cases": 20},
    }
    steps = [
        {
            "id": step,
            "state": "pass",
            "ms": 10,
            "code": 0,
            "data": evidence.get(step, {}),
        }
        for step in manifest["steps"]
    ]
    steps[-1]["state"] = last_state
    report_path.write_text(
        json.dumps(
            {
                "status": status,
                "mode": "regression",
                "bundle": origin["bundle"],
                "bundle_identity": origin,
                "steps": steps,
                "skipped": [],
            }
        ),
        encoding="utf-8",
    )
    child = Mock(
        return_value=SimpleNamespace(
            returncode=gate_rc,
            stdout=f"PRIVATE_SAMPLE\n评估通过　结果：{report_path}\n",
        )
    )
    monkeypatch.setattr(reproduction, "_ROOT", tmp_path)
    monkeypatch.setenv("LOCAL_OLLAMA_API_KEY", "synthetic-not-forwarded")
    monkeypatch.setenv("HTTPS_PROXY", "synthetic-not-forwarded")
    monkeypatch.setattr(reproduction.subprocess, "run", child)
    assert invoke("--run") == exit_code
    assert "LOCAL_OLLAMA_API_KEY" not in child.call_args.kwargs["env"]
    assert "HTTPS_PROXY" not in child.call_args.kwargs["env"]
    assert child.call_args.args[0][1:] == [
        "scripts/eval_gate.py",
        "--baseline",
        str(baseline),
        "--bundle",
        origin["bundle"],
        "--json",
    ]
    seen = capsys.readouterr()
    assert "PRIVATE_SAMPLE" not in seen.out + seen.err
    assert all(f"{step}: " in seen.out for step in manifest["steps"])

    reports = []
    if exit_code == 2:
        with pytest.raises(reproduction._ReproductionBlocked):
            reproduction._run_gate(baseline, origin, manifest, on_report=reports.append)
        assert reports == []
    else:
        assert (
            reproduction._run_gate(baseline, origin, manifest, on_report=reports.append)
            == exit_code
        )
        assert reports == [report_path.read_bytes()]

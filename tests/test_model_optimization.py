import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "model_optimization.py"
BUNDLE_ID = "pb_20261221_123456_7"
FINGERPRINT = "0123456789abcdef"


@pytest.fixture
def optimizer(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("model_optimization_test", SCRIPT)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    monkeypatch.setattr(loaded, "ROOT", tmp_path)
    return loaded


def _use_loader(monkeypatch, loader):
    package = types.ModuleType("prompt_stack")
    package.__path__ = []
    module = types.ModuleType("prompt_stack.prompt_bundle")
    module.prompt_bundle_load = loader
    package.prompt_bundle = module
    monkeypatch.setitem(sys.modules, "prompt_stack", package)
    monkeypatch.setitem(sys.modules, "prompt_stack.prompt_bundle", module)


def _valid(bundle_id):
    return {
        "bundle_id": bundle_id,
        "fingerprint": FINGERPRINT,
        "static": {"persona": "calm", "constraints": "no-live"},
        "layers": {"layers": ["base"]},
        "params": {"model": "model-a"},
    }


def _log_lines(tmp_path, run_id):
    path = tmp_path / "logs" / "optimization" / f"{run_id}.jsonl"
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def test_complete_bundle_passes(optimizer, monkeypatch, tmp_path, capsys):
    calls = []

    def loader(bundle_id):
        calls.append(bundle_id)
        return _valid(bundle_id)

    _use_loader(monkeypatch, loader)
    code = optimizer.main(["--bundle", BUNDLE_ID])
    out = json.loads(capsys.readouterr().out)

    assert code == 0
    assert calls == [BUNDLE_ID]
    assert out["status"] == "awaiting_turn_evidence"
    assert out["next_step"] == "awaiting_turn_evidence"
    assert out["reason_code"] == "bundle_verified"
    assert out["bundle_id"] == BUNDLE_ID
    assert out["fingerprint"] == FINGERPRINT
    lines = _log_lines(tmp_path, out["run_id"])
    assert len(lines) == 2
    assert lines[0]["phase"] == "start"
    assert lines[1] == out


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--bundle"],
        ["--bundle", BUNDLE_ID, "--evidence"],
        [BUNDLE_ID],
        [f"--bundle={BUNDLE_ID}"],
    ],
)
def test_fragmented_or_missing_arguments_are_rejected(
    optimizer, monkeypatch, tmp_path, capsys, argv
):
    calls = []

    def loader(bundle_id):
        calls.append(bundle_id)
        return _valid(bundle_id)

    _use_loader(monkeypatch, loader)
    code = optimizer.main(argv)
    out = json.loads(capsys.readouterr().out)

    assert code == 2
    assert calls == []
    assert out["status"] == "blocked"
    assert out["reason_code"] == "invalid_arguments"
    assert "bundle_id" not in out
    assert "fingerprint" not in out
    lines = _log_lines(tmp_path, out["run_id"])
    assert len(lines) == 2
    assert lines[1] == out


def test_missing_bundle_is_blocked_and_sanitized(
    optimizer, monkeypatch, tmp_path, capsys
):
    def loader(_bundle_id):
        raise FileNotFoundError("C:/private/secret-bundle.json")

    _use_loader(monkeypatch, loader)
    code = optimizer.main(["--bundle", BUNDLE_ID])
    captured = capsys.readouterr()
    out = json.loads(captured.out)

    assert code == 2
    assert out["status"] == "blocked"
    assert out["reason_code"] == "bundle_load_failed"
    assert out["bundle_id"] == BUNDLE_ID
    assert "fingerprint" not in out
    lines = _log_lines(tmp_path, out["run_id"])
    assert len(lines) == 2
    combined = captured.out + captured.err + json.dumps(lines)
    assert "secret-bundle" not in combined
    assert "C:/private" not in combined


def test_duplicate_run_log_is_blocked_without_overwrite(
    optimizer, monkeypatch, tmp_path, capsys
):
    _use_loader(monkeypatch, lambda bundle_id: _valid(bundle_id))
    fixed_run_id = "20261221T000000000000Z_dup"
    monkeypatch.setattr(optimizer, "_new_run_id", lambda: fixed_run_id)

    assert optimizer.main(["--bundle", BUNDLE_ID]) == 0
    first_out = json.loads(capsys.readouterr().out)
    code = optimizer.main(["--bundle", BUNDLE_ID])
    out = json.loads(capsys.readouterr().out)

    assert first_out["status"] == "awaiting_turn_evidence"
    assert code == 2
    assert out["status"] == "blocked"
    assert out["reason_code"] == "log_failed"
    lines = _log_lines(tmp_path, fixed_run_id)
    assert len(lines) == 2


def test_log_failure_blocks_and_prints_terminal_json(
    optimizer, monkeypatch, tmp_path, capsys
):
    calls = []

    def loader(bundle_id):
        calls.append(bundle_id)
        return _valid(bundle_id)

    _use_loader(monkeypatch, loader)
    (tmp_path / "logs").write_text("not-a-directory", encoding="utf-8")
    code = optimizer.main(["--bundle", BUNDLE_ID])
    out = json.loads(capsys.readouterr().out)

    assert code == 2
    assert calls == []
    assert out["status"] == "blocked"
    assert out["reason_code"] == "log_failed"
    assert out["next_step"] == "restore_logging"
    assert out["bundle_id"] == BUNDLE_ID
    assert "fingerprint" not in out
    assert out["run_id"]
    assert out["utc"]


def test_turn_evidence_gate(tmp_path, monkeypatch, capsys, optimizer):
    _use_loader(monkeypatch, _valid)
    report = tmp_path / "logs/probe/eval_gate_1.json"
    turns = tmp_path / "logs/turns/a.jsonl"
    report.parent.mkdir(parents=True)
    turns.parent.mkdir(parents=True)
    report.write_text(
        json.dumps(
            {
                "bundle": BUNDLE_ID,
                "bundle_identity": {"bundle": BUNDLE_ID, "fingerprint": FINGERPRINT},
                "passed": False,
            }
        ),
        encoding="utf-8",
    )
    turn = {
        "trace_id": "trace-1",
        "output": {"text": "SECRET-CANARY"},
        "prompt": {
            "bundle": {"bundle_id": BUNDLE_ID, "fingerprint": FINGERPRINT + "-wrong"},
            "messages": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "SECRET-USER"},
            ],
        },
    }
    turns.write_text(json.dumps(turn) + "\n{not-json}\n", encoding="utf-8")
    optimizer.main(["--bundle", BUNDLE_ID])
    first = json.loads(capsys.readouterr().out)
    assert first["status"] == "awaiting_turn_evidence"
    assert first["evidence"]["reviewable_turns"] == 0
    assert first["scan_complete"] is False
    assert first["evidence"]["failed_reports"] == 1
    turn["prompt"]["bundle"]["fingerprint"] = FINGERPRINT
    turns.write_text(json.dumps(turn) + "\n", encoding="utf-8")
    optimizer.main(["--bundle", BUNDLE_ID])
    out = capsys.readouterr().out
    second = json.loads(out)
    assert second["status"] == "awaiting_review"
    assert "SECRET" not in out

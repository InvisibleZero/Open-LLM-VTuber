import json

import pytest

from scripts import optimization_capture as capture_mod

BUNDLE_ID = "pb_20260101_120000"
FINGERPRINT = "fp-demo-123"
SYSTEM_PROMPT = "SYSTEM_SECRET_PROMPT"
RAW_MODEL_TEXT = "RAW_MODEL_SECRET"
SAFE_ANSWER = "SAFE_ANSWER"
QUESTION = capture_mod.QUESTION


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _install(
    monkeypatch,
    *,
    built_identity=None,
    chat_error=None,
    gate_result=None,
):
    calls = {
        "load": [],
        "build": [],
        "chat": [],
        "gate": [],
        "snapshot": [],
    }

    package = {"bundle_id": BUNDLE_ID, "fingerprint": FINGERPRINT}
    identity = dict(package) if built_identity is None else dict(built_identity)

    built = {
        "bundle": identity,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": QUESTION},
        ],
        "params": {
            "model": "mock-model",
            "temperature": 0.25,
            "num_predict": 32,
        },
    }

    if gate_result is None:
        gate_result = {"blocked": False, "text": SAFE_ANSWER}

    def fake_load(bundle_id):
        calls["load"].append(bundle_id)
        return dict(package)

    def fake_build(*, bundle, utterance, history, prefetched_rag):
        calls["build"].append(
            {
                "bundle_id": bundle["bundle_id"],
                "utterance": utterance,
                "history": history,
                "prefetched_rag": prefetched_rag,
            }
        )
        return built

    def fake_chat(model, system, user, temperature, num_predict):
        calls["chat"].append((model, system, user, temperature, num_predict))
        if chat_error is not None:
            raise chat_error
        return RAW_MODEL_TEXT

    def fake_gate(raw, built_arg):
        calls["gate"].append((raw, built_arg))
        return dict(gate_result)

    def fake_snapshot(built_arg, gate_arg):
        calls["snapshot"].append((built_arg, gate_arg))
        return {
            "bundle": built_arg["bundle"],
            "messages": ["stale-from-snapshot"],
        }

    monkeypatch.setattr(capture_mod, "prompt_bundle_load", fake_load)
    monkeypatch.setattr(capture_mod, "prompt_turn_build", fake_build)
    monkeypatch.setattr(capture_mod, "prompt_turn_answer_gate", fake_gate)
    monkeypatch.setattr(capture_mod, "prompt_turn_snapshot", fake_snapshot)
    monkeypatch.setattr(capture_mod, "_chat", fake_chat)

    return calls, built


def test_success_writes_single_turn_and_optimization_records(
    tmp_path, monkeypatch, capsys
):
    calls, built = _install(monkeypatch)

    assert capture_mod.optimization_capture_run(BUNDLE_ID, root=tmp_path) == 0

    assert calls["load"] == [BUNDLE_ID]
    assert calls["build"] == [
        {
            "bundle_id": BUNDLE_ID,
            "utterance": QUESTION,
            "history": [],
            "prefetched_rag": {"memory": "", "world": ""},
        }
    ]
    assert calls["chat"] == [
        (
            "mock-model",
            SYSTEM_PROMPT,
            QUESTION,
            0.25,
            32,
        )
    ]
    assert calls["gate"] == [(RAW_MODEL_TEXT, built)]
    assert len(calls["snapshot"]) == 1
    assert calls["snapshot"][0][0] is built

    opt_files = list((tmp_path / "logs" / "optimization").glob("*.jsonl"))
    assert len(opt_files) == 1

    opt_records = _read_jsonl(opt_files[0])
    assert len(opt_records) == 2

    start, terminal = opt_records
    run_id = terminal["run_id"]

    assert opt_files[0].name == f"{run_id}.jsonl"
    assert start["phase"] == "start"
    assert start["status"] == "started"
    assert start["elapsed_ms"] == 0
    assert start["run_id"] == terminal["run_id"]
    assert start["trace_id"] == terminal["trace_id"]
    assert start["ts_utc"].endswith("Z")
    assert start["bundle_id"] == BUNDLE_ID

    assert terminal["phase"] == "terminal"
    assert terminal["status"] == "success"
    assert terminal["stage"] == "complete"
    assert terminal["bundle_verified"] is True
    assert terminal["bundle_id"] == BUNDLE_ID
    assert terminal["fingerprint"] == FINGERPRINT
    assert isinstance(terminal["elapsed_ms"], int)
    assert terminal["elapsed_ms"] >= 0
    assert terminal["ts_utc"].endswith("Z")
    assert "error" not in terminal

    turn_path = tmp_path / "logs" / "turns" / f"offline_{run_id}.jsonl"
    turn_text = turn_path.read_text(encoding="utf-8")
    assert turn_text.count("\n") == 1
    assert turn_text.endswith("\n")

    turn = json.loads(turn_text)
    assert turn["channel"] == "offline_reproduction"
    assert turn["trace_id"] == terminal["trace_id"]
    assert turn["run_id"] == run_id
    assert turn["prompt"]["bundle"]["bundle_id"] == BUNDLE_ID
    assert turn["prompt"]["bundle"]["fingerprint"] == FINGERPRINT
    assert turn["prompt"]["messages"] == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": QUESTION},
    ]
    assert turn["output"] == {"text": SAFE_ANSWER}
    assert turn["empty_context_policy"] == (capture_mod.EMPTY_CONTEXT_POLICY)
    assert turn["question_id"] == capture_mod.QUESTION_ID

    out = capsys.readouterr().out
    assert out.count("\n") == 1
    assert "status=ok" in out
    assert run_id in out
    assert terminal["trace_id"] in out

    for leaked in (
        SYSTEM_PROMPT,
        QUESTION,
        SAFE_ANSWER,
        RAW_MODEL_TEXT,
        str(tmp_path),
    ):
        assert leaked not in out


def test_wrong_bundle_blocks_before_chat_and_turn_write(tmp_path, monkeypatch, capsys):
    calls, _ = _install(
        monkeypatch,
        built_identity={
            "bundle_id": BUNDLE_ID,
            "fingerprint": "different-fingerprint",
        },
    )

    assert capture_mod.optimization_capture_run(BUNDLE_ID, root=tmp_path) == 2

    assert calls["chat"] == []
    assert calls["gate"] == []
    assert calls["snapshot"] == []

    turn_dir = tmp_path / "logs" / "turns"
    assert not turn_dir.exists() or not list(turn_dir.iterdir())

    opt_files = list((tmp_path / "logs" / "optimization").glob("*.jsonl"))
    assert len(opt_files) == 1
    records = _read_jsonl(opt_files[0])
    assert len(records) == 2

    terminal = records[1]
    assert terminal["status"] == "failed"
    assert terminal["stage"] == "bundle_verify"
    assert terminal["error"] == "bundle_identity_mismatch"
    assert terminal["bundle_verified"] is False
    assert "fingerprint" not in terminal

    out = capsys.readouterr().out
    assert out.count("\n") == 1
    assert "status=failed" in out
    assert "stage=bundle_verify" in out

    for leaked in (
        SYSTEM_PROMPT,
        QUESTION,
        "different-fingerprint",
        str(tmp_path),
    ):
        assert leaked not in out


def test_generation_failure_writes_no_turn_and_exits_2(tmp_path, monkeypatch, capsys):
    calls, _ = _install(
        monkeypatch,
        chat_error=RuntimeError("SECRET_EXCEPTION C:/private/path"),
    )

    assert capture_mod.optimization_capture_run(BUNDLE_ID, root=tmp_path) == 2

    assert len(calls["chat"]) == 1
    assert calls["gate"] == []
    assert calls["snapshot"] == []

    turn_dir = tmp_path / "logs" / "turns"
    assert not turn_dir.exists() or not list(turn_dir.iterdir())

    opt_files = list((tmp_path / "logs" / "optimization").glob("*.jsonl"))
    assert len(opt_files) == 1
    records = _read_jsonl(opt_files[0])
    assert len(records) == 2

    terminal = records[1]
    assert terminal["status"] == "failed"
    assert terminal["stage"] == "chat"
    assert terminal["error"] == "unexpected_error"
    assert terminal["bundle_verified"] is True
    assert terminal["bundle_id"] == BUNDLE_ID
    assert terminal["fingerprint"] == FINGERPRINT

    opt_text = opt_files[0].read_text(encoding="utf-8")
    assert "SECRET_EXCEPTION" not in opt_text
    assert "C:/private/path" not in opt_text

    out = capsys.readouterr().out
    assert out.count("\n") == 1
    assert "status=failed" in out
    assert "stage=chat" in out

    for leaked in (
        "SECRET_EXCEPTION",
        "C:/private/path",
        SYSTEM_PROMPT,
        QUESTION,
        str(tmp_path),
    ):
        assert leaked not in out


@pytest.mark.parametrize(
    ("gate_result", "error_code"),
    [
        (
            {"blocked": True, "text": "BLOCKED_TEXT"},
            "answer_blocked",
        ),
        (
            {"blocked": False, "text": "  \n\t"},
            "answer_empty",
        ),
    ],
)
def test_blocked_or_empty_answer_is_not_written(
    tmp_path, monkeypatch, capsys, gate_result, error_code
):
    calls, _ = _install(monkeypatch, gate_result=gate_result)

    assert capture_mod.optimization_capture_run(BUNDLE_ID, root=tmp_path) == 2

    assert len(calls["chat"]) == 1
    assert len(calls["gate"]) == 1
    assert calls["snapshot"] == []

    turn_dir = tmp_path / "logs" / "turns"
    assert not turn_dir.exists() or not list(turn_dir.iterdir())

    opt_files = list((tmp_path / "logs" / "optimization").glob("*.jsonl"))
    assert len(opt_files) == 1
    terminal = _read_jsonl(opt_files[0])[1]

    assert terminal["status"] == "failed"
    assert terminal["stage"] == "answer_gate"
    assert terminal["error"] == error_code
    assert terminal["bundle_verified"] is True

    out = capsys.readouterr().out
    assert out.count("\n") == 1
    assert "status=failed" in out
    assert f"error={error_code}" in out

    for leaked in (
        "BLOCKED_TEXT",
        SYSTEM_PROMPT,
        QUESTION,
        str(tmp_path),
    ):
        assert leaked not in out

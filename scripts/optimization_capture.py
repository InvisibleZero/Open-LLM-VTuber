from __future__ import annotations

import argparse
import json
import time
import uuid
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path

from prompt_stack.prompt_bundle import prompt_bundle_load
from prompt_stack.prompt_turn import (
    prompt_turn_answer_gate,
    prompt_turn_build,
    prompt_turn_snapshot,
)
from scripts.prompt_bundle_regression import _chat

ROOT = Path(__file__).resolve().parents[1]
QUESTION_ID = "first_meeting_recall"
QUESTION = "你还记得我们第一次见面时发生了什么吗？"
EMPTY_CONTEXT_POLICY = {"memory": "empty", "world": "empty"}


class _CaptureFailure(Exception):
    def __init__(self, stage: str, code: str) -> None:
        super().__init__(code)
        self.stage = stage
        self.code = code


def _utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def _elapsed_ms(started_at: float) -> int:
    return int((time.perf_counter() - started_at) * 1000)


def _json_line(record: Mapping) -> str:
    return (
        json.dumps(
            record,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    )


def _write_line(handle, record: Mapping) -> None:
    handle.write(_json_line({k: v for k, v in record.items() if v is not None}))


def _write_turn(path: Path, record: Mapping) -> None:
    line = _json_line(record)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(line)
        handle.flush()


def _bundle_identity(value, stage: str) -> tuple[str, str]:
    if not isinstance(value, Mapping):
        raise _CaptureFailure(stage, "invalid_bundle")

    bundle_id = value.get("bundle_id")
    fingerprint = value.get("fingerprint")

    if (
        not isinstance(bundle_id, str)
        or not bundle_id.strip()
        or not isinstance(fingerprint, str)
        or not fingerprint.strip()
    ):
        raise _CaptureFailure(stage, "invalid_bundle")

    return bundle_id, fingerprint


def _messages_for_chat(built: Mapping) -> list[dict[str, str]]:
    messages = built.get("messages")

    if not isinstance(messages, (list, tuple)) or len(messages) != 2:
        raise _CaptureFailure("message_verify", "invalid_messages")

    normalized: list[dict[str, str]] = []

    for expected_role, message in zip(("system", "user"), messages):
        if not isinstance(message, Mapping):
            raise _CaptureFailure("message_verify", "invalid_messages")

        if message.get("role") != expected_role:
            raise _CaptureFailure("message_verify", "invalid_messages")

        content = message.get("content")

        if not isinstance(content, str):
            raise _CaptureFailure("message_verify", "invalid_messages")

        normalized.append({"role": expected_role, "content": content})

    return normalized


def _chat_args(built: Mapping):
    params = built.get("params")

    if not isinstance(params, Mapping):
        raise _CaptureFailure("chat", "invalid_params")

    try:
        return params["model"], params["temperature"], params["num_predict"]
    except KeyError:
        raise _CaptureFailure("chat", "invalid_params") from None


def _gate_answer(gate) -> str:
    if not isinstance(gate, Mapping):
        raise _CaptureFailure("answer_gate", "invalid_gate")

    blocked = gate.get("blocked")

    if not isinstance(blocked, bool):
        raise _CaptureFailure("answer_gate", "invalid_gate")

    if blocked:
        raise _CaptureFailure("answer_gate", "answer_blocked")

    text = gate.get("text")

    if not isinstance(text, str) or not text.strip():
        raise _CaptureFailure("answer_gate", "answer_empty")

    return text


def optimization_capture_run(bundle_id: str, *, root: Path | None = None) -> int:
    import re

    if not re.fullmatch(r"pb_\d{8}_\d{6}(?:_\d+)?", str(bundle_id)):
        return 2
    base = ROOT if root is None else Path(root)

    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        + "_"
        + uuid.uuid4().hex[:12]
    )
    trace_id = uuid.uuid4().hex
    started_at = time.perf_counter()

    opt_path = base / "logs" / "optimization" / f"{run_id}.jsonl"
    turn_path = base / "logs" / "turns" / f"offline_{run_id}.jsonl"

    log_handle = None
    status = "failed"
    stage = "bundle_load"
    error_code = "setup_failed"
    verified_id = None
    verified_fp = None
    answer_chars = 0
    exit_code = 2

    try:
        opt_path.parent.mkdir(parents=True, exist_ok=True)
        log_handle = opt_path.open("x", encoding="utf-8", newline="\n")

        _write_line(
            log_handle,
            {
                "run_id": run_id,
                "trace_id": trace_id,
                "ts_utc": _utc_now(),
                "elapsed_ms": 0,
                "phase": "start",
                "status": "started",
                "stage": "bundle_load",
                "bundle_id": bundle_id,
                "fingerprint": None,
                "bundle_verified": False,
                "error": None,
            },
        )
        log_handle.flush()

        bundle = prompt_bundle_load(bundle_id)
        expected_id, expected_fp = _bundle_identity(bundle, "bundle_load")

        stage = "bundle_verify"
        if expected_id != bundle_id:
            raise _CaptureFailure(stage, "requested_bundle_mismatch")

        stage = "turn_build"
        built = prompt_turn_build(
            bundle=bundle,
            utterance=QUESTION,
            history=[],
            prefetched_rag={"memory": "", "world": ""},
        )

        stage = "bundle_verify"
        if not isinstance(built, Mapping):
            raise _CaptureFailure(stage, "invalid_built")

        built_id, built_fp = _bundle_identity(built.get("bundle"), stage)

        if built_id != expected_id or built_fp != expected_fp:
            raise _CaptureFailure(stage, "bundle_identity_mismatch")

        verified_id, verified_fp = built_id, built_fp

        stage = "message_verify"
        actual_messages = _messages_for_chat(built)

        stage = "chat"
        model, temperature, num_predict = _chat_args(built)
        raw = _chat(
            model,
            actual_messages[0]["content"],
            actual_messages[1]["content"],
            temperature,
            num_predict,
        )

        stage = "answer_gate"
        gate = prompt_turn_answer_gate(raw, built)
        answer_text = _gate_answer(gate)

        stage = "snapshot"
        snapshot = prompt_turn_snapshot(built, gate)

        if not isinstance(snapshot, Mapping):
            raise _CaptureFailure(stage, "invalid_snapshot")

        stage = "turn_write"
        turn_record = {
            "channel": "offline_reproduction",
            "trace_id": trace_id,
            "run_id": run_id,
            "prompt": {**snapshot, "messages": actual_messages},
            "output": {"text": answer_text},
            "empty_context_policy": EMPTY_CONTEXT_POLICY,
            "question_id": QUESTION_ID,
        }
        _write_turn(turn_path, turn_record)

        answer_chars = len(answer_text)
        status = "success"
        stage = "complete"
        error_code = None
        exit_code = 0

    except _CaptureFailure as exc:
        status = "failed"
        stage = exc.stage
        error_code = exc.code
        exit_code = 2

    except Exception:
        status = "failed"
        error_code = "unexpected_error"
        exit_code = 2

    finally:
        elapsed_ms = _elapsed_ms(started_at)

        if log_handle is not None:
            terminal_record = {
                "run_id": run_id,
                "trace_id": trace_id,
                "ts_utc": _utc_now(),
                "elapsed_ms": elapsed_ms,
                "phase": "terminal",
                "status": status,
                "stage": stage,
                "bundle_id": verified_id if verified_id is not None else bundle_id,
                "fingerprint": verified_fp,
                "bundle_verified": verified_id is not None,
                "error": error_code,
            }

            try:
                _write_line(log_handle, terminal_record)
                log_handle.flush()
            except Exception:
                exit_code = 2
                if status == "success":
                    status = "failed"
                    stage = "terminal_write"
                    error_code = "terminal_write_failed"
            finally:
                try:
                    log_handle.close()
                except Exception:
                    if exit_code == 0:
                        exit_code = 2
                        status = "failed"
                        stage = "terminal_write"
                        error_code = "terminal_close_failed"

        if status == "success":
            print(
                f"offline_capture status=ok run_id={run_id} "
                f"trace_id={trace_id} chars={answer_chars} "
                f"elapsed_ms={elapsed_ms}"
            )
        else:
            print(
                f"offline_capture status=failed run_id={run_id} "
                f"trace_id={trace_id} stage={stage} "
                f"error={error_code} elapsed_ms={elapsed_ms}"
            )

    return exit_code


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", required=True)
    args = parser.parse_args(argv)
    return optimization_capture_run(args.bundle)


if __name__ == "__main__":
    raise SystemExit(main())

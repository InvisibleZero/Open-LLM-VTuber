"""Validate one complete prompt bundle without activating or generating."""

from __future__ import annotations

import json
import re
import secrets
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BUNDLE_ID_RE = re.compile(r"pb_\d{8}_\d{6}(?:_\d+)?\Z")
FINGERPRINT_RE = re.compile(r"[0-9a-f]{16}\Z")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _new_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return f"{stamp}_{secrets.token_hex(4)}"


def _nonempty(value: object) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, dict)):
        return bool(value)
    return False


def _load_bundle(bundle_id: str) -> object:
    import prompt_stack.prompt_bundle as prompt_bundle

    return prompt_bundle.prompt_bundle_load(bundle_id)


def _verify_bundle(bundle_id: str) -> tuple[str | None, str | None]:
    try:
        data = _load_bundle(bundle_id)
    except Exception:
        return None, "bundle_load_failed"
    if not isinstance(data, dict) or data.get("bundle_id") != bundle_id:
        return None, "bundle_invalid"
    fingerprint = data.get("fingerprint")
    if not isinstance(fingerprint, str) or not FINGERPRINT_RE.fullmatch(fingerprint):
        return None, "bundle_invalid"
    static = data.get("static")
    layers = data.get("layers")
    params = data.get("params")
    if (
        not isinstance(static, dict)
        or not _nonempty(static.get("persona"))
        or not _nonempty(static.get("constraints"))
        or not isinstance(layers, dict)
        or not _nonempty(layers.get("layers"))
        or not isinstance(params, dict)
        or not _nonempty(params.get("model"))
    ):
        return None, "bundle_invalid"
    return fingerprint, None


def _payload(
    run_id, phase, started, status, reason, next_step, bundle_id=None, fingerprint=None
):
    record = {
        "utc": _utc_now(),
        "run_id": run_id,
        "phase": phase,
        "duration_ms": int((time.perf_counter() - started) * 1000),
        "status": status,
        "reason_code": reason,
        "next_step": next_step,
        "bundle_id": bundle_id,
        "fingerprint": fingerprint,
    }
    return {key: value for key, value in record.items() if value is not None}


def _write_line(handle, payload) -> None:
    handle.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
    handle.flush()


def _emit(payload) -> None:
    print(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))


def _close(handle) -> None:
    if handle is not None:
        try:
            handle.close()
        except Exception:
            pass


def _collect_turn_evidence(bundle_id, fingerprint):
    counts = {
        "matched_turns": 0,
        "trace_id_turns": 0,
        "output_text_turns": 0,
        "reviewable_turns": 0,
        "matched_reports": 0,
        "failed_reports": 0,
        "bad_lines": 0,
        "unreadable_files": 0,
        "bad_reports": 0,
    }

    def has_text(value):
        return isinstance(value, str) and bool(value.strip())

    def has_role(messages, role):
        if not isinstance(messages, list):
            return False
        for message in messages:
            if not isinstance(message, dict) or message.get("role") != role:
                continue
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                return True
            if isinstance(content, list) and any(
                isinstance(part, dict) and has_text(part.get("text"))
                for part in content
            ):
                return True
        return False

    try:
        turn_paths = sorted((ROOT / "logs" / "turns").glob("*.jsonl"))
    except OSError:
        counts["unreadable_files"] += 1
        turn_paths = []

    for path in turn_paths:
        try:
            handle = path.open("r", encoding="utf-8")
        except OSError:
            counts["unreadable_files"] += 1
            continue
        with handle:
            try:
                for line in handle:
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        counts["bad_lines"] += 1
                        continue
                    if not isinstance(record, dict):
                        counts["bad_lines"] += 1
                        continue
                    prompt = record.get("prompt")
                    bundle = prompt.get("bundle") if isinstance(prompt, dict) else None
                    if not isinstance(bundle, dict):
                        continue
                    if (
                        bundle.get("bundle_id") != bundle_id
                        or bundle.get("fingerprint") != fingerprint
                    ):
                        continue
                    counts["matched_turns"] += 1
                    trace_ok = has_text(record.get("trace_id"))
                    output = record.get("output")
                    text_ok = isinstance(output, dict) and has_text(output.get("text"))
                    if trace_ok:
                        counts["trace_id_turns"] += 1
                    if text_ok:
                        counts["output_text_turns"] += 1
                    roles_ok = has_role(prompt.get("messages"), "system") and has_role(
                        prompt.get("messages"), "user"
                    )
                    if trace_ok and text_ok and roles_ok:
                        counts["reviewable_turns"] += 1
            except (OSError, UnicodeDecodeError):
                counts["unreadable_files"] += 1

    try:
        report_paths = sorted((ROOT / "logs" / "probe").glob("eval_gate_*.json"))
    except OSError:
        counts["unreadable_files"] += 1
        report_paths = []

    for path in report_paths:
        try:
            with path.open("r", encoding="utf-8") as handle:
                report = json.load(handle)
        except OSError:
            counts["unreadable_files"] += 1
            continue
        except (json.JSONDecodeError, UnicodeDecodeError):
            counts["bad_reports"] += 1
            continue
        if not isinstance(report, dict):
            counts["bad_reports"] += 1
            continue
        identity = report.get("bundle_identity")
        if not isinstance(identity, dict):
            continue
        if (
            report.get("bundle") != bundle_id
            or identity.get("bundle") != bundle_id
            or identity.get("fingerprint") != fingerprint
        ):
            continue
        counts["matched_reports"] += 1
        if report.get("passed") is False:
            counts["failed_reports"] += 1

    return counts


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    started = time.perf_counter()
    run_id = _new_run_id()
    bundle_id = args[1] if len(args) == 2 and args[0] == "--bundle" else None
    reason = None
    if bundle_id is None:
        reason = "invalid_arguments"
    elif not BUNDLE_ID_RE.fullmatch(bundle_id):
        reason = "invalid_bundle_id"
        bundle_id = None

    handle = None
    try:
        log_dir = ROOT / "logs" / "optimization"
        log_dir.mkdir(parents=True, exist_ok=True)
        handle = (log_dir / f"{run_id}.jsonl").open("x", encoding="utf-8")
        start_step = "verify_bundle" if reason is None else "reject_request"
        _write_line(
            handle,
            _payload(
                run_id, "start", started, "running", "started", start_step, bundle_id
            ),
        )
    except Exception:
        _close(handle)
        terminal = _payload(
            run_id,
            "blocked",
            started,
            "blocked",
            "log_failed",
            "restore_logging",
            bundle_id,
        )
        _emit(terminal)
        return 2

    fingerprint = None
    if reason is None:
        fingerprint, reason = _verify_bundle(bundle_id)

    if reason is None:
        evidence = _collect_turn_evidence(bundle_id, fingerprint)
        read_errors = (
            evidence["bad_lines"]
            + evidence["unreadable_files"]
            + evidence["bad_reports"]
        )
        if evidence["reviewable_turns"] > 0:
            status = "awaiting_review"
        else:
            status = "awaiting_turn_evidence"
        terminal = _payload(
            run_id,
            "complete",
            started,
            status,
            "bundle_verified",
            status,
            bundle_id,
            fingerprint,
        )
        terminal["evidence"] = evidence
        terminal["scan_complete"] = read_errors == 0
        code = 0
        try:
            from scripts.optimization_review import optimization_review_lookup

            _review = optimization_review_lookup(ROOT, bundle_id, fingerprint)
            if _review is not None:
                terminal["review"] = _review
                terminal["status"] = _review["status"]
                terminal["next_step"] = _review["next_step"]
                if _review["status"] in ("blocked", "execution_failed"):
                    code = 2
        except Exception:
            terminal["status"] = "blocked"
            terminal["next_step"] = "复核异常，阻塞，不激活"
            code = 2
    else:
        next_step = {
            "invalid_arguments": "provide_bundle_argument",
            "invalid_bundle_id": "provide_valid_bundle_id",
            "bundle_load_failed": "inspect_bundle",
            "bundle_invalid": "inspect_bundle",
        }[reason]
        terminal = _payload(
            run_id, "blocked", started, "blocked", reason, next_step, bundle_id
        )
        code = 2

    try:
        _write_line(handle, terminal)
        handle.close()
    except Exception:
        _close(handle)
        terminal = _payload(
            run_id,
            "blocked",
            started,
            "blocked",
            "log_failed",
            "restore_logging",
            bundle_id,
        )
        _emit(terminal)
        return 2

    _emit(terminal)
    return code


if __name__ == "__main__":
    raise SystemExit(main())

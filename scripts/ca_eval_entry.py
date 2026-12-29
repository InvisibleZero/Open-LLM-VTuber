"""CA Eval stdin/stdout entrypoint.

The director copies this file to ``.change-acceptance/eval/eval.py``. CA runs it
with ``python -I -B <absolute path>`` from the project root. It reads one strict
UTF-8 JSON request from stdin, loads the project-root adapter explicitly, and
writes either one strict five-key JSON payload on stdout (exit 0, including
business gate failure) or a fixed sanitized error on stderr (non-zero exit).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


class _StdinError(Exception):
    pass


def _reject_constant(value):
    raise ValueError(f"invalid JSON constant: {value}")


def _no_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _read_stdin_request():
    try:
        stream = getattr(sys.stdin, "buffer", None)
        if stream is not None:
            raw = stream.read()
        else:
            raw = sys.stdin.read().encode("utf-8")
    except Exception:
        raise _StdinError from None
    if isinstance(raw, str):
        raw = raw.encode("utf-8")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise _StdinError from None
    try:
        value = json.loads(
            text,
            object_pairs_hook=_no_duplicates,
            parse_constant=_reject_constant,
        )
    except (ValueError, TypeError, json.JSONDecodeError):
        raise _StdinError from None
    if not isinstance(value, dict):
        raise _StdinError
    return value


def _write_bytes(stream, raw: bytes) -> None:
    buffer = getattr(stream, "buffer", None)
    if buffer is not None:
        buffer.write(raw)
        buffer.flush()
    else:
        stream.write(raw.decode("utf-8"))
        stream.flush()


def _write_error(code: str) -> None:
    raw = (
        json.dumps(
            {"error": code},
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
        + b"\n"
    )
    try:
        _write_bytes(sys.stderr, raw)
    except Exception:
        pass


def _resolve_project_root() -> Path:
    cwd = Path(os.getcwd())
    if (cwd / "scripts" / "eval_ca_adapter.py").is_file():
        return cwd
    here = Path(__file__).resolve()
    candidates = []
    if here.parent.name == "eval" and here.parent.parent.name == ".change-acceptance":
        candidates.append(here.parents[2])
    candidates.append(here.parent)
    candidates.append(here.parent.parent)
    for candidate in candidates:
        if (candidate / "scripts" / "eval_ca_adapter.py").is_file():
            return candidate
    raise RuntimeError("project root not found")


def _load_adapter(root: Path):
    root_text = str(root)
    if not sys.path or sys.path[0] != root_text:
        sys.path.insert(0, root_text)
    import importlib

    module = importlib.import_module("scripts.eval_ca_adapter")
    module_file = getattr(module, "__file__", None)
    if not isinstance(module_file, str):
        raise RuntimeError("adapter path unavailable")
    resolved = Path(module_file).resolve()
    resolved.relative_to(root.resolve())
    return module


def _check_payload(payload) -> None:
    if not isinstance(payload, dict) or set(payload) != {
        "gate",
        "metrics",
        "custom",
        "report",
        "measurement",
    }:
        raise ValueError("invalid payload shape")
    if payload.get("gate") not in ("passed", "failed"):
        raise ValueError("invalid gate")
    if not isinstance(payload.get("metrics"), dict):
        raise ValueError("invalid metrics")
    if not isinstance(payload.get("custom"), dict):
        raise ValueError("invalid custom")
    if not isinstance(payload.get("report"), dict):
        raise ValueError("invalid report")
    if not isinstance(payload.get("measurement"), dict):
        raise ValueError("invalid measurement")


def main() -> int:
    try:
        request = _read_stdin_request()
    except _StdinError:
        _write_error("invalid_request")
        return 2
    try:
        root = _resolve_project_root()
    except Exception:
        _write_error("project_root_invalid")
        return 2
    try:
        adapter = _load_adapter(root)
    except Exception:
        _write_error("adapter_unavailable")
        return 2
    try:
        payload = adapter.run_ca_evaluation(root, request)
    except Exception as exc:
        code = "internal_error"
        if isinstance(exc, adapter.EvalCAAdapterError) and isinstance(
            getattr(exc, "code", None), str
        ):
            code = exc.code or "internal_error"
        _write_error(code)
        return 2
    try:
        _check_payload(payload)
        raw = (
            json.dumps(
                payload,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            ).encode("utf-8")
            + b"\n"
        )
    except Exception:
        _write_error("internal_error")
        return 2
    try:
        _write_bytes(sys.stdout, raw)
    except Exception:
        _write_error("internal_error")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import URLError

_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_EXPECTED = 16
_NET = (URLError, TimeoutError, ConnectionError)
_VER = ("sha256", "identity", "params")
_EVIDENCE = "logs/optimization/{0}.plan.json", "logs/turns/offline_{0}.jsonl"


def _safe_id(run_id):
    if (
        not isinstance(run_id, str)
        or not _ID.fullmatch(run_id)
        or ".." in run_id
        or run_id.endswith(".")
    ):
        raise ValueError("invalid run_id")
    return run_id


def _classify(exc, stage):
    if exc is None:
        return None
    if stage == "generation" and isinstance(exc, _NET):
        return "DEPENDENCY_UNAVAILABLE"
    if isinstance(exc, OSError):
        return "STORAGE_FAILED"
    if isinstance(exc, RuntimeError):
        if any(token in str(exc) for token in _VER):
            return "VERSION_MISMATCH"
        return "PRECONDITION_FAILED"
    if isinstance(exc, ValueError):
        return "INVALID_INPUT"
    return "EXECUTION_FAILED"


class OptimizationEvents:
    def __init__(self, root, run_id):
        self.root, self.run_id = Path(root), _safe_id(run_id)
        self._started = time.monotonic()
        self._dir = self.root / "logs" / "optimization" / "events"
        self._path = self._dir / f"{self.run_id}.jsonl"
        self._fh = self._stage = None
        self._preconditions = {}

    def _write(self, record):
        if self._fh is None:
            self._dir.mkdir(parents=True, exist_ok=True)
            self._fh = self._path.open("x", encoding="utf-8")
        self._fh.write(
            json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        )
        self._fh.flush()
        return record

    def _record(self, event, completed, **extra):
        record = {
            "run_id": self.run_id,
            "event": event,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "duration_ms": round((time.monotonic() - self._started) * 1000, 3),
            "preconditions": dict(self._preconditions),
            "progress": {"completed": completed, "expected": _EXPECTED},
            "evidence_refs": [t.format(self.run_id) for t in _EVIDENCE],
        }
        record.update(extra)
        return record

    def stage(self, name, completed, **conditions):
        self._stage = name
        self._preconditions.update(
            {k: v for k, v in conditions.items() if isinstance(v, bool)}
        )
        return self._write(self._record("stage", completed, stage=name))

    def finish(self, status, completed, exc=None):
        record = self._record("finish", completed, status=status, stage=self._stage)
        if exc is not None:
            record["error_code"] = _classify(exc, self._stage)
        self._write(record)
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        return record


def optimization_events_read(root, run_id):
    rid = _safe_id(run_id)
    path = Path(root) / "logs" / "optimization" / "events" / f"{rid}.jsonl"
    if not path.exists():
        return None
    try:
        events = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        rid = run_id
        if not events or any(
            not isinstance(e, dict) or e.get("run_id") != rid for e in events
        ):
            raise ValueError("invalid optimization event log")
        last = events[-1]
        allowed = (
            "run_id",
            "event",
            "status",
            "stage",
            "error_code",
            "timestamp",
            "progress",
            "evidence_refs",
            "preconditions",
            "duration_ms",
        )
        record = {key: last[key] for key in allowed if key in last}
        if record.get("event") != "finish":
            record["error_code"] = "INCOMPLETE"
            record["status"] = "INCOMPLETE"
        record["rerun_allowed"] = False
        return record
    except (OSError, ValueError, TypeError):
        return {
            "error": "LOG_CORRUPTED",
            "error_code": "LOG_CORRUPTED",
            "rerun_allowed": False,
        }


def optimization_events_entry(root, run_id):
    try:
        safe_id = _safe_id(run_id)
    except ValueError:
        return None
    rel = f"logs/optimization/{safe_id}.jsonl"
    path = Path(root) / rel
    if not path.is_file():
        return None
    try:
        lines = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except (OSError, json.JSONDecodeError):
        return None
    if not lines:
        return None

    first, last = lines[0], lines[-1]
    has_freeze = "expected_sha256" in first
    if has_freeze and not (len(lines) == 1 or lines[1].get("status") == "error"):
        return None

    if has_freeze:
        stage, expected = "freeze", "result"
    elif "case_id" in first:
        stage, expected = "case", "terminal"
    elif run_id.startswith("plan-"):
        stage, expected = "plan", "final"
    else:
        return None
    error_code = None
    if last.get("event") != expected:
        status = "INCOMPLETE"
        error_code = "INCOMPLETE"
    else:
        status = last.get("status")
        if status in ("blocked", "error"):
            error_code = last.get("error_code")
            if not error_code:
                reason = str(last.get("reason") or "").lower()
                error_code = (
                    "MISSING_EVIDENCE" if "missing" in reason else "INVALID_INPUT"
                )

    entry = {
        "run_id": run_id,
        "stage": stage,
        "status": status,
        "authorized": False,
        "rerun_allowed": False,
        "evidence_refs": [rel],
    }
    if error_code:
        entry["error_code"] = error_code
    return entry

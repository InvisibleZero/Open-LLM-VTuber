"""Private definition storage and review for optimization cases."""

import hashlib
import json
import os
import sys

_REVIEWERS = {"agent", "human"}
_RELEVANCES = {"related", "insufficient", "unrelated"}
_BASE_KEYS = ("reviewer", "relevance", "rationale")
_EVIDENCE_KEYS = ("observed", "expected", "positive", "negative", "metric")


def _blocked(reason):
    return "blocked", reason, 2


def _valid_text(value):
    return isinstance(value, str) and bool(value.strip())


def _safe_cid(cid):
    return (
        isinstance(cid, str)
        and bool(cid)
        and cid not in (".", "..")
        and "/" not in cid
        and "\\" not in cid
    )


def _validate(payload):
    if not isinstance(payload, dict):
        return None
    relevance = payload.get("relevance")
    allowed = set(_BASE_KEYS)
    if relevance == "related":
        allowed.update(_EVIDENCE_KEYS)
    if set(payload) - allowed:
        return None
    if payload.get("reviewer") not in _REVIEWERS:
        return None
    if relevance not in _RELEVANCES:
        return None
    if not _valid_text(payload.get("rationale")):
        return None
    clean = {key: payload[key] for key in _BASE_KEYS}
    if relevance == "related":
        for key in _EVIDENCE_KEYS:
            if not _valid_text(payload.get(key)):
                return None
        if payload["positive"].strip() == payload["negative"].strip():
            return None
        clean.update({key: payload[key] for key in _EVIDENCE_KEYS})
    return clean


def _sha256_file(path):
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def _load_json(path):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def _write_exclusive(path, record):
    data = json.dumps(
        record, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return "exists"
    except OSError:
        return "error"
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except OSError:
        try:
            os.unlink(path)
        except OSError:
            pass
        return "error"
    return "created"


def _review_existing(definition_path, link_sha):
    record = _load_json(definition_path)
    if not isinstance(record, dict):
        return _blocked("definition_corrupt")
    if record.get("link_sha256") != link_sha:
        return _blocked("link_mismatch")
    payload = {key: value for key, value in record.items() if key != "link_sha256"}
    clean = _validate(payload)
    if clean is None:
        return _blocked("definition_invalid")
    if clean["relevance"] == "related":
        return "ready_for_design", "related", 0
    return "needs_evidence", clean["relevance"], 0


def optimization_definition_review(case_dir, cid, submit=False):
    if not _safe_cid(cid):
        return _blocked("invalid_case")
    link_path = os.path.join(case_dir, f"{cid}.link.json")
    definition_path = os.path.join(case_dir, f"{cid}.definition.json")
    if not os.path.isfile(link_path):
        return _blocked("link_missing")
    try:
        link_sha = _sha256_file(link_path)
    except OSError:
        return _blocked("link_unreadable")
    if not submit:
        if not os.path.exists(definition_path):
            return "awaiting_review", "linked", 0
        return _review_existing(definition_path, link_sha)
    try:
        payload = json.loads(sys.stdin.read())
    except (OSError, ValueError):
        return _blocked("invalid_json")
    clean = _validate(payload)
    if clean is None:
        return _blocked("invalid_definition")
    record = dict(clean)
    record["link_sha256"] = link_sha
    outcome = _write_exclusive(definition_path, record)
    if outcome == "error":
        return _blocked("write_failed")
    if outcome == "exists":
        if _load_json(definition_path) != record:
            return _blocked("definition_conflict")
    if clean["relevance"] == "related":
        return "ready_for_design", "related", 0
    return "needs_evidence", clean["relevance"], 0

"""Link optimization cases to verified prompt bundles and turn traces."""

import hashlib
import json
from pathlib import Path


def _get(obj, *keys):
    for key in keys:
        obj = obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)
    return obj


def _safe_id(value):
    return (
        isinstance(value, str)
        and value not in ("", ".", "..")
        and all(c.isalnum() or c in "._-" for c in value)
    )


def _read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _load_bundle(bid):
    try:
        from prompt_stack.prompt_bundle import prompt_bundle_load

        bundle = prompt_bundle_load(bid)
    except Exception:
        return None
    if not isinstance(bundle, dict):
        return None
    if bundle.get("bundle_id") != bid:
        return None
    fp = bundle.get("fingerprint")
    if not isinstance(fp, str) or not fp.strip():
        return None
    return bundle, fp


def _find_trace(turns_dir, tid):
    if not _safe_id(tid) or not turns_dir.is_dir():
        return None, "invalid_trace_id" if not _safe_id(tid) else "turns_missing"
    hits = []
    try:
        for path in sorted(turns_dir.glob("*.jsonl")):
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    raw = line.rstrip("\r\n")
                    record = json.loads(raw)
                    if not isinstance(record, dict):
                        raise ValueError
                    if record.get("trace_id") == tid:
                        hits.append((raw, record))
    except Exception:
        return None, "turn_corrupt"
    if not hits or len(hits) > 1:
        return None, "trace_missing" if not hits else "trace_duplicate"
    return hits[0], None


def optimization_link_check(case_dir, cid, bundle_id=None, trace_id=None):
    case_dir = Path(case_dir)
    summary = {"case_id": cid}

    def blocked(reason):
        return "blocked", reason, 2, {**summary, "reason": reason}

    if not _safe_id(cid):
        return blocked("invalid_case_id")
    link = case_dir / f"{cid}.link.json"
    existing = _read_json(link) if link.exists() else None
    if link.exists() and not isinstance(existing, dict):
        return blocked("link_corrupt")
    if bundle_id is None and trace_id is None:
        if existing is None:
            return "awaiting_evidence", "unlinked", 0, summary
        bundle_id, trace_id = existing.get("bundle_id"), existing.get("trace_id")
    elif not (_safe_id(bundle_id) and _safe_id(trace_id)):
        return blocked("invalid_args")
    case_path = case_dir / f"{cid}.json"
    try:
        case_bytes = case_path.read_bytes()
        case_obj = json.loads(case_bytes.decode("utf-8"))
    except FileNotFoundError:
        return blocked("case_missing")
    except Exception:
        return blocked("case_corrupt")
    if not (loaded := _load_bundle(bundle_id)):
        return blocked("bundle_invalid")
    bundle, fingerprint = loaded
    found, reason = _find_trace(case_dir.parents[2] / "logs" / "turns", trace_id)
    if reason:
        return blocked(reason)
    raw, rec = found
    if not isinstance(case_obj, dict):
        return blocked("case_missing")
    if _get(case_obj, "case_id") != cid:
        return blocked("case_id_mismatch")
    symptom = _get(case_obj, "symptom")
    if not isinstance(symptom, str) or not symptom.strip():
        return blocked("symptom_missing")
    bundle = _get(rec, "prompt", "bundle")
    if not isinstance(bundle, dict):
        return blocked("bundle_missing")
    if "bundle_id" not in bundle or bundle.get("bundle_id") != bundle_id:
        return blocked("bundle_id_mismatch")
    if "fingerprint" not in bundle or bundle.get("fingerprint") != fingerprint:
        return blocked("fingerprint_mismatch")
    messages = _get(rec, "prompt", "messages")
    if not isinstance(messages, list) or not messages:
        return blocked("messages_missing")
    has_system = False
    has_user = False
    for message in messages:
        if not isinstance(message, dict):
            return blocked("message_invalid")
        role = _get(message, "role")
        content = _get(message, "content")
        if role == "system":
            if not isinstance(content, str) or not content.strip():
                return blocked("system_message_missing")
            has_system = True
        elif role == "user":
            if not isinstance(content, str) or not content.strip():
                return blocked("user_message_missing")
            has_user = True
    if not has_system:
        return blocked("system_message_missing")
    if not has_user:
        return blocked("user_message_missing")
    output_text = _get(rec, "output", "text")
    if not isinstance(output_text, str) or not output_text.strip():
        return blocked("output_text_missing")
    channel = _get(rec, "channel")
    if not isinstance(channel, str) or not channel.strip():
        channel = "unknown"
    record = {
        "case_id": cid,
        "bundle_id": bundle_id,
        "fingerprint": fingerprint,
        "trace_id": trace_id,
        "turn_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
        "case_sha256": hashlib.sha256(case_bytes).hexdigest(),
        "channel": channel,
    }
    if existing is not None:
        if set(existing) != set(record) or any(
            existing.get(k) != record[k]
            for k in ("case_id", "bundle_id", "trace_id", "channel")
        ):
            return blocked("link_conflict")
        if (
            existing["case_sha256"] != record["case_sha256"]
            or existing["turn_sha256"] != record["turn_sha256"]
        ):
            return blocked("evidence_changed")
        if existing["fingerprint"] != fingerprint:
            return blocked("fingerprint_mismatch")
    else:
        try:
            with link.open("x", encoding="utf-8") as handle:
                json.dump(record, handle, ensure_ascii=False, sort_keys=True)
        except FileExistsError:
            if _read_json(link) != record:
                return blocked("link_conflict")
        except Exception:
            return blocked("link_write_failed")
    return (
        "awaiting_review",
        "linked",
        0,
        {**summary, **{k: record[k] for k in ("bundle_id", "trace_id", "channel")}},
    )

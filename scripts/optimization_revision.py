import argparse
import hashlib
import json
import re
import sys
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from scripts import optimization_plan as op

ROOT = Path(__file__).resolve().parents[1] / "logs" / "optimization"
ID_RE = re.compile(r"plan-[0-9]{8}T[0-9]{6}Z-[0-9a-f]{6}")
KEYS = ("necessity", "comparison", "pilot")
TARGET = "prompt_layer_add"
STATUS = "pending_structure_review"


class _Blocked(Exception):
    pass


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise _Blocked


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _path(plan_id, suffix):
    if not ID_RE.fullmatch(plan_id):
        raise _Blocked
    return ROOT / f"{plan_id}{suffix}"


def _answers(value):
    if not isinstance(value, dict) or set(value) != set(KEYS):
        raise _Blocked
    if any(not isinstance(value[k], str) or not value[k].strip() for k in KEYS):
        raise _Blocked
    return {k: value[k] for k in KEYS}


def _stdin_answers():
    try:
        return _answers(json.loads(sys.stdin.read()))
    except (ValueError, TypeError):
        raise _Blocked from None


def _create(path, obj):
    text = json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    data = text.encode()
    with path.open("xb") as handle:
        handle.write(data)
    return data


def _load_parent(plan_id):
    raw = _path(plan_id, ".proposal.json").read_bytes()
    proposal = json.loads(raw)
    digest = _sha(raw)
    if not isinstance(proposal, dict) or proposal.get("target") != TARGET:
        raise _Blocked
    if proposal.get("authorized", False) is not False:
        raise _Blocked
    text = _path(plan_id, ".jsonl").read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise _Blocked
    last = json.loads(lines[-1])
    if not isinstance(last, dict):
        raise _Blocked
    if last.get("run_id") != plan_id or last.get("status") != STATUS:
        raise _Blocked
    if last.get("authorized") is not False or last.get("plan_sha256") != digest:
        raise _Blocked
    if last.get("target", TARGET) != TARGET:
        raise _Blocked
    return proposal, digest


def _summary(plan_id, digest, proposal):
    return {
        "run_id": plan_id,
        "plan_sha256": digest,
        "target": proposal["target"],
        "status": STATUS,
        "fields": sorted(proposal),
    }


def _load_return(plan_id, digest):
    raw = _path(plan_id, ".return.json").read_bytes()
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise _Blocked
    if obj.get("run_id") != plan_id or obj.get("plan_sha256") != digest:
        raise _Blocked
    if not isinstance(obj.get("summary"), dict):
        raise _Blocked
    if not isinstance(obj.get("time"), str) or not obj["time"].strip():
        raise _Blocked
    return obj, _answers(obj.get("feedback")), _sha(raw)


def _return(args):
    proposal, digest = _load_parent(args.parent)
    feedback = _stdin_answers()
    now = _now()
    record = {
        "run_id": args.parent,
        "plan_sha256": digest,
        "summary": _summary(args.parent, digest, proposal),
        "time": now,
        "feedback": feedback,
    }
    data = _create(_path(args.parent, ".return.json"), record)
    out = {"run_id": args.parent, "return_sha256": _sha(data), "time": now}
    print(json.dumps(out, ensure_ascii=False, sort_keys=True))


def _show(args):
    _, digest = _load_parent(args.parent)
    obj, feedback, _ = _load_return(args.parent, digest)
    out = {
        "run_id": args.parent,
        "summary": obj["summary"],
        "time": obj["time"],
        "feedback": feedback,
    }
    print(json.dumps(out, ensure_ascii=False, sort_keys=True))


def _resubmit(args):
    proposal, parent_sha = _load_parent(args.parent)
    _, _, feedback_sha = _load_return(args.parent, parent_sha)
    answers = _stdin_answers()
    if "revision" in proposal:
        raise _Blocked
    new_proposal = deepcopy(proposal)
    new_proposal["revision"] = {
        "parent_id": args.parent,
        "parent_sha256": parent_sha,
        "feedback_sha256": feedback_sha,
        "answers": answers,
    }
    status, next_step = op.optimization_plan_upgrade(deepcopy(new_proposal))
    if status != STATUS:
        raise _Blocked
    new_id, handle = op.optimization_plan_open_log()
    try:
        if not ID_RE.fullmatch(new_id) or new_id == args.parent:
            raise _Blocked
        data = _create(_path(new_id, ".proposal.json"), new_proposal)
        new_sha = _sha(data)
        now = _now()
        base = {
            "run_id": new_id,
            "parent_id": args.parent,
            "status": status,
            "authorized": False,
            "plan_sha256": new_sha,
            "time": now,
        }
        op.optimization_plan_write(handle, {"event": "start", **base})
        op.optimization_plan_write(handle, {"event": "final", **base})
    finally:
        handle.close()
    out = {
        "run_id": new_id,
        "parent_id": args.parent,
        "status": status,
        "authorized": False,
        "plan_sha256": new_sha,
        "next_step": next_step,
    }
    print(json.dumps(out, ensure_ascii=False, sort_keys=True))
    return 2


def _parser():
    parser = _Parser()
    parser.add_argument("--parent", required=True)
    parser.add_argument(
        "--action", required=True, choices=("return", "show", "resubmit")
    )
    return parser


def main(argv=None):
    try:
        args = _parser().parse_args(argv)
        if args.action == "show":
            _show(args)
            return 0
        if args.action == "return":
            _return(args)
            return 0
        return _resubmit(args)
    except Exception:
        print("blocked", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

"""Register or restore a desensitized optimization case; no experiment binding."""

import json
import re
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "logs" / "optimization"
CASE_DIR = LOG_DIR / "cases"
CASE_RE = re.compile(r"case_[0-9a-f]{32}")
NEXT_STEP = "确认生效整包和trace"


def _log(fp, run_id, event, case_id, status, reason, ms):
    rec = {
        "utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "run_id": run_id,
        "event": event,
        "case_id": case_id,
        "status": status,
        "reason": reason,
        "elapsed_ms": ms,
    }
    fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
    fp.flush()


def _new(symptom):
    if not symptom.strip():
        return None, "blocked", "empty_symptom", 2
    CASE_DIR.mkdir(parents=True, exist_ok=True)
    cid = f"case_{uuid.uuid4().hex}"
    path = CASE_DIR / f"{cid}.json"
    try:
        f = open(path, "x", encoding="utf-8")
    except OSError:
        return None, "blocked", "write_failed", 2
    try:
        with f:
            json.dump({"case_id": cid, "symptom": symptom}, f, ensure_ascii=False)
        return cid, "awaiting_evidence", "registered", 0
    except Exception:
        path.unlink(missing_ok=True)
        return None, "blocked", "write_failed", 2


def _show(cid):
    if not CASE_RE.fullmatch(cid):
        return None, "blocked", "invalid_case_id", 2
    try:
        with open(CASE_DIR / f"{cid}.json", encoding="utf-8") as f:
            obj = json.load(f)
        if not (
            isinstance(obj, dict)
            and obj.get("case_id") == cid
            and isinstance(obj.get("symptom"), str)
            and obj["symptom"].strip()
        ):
            return cid, "blocked", "case_corrupted", 2
        return cid, "awaiting_evidence", "found", 0
    except FileNotFoundError:
        return cid, "blocked", "case_not_found", 2
    except Exception:
        return cid, "blocked", "case_corrupted", 2


def _supplement(parent, bid, tid):
    from scripts.optimization_link import optimization_link_check
    from scripts.optimization_definition import optimization_definition_review

    try:
        if not isinstance(parent, str) or not parent:
            return parent, "blocked", "parent case invalid", 2, {}
        if not isinstance(bid, str) or not bid or not isinstance(tid, str) or not tid:
            return parent, "blocked", "supplement link invalid", 2, {}

        cid, status, reason, code = _show(parent)
        if code != 0:
            return parent, "blocked", "parent case unavailable", 2, {}

        link_status, link_reason, link_code, summary = optimization_link_check(
            CASE_DIR, parent
        )
        if link_code != 0 or link_status != "awaiting_review":
            return parent, "blocked", "parent link not awaiting review", 2, {}
        if not isinstance(summary, dict):
            return parent, "blocked", "parent link summary unavailable", 2, {}
        if summary.get("bundle_id") != bid:
            return parent, "blocked", "supplement bundle mismatch", 2, {}
        old_trace = summary.get("trace_id")
        if not isinstance(old_trace, str) or not old_trace:
            return parent, "blocked", "parent trace unavailable", 2, {}
        if tid == old_trace:
            return parent, "blocked", "supplement trace not new", 2, {}

        definition = optimization_definition_review(CASE_DIR, parent)
        if not definition or definition[0] != "needs_evidence":
            return parent, "blocked", "parent definition not ready", 2, {}

        parent_path = CASE_DIR / (parent + ".json")
        parent_data = json.loads(parent_path.read_text(encoding="utf-8"))
        if not isinstance(parent_data, dict) or "symptom" not in parent_data:
            return parent, "blocked", "parent symptom unavailable", 2, {}

        child_id = (
            "case_"
            + uuid.uuid5(
                uuid.NAMESPACE_URL,
                parent + "|" + bid + "|" + tid,
            ).hex
        )
        record = {
            "case_id": child_id,
            "symptom": parent_data["symptom"],
            "parent_case": parent,
        }

        child_path = CASE_DIR / (child_id + ".json")
        try:
            with child_path.open("x", encoding="utf-8") as fh:
                json.dump(record, fh, ensure_ascii=False, indent=2)
        except FileExistsError:
            existing = json.loads(child_path.read_text(encoding="utf-8"))
            if existing != record:
                return parent, "blocked", "supplement case conflict", 2, {}

        out_status, out_reason, out_code, out_summary = optimization_link_check(
            CASE_DIR, child_id, bid, tid
        )
        if not isinstance(out_summary, dict):
            return parent, "blocked", "supplement summary unavailable", 2, {}
        merged_summary = dict(out_summary)
        merged_summary["parent_case"] = parent
        return child_id, out_status, out_reason, out_code, merged_summary
    except Exception:
        return parent, "blocked", "supplement unavailable", 2, {}


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    run_id, started = uuid.uuid4().hex, time.perf_counter()
    case_id, status, reason, code = None, "blocked", "invalid_arguments", 2
    log = None
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        log = open(LOG_DIR / f"{run_id}.jsonl", "x", encoding="utf-8")
        _log(log, run_id, "start", None, "started", "started", 0)
        if len(args) == 2 and args[0] == "--new":
            case_id, status, reason, code = _new(args[1])
        elif args and args[0] == "--link":
            if len(args) != 6 or args[2] != "--bundle" or args[4] != "--trace":
                status, reason, code, summary = (
                    "error",
                    "usage: --link CASE --bundle BID --trace TID",
                    2,
                    {},
                )
            else:
                case_id, status, reason, code = _show(args[1])
                if code == 0:
                    from scripts.optimization_link import optimization_link_check

                    status, reason, code, summary = optimization_link_check(
                        CASE_DIR, case_id, args[3], args[5]
                    )
        elif (
            len(args) >= 2
            and len(args) % 2 == 0
            and args[0] == "--show"
            and all(
                args[i] == "--feature"
                and args[i + 1].isascii()
                and "." in args[i + 1]
                and all(
                    p
                    and p[0].isalpha()
                    and p[0].islower()
                    and all(
                        c.islower() or c.isdigit() or c == "_"
                        for c in p[1:]
                    )
                    for p in args[i + 1].split(".")
                )
                for i in range(2, len(args), 2)
            )
        ):
            case_id, status, reason, code = _show(args[1])
            if code == 0 and (CASE_DIR / f"{case_id}.link.json").exists():
                from scripts.optimization_link import optimization_link_check

                status, reason, code, summary = optimization_link_check(
                    CASE_DIR, case_id
                )
        elif len(args) == 2 and args[0] == "--define":
            case_id, status, reason, code = _show(args[1])
            if code == 0:
                from scripts.optimization_link import optimization_link_check

                status, reason, code, summary = optimization_link_check(
                    CASE_DIR, case_id
                )
                if status == "awaiting_evidence":
                    status, reason, code = "blocked", "unlinked", 2
        elif (
            len(args) == 6
            and args[0] == "--supplement"
            and args[2] == "--bundle"
            and args[4] == "--trace"
        ):
            case_id, status, reason, code, summary = _supplement(
                args[1], args[3], args[5]
            )
        if status == "awaiting_review":
            from scripts.optimization_definition import optimization_definition_review

            status, reason, code = optimization_definition_review(
                CASE_DIR, case_id, submit=args[0] == "--define"
            )
    except Exception:
        status, reason, code = "blocked", "write_failed", 2
    try:
        if log is not None:
            elapsed = int((time.perf_counter() - started) * 1000)
            _log(log, run_id, "terminal", case_id, status, reason, elapsed)
    except Exception:
        status, reason, code = "blocked", "write_failed", 2
    finally:
        if log is not None:
            log.close()
    out = {
        "run_id": run_id,
        "case_id": case_id,
        "status": status,
        "reason": reason,
        "next_step": NEXT_STEP,
        "authorized": False,
    }
    summary = locals().get("summary")
    if summary is not None:
        out["summary"] = summary
    next_steps = {
        "ready_for_design": "Definition recorded; design only, no implementation.",
        "needs_evidence": "Definition recorded; collect evidence before design.",
        "awaiting_evidence": "补证据：确认 case 证据完整后执行 --link 关联 bundle 与 trace",
        "awaiting_review": "复核相关性：确认该 bundle 与 trace 确实对应当前 case",
        "blocked": "查看 reason 并修复证据后重试",
    }
    current_status = locals().get("status")
    if current_status in next_steps:
        out["next_step"] = next_steps[current_status]
    if code == 0 and args and args[0] == "--show":
        from scripts.optimization_review import optimization_review_run

        code_re = r"[A-Za-z0-9_.-]+"
        root = LOG_DIR.parent.parent
        experiments = []
        corrupt = 0
        incomplete = False
        for plan_path in sorted(LOG_DIR.glob("*.plan.json")):
            if not re.fullmatch(r"[0-9a-f]{32}\.plan\.json", plan_path.name):
                continue
            experiment_id = plan_path.name[:-10]
            try:
                plan = json.loads(plan_path.read_text(encoding="utf-8"))
            except Exception:
                plan = None
            if not isinstance(plan, dict):
                corrupt += 1
                incomplete = True
                continue
            if plan.get("source_case") != case_id:
                continue
            try:
                review = optimization_review_run(root, experiment_id)
                if not isinstance(review, dict):
                    raise ValueError
            except Exception:
                review = {
                    "status": "blocked",
                    "next_step": "retry_review",
                    "block_reason": "review_error",
                }
                incomplete = True
            run_id = review.get("run_id")
            if not (isinstance(run_id, str) and re.fullmatch(code_re, run_id)):
                run_id = experiment_id
            item = {"run_id": run_id}
            for key in ("status", "next_step", "reason", "block_reason"):
                value = review.get(key)
                if isinstance(value, str) and re.fullmatch(code_re, value):
                    item[key] = value
                for key in ("completed_rounds", "rerun_allowed", "scan_incomplete"):
                    if key in review:
                        item[key] = review[key]
            execution_context = review.get("execution_context")
            if isinstance(execution_context, dict):
                item["execution_context"] = execution_context
            experiments.append(item)
        out["experiments"] = experiments
        if len(experiments) == 1 and "next_step" in experiments[0]:
            out["next_step"] = experiments[0]["next_step"]
        elif len(experiments) > 1:
            out["next_step"] = "review_each_experiment"
        if corrupt:
            out["corrupt_plan_count"] = corrupt
        if incomplete:
            out["scan_incomplete"] = True
        if out.get("status") == "ready_for_design" and "history" not in out:
            try:
                import copy
                from scripts.experience_registry import attach

                history = attach(copy.deepcopy(out), args[3::2], root)["history"]
                if not isinstance(history, dict) or not isinstance(history.get("items"), list):
                    raise ValueError("invalid_history")
                history["status_guide"] = (
                    "items.status 为问句诊断裁决；"
                    "execution_context 为执行阶段快照；"
                    "二者均非授权。"
                )
                json.dumps(history, ensure_ascii=False)
                out["history"] = history
                try:
                    from scripts.eval_history import enrich
                    from scripts.eval_store import load

                    _enriched = enrich({"history": copy.deepcopy(history)}, lambda rid: load(root, rid))
                    _history = _enriched["history"]
                    json.dumps(_history)
                    out["history"] = _history
                except Exception:
                    history["eval_warning"] = "eval_unavailable"
            except Exception:
                out["history"] = {
                    "incomplete": True,
                    "items": [],
                    "warning": "history_unavailable",
                }
    print(json.dumps(out, ensure_ascii=False))
    return code


if __name__ == "__main__":
    raise SystemExit(main())

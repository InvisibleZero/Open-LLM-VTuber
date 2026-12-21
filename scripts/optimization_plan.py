"""Offline grounding_v1 design pre-check; design only, never runs experiments."""

import argparse
import hashlib
import json
import secrets
import time
from pathlib import Path

from scripts.optimization_review import optimization_review_run

ROOT = Path(__file__).resolve().parents[1]
FIELDS = (
    "hypothesis",
    "evidence",
    "variable",
    "control",
    "expected",
    "side_effect",
    "stop",
)
BUCKETS = ("support", "refute", "uncertain")
DOMAIN = set(range(7))


def _utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _has_text(obj, key):
    value = obj.get(key)
    return isinstance(value, str) and bool(value.strip())


def _partition_errors(plan):
    errors = []
    seen = {}
    bad_lists = False
    for bucket in BUCKETS:
        values = plan.get(bucket)
        if not isinstance(values, list):
            errors.append({"code": "bucket_not_list", "bucket": bucket})
            bad_lists = True
            continue
        bad_int, out = False, []
        for value in values:
            if isinstance(value, bool) or not isinstance(value, int):
                bad_int = True
            elif value not in DOMAIN:
                out.append(value)
            else:
                seen.setdefault(value, []).append(bucket)
        if bad_int:
            errors.append({"code": "partition_non_integer", "bucket": bucket})
        if out:
            errors.append(
                {
                    "code": "partition_out_of_range",
                    "bucket": bucket,
                    "values": sorted(set(out)),
                }
            )
    if not bad_lists:
        if not plan["support"]:
            errors.append({"code": "support_empty"})
        if not plan["refute"]:
            errors.append({"code": "refute_empty"})
    overlap = sorted(v for v, owners in seen.items() if len(owners) > 1)
    missing = sorted(DOMAIN - set(seen))
    if overlap or missing:
        errors.append(
            {
                "code": "partition_coverage",
                "missing": missing,
                "overlap": overlap,
            }
        )
    return errors


def optimization_plan_upgrade(plan):
    if not isinstance(plan, dict):
        return None
    declared = False
    targets = []
    for source, key in ((plan, "target"), (plan.get("design"), "variable")):
        if not isinstance(source, dict) or key not in source:
            continue
        value = source[key]
        if value is None:
            continue
        declared = True
        values = [value] if isinstance(value, str) else value
        if not isinstance(values, (list, tuple)):
            return ("unsupported", "reject_unsupported_target")
        for item in values:
            if not isinstance(item, str):
                return ("unsupported", "reject_unsupported_target")
            item = item.strip()
            if not item:
                return ("unsupported", "reject_unsupported_target")
            targets.append(item)
    if not declared:
        return None
    if not targets:
        return ("unsupported", "reject_unsupported_target")
    governance = {
        "eval_metric",
        "eval_baseline",
        "eval_threshold",
        "gate_rule",
        "permission",
    }
    structure = {
        "prompt_layer_add",
        "prompt_layer_remove",
        "prompt_layer_reorder",
    }
    known = governance | structure | {"question_wording"}
    if any(item not in known for item in targets):
        return ("unsupported", "reject_unsupported_target")
    if any(item in governance for item in targets):
        return ("pending_governance_review", "escalate_to_governance_review")
    if any(item in structure for item in targets):
        return ("pending_structure_review", "escalate_to_structure_review")
    return None


def optimization_plan_validate(plan):
    upgrade = optimization_plan_upgrade(plan)
    if upgrade is not None:
        return [{"code": "upgrade_required"}]
    if not isinstance(plan, dict):
        return [{"code": "plan_not_object"}]
    errors = []
    if plan.get("diagnosis") != "grounding_v1":
        errors.append({"code": "diagnosis_not_grounding_v1"})
    if plan.get("scope") != "offline_only":
        errors.append({"code": "scope_not_offline_only"})
    if plan.get("memory") != "2/2":
        errors.append({"code": "memory_precondition"})
    source_keys = [key for key in ("source_run", "source_case") if key in plan]
    if len(source_keys) != 1:
        errors.append({"code": "plan.source_selector"})
    selected_source_key = source_keys[0] if source_keys else "source_case"
    for field in [*FIELDS, selected_source_key]:  # 下方原循环体保持不变
        if not _has_text(plan, field):
            errors.append({"code": "missing_field", "field": field})
    errors.extend(_partition_errors(plan))
    return errors


def _review(source_run):
    try:
        review = optimization_review_run(ROOT, source_run)
    except Exception:
        return [{"code": "review_unavailable"}], []
    if not isinstance(review, dict):
        return [{"code": "review_invalid"}], []
    errors = []
    if review.get("status") != "rejected":
        errors.append({"code": "source_review_not_rejected"})
    checkpoint = review.get("checkpoint")
    if not isinstance(checkpoint, dict) or checkpoint.get("reviewed") is not True:
        errors.append({"code": "source_review_not_reviewed"})
    warnings = []
    regression = review.get("regression")
    if isinstance(regression, dict) and regression.get("status") == "blocked":
        warnings.append("regression_status_blocked")
    return errors, warnings


def optimization_plan_source(plan, root):
    import json
    from pathlib import Path

    errors, warnings = [], []
    if not isinstance(plan, dict):
        errors.append({"code": "plan.not_object"})
        return errors, warnings

    has_run = "source_run" in plan
    has_case = "source_case" in plan
    if has_run == has_case:
        errors.append({"code": "plan.source_selector"})
        return errors, warnings

    if has_run:
        reviewed = _review(plan["source_run"])
        if isinstance(reviewed, tuple) and len(reviewed) == 2:
            run_errors, run_warnings = reviewed
        else:
            run_errors, run_warnings = reviewed, []
        errors.extend(run_errors or [])
        warnings.extend(run_warnings or [])
        return errors, warnings

    cid = plan.get("source_case")
    if (
        not isinstance(cid, str)
        or len(cid) != 37
        or not cid.startswith("case_")
        or any(ch not in "0123456789abcdef" for ch in cid[5:])
    ):
        errors.append({"code": "source_case.invalid_id"})
        return errors, warnings

    case_dir = Path(root) / "logs/optimization/cases"
    try:
        from scripts.optimization_definition import optimization_definition_review
        from scripts.optimization_link import optimization_link_check

        link_result = optimization_link_check(case_dir, cid)
        if not isinstance(link_result, tuple) or len(link_result) != 4:
            raise ValueError
        link_status, _reason, link_code, summary = link_result
        if link_status != "awaiting_review" or link_code != 0:
            errors.append({"code": "source_case.link_rejected"})
            return errors, warnings

        definition_result = optimization_definition_review(case_dir, cid)
        if not isinstance(definition_result, tuple) or len(definition_result) != 3:
            raise ValueError
        definition_status, _reason, definition_code = definition_result
        if definition_status != "ready_for_design" or definition_code != 0:
            errors.append({"code": "source_case.definition_rejected"})
            return errors, warnings

        if "design" in plan:
            design = plan.get("design")

            def _get(obj, key):
                if isinstance(obj, dict):
                    return obj.get(key)
                return getattr(obj, key, None)

            link_path = case_dir / f"{cid}.link.json"
            link = json.loads(link_path.read_text(encoding="utf-8"))
            design_bundle = _get(design, "bundle_id")
            design_fp = _get(design, "fingerprint")
            summary_bundle = _get(summary, "bundle_id")
            link_fp = _get(link, "fingerprint")
            if not all(
                isinstance(value, str) and value
                for value in (design_bundle, design_fp, summary_bundle, link_fp)
            ):
                errors.append({"code": "source_case.design_mismatch"})
            elif design_bundle != summary_bundle or design_fp != link_fp:
                errors.append({"code": "source_case.design_mismatch"})
    except Exception:
        errors.append({"code": "source_case.review_failed"})
    return errors, warnings


def optimization_plan_open_log():
    log_dir = ROOT / "logs" / "optimization"
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    for _ in range(8):
        run_id = f"plan-{stamp}-{secrets.token_hex(3)}"
        path = log_dir / f"{run_id}.jsonl"
        try:
            return run_id, path.open("x", encoding="utf-8", newline="\n")
        except FileExistsError:
            continue
    raise OSError("run_id_exhausted")


def optimization_plan_write(handle, record):
    handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    handle.flush()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="scripts.optimization_plan")
    parser.add_argument("--plan", required=True)
    args = parser.parse_args(argv)
    started = time.monotonic()
    raw, plan, errors, warnings = None, None, [], []
    try:
        raw = Path(args.plan).read_bytes()
        plan = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        errors = [{"code": "plan_unreadable_or_invalid"}]
    digest = hashlib.sha256(raw).hexdigest() if raw is not None else None
    try:
        run_id, handle = optimization_plan_open_log()
    except OSError:
        blocked = {
            "status": "blocked",
            "plan_sha256": digest,
            "errors": [{"code": "log_unavailable"}],
            "next_step": "resolve_errors_and_rerun",
        }
        print(json.dumps(blocked, ensure_ascii=False, sort_keys=True))
        return 2
    with handle:
        optimization_plan_write(
            handle,
            {
                "event": "start",
                "at": _utc(),
                "run_id": run_id,
                "plan_sha256": digest,
            },
        )
        upgrade = optimization_plan_upgrade(plan)
        if upgrade is not None:
            status, next_step = upgrade
            required = (
                "hypothesis",
                "evidence",
                "alternative",
                "impact",
                "rollback",
                "validation",
            )
            missing = [key for key in required if not _has_text(plan, key)]
            if missing:
                status, next_step = "needs_evidence", "provide_evidence"
            else:
                proposal_path = Path(handle.name).with_suffix(".proposal.json")
                try:
                    with proposal_path.open("xb") as proposal:
                        proposal.write(raw)
                except OSError:
                    status, next_step = "blocked", "fix_proposal_write_failure"
            at = _utc()
            record = {
                "status": status,
                "run_id": run_id,
                "plan_sha256": digest,
                "missing": missing,
                "next_step": next_step,
                "authorized": False,
                "event": "final",
                "elapsed_s": time.monotonic() - started,
                "at": at,
            }
            optimization_plan_write(handle, record)
            print(json.dumps(record, ensure_ascii=False))
            return 2
        if not errors:
            errors = optimization_plan_validate(plan)
            source_errors, source_warnings = optimization_plan_source(plan, ROOT)
            errors.extend(source_errors or [])
            warnings.extend(source_warnings or [])
        status = "blocked" if errors else "ready_for_review"
        next_step = (
            "resolve_errors_and_rerun" if errors else "submit_to_director_for_review"
        )
        elapsed = round(time.monotonic() - started, 6)
        optimization_plan_write(
            handle,
            {
                "event": "final",
                "at": _utc(),
                "run_id": run_id,
                "status": status,
                "elapsed_s": elapsed,
                "plan_sha256": digest,
                "errors": errors,
                "warnings": warnings,
            },
        )
    result = {
        "run_id": run_id,
        "status": status,
        "plan_sha256": digest,
        "elapsed_s": elapsed,
        "errors": errors,
        "warnings": warnings,
        "next_step": next_step,
    }
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 2 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())

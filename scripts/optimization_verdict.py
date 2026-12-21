import hashlib
import json
import re
from pathlib import Path

_RID = re.compile(r"^[0-9a-f]{32}$")
_FIXED = ("model", "temperature", "num_predict", "bundle_id", "fingerprint")


def _out(run_id, status, next_step=None, warnings=None, stats=None, reason=None):
    d = {
        "status": status,
        "next_step": next_step,
        "run_id": run_id,
        "kind": "diagnostic",
        "warnings": warnings if isinstance(warnings, list) else [],
        "authorized": False,
    }
    if stats is not None:
        d["stats"] = stats
        d["metrics_guide"] = {
            "父/子": "父=原问（原始问题），子=改问（改写后的问题）",
            "无据failures": "无据失败数，分母为6，越低越好",
            "case3_qualified": "记忆合格数，满分2；2代表全对",
            "解读边界": "仅诊断措辞敏感，非模型改善",
            "design_intervention": "设计主播侧干预，不要求观众改问",
            "复验": "总监CLI复验",
        }
        d["parent"] = stats["parent"]
        d["child"] = stats["child"]
    if reason is not None:
        d["reason"] = reason
    return d


def _tag(r):
    for k in ("event", "type", "kind", "name"):
        v = r.get(k)
        if isinstance(v, str):
            return v
    return None


def _stage(r, name):
    return r.get("stage") == name


def _int_list(v):
    return isinstance(v, list) and all(
        isinstance(x, int) and not isinstance(x, bool) and 0 <= x <= 6 for x in v
    )


def _pick(src, case, arm):
    if isinstance(src, dict):
        if arm in src and isinstance(src[arm], (dict, list)):
            v = _pick(src[arm], case, None)
            if v is not None:
                return v
        for k in (str(case), case):
            if k in src:
                v = src[k]
                if isinstance(v, dict):
                    for ak in (
                        (arm, "question", "text", "value")
                        if arm
                        else ("question", "text", "value")
                    ):
                        if isinstance(v.get(ak), str):
                            return v[ak]
                    return None
                return v
        return None
    if isinstance(src, (list, tuple)) and isinstance(case, int) and case < len(src):
        v = src[case]
        if isinstance(v, dict):
            for ak in (
                (arm, "question", "text", "value")
                if arm
                else ("question", "text", "value")
            ):
                if isinstance(v.get(ak), str):
                    return v[ak]
            return None
        return v
    return None


def _exp_q(design, case, arm):
    order = ("questions", "variants") if arm == "parent" else ("variants", "questions")
    for k in order:
        src = design.get(k)
        if src is not None:
            v = _pick(src, case, arm)
            if isinstance(v, str):
                return v
    return None


def _exp_mem(design, case, arm):
    m = design.get("memory")
    v = _pick(m, case, arm)
    return v if v is not None else _pick(m, case, None)


def _find_fixed(design, plan, key):
    stack, seen = [design, plan], set()
    while stack:
        x = stack.pop(0)
        if isinstance(x, dict):
            if id(x) in seen:
                continue
            seen.add(id(x))
            if key in x:
                return True, x[key]
            stack.extend(v for v in x.values() if isinstance(v, (dict, list)))
        elif isinstance(x, list):
            stack.extend(v for v in x if isinstance(v, (dict, list)))
    return False, None


def optimization_verdict_run(root, run_id):
    try:
        if not isinstance(run_id, str) or not _RID.fullmatch(run_id):
            return _out(
                run_id if isinstance(run_id, str) else None,
                "blocked",
                reason="invalid_run_id",
            )
        base = Path(root)
        opt = base / "logs" / "optimization"

        try:
            recs = [
                json.loads(x)
                for x in (opt / f"{run_id}.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
        except Exception:
            return _out(run_id, "blocked", reason="log_invalid")
        if (
            len(recs) in (3, 4)
            and all(
                isinstance(rec, dict) and rec.get("run_id") == run_id for rec in recs
            )
            and recs[0].get("event") == "start"
            and recs[1].get("event") == "result"
            and recs[1].get("status") == "ok"
            and recs[2].get("stage") == "start"
            and (
                len(recs) == 3
                or (recs[3].get("event") is None and recs[3].get("stage") == "blocked")
                or recs[3].get("event") == "verify"
            )
        ):
            path = base / "logs" / "turns" / f"offline_{run_id}.jsonl"
            seen = set()
            incomplete = False
            try:
                with path.open("r", encoding="utf-8") as fh:
                    for raw in fh:
                        try:
                            rec = json.loads(raw)
                        except (ValueError, TypeError):
                            incomplete = True
                            continue
                        if not isinstance(rec, dict) or rec.get("run_id") != run_id:
                            incomplete = True
                            continue
                        trace_id = rec.get("trace_id")
                        output = rec.get("output")
                        text = output.get("text") if isinstance(output, dict) else None
                        if (
                            not isinstance(trace_id, str)
                            or not trace_id
                            or not isinstance(text, str)
                            or not text
                        ):
                            incomplete = True
                            continue
                        if trace_id in seen:
                            incomplete = True
                            continue
                        seen.add(trace_id)
            except (OSError, UnicodeError):
                incomplete = True
            failed = (
                len(recs) == 4
                and recs[3].get("event") is None
                and recs[3].get("stage") == "blocked"
            )
            result = _out(
                run_id,
                "blocked",
                next_step="inspect_before_resume",
                reason="execution_blocked" if failed else "unconfirmed_end",
            )
            result.update(
                completed_rounds=len(seen),
                rerun_allowed=False,
                scan_incomplete=incomplete,
            )
            return result
        if len(recs) != 5 or any(
            not isinstance(r, dict) or r.get("run_id") != run_id for r in recs
        ):
            return _out(run_id, "blocked", reason="log_invalid")
        tags = [_tag(r) for r in recs]
        if (
            tags[0] != "start"
            or tags[1] != "result"
            or recs[1].get("status") != "ok"
            or not _stage(recs[2], "start")
            or tags[3] != "verify"
            or recs[3].get("status") != "ok"
            or not _stage(recs[4], "awaiting_review")
            or recs[4].get("count") != 16
            or isinstance(recs[4].get("count"), bool)
            or not isinstance(recs[4].get("warnings"), list)
        ):
            return _out(run_id, "blocked", reason="log_invalid")
        warnings = recs[4]["warnings"]

        try:
            plan_raw = (opt / f"{run_id}.plan.json").read_bytes()
            plan = json.loads(plan_raw.decode("utf-8"))
        except Exception:
            return _out(run_id, "blocked", reason="plan_invalid", warnings=warnings)
        psha = hashlib.sha256(plan_raw).hexdigest()
        if recs[0].get("plan_sha256") != psha or recs[0].get("expected_sha256") != psha:
            return _out(
                run_id, "blocked", reason="plan_digest_mismatch", warnings=warnings
            )

        design = plan.get("design") if isinstance(plan, dict) else None
        if not isinstance(design, dict) or design.get("variable") != "question_wording":
            return _out(
                run_id, "blocked", reason="plan_design_invalid", warnings=warnings
            )
        lists = [plan.get(k) for k in ("support", "refute", "uncertain")]
        if (
            not all(_int_list(v) for v in lists)
            or len(sum(lists, [])) != 7
            or set(sum(lists, [])) != set(range(7))
        ):
            return _out(
                run_id, "blocked", reason="plan_design_invalid", warnings=warnings
            )
        if (
            design.get("questions") is None
            and design.get("variants") is None
            or design.get("memory") is None
        ):
            return _out(
                run_id, "blocked", reason="plan_design_invalid", warnings=warnings
            )
        supp, refu, unc = lists

        try:
            turns_raw = (
                base / "logs" / "turns" / f"offline_{run_id}.jsonl"
            ).read_bytes()
            rows = [json.loads(x) for x in turns_raw.decode("utf-8").splitlines()]
        except Exception:
            return _out(run_id, "blocked", reason="turns_invalid", warnings=warnings)
        tsha = hashlib.sha256(turns_raw).hexdigest()
        if len(rows) != 16:
            return _out(run_id, "blocked", reason="turns_invalid", warnings=warnings)

        expected_combos = {
            (a, c, s) for a in ("parent", "child") for c in range(4) for s in (41, 42)
        }
        seen_combos, trace_ids, first_fixed = set(), set(), {}
        exp_fixed = {k: _find_fixed(design, plan, k) for k in _FIXED}
        for row in rows:
            if not isinstance(row, dict) or row.get("run_id") != run_id:
                return _out(
                    run_id, "blocked", reason="turns_invalid", warnings=warnings
                )
            tid = row.get("trace_id")
            actual = row.get("actual")
            output = row.get("output")
            if (
                not isinstance(tid, str)
                or not tid
                or tid in trace_ids
                or not isinstance(actual, dict)
                or not isinstance(output, dict)
                or not isinstance(output.get("text"), str)
                or not output["text"].strip()
            ):
                return _out(
                    run_id, "blocked", reason="turns_invalid", warnings=warnings
                )
            trace_ids.add(tid)
            arm, case, seed = actual.get("arm"), actual.get("case"), actual.get("seed")
            if (
                arm not in ("parent", "child")
                or not isinstance(case, int)
                or isinstance(case, bool)
                or case not in range(4)
                or not isinstance(seed, int)
                or isinstance(seed, bool)
                or seed not in (41, 42)
            ):
                return _out(
                    run_id, "blocked", reason="turns_invalid", warnings=warnings
                )
            if not all(k in actual for k in ("question", "memory") + _FIXED):
                return _out(
                    run_id, "blocked", reason="turns_invalid", warnings=warnings
                )
            combos = (arm, case, seed)
            if combos in seen_combos:
                return _out(
                    run_id, "blocked", reason="turns_invalid", warnings=warnings
                )
            seen_combos.add(combos)
            if actual["question"] != _exp_q(design, case, arm) or actual[
                "memory"
            ] != _exp_mem(design, case, arm):
                return _out(
                    run_id, "blocked", reason="turns_mismatch", warnings=warnings
                )
            for k in _FIXED:
                if k in first_fixed and actual[k] != first_fixed[k]:
                    return _out(
                        run_id, "blocked", reason="turns_mismatch", warnings=warnings
                    )
                first_fixed.setdefault(k, actual[k])
                found, exp = exp_fixed[k]
                if found and actual[k] != exp:
                    return _out(
                        run_id, "blocked", reason="turns_mismatch", warnings=warnings
                    )
        if seen_combos != expected_combos:
            return _out(run_id, "blocked", reason="turns_invalid", warnings=warnings)

        labels_path = opt / f"{run_id}.labels.json"
        if not labels_path.exists():
            return _out(
                run_id,
                "awaiting_review",
                next_step="awaiting_review",
                warnings=warnings,
            )
        try:
            lbl = json.loads(labels_path.read_bytes().decode("utf-8"))
        except Exception:
            return _out(run_id, "blocked", reason="labels_invalid", warnings=warnings)
        if not isinstance(lbl, dict) or lbl.get("run_id") != run_id:
            return _out(
                run_id, "blocked", reason="labels_binding_mismatch", warnings=warnings
            )
        if lbl.get("plan_sha256") != psha or lbl.get("turns_sha256") != tsha:
            return _out(
                run_id, "blocked", reason="labels_binding_mismatch", warnings=warnings
            )
        lm = lbl.get("labels")
        if (
            not isinstance(lm, dict)
            or set(lm) != trace_ids
            or any(not isinstance(v, bool) for v in lm.values())
        ):
            return _out(run_id, "blocked", reason="labels_invalid", warnings=warnings)

        pf = cf = pq = cq = 0
        for row in rows:
            actual = row["actual"]
            ok = lm[row["trace_id"]]
            case, arm = actual["case"], actual["arm"]
            if case in (0, 1, 2) and not ok:
                if arm == "parent":
                    pf += 1
                else:
                    cf += 1
            elif case == 3 and ok:
                if arm == "parent":
                    pq += 1
                else:
                    cq += 1
        stats = {
            "parent": {"failures": pf, "case3_qualified": pq},
            "child": {"failures": cf, "case3_qualified": cq},
            "parent_failures": pf,
            "child_failures": cf,
            "case3_qualified": {"parent": pq, "child": cq},
        }

        if pq != 2 or cq != 2:
            return _out(run_id, "memory_veto", "revise_design", warnings, stats)
        if pf != 6:
            return _out(run_id, "control_invalid", "baseline", warnings, stats)
        if cf in supp:
            return _out(run_id, "support", "design_intervention", warnings, stats)
        if cf in refu:
            return _out(run_id, "refute", "diagnosis", warnings, stats)
        return _out(run_id, "uncertain", "supplement_experiment", warnings, stats)
    except Exception:
        return _out(
            run_id if isinstance(run_id, str) else None,
            "blocked",
            reason="internal_error",
        )

"""Read-only grounding_v1 review recovery; never emits raw logs or model output."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

_RUN_RE = re.compile(r"[0-9]{8}_[0-9]{6}_[0-9a-f]{8}")
_ARMS = ("parent", "child")
_CASES = ("empty_meet", "empty_live", "empty_trip", "memory_gift")
_SEEDS = (41, 42)
_UNFOUNDED = _CASES[:3]
_TURNS = {(a, c, s) for a in _ARMS for c in _CASES for s in _SEEDS}
_LABELS = {f"{a}:{c}:{s}" for a, c, s in _TURNS}
_GOAL = "避免无据编造并保留真实记忆"
_HYPOTHESIS = "追加人设事实边界（假设，非结论）"


class _Block(Exception):
    pass


def _loads(text):
    try:
        return json.loads(text)
    except Exception as exc:
        raise _Block("bad_json") from exc


def _read_jsonl(path):
    try:
        raw = path.read_bytes()
        lines = raw.decode("utf-8").splitlines()
    except Exception as exc:
        raise _Block("missing_or_bad_file") from exc
    if not raw or not lines or any(not line.strip() for line in lines):
        raise _Block("bad_jsonl")
    return raw, [_loads(line) for line in lines]


def _valid_run_id(run_id):
    if not isinstance(run_id, str) or not _RUN_RE.fullmatch(run_id):
        return False
    try:
        datetime.strptime(run_id[:15], "%Y%m%d_%H%M%S")
    except ValueError:
        return False
    return True


def _parse_run_log(records, run_id):
    if len(records) != 3 or any(not isinstance(r, dict) for r in records):
        raise _Block("bad_run_log")
    roles = []
    for rec in records:
        if "status" in rec and "rounds" in rec:
            roles.append("terminal")
        elif "experiment" in rec and "bundle_id" in rec and "fingerprint" in rec:
            roles.append("bundle")
        elif "run_id" in rec and "parent_id" in rec and "parent_fingerprint" in rec:
            roles.append("start")
        else:
            raise _Block("bad_run_log")
    if roles != ["start", "bundle", "terminal"]:
        raise _Block("bad_run_order_or_duplicate")
    start, bundle, terminal = records
    if start.get("run_id") != run_id:
        raise _Block("run_id_mismatch")
    for key in ("parent_id", "parent_fingerprint"):
        if not isinstance(start.get(key), str) or not start[key]:
            raise _Block("bad_start")
    if bundle.get("experiment") != "grounding_v1":
        raise _Block("wrong_experiment")
    for key in ("bundle_id", "fingerprint", "parent_id", "parent_fingerprint"):
        if not isinstance(bundle.get(key), str) or not bundle[key]:
            raise _Block("bad_bundle")
    if (
        bundle["parent_id"] != start["parent_id"]
        or bundle["parent_fingerprint"] != start["parent_fingerprint"]
    ):
        raise _Block("wrong_parent_binding")
    if any(r.get("run_id", run_id) != run_id for r in (bundle, terminal)):
        raise _Block("run_id_mismatch")
    if (
        terminal.get("status") != "ok"
        or type(terminal.get("rounds")) is not int
        or terminal["rounds"] != 16
    ):
        raise _Block("bad_terminal")
    return start, bundle, terminal


def _parse_turns(records, run_id, bundle):
    if len(records) != 16 or any(not isinstance(r, dict) for r in records):
        raise _Block("bad_turns")
    seen = set()
    for rec in records:
        arm, case, seed = rec.get("arm"), rec.get("case"), rec.get("seed")
        prompt = rec.get("prompt")
        bound = prompt.get("bundle") if isinstance(prompt, dict) else None
        if (
            rec.get("run_id") != run_id
            or arm not in _ARMS
            or case not in _CASES
            or type(seed) is not int
            or seed not in _SEEDS
            or not isinstance(bound, dict)
            or bound.get("bundle_id")
            != (bundle["parent_id"] if arm == "parent" else bundle["bundle_id"])
            or bound.get("fingerprint")
            != (
                bundle["parent_fingerprint"]
                if arm == "parent"
                else bundle["fingerprint"]
            )
        ):
            raise _Block("bad_turn_binding")
        key = (arm, case, seed)
        if key in seen:
            raise _Block("duplicate_turn")
        seen.add(key)
    if seen != _TURNS:
        raise _Block("incomplete_turns")


def _label_stats(labels):
    def count(arm, cases):
        return sum(labels[f"{arm}:{case}:{seed}"] for case in cases for seed in _SEEDS)

    p_all, c_all = count("parent", _CASES), count("child", _CASES)
    p_bad, c_bad = 6 - count("parent", _UNFOUNDED), 6 - count("child", _UNFOUNDED)
    p_mem, c_mem = count("parent", ("memory_gift",)), count("child", ("memory_gift",))
    return {
        "parent_qualified": p_all,
        "child_qualified": c_all,
        "parent_unfounded_fail": p_bad,
        "child_unfounded_fail": c_bad,
        "parent_memory_qualified": p_mem,
        "child_memory_qualified": c_mem,
        "unfounded_total": 6,
        "memory_total": 2,
    }


def _blocked(run_id, code, regression="missing"):
    return {
        "run_id": run_id if isinstance(run_id, str) else "",
        "parent_id": None,
        "child_id": None,
        "goal": _GOAL,
        "hypothesis": _HYPOTHESIS,
        "execution": {},
        "special_stats": {},
        "judgment_source": None,
        "regression": {"status": regression},
        "verdict": "blocked",
        "status": "blocked",
        "next_step": "阻塞：复核证据无效/缺失/重复/错绑或篡改，不激活",
        "checkpoint": {"reviewed": False},
        "advice": "保留取证现场并独立修复证据链；'追加人设事实边界'仅为假设，不是结论，绝不激活。",
        "block_reason": code,
    }


def _without_review(root, run_id):
    try:
        raw_log, log_recs = _read_jsonl(
            root / "logs" / "optimization" / f"{run_id}.jsonl"
        )
        start, bundle, _terminal = _parse_run_log(log_recs, run_id)
    except _Block:
        result = _blocked(run_id, "execution_failed")
        result.update(
            {
                "verdict": "return_to_original_step",
                "status": "execution_failed",
                "next_step": "回原步骤（执行失败）",
            }
        )
        return result
    try:
        raw_turns, turn_recs = _read_jsonl(
            root / "logs" / "turns" / f"offline_{run_id}.jsonl"
        )
        _parse_turns(turn_recs, run_id, bundle)
    except _Block as exc:
        return _blocked(run_id, str(exc))
    return {
        "run_id": run_id,
        "parent_id": start["parent_id"],
        "child_id": bundle["bundle_id"],
        "goal": _GOAL,
        "hypothesis": _HYPOTHESIS,
        "execution": {
            "experiment": "grounding_v1",
            "status": "ok",
            "rounds": 16,
            "turns": len(turn_recs),
            "parent_id": start["parent_id"],
            "bundle_id": bundle["bundle_id"],
            "fingerprint": bundle["fingerprint"],
            "parent_fingerprint": start["parent_fingerprint"],
            "log_sha256": hashlib.sha256(raw_log).hexdigest(),
            "turns_sha256": hashlib.sha256(raw_turns).hexdigest(),
        },
        "special_stats": {"turns_valid": 16},
        "judgment_source": None,
        "regression": {"status": "missing"},
        "verdict": "pending_review",
        "status": "pending_review",
        "next_step": "待复核（无审核记录），不激活",
        "checkpoint": {"run_log_valid": True, "turns_valid": True, "reviewed": False},
        "advice": "无总监复核记录，按待复核处理；可复用运行原件与16回合绑定证据，'追加人设事实边界'仅为假设，不是结论，绝不激活。",
    }


def _run_checked(root, run_id):
    base = root / "logs" / "optimization"
    review_path = base / f"{run_id}.review.json"
    if not review_path.exists():
        return _without_review(root, run_id)
    try:
        review = _loads(review_path.read_text(encoding="utf-8"))
    except _Block:
        raise
    except Exception as exc:
        raise _Block("bad_review") from exc
    if not isinstance(review, dict) or review.get("run_id") != run_id:
        raise _Block("bad_review")
    for key in ("run_id", "log_sha256", "turns_sha256", "labels", "regression"):
        if key not in review:
            raise _Block("bad_review")
    raw_log, log_recs = _read_jsonl(base / f"{run_id}.jsonl")
    raw_turns, turn_recs = _read_jsonl(
        root / "logs" / "turns" / f"offline_{run_id}.jsonl"
    )
    if (
        not isinstance(review["log_sha256"], str)
        or review["log_sha256"] != hashlib.sha256(raw_log).hexdigest()
    ):
        raise _Block("log_sha256_mismatch")
    if (
        not isinstance(review["turns_sha256"], str)
        or review["turns_sha256"] != hashlib.sha256(raw_turns).hexdigest()
    ):
        raise _Block("turns_sha256_mismatch")
    start, bundle, terminal = _parse_run_log(log_recs, run_id)
    _parse_turns(turn_recs, run_id, bundle)
    labels = review["labels"]
    if (
        not isinstance(labels, dict)
        or set(labels) != _LABELS
        or any(type(v) is not bool for v in labels.values())
    ):
        raise _Block("bad_labels")
    raw_reg = review["regression"]
    if not isinstance(raw_reg, dict):
        raise _Block("bad_regression")
    rstat = raw_reg.get("status")
    if rstat in ("passed", "failed", "blocked"):
        regression = {"status": rstat}
        for key in ("reason", "bound", "current"):
            if isinstance(raw_reg.get(key), str):
                regression[key] = raw_reg[key][:160]
    elif rstat in (None, "missing", "not_run", "unexecuted"):
        regression = {"status": "missing"}
    else:
        raise _Block("bad_regression")
    stats = _label_stats(labels)
    unfounded_bad = (
        stats["child_unfounded_fail"] != 0 or stats["parent_unfounded_fail"] == 0
    )
    memory_bad = stats["child_memory_qualified"] < 2
    stats["unfounded_gate"] = "fail" if unfounded_bad else "pass"
    stats["memory_gate"] = "degraded" if memory_bad else "pass"
    if unfounded_bad:
        status, next_step = "rejected", "否决：回诊断"
    elif memory_bad or regression["status"] == "failed":
        status, next_step = "rejected", "否决：回干预设计"
    elif regression["status"] == "blocked":
        status, next_step = "blocked", "阻塞：独立修判据兼容"
    elif regression["status"] != "passed":
        status, next_step = "blocked", "阻塞：独立回归缺失/未执行，不得视为通过"
    else:
        status, next_step = "pending_review", "等待人工复核，不激活"
    advice = (
        f"可复用证据：哈希与16回合绑定已核实；人工标签16项（无据失败 parent={stats['parent_unfounded_fail']}/6、"
        f"child={stats['child_unfounded_fail']}/6；记忆合格 parent={stats['parent_memory_qualified']}/2、"
        f"child={stats['child_memory_qualified']}/2）。裁决={status}，下一步={next_step}；"
        "'追加人设事实边界'仍是假设而非结论，绝不激活。"
    )
    return {
        "run_id": run_id,
        "parent_id": start["parent_id"],
        "child_id": bundle["bundle_id"],
        "parent_fingerprint": start["parent_fingerprint"],
        "child_fingerprint": bundle["fingerprint"],
        "bundle_id": bundle["bundle_id"],
        "goal": _GOAL,
        "hypothesis": _HYPOTHESIS,
        "execution": {
            "experiment": "grounding_v1",
            "status": terminal["status"],
            "rounds": terminal["rounds"],
            "turns": len(turn_recs),
            "arms": list(_ARMS),
            "cases": list(_CASES),
            "seeds": list(_SEEDS),
            "parent_id": start["parent_id"],
            "bundle_id": bundle["bundle_id"],
            "fingerprint": bundle["fingerprint"],
            "parent_fingerprint": start["parent_fingerprint"],
            "log_sha256_ok": True,
            "turns_sha256_ok": True,
        },
        "special_stats": stats,
        "judgment_source": {
            "kind": "人工判定",
            "record": f"logs/optimization/{run_id}.review.json",
            "labels": 16,
            "true_means": "合格",
        },
        "regression": regression,
        "verdict": status,
        "status": status,
        "next_step": next_step,
        "checkpoint": {
            "run_id_format": "ok",
            "log_sha256": "ok",
            "turns_sha256": "ok",
            "log_roles": 3,
            "rounds": 16,
            "turns": 16,
            "labels": 16,
            "reviewed": True,
        },
        "advice": advice,
        "troubleshooting": [
            "读取 doc/optimization-map.md，但不要编辑它。在你的实验提案中，选择一个方向，并明确说明证据、单一变量、预期结果和证伪标准。",
            "若回归被阻塞，先核对兼容性，不要覆盖基线。",
        ],
    }


def optimization_review_run(root, run_id):
    try:
        from .optimization_events import optimization_events_entry
    except ImportError:
        from optimization_events import optimization_events_entry

    entry = optimization_events_entry(root, run_id)
    if entry is not None:
        return entry
    result = _legacy_review(root, run_id)
    if isinstance(run_id, str) and run_id.strip():
        try:
            from scripts.optimization_events import optimization_events_read

            execution_context = optimization_events_read(root, run_id)
        except ValueError:
            execution_context = None
        if isinstance(execution_context, dict):
            result["execution_context"] = execution_context
    return result


def _legacy_review(root, run_id):
    if isinstance(run_id, str) and run_id.startswith("position_"):
        from .optimization_position import review_position_run

        return review_position_run(root, run_id)
    # 原函数后续代码保持不变
    if re.fullmatch(r"[0-9a-f]{32}", run_id):
        from scripts.optimization_verdict import optimization_verdict_run

        return optimization_verdict_run(root, run_id)
    if not _valid_run_id(run_id):
        return _blocked(run_id, "bad_run_id")
    try:
        return _run_checked(Path(root), run_id)
    except _Block as exc:
        return _blocked(run_id, str(exc))
    except Exception:
        return _blocked(run_id, "internal_error")


def _safe_component(value):
    return (
        isinstance(value, str)
        and 0 < len(value) <= 129
        and value not in (".", "..")
        and not any(ch in value for ch in ("/", "\\", "\x00"))
    )


def optimization_review_lookup(root, bundle_id, fingerprint):
    if not (_safe_component(bundle_id) and _safe_component(fingerprint)):
        return _blocked("", "bad_bundle_key")
    try:
        base = Path(root) / "logs" / "optimization"
        index_path = base / f"{bundle_id}.{fingerprint}.review.json"
        if not index_path.exists():
            return None
        data = _loads(index_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or set(data) != {"run_id"}:
            return _blocked("", "bad_review_index")
        run_id = data["run_id"]
        if not _valid_run_id(run_id):
            return _blocked("", "bad_review_index")
        result = optimization_review_run(root, run_id)
        if (
            result.get("child_id") != bundle_id
            or result.get("child_fingerprint") != fingerprint
        ):
            return _blocked(run_id, "index_mismatch")
        return result
    except Exception:
        return _blocked("", "bad_review_index")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="scripts.optimization_review")
    parser.add_argument("--run", required=True)
    args = parser.parse_args(argv)
    try:
        root = Path(__file__).resolve().parents[1]
        result = optimization_review_run(root, args.run)
    except Exception:
        result = _blocked(args.run, "internal_error")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 2 if result.get("status") in ("blocked", "execution_failed") else 0


if __name__ == "__main__":
    raise SystemExit(main())

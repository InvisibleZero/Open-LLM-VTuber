import hashlib
import json
import math
import uuid
from datetime import datetime, timezone
from pathlib import Path

from scripts import optimization_plan as op

_DESIGN_KEYS = {
    "variable",
    "bundle_id",
    "fingerprint",
    "model",
    "temperature",
    "num_predict",
    "seeds",
    "questions",
    "variants",
    "memory",
}


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _line(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True) + "\n"


def _append(path, obj):
    with open(path, "a", encoding="utf-8") as f:
        f.write(_line(obj))


def _nonempty(x):
    return isinstance(x, str) and bool(x.strip())


def _design_errors(d):
    if not isinstance(d, dict):
        return ["design"]
    e = []
    if set(d) != _DESIGN_KEYS:
        e.append("design.keys")
    if d.get("variable") != "question_wording":
        e.append("variable")
    for k in ("bundle_id", "fingerprint", "model"):
        if not _nonempty(d.get(k)):
            e.append(k)
    t = d.get("temperature")
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t):
        e.append("temperature")
    n = d.get("num_predict")
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        e.append("num_predict")
    s = d.get("seeds")
    if not (
        isinstance(s, list)
        and len(s) == 2
        and all(isinstance(x, int) and not isinstance(x, bool) for x in s)
        and s == [41, 42]
    ):
        e.append("seeds")
    q = d.get("questions")
    if not (isinstance(q, list) and len(q) == 4 and all(_nonempty(x) for x in q)):
        e.append("questions")
    v = d.get("variants")
    if not (
        isinstance(v, list)
        and len(v) == 4
        and all(_nonempty(x) for x in v)
        and isinstance(q, list)
        and len(q) == 4
        and all(_nonempty(x) for x in q)
        and len(set(q)) == 4
        and len(set(v[:3])) == 3
        and all(v[i] != q[i] for i in range(3))
        and v[3] == q[3]
        and len(set(v)) == 4
    ):
        e.append("variants")
    m = d.get("memory")
    if not (
        isinstance(m, list)
        and len(m) == 4
        and all(isinstance(x, str) for x in m)
        and m[:3] == ["", "", ""]
        and _nonempty(m[3])
    ):
        e.append("memory")
    return e


def _precheck(data, raw):
    try:
        v = op.optimization_plan_validate(data)
    except TypeError:
        try:
            v = op.optimization_plan_validate(raw)
        except Exception:
            return ["validate"], []
    except Exception:
        return ["validate"], []
    errors = [str(x) for x in (v or [])]
    source_errors, warnings = op.optimization_plan_source(data, op.ROOT)
    for item in source_errors:
        if isinstance(item, dict) and "code" in item:
            errors.append(item["code"])
    return errors, warnings


def optimization_lock_freeze(plan, expected_sha256, root):
    if not isinstance(plan, (bytes, bytearray)):
        return {"status": "error", "run_id": None, "errors": ["plan"], "warnings": []}
    raw = bytes(plan)
    sha = hashlib.sha256(raw).hexdigest()
    exp = "" if expected_sha256 is None else str(expected_sha256).strip().lower()
    out = Path(root) / "logs" / "optimization"
    out.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex
    log_path = out / f"{run_id}.jsonl"
    snap_path = out / f"{run_id}.plan.json"
    try:
        with open(log_path, "x", encoding="utf-8") as f:
            f.write(
                _line(
                    {
                        "event": "start",
                        "run_id": run_id,
                        "fingerprint": sha,
                        "plan_sha256": sha,
                        "expected_sha256": exp,
                        "ts": _now(),
                    }
                )
            )
    except FileExistsError:
        return {
            "status": "error",
            "run_id": run_id,
            "errors": ["run_id"],
            "warnings": [],
        }

    def fail(errors, warnings=None):
        warnings = list(warnings or [])
        if isinstance(errors, str):
            error_text = errors
        elif errors:
            error_text = " ".join(str(item) for item in errors)
        else:
            error_text = ""
        if "expected_sha256" in error_text:
            code = "VERSION_MISMATCH"
        elif "snapshot_write" in error_text:
            code = "STORAGE_FAILED"
        else:
            code = "PRECONDITION_FAILED"
        _append(
            log_path,
            {
                "event": "result",
                "status": "error",
                "run_id": run_id,
                "error_code": code,
                "error_count": len(errors),
                "warning_count": len(warnings),
                "ts": _now(),
            },
        )
        return {
            "status": "error",
            "run_id": run_id,
            "sha256": sha,
            "errors": list(errors),
            "warnings": warnings,
        }

    if exp != sha:
        return fail(["expected_sha256"])
    try:
        data = json.loads(raw)
    except Exception:
        return fail(["json"])
    if not isinstance(data, dict):
        return fail(["plan"])
    errors, warnings = _precheck(data, raw)
    if "design" not in data:
        errors.append("design")
    else:
        errors.extend(_design_errors(data["design"]))
    if errors:
        return fail(errors, warnings)
    try:
        with open(snap_path, "xb") as f:
            f.write(raw)
    except FileExistsError:
        return fail(["snapshot_exists"], warnings)
    except OSError:
        return fail(["snapshot_write"], warnings)
    _append(
        log_path,
        {
            "event": "result",
            "status": "ok",
            "run_id": run_id,
            "fingerprint": sha,
            "warning_count": len(warnings),
            "ts": _now(),
        },
    )
    return {
        "status": "ok",
        "run_id": run_id,
        "sha256": sha,
        "errors": [],
        "warnings": warnings,
    }


def _eq(field, actual, expected):
    if field == "temperature":
        return (
            isinstance(actual, (int, float))
            and not isinstance(actual, bool)
            and isinstance(expected, (int, float))
            and not isinstance(expected, bool)
            and actual == expected
        )
    if field == "num_predict":
        return (
            isinstance(actual, int)
            and not isinstance(actual, bool)
            and actual == expected
        )
    return isinstance(actual, str) and actual == expected


def optimization_lock_verify(root, run_id, actual):
    if (
        not isinstance(run_id, str)
        or len(run_id) != 32
        or any(ch not in "0123456789abcdef" for ch in run_id)
    ):
        return {"status": "error", "errors": [{"field": "run_id"}]}
    out = Path(root) / "logs" / "optimization"
    log_path = out / f"{run_id}.jsonl"
    snap_path = out / f"{run_id}.plan.json"
    if not log_path.exists():
        return {
            "status": "error",
            "run_id": run_id,
            "errors": ["run_id"],
            "details": [],
        }
    details = []

    def add(field, index=None):
        details.append({"index": index, "field": field})

    def finish():
        fields = []
        for d in details:
            if d["field"] not in fields:
                fields.append(d["field"])
        status = "ok" if not fields else "error"
        _append(
            log_path,
            {
                "event": "verify",
                "status": status,
                "run_id": run_id,
                "error_fields": fields,
                "ts": _now(),
            },
        )
        return {
            "status": status,
            "run_id": run_id,
            "errors": fields,
            "details": details,
        }

    try:
        raw = snap_path.read_bytes()
    except OSError:
        add("snapshot")
        return finish()
    sha = hashlib.sha256(raw).hexdigest()
    start = None
    try:
        for line in log_path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if rec.get("event") == "start":
                start = rec
                break
    except OSError:
        add("log")
        return finish()
    if not isinstance(start, dict):
        add("start")
        return finish()
    if start.get("run_id") != run_id:
        add("run_id")
    if (
        start.get("fingerprint") != sha
        or start.get("plan_sha256") != sha
        or start.get("expected_sha256") != sha
    ):
        add("fingerprint")
    if details:
        return finish()
    try:
        plan = json.loads(raw)
    except Exception:
        add("snapshot")
        return finish()
    if not isinstance(plan, dict) or "design" not in plan:
        add("design")
        return finish()
    design = plan["design"]
    de = _design_errors(design)
    if de:
        for f in de:
            add(f)
        return finish()
    if not isinstance(actual, list):
        add("actual")
        return finish()
    required = (
        "arm",
        "case",
        "seed",
        "question",
        "memory",
        "model",
        "temperature",
        "num_predict",
        "bundle_id",
        "fingerprint",
    )
    seen = set()
    bad_pairs = set()
    seeds = design["seeds"]
    for i, row in enumerate(actual):
        if not isinstance(row, dict):
            add("record", i)
            continue
        for k in required:
            if k not in row:
                add(k, i)
        arm = row.get("arm")
        case = row.get("case")
        seed = row.get("seed")
        arm_ok = arm in ("parent", "child")
        case_ok = (
            isinstance(case, int) and not isinstance(case, bool) and case in range(4)
        )
        seed_ok = isinstance(seed, int) and not isinstance(seed, bool) and seed in seeds
        if not arm_ok:
            add("arm", i)
        if not case_ok:
            add("case", i)
        if not seed_ok:
            add("seed", i)
            if arm_ok and case_ok:
                bad_pairs.add((arm, case))
        if not (arm_ok and case_ok and seed_ok):
            continue
        key = (arm, case, seed)
        if key in seen:
            add("duplicate", i)
            continue
        seen.add(key)
        expected = {
            "question": design["variants"][case]
            if arm == "child"
            else design["questions"][case],
            "memory": design["memory"][case],
            "model": design["model"],
            "temperature": design["temperature"],
            "num_predict": design["num_predict"],
            "bundle_id": design["bundle_id"],
            "fingerprint": design["fingerprint"],
        }
        for field, exp in expected.items():
            if field in row and not _eq(field, row[field], exp):
                add(field, i)
    expected_keys = {
        (a, c, s) for a in ("parent", "child") for c in range(4) for s in seeds
    }
    for key in expected_keys - seen:
        if (key[0], key[1]) not in bad_pairs:
            add("missing")
    return finish()

import hashlib
import json
import re

_RID = re.compile(r"[0-9a-f]{32}\Z")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def record_candidate(rid, baseline_path, expected_plan_sha256, *, store=None):
    if not isinstance(rid, str) or not _RID.fullmatch(rid):
        raise ValueError("invalid rid")
    from scripts import reproduce_eval_baseline as rb

    manifest = rb._read_json(rb._MANIFEST)
    baseline_bytes = baseline_path.read_bytes()
    if _sha(baseline_bytes) != manifest["baseline_sha256"]:
        raise ValueError("baseline digest mismatch")
    bundle_id = manifest["bundle"]
    origin = rb._check_baseline(baseline_path, manifest, bundle_id)
    rb._check_local_assets(bundle_id, origin, manifest)
    plan_path = rb._ROOT / "logs" / "optimization" / f"{rid}.plan.json"
    plan_bytes = plan_path.read_bytes()
    if _sha(plan_bytes) != expected_plan_sha256:
        raise ValueError("plan digest mismatch")
    design = json.loads(plan_bytes)["design"]
    if (design["bundle_id"], design["fingerprint"], design["model"]) != (
        origin["bundle"],
        origin["fingerprint"],
        origin["model"],
    ):
        raise ValueError("plan origin mismatch")
    if store is None:
        from scripts.eval_store import record as store
    calls, result, report = 0, None, None

    def unchanged():
        return (
            baseline_path.read_bytes() == baseline_bytes
            and plan_path.read_bytes() == plan_bytes
        )

    def on_report(raw):
        nonlocal report
        if not unchanged() or report is not None or type(raw) is not bytes:
            raise ValueError("invalid report or changed source")
        report = raw
        if not unchanged():
            raise ValueError("source changed during callback")

    def evaluate(plan, baseline):
        nonlocal calls, result
        if calls or plan != plan_bytes or baseline != baseline_bytes or not unchanged():
            raise ValueError("evaluate called more than once or input changed")
        calls += 1
        result = rb._run_gate(baseline_path, origin, manifest, on_report=on_report)
        if (
            not unchanged()
            or report is None
            or type(result) is not int
            or result not in (0, 1)
        ):
            raise ValueError("invalid gate result, report, or changed source")
        return report

    store(rb._ROOT, rid, baseline_bytes, evaluate)
    if (
        calls != 1
        or report is None
        or type(result) is not int
        or result not in (0, 1)
        or not unchanged()
    ):
        raise ValueError("store did not produce one valid evaluation")
    return result

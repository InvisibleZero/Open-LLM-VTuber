import argparse
import hashlib
import json
import sys
from pathlib import Path

from scripts.optimization_lock import (
    optimization_lock_freeze,
    optimization_lock_verify,
)

ROOT = Path(__file__).resolve().parents[1]


def emit(run_id, count, status, warnings):
    data = {
        "run_id": run_id,
        "mode": "dry-run",
        "count": count,
        "status": status,
        "warnings": warnings,
    }
    print(json.dumps(data, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--plan", required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    run_id, warnings = "", []
    if not args.dry_run:
        emit(run_id, 0, "blocked", warnings)
        return 2
    try:
        raw = Path(args.plan).read_bytes()
        frozen = optimization_lock_freeze(raw, args.sha256, ROOT)
        run_id, warnings = frozen.get("run_id", ""), frozen.get("warnings", [])
        if frozen.get("status") != "ok" or not run_id:
            raise ValueError
        plan_path = ROOT / "logs" / "optimization" / f"{run_id}.plan.json"
        frozen_raw = plan_path.read_bytes()
        if hashlib.sha256(frozen_raw).hexdigest().lower() != args.sha256.lower():
            raise ValueError
        design = json.loads(frozen_raw)["design"]
        if design.get("model") != "mock":
            raise ValueError
        tail = {
            k: design[k]
            for k in ("model", "temperature", "num_predict", "bundle_id", "fingerprint")
        }
        requests = []
        for arm in ("parent", "child"):
            for case in range(4):
                for seed in design["seeds"]:
                    q = design["questions" if arm == "parent" else "variants"][case]
                    requests.append(
                        {
                            "arm": arm,
                            "case": case,
                            "seed": seed,
                            "question": q,
                            "memory": design["memory"][case],
                            **tail,
                        }
                    )
        if len(requests) != 16:
            raise ValueError
        req_path = plan_path.with_name(f"{run_id}.requests.jsonl")
        with open(req_path, "x", encoding="utf-8") as handle:
            for request in requests:
                handle.write(json.dumps(request, ensure_ascii=False) + "\n")
        with req_path.open(encoding="utf-8") as handle:
            actual = [json.loads(line) for line in handle if line.strip()]
        verdict = optimization_lock_verify(ROOT, run_id, actual)
        if verdict.get("status") != "ok" or verdict.get("errors"):
            raise ValueError
        emit(run_id, len(requests), "ok", warnings)
        return 0
    except Exception:
        emit(run_id, 0, "blocked", warnings)
        return 2


if __name__ == "__main__":
    sys.exit(main())

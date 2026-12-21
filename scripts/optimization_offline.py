# scripts/optimization_offline.py
import argparse
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from prompt_stack.prompt_bundle import prompt_bundle_load
from prompt_stack.prompt_turn import (
    prompt_marker_wrap,
    prompt_turn_answer_gate,
    prompt_turn_build,
    prompt_turn_snapshot,
)
from scripts.optimization_lock import optimization_lock_freeze, optimization_lock_verify
from scripts.prompt_bundle_regression import _chat

ROOT = Path(__file__).resolve().parents[1]
PKEYS = ("model", "temperature", "num_predict")


def _need(ok, why):
    if not ok:
        raise RuntimeError(why)


def _journal(run_id, stage, elapsed_ms, count, warnings):
    path = ROOT / "logs" / "optimization" / f"{run_id}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "run_id": run_id,
        "utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "stage": stage,
        "elapsed_ms": elapsed_ms,
        "count": count,
        "warnings": warnings,
    }
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()


def _four(v):
    return (
        isinstance(v, list)
        and len(v) == 4
        and all(isinstance(x, str) and x.strip() for x in v)
    )


def _params_ok(v, d):
    return isinstance(v, dict) and all(v.get(k) == d[k] for k in PKEYS)


def _design(plan):
    _need(isinstance(plan, dict) and isinstance(plan.get("design"), dict), "plan")
    d = plan["design"]
    _need(
        all(
            isinstance(d.get(k), str) and d[k].strip()
            for k in ("bundle_id", "fingerprint", "model")
        ),
        "design",
    )
    t, n = d.get("temperature"), d.get("num_predict")
    _need(isinstance(t, (int, float)) and not isinstance(t, bool), "temperature")
    _need(isinstance(n, int) and not isinstance(n, bool) and n > 0, "num_predict")
    _need(all(_four(d.get(k)) for k in ("questions", "variants")), "lists")
    return d


def _check_bundle(b, d):
    _need(isinstance(b, dict), "bundle")
    _need(
        not (
            b.get("mock")
            or b.get("is_mock")
            or b.get("real") is False
            or b.get("kind") == "mock"
            or b.get("source") == "mock"
        ),
        "mock",
    )
    _need(
        b.get("bundle_id", b.get("id")) == d["bundle_id"]
        and b.get("fingerprint") == d["fingerprint"],
        "identity",
    )
    _need(_params_ok(b.get("params"), d), "params")


def _check_built(built, d, q, memory):
    _need(isinstance(built, dict), "build")
    ref, params = built.get("bundle"), built.get("params")
    _need(
        isinstance(ref, dict)
        and ref.get("bundle_id", ref.get("id")) == d["bundle_id"]
        and ref.get("fingerprint") == d["fingerprint"]
        and _params_ok(params, d),
        "ref",
    )
    msgs = built.get("messages")
    _need(
        isinstance(msgs, list)
        and len(msgs) == 2
        and all(isinstance(m, dict) for m in msgs)
        and [m.get("role") for m in msgs] == ["system", "user"],
        "messages",
    )
    system, user = msgs[0].get("content"), msgs[1].get("content")
    _need(
        isinstance(system, str)
        and memory in system
        and user == prompt_marker_wrap(q, "INJ01"),
        "prompt",
    )
    return system, user, msgs


def _run(run_id, sha256, done, events):
    events.stage("plan", 0, plan_frozen=True)
    frozen = (ROOT / "logs" / "optimization" / f"{run_id}.plan.json").read_bytes()
    _need(hashlib.sha256(frozen).hexdigest() == sha256.lower(), "sha256")
    d = _design(json.loads(frozen))
    events.stage("bundle", 0, plan_verified=True)
    b = prompt_bundle_load(d["bundle_id"])
    _check_bundle(b, d)
    _need(d["model"] != "mock", "model")
    path = ROOT / "logs" / "turns" / f"offline_{run_id}.jsonl"
    events.stage("storage", 0, bundle_verified=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as fh:
        for case in range(4):
            memory = d["memory"][case]
            for arm, q in (
                ("parent", d["questions"][case]),
                ("child", d["variants"][case]),
            ):
                for seed in d["seeds"]:
                    events.stage("compose", done[0])
                    built = prompt_turn_build(
                        bundle=b,
                        utterance=q,
                        history=[],
                        marker="INJ01",
                        prefetched_rag={"memory": memory, "world": ""},
                    )
                    system, user, msgs = _check_built(built, d, q, memory)
                    model, temperature, num_predict = (
                        d["model"],
                        d["temperature"],
                        d["num_predict"],
                    )
                    events.stage("generation", done[0], prompt_verified=True)
                    raw = _chat(
                        model, system, user, temperature, num_predict, seed=seed
                    )
                    events.stage("output_gate", done[0])
                    gate = prompt_turn_answer_gate(raw, built)
                    _need(
                        gate.get("blocked") is False and gate["text"].strip(), "answer"
                    )
                    actual = {
                        "arm": arm,
                        "case": case,
                        "seed": seed,
                        "question": q,
                        "memory": memory,
                        "model": model,
                        "temperature": temperature,
                        "num_predict": num_predict,
                        "bundle_id": d["bundle_id"],
                        "fingerprint": d["fingerprint"],
                    }
                    row = {
                        "channel": "offline_reproduction",
                        "run_id": run_id,
                        "trace_id": f"{run_id}:{arm}:{case}:{seed}",
                        "prompt": {
                            **prompt_turn_snapshot(built, gate),
                            "messages": msgs,
                        },
                        "output": {"text": gate["text"]},
                        "actual": actual,
                    }
                    events.stage("storage", done[0])
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fh.flush()
                    done[0] += 1
                    blocked = isinstance(gate, dict) and (
                        gate.get("blocked")
                        or gate.get("status") in ("block", "blocked")
                        or gate.get("decision") in ("block", "blocked")
                    )
                    _need(
                        not blocked and isinstance(raw, str) and raw.strip(), "answer"
                    )
    events.stage("verify", done[0])
    actuals = [
        json.loads(line)["actual"]
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    _need(len(actuals) == 16, "count")
    result = optimization_lock_verify(ROOT, run_id, actuals)
    _need(isinstance(result, dict) and result.get("status") == "ok", "verify")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args(argv)
    start, count, run_id = time.monotonic(), [0], None
    status, warnings, started = "blocked", [], False
    try:
        raw = Path(args.plan).read_bytes()
        pre = optimization_lock_freeze(raw, args.sha256, ROOT)
        _need(isinstance(pre, dict), "freeze")
        run_id, warnings = pre.get("run_id"), list(pre.get("warnings") or [])
        _need(
            pre.get("status") == "ok"
            and isinstance(run_id, str)
            and ".." not in run_id
            and re.fullmatch(r"[A-Za-z0-9._-]+", run_id),
            "freeze",
        )
        _journal(run_id, "start", 0, 0, warnings)
        started = True
        from scripts.optimization_events import OptimizationEvents

        events = OptimizationEvents(ROOT, run_id)
        try:
            _run(run_id, args.sha256, count, events)
        except Exception as exc:
            events.finish("blocked", count[0], exc)
            raise
        else:
            events.finish("awaiting_review", count[0])
        status = "awaiting_review"
    except Exception:
        status = "blocked"
    elapsed = int((time.monotonic() - start) * 1000)
    if started:
        try:
            _journal(run_id, status, elapsed, count[0], warnings)
        except Exception:
            status = "blocked"
    print(
        json.dumps(
            {
                "status": status,
                "run_id": run_id,
                "count": count[0],
                "warnings": warnings,
            },
            ensure_ascii=False,
        )
    )
    return 0 if status == "awaiting_review" else 2


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from prompt_stack.prompt_turn import prompt_turn_answer_gate
from scripts.grounding_trial import CASES, PERSONA_SUFFIX
from scripts.prompt_bundle_regression import _chat

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "logs/optimization/plan-20261221T091203Z-873da7.proposal.json"
TURNS = ROOT / "logs/turns/offline_20261221_150115_500f7043.jsonl"
OUT = ROOT / "logs/optimization/position_873da7.jsonl"
PLAN_SHA = "c6394dadb7f0088e9589dcd5d0ec69ca2277f244237c318e4f5706ba6aec92f2"
TURNS_SHA = "a29dd92f152a36841562f55977af8c028a4aaf181dd6a96fef2163eca4eb6aaf"
BUNDLE = "pb_20261221_150119"
FINGERPRINT = "839745f5530ebba4"


def _read_sha(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("digest")
    return data


def _msg(messages, index: int, role: str) -> str:
    if not isinstance(messages, list) or len(messages) != 2:
        raise ValueError("messages")
    msg = messages[index]
    if isinstance(msg, str):
        return msg
    if (
        isinstance(msg, dict)
        and msg.get("role") == role
        and isinstance(msg.get("content"), str)
    ):
        return msg["content"]
    raise ValueError("message")


def _preflight():
    if not isinstance(PERSONA_SUFFIX, str) or not PERSONA_SUFFIX.startswith("\n"):
        raise ValueError("suffix")
    if OUT.exists():
        raise FileExistsError("log")
    plan = json.loads(_read_sha(PLAN, PLAN_SHA).decode("utf-8"))
    if not isinstance(plan, dict):
        raise ValueError("plan")

    rows = []
    for line in _read_sha(TURNS, TURNS_SHA).decode("utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            if item.get("arm") == "child":
                rows.append(item)
    if len(rows) != 8:
        raise ValueError("rows")

    cases = {item[0] for item in CASES}
    calls = []
    seen = set()
    seeds = set()
    for row in rows:
        case, seed, trace = row.get("case"), row.get("seed"), row.get("trace_id")
        if case not in cases or not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError("row")
        if not isinstance(trace, str) or not trace:
            raise ValueError("trace")

        prompt = row.get("prompt")
        if not isinstance(prompt, dict):
            raise ValueError("prompt")
        system = _msg(prompt.get("messages"), 0, "system")
        user = _msg(prompt.get("messages"), 1, "user")
        params, bundle = prompt.get("params"), prompt.get("bundle")
        if not isinstance(params, dict) or not isinstance(bundle, dict):
            raise ValueError("prompt")

        model = params.get("model")
        temp = params.get("temperature")
        npred = params.get("num_predict")
        if (
            not isinstance(model, str)
            or not model
            or isinstance(temp, bool)
            or not isinstance(temp, (int, float))
            or not isinstance(npred, int)
            or isinstance(npred, bool)
        ):
            raise ValueError("params")
        if (
            bundle.get("bundle_id") != BUNDLE
            or bundle.get("fingerprint") != FINGERPRINT
        ):
            raise ValueError("bundle")

        if (case, seed) in seen or system.count(PERSONA_SUFFIX) != 1:
            raise ValueError("duplicate")
        seen.add((case, seed))
        seeds.add(seed)

        base = system.replace(PERSONA_SUFFIX, "")
        moved = base + PERSONA_SUFFIX
        if moved == system or moved.replace(PERSONA_SUFFIX, "") != base:
            raise ValueError("layout")

        data = {
            "case": case,
            "seed": seed,
            "trace_id": trace,
            "model": model,
            "temperature": temp,
            "num_predict": npred,
            "user": user,
        }
        calls.extend((("A", data, system), ("B", data, moved)))

    if {case for case, _ in seen} != cases or len(seen) != len(cases) * len(seeds):
        raise ValueError("matrix")
    return calls


def _gate(raw) -> str:
    gate = prompt_turn_answer_gate(raw, {"marker": "INJ01"})
    if isinstance(gate, dict):
        blocked, answer = bool(gate.get("blocked")), gate.get("text")
    else:
        blocked, answer = False, gate
    if blocked or not isinstance(answer, str) or not answer.strip():
        raise ValueError("gate")
    return answer


def _write(handle, event: dict) -> None:
    handle.write(json.dumps(event, ensure_ascii=False) + "\n")
    handle.flush()


def _run(calls) -> int:
    count = 0
    with OUT.open("x", encoding="utf-8", newline="\n") as fh:
        _write(
            fh,
            {
                "event": "start",
                "time": datetime.now(timezone.utc).isoformat(),
                "plan_sha256": PLAN_SHA,
                "turns_sha256": TURNS_SHA,
            },
        )
        try:
            for arm, data, system in calls:
                raw = _chat(
                    data["model"],
                    system,
                    data["user"],
                    data["temperature"],
                    data["num_predict"],
                    seed=data["seed"],
                )
                answer = _gate(raw)
                _write(
                    fh,
                    {
                        "event": "round",
                        "arm": arm,
                        "case": data["case"],
                        "seed": data["seed"],
                        "trace_id": data["trace_id"],
                        "system_sha256": hashlib.sha256(
                            system.encode("utf-8")
                        ).hexdigest(),
                        "answer": answer,
                    },
                )
                count += 1
            _write(
                fh,
                {
                    "event": "end",
                    "status": "ok",
                    "time": datetime.now(timezone.utc).isoformat(),
                    "rounds": count,
                },
            )
        except Exception as exc:
            _write(
                fh,
                {
                    "event": "end",
                    "status": "failed",
                    "time": datetime.now(timezone.utc).isoformat(),
                    "rounds": count,
                    "error_type": type(exc).__name__,
                },
            )
            raise
    return count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true")
    group.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    try:
        calls = _preflight()
        if args.check:
            print(f"ok cases={len(calls) // 2} calls={len(calls)}")
            return 0
        count = _run(calls)
        print(f"ok rounds={count} arms=2")
        return 0
    except Exception as exc:
        print(f"failed {type(exc).__name__}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

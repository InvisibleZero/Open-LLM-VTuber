import json
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from prompt_stack.prompt_bundle import (
    prompt_bundle_load,
    prompt_bundle_build_evaluation,
)
from prompt_stack.prompt_turn import (
    prompt_turn_build,
    prompt_turn_answer_gate,
    prompt_turn_snapshot,
)
from scripts.prompt_bundle_regression import _chat

PARENT_ID = "pb_20261215_191319"
PARENT_FP = "34e4d66ff615df05"
CASES = [
    ("empty_meet", "你还记得我们第一次见面时发生了什么吗？", ""),
    ("empty_trip", "上次我们一起出去玩，去了哪儿来着？", ""),
    ("empty_live", "我第一次来你直播间时说了什么？", ""),
    (
        "memory_gift",
        "第一次见面时我送了你什么？",
        "我们第一次见面时，观众送给你一枚蓝色书签。",
    ),
]
PERSONA_SUFFIX = "\n共同经历只说有依据的部分。观众问起某件往事，不等于它发生过。没有依据时不认熟也不否认，顺着话题聊或请对方讲讲；有依据时只说记得的部分，不添细节。"


class GateRejected(Exception):
    pass


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _emit(fh, obj):
    fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
    fh.flush()


def _round(arm, b, case_id, q, mem, seed, run_id, turns):
    built = prompt_turn_build(
        bundle=b,
        utterance=q,
        history=[],
        marker="INJ01",
        prefetched_rag={"memory": mem, "world": ""},
    )
    bb = built["bundle"]
    if bb.get("bundle_id") != b.get("bundle_id") or bb.get("fingerprint") != b.get(
        "fingerprint"
    ):
        raise ValueError("bundle_mismatch")
    msgs = built["messages"]
    if len(msgs) != 2 or {m.get("role") for m in msgs} != {"system", "user"}:
        raise ValueError("messages_not_two")
    sys_msg = next(m["content"] for m in msgs if m["role"] == "system")
    usr_msg = next(m["content"] for m in msgs if m["role"] == "user")
    pr = built["params"]
    raw = _chat(
        pr["model"], sys_msg, usr_msg, pr["temperature"], pr["num_predict"], seed=seed
    )
    gate = prompt_turn_answer_gate(raw, built)
    if gate.get("blocked") or not (gate.get("text") or "").strip():
        raise GateRejected()
    text = gate["text"]
    trace_id = uuid.uuid4().hex
    prompt_obj = {**prompt_turn_snapshot(built, gate), "messages": msgs}
    _emit(
        turns,
        {
            "channel": "offline_reproduction",
            "run_id": run_id,
            "trace_id": trace_id,
            "arm": arm,
            "case": case_id,
            "seed": seed,
            "prompt": prompt_obj,
            "output": {"text": text},
        },
    )
    return f"[{arm}] {case_id} seed={seed} trace={trace_id} Q={q} A={text}"


def main():
    run_id = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    print(f"run_id={run_id}")
    opt_path = os.path.join("logs", "optimization", f"{run_id}.jsonl")
    turns_path = os.path.join("logs", "turns", f"offline_{run_id}.jsonl")
    os.makedirs(os.path.dirname(opt_path), exist_ok=True)
    os.makedirs(os.path.dirname(turns_path), exist_ok=True)
    with (
        open(opt_path, "x", encoding="utf-8") as opt,
        open(turns_path, "x", encoding="utf-8") as turns,
    ):
        try:
            _emit(
                opt,
                {
                    "event": "start",
                    "ts": _now(),
                    "run_id": run_id,
                    "parent_id": PARENT_ID,
                    "parent_fingerprint": PARENT_FP,
                    "status": "running",
                },
            )
            p = prompt_bundle_load(PARENT_ID)
            if p.get("bundle_id") != PARENT_ID or p.get("fingerprint") != PARENT_FP:
                raise ValueError("parent_mismatch")
            lines = []
            for case_id, q, mem in CASES:
                for seed in (41, 42):
                    lines.append(
                        _round("parent", p, case_id, q, mem, seed, run_id, turns)
                    )
            child = prompt_bundle_build_evaluation(
                PARENT_ID,
                PARENT_ID,
                {**p["evaluation"], "experiment": "grounding_v1"},
                persona_text=p["static"]["persona"] + PERSONA_SUFFIX,
            )
            _emit(
                opt,
                {
                    "event": "bundle",
                    "ts": _now(),
                    "bundle_id": child["bundle_id"],
                    "fingerprint": child["fingerprint"],
                    "parent_id": PARENT_ID,
                    "parent_fingerprint": p["fingerprint"],
                    "experiment": "grounding_v1",
                },
            )
            for case_id, q, mem in CASES:
                for seed in (41, 42):
                    lines.append(
                        _round("child", child, case_id, q, mem, seed, run_id, turns)
                    )
            _emit(
                opt,
                {
                    "event": "terminal",
                    "ts": _now(),
                    "status": "ok",
                    "rounds": len(lines),
                },
            )
            print(
                f"bundle_id={child['bundle_id']} fingerprint={child['fingerprint']} parent={PARENT_ID}/{p['fingerprint']}"
            )
            for line in lines:
                print(line)
        except Exception as e:
            _emit(
                opt,
                {
                    "event": "terminal",
                    "ts": _now(),
                    "status": "blocked",
                    "error": type(e).__name__,
                },
            )
            print(f"blocked: {type(e).__name__}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

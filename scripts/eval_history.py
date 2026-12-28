"""Attach eval gate projections to history items without side effects."""

import copy
from scripts.eval_summary import summarize

from scripts import eval_link

def _eval_entry(run_id, load):
    try:
        loaded = load(run_id)
    except Exception:
        return {"status": "unverified"}
    if loaded is None:
        return {"status": "missing"}
    if not isinstance(loaded, tuple) or len(loaded) != 4:
        return {"status": "unverified"}
    receipt, plan, baseline, report = loaded
    try:
        result = eval_link.inspect_gate(run_id, receipt, plan, baseline, report)
        if not isinstance(result, dict) or result.get("status") != "matched":
            return {"status": "unverified"}
        entry = summarize(result, baseline)
        entry["note"] = (
            "无摘要，保留原始成绩。"
            if entry.get("summary_status") == "unavailable"
            else (
                "percent 为相对基线的变化幅度，不是门禁阈值。"
                "门禁不代表授权或基线更新。"
            )
        )
        return entry
    except Exception:
        return {"status": "unverified"}


def enrich(node, load):
    out = copy.deepcopy(node)
    history = out.get("history") if isinstance(out, dict) else None
    if isinstance(history, dict):
        items = history.get("items")
    elif isinstance(history, list):
        items = history
    else:
        items = None
    if not isinstance(items, list):
        return out
    for item in items:
        if not isinstance(item, dict) or "eval" in item:
            continue
        try:
            item["eval"] = _eval_entry(item.get("run_id"), load)
        except Exception:
            item["eval"] = {"status": "unverified"}
    return out

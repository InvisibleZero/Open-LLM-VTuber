# -*- coding: utf-8 -*-
"""提示词分层 / 企划 / 活动记录 / 出包状态的只读视图。

从 panel.py 的「提示词分层（只读）」段抽出，刻意不依赖 panel / panel_events：
- prompt_stack / live_program / rag 的读取函数全部由调用方注入，本模块不 import
  这三层，也不自行读层表、企划库、活动记录或包状态；
- 本模块只做字典裁剪与拼装，不写文件、不启动服务、不联网、不跑模型。

关键行为（与旧 panel 逐字一致，勿改）：
- prompt_layers_view 以 strict_sources=False 读层表，预算与来源问题原样带回；
- prompt_program_view 依次取 lib、current、probe，probe 用调用方注入的函数
  （panel 侧保证它按调用时解析 panel.prompt_probe_hash）；
- prompt_probe_hash 固定 sender={ref:""}、marker="PROBE"、use_rag=False；
- activity_list_view 只在当前是小类时按 program_id + status=active 查记录；
  activity_current 不属于当前小类时丢弃；options 先 subjects 后关键词并去重；
- prompt_bundle_view 的 active 只保留 5 个字段，空包返回 None；
- 这些入口原本就不吞异常，服务同样不捕获，导入 / 读取异常原样上抛。
"""


def prompt_layers_view(*, spec_fn, budget_fn, source_check_fn):
    """只读：当前层表长什么样、每层多少预算、来源在不在。"""
    spec = spec_fn(strict_sources=False)
    return {
        "ok": True,
        "version": spec.get("version"),
        "layers": spec["layers"],
        "budget_total": budget_fn(spec),
        "cap": spec["total_budget_tokens"],
        "issues": source_check_fn(spec),
    }


def prompt_program_view(*, lib_fn, current_fn, probe_fn):
    """只读：企划库 + 当前这一局 + system 指纹。"""
    lib = lib_fn()
    return {
        "ok": True,
        "items": lib["items"],
        "current": current_fn(),
        "probe_hash": probe_fn(),
    }


def prompt_probe_hash(utterance="预热", *, build):
    """固定标记 + 不检索，拼一次 system 只看指纹。"""
    b = build(sender={"ref": ""}, utterance=utterance, marker="PROBE", use_rag=False)
    return b["system_hash"]


def activity_list_view(*, current_fn, list_fn, activity_current_fn, lib_fn):
    """活动记录（直播间页「活动记录」卡）。只读。

    当前对象是小类的分支：items / options / activity_current 都只算当前小类；
    lib 仍全量返回，供大类 / 小类两个下拉使用。
    """
    cur = current_fn()
    sid = cur.get("id") or ""
    # 只有 on_air 是小类才有对象归属；当前是大类时 items / options 都为空
    # 只看 active：手动删掉的对象会被归档，不能再从活动记录里冒回候选
    items = (
        list_fn(limit=100, program_id=sid, status="active") if cur.get("sub") else []
    )
    act_cur = activity_current_fn()
    if act_cur and act_cur.get("program_id") != sid:
        act_cur = None  # 上一个局留下来的，不算当前
    seen, options = set(), []
    for name in cur.get("subjects") or []:
        if name not in seen:
            seen.add(name)
            options.append(name)
    for x in items:
        k = (x.get("keyword") or "").strip()
        if k and k not in seen:
            seen.add(k)
            options.append(k)

    lib_items = lib_fn()["items"]
    label_of = {x.get("id"): (x.get("label") or x.get("id")) for x in lib_items}
    cat_of = {x.get("id"): (x.get("category") or x.get("id")) for x in lib_items}
    cat_label = {
        x.get("id"): (x.get("label") or x.get("id"))
        for x in lib_items
        if not x.get("sub")
    }

    def _src(pid, count, last_seen, frm):
        cid = cat_of.get(pid, pid)
        return {
            "sub": pid,
            "label": label_of.get(pid, pid),
            "category": cid,
            "cat_label": cat_label.get(cid, cid),
            "count": count,
            "last_seen": last_seen,
            "from": frm,
        }

    others = [x for x in lib_items if x.get("sub") and x.get("id") != sid]
    item_by_kw = {x.get("keyword"): x for x in items}
    sources = {}
    for kw in options:
        found = {}
        it = item_by_kw.get(kw) or {}
        raw = (it.get("source_programs") or "").strip(",")
        src_ids = [x for x in raw.split(",") if x.strip()]
        if not src_ids and it.get("program_id"):
            src_ids = [it["program_id"]]
        for pid in src_ids:
            found[pid] = _src(
                pid, it.get("mention_count") or 1, it.get("last_seen"), "activity"
            )
        for o in others:
            if kw in (o.get("subjects") or []) and o["id"] not in found:
                found[o["id"]] = _src(o["id"], 0, None, "config")
        if found:
            sources[kw] = list(found.values())
    return {
        "ok": True,
        "items": items,
        "options": options,
        "sources": sources,
        "activity_current": act_cur,
        "program": cur,
        "lib": lib_items,
    }


def prompt_bundle_view(*, active_fn, state_fn, list_fn, drift_fn):
    """出包状态：本场用哪个包、有哪些包、原件漂移了没有。只读。"""
    active = active_fn()
    return {
        "ok": True,
        "active": (
            {
                "bundle_id": active["bundle_id"],
                "fingerprint": active["fingerprint"],
                "created_at": active.get("created_at"),
                "passed_at": ((active.get("regression") or {}).get("passed_at")),
                "note": active.get("note"),
            }
            if active
            else None
        ),
        "state": state_fn(),
        "items": list_fn(),
        "drift": drift_fn(),
    }

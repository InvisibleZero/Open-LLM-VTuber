"""企划切换 / 活动对象 / 小类 / 出包的写侧。

从 panel.py 的「提示词分层（只读）」段之后抽出，刻意不依赖 panel / panel_events：

- live_program / rag 的读写函数全部由调用方注入，本模块不 import 这两层；
- 日志由调用方注入，服务不自行写 panel 的日志环；
- 本模块只改调用方给的对象，不读真实企划库 / 活动记录 / 包目录，
  不启动服务 / 网络 / 模型，也不上线任何包（activate 仅转发一次调用）。

关键行为（与旧 panel 逐字一致，勿改）：

- prompt_program_switch 只捕获 live_program_set 的 ValueError，探针在 try 外；
- activity_option_add 的 current 回落、空名 / 空小类三种拒绝文案不变；
- activity_option_delete 先删配置再摘来源；摘来源的任何异常都只记日志、不影响删除，
  detached / archived 仅在来源返回 removed / archived 时为 1；
- activity_set_subject 不吞异常，subject_kind 缺失时日志里用 '-';
- program_sub_add 的 id 用「大类.s+标签 md5 前 6 位」，写 version=2 的新字典；
- program_sub_delete 正在用的也能删、自动切同类第一个；每类至少留一个；
  删配置的 ValueError 原样返回，归档活动记录的异常只记日志；
- prompt_bundle_build_view 不捕获异常；prompt_bundle_activate_view 捕获所有异常
  并转成 `{ok:false, msg:"类型: 信息"}`；
- 所有入口的返回键与日志文案保持原样。
"""

import hashlib


def prompt_program_switch(body, *, set_fn, probe_fn, log):
    """切企划：只写状态文件，不重启主服务；探针在切换前后各取一次。"""
    pid = str((body or {}).get("id") or "").strip()
    before = probe_fn()
    try:
        r = set_fn(pid)
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    after = probe_fn()
    log(f"切企划 → {pid}（system 指纹 {before} → {after}）", "live")
    return {"ok": True, **r, "probe_hash": after, "changed": before != after}


def activity_option_add(body, *, current_fn, add_fn, log):
    """给指定小类（默认当前小类）加一个候选对象。"""
    b = body or {}
    name = str(b.get("name") or "").strip()
    if not name:
        return {"ok": False, "error": "对象名不能为空"}
    sid = str(b.get("sub") or "").strip()
    if not sid:
        cur = current_fn()
        sid = cur.get("id") or ""
        if not cur.get("sub"):
            return {"ok": False, "error": "当前还没选小类，先选一个小类再加对象"}
    try:
        r = add_fn(sid, name)
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    log(f"小类 {sid} 加候选对象 → {name}", "live")
    return {"ok": True, **r}


def activity_option_delete(body, *, current_fn, remove_fn, remove_source_fn, log):
    """从指定小类删对象：先删配置，再把该小类从活动记录来源里摘掉。"""
    b = body or {}
    name = str(b.get("name") or "").strip()
    sid = str(b.get("sub") or "").strip()
    if not sid:
        cur = current_fn()
        sid = cur.get("id") or ""
        if not cur.get("sub"):
            return {"ok": False, "error": "当前没选小类"}
    if not name:
        return {"ok": False, "error": "对象名为空"}
    try:
        r = remove_fn(sid, name)
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    detached, archived = 0, 0
    try:
        res = remove_source_fn(name, sid)
        detached = 1 if res.get("removed") else 0
        archived = 1 if res.get("archived") else 0
    except Exception as e:  # noqa: BLE001
        log(f"摘除活动来源失败（不影响删除）：{e}", "live")
    log(f"小类 {sid} 删对象 → {name}（摘来源 {detached}，整条归档 {archived}）", "live")
    return {"ok": True, **r, "detached": detached, "archived": archived}


def activity_set_subject(body, *, set_subject_fn, log):
    """设「当前对象」。类型由当前小类的大类推断，不从这里传。"""
    b = body or {}
    subject = str(b.get("subject") or "").strip()
    r = set_subject_fn(subject)
    log(f"设当前对象 → {subject or '(空)'}（{r.get('subject_kind') or '-'}）", "live")
    return {"ok": True, **r}


def program_sub_add(body, *, lib_fn, write_fn, log):
    """新增一个小类。id 用「大类.s+标签哈希」，避免中文进 id。"""
    b = body or {}
    cat = str(b.get("category") or "").strip()
    label = str(b.get("label") or "").strip()
    if not cat or not label:
        return {"ok": False, "error": "缺 category 或 label"}
    lib = lib_fn()
    items = lib["items"]
    if cat not in {x["id"] for x in items if not x.get("sub")}:
        return {"ok": False, "error": f"没有这个大类：{cat}"}
    sid = cat + ".s" + hashlib.md5(label.encode("utf-8")).hexdigest()[:6]
    if any(x.get("id") == sid for x in items):
        return {"ok": False, "error": f"已存在：{label}"}
    items.append(
        {
            "id": sid,
            "category": cat,
            "sub": "s" + sid.split(".s")[-1],
            "label": label,
            "verb": "",
            "note": "",
            "task_text": "",
            "style_override": "",
            "max_chars_per_segment": 0,
            "rag_policy": "on",
            "subjects": [],
        }
    )
    try:
        write_fn({"version": 2, "items": items})
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    log(f"新增小类 {label} → {sid}", "live")
    return {"ok": True, "id": sid}


def program_sub_delete(body, *, lib_fn, write_fn, state_fn, set_fn, archive_fn, log):
    """删一个小类；正在用的也能删，删完自动切到同大类剩下的第一个。"""
    b = body or {}
    sid = str(b.get("id") or "").strip()
    lib = lib_fn()
    items = lib["items"]
    target = next((x for x in items if x.get("id") == sid), None)
    if not target or not target.get("sub"):
        return {"ok": False, "error": f"没有这个小类：{sid}"}
    same_cat = [
        x for x in items if x.get("category") == target.get("category") and x.get("sub")
    ]
    if len(same_cat) <= 1:
        return {
            "ok": False,
            "error": "这是该大类唯一的小类，删了就没得切换。先加一个再删",
        }
    in_use = state_fn().get("on_air") == sid
    remain = [x for x in same_cat if x.get("id") != sid]
    lib["items"] = [x for x in items if x.get("id") != sid]
    try:
        write_fn(lib)
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    switched_to = None
    if in_use and remain:
        # 删的正是当前局 → 自动切到同类剩下的第一个（切企划会清空当前对象）
        nxt = remain[0]
        set_fn(nxt["id"])
        switched_to = {"id": nxt["id"], "label": nxt.get("label") or nxt["id"]}
    # 这个局的活动记录一并归档：小类都没了，留着只会占召回
    try:
        archive_fn(sid)
    except Exception as e:  # noqa: BLE001
        log(f"归档该小类活动记录失败（不影响删除）：{e}", "live")
    log(
        f"删除小类 {sid}" + (f"，自动切到 {switched_to['id']}" if switched_to else ""),
        "live",
    )
    return {"ok": True, "id": sid, "switched_to": switched_to}


def prompt_bundle_build_view(body, *, build_fn, log):
    """出包（不回归）。出完是「未验包」，不能上线。"""
    note = str((body or {}).get("note") or "").strip()
    b = build_fn(note=note)
    log(f"出包 {b['bundle_id']}（指纹 {b['fingerprint']}，未验）", "live")
    return {
        "ok": True,
        "bundle_id": b["bundle_id"],
        "fingerprint": b["fingerprint"],
        "next": f"python scripts/prompt_bundle_regression.py --bundle {b['bundle_id']}",
    }


def prompt_bundle_activate_view(body, *, activate_fn, log):
    """上线某个已验包。没验过的会被拒绝（通行证由 prompt_bundle_activate 校验）。"""
    bid = str((body or {}).get("id") or "").strip()
    try:
        r = activate_fn(bid)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "msg": f"{type(e).__name__}: {e}"}
    log(f"上线包 {bid}（下一轮生效，不重启主服务）", "live")
    return {"ok": True, **r}

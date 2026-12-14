"""训练素材源的写侧：问题 / 答案 / 答案本的增删改、语料合并、直播台账导入。

从 panel.py 的「训练素材源（三源同构）」段抽出；目录、存储、汇总、答案元数据、
时钟、文件名清理和日志均由调用方注入。只改指定目录，不依赖 panel / panel_events，
不启动训练、服务或直播。关键行为（与旧 panel 一致，勿改）：

- 整份重写 jsonl 永远先写 `<path>.tmp` 再替换，序列化中途失败时正式文件不动；
- 问题与答案分开落盘：问题在 `questions.jsonl`，答案按老师分本；
- 新增问题的编号由「行号 + 问句」算，撞号时用「旧编号 + 时间」再散列，
  在 regression tab 新增的题 role=regression，其余 role=train；
- 改答案只替换第一条 aid 命中的行并沿用原 aid；手写行 edited=1、
  teacher=manual；答案本没有头行时补一行；
- 删答案本只是改名成 `.bak`，不直接删；删答案只删第一条命中，问题保留；
- 删条目同时清问题行和各答案本里的同编号答案，头行保留；
- 合并语料按「去掉所有空白后的问句」去重，已有文件只在确有新增时重写；
- 直播导入只收 human 行、正文长度 >= 2，编号由「配置目录|文件|行号」决定，
  坏 JSON / 非列表文件跳过，重复扫描不重复收。
"""

import hashlib
import json
import os
import re


def source_write_jsonl(path, rows, *, makedirs, replace, open_file):
    """整份重写 jsonl。写临时文件再换，中途崩了不会留下半份。"""
    makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open_file(tmp, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    replace(tmp, path)


def _clamp_want(value, want_default, want_max):
    """「答几次」按旧规则夹紧：非数字回落默认，再夹到 1..want_max。"""
    try:
        n = int(value or want_default)
    except (TypeError, ValueError):
        n = want_default
    return max(1, min(want_max, n))


def _source_mutation_result(message, summary, **fields):
    return {"ok": True, "msg": message, **fields, "sources": summary()}


def source_item_save(
    body,
    *,
    editable,
    qfile_path,
    read_jsonl,
    write_jsonl,
    summary,
    row_id,
    want_default,
    want_max,
    now,
    label,
    tag,
    log,
):
    """新增或改一条**问题**（含「答几次」）。答案不在这里写。"""
    kind = (body.get("kind") or "").strip()
    if kind not in editable:
        return {"ok": False, "msg": "没有这个源"}
    lib = (body.get("lib") or "").strip()
    qp, _d = qfile_path(kind, lib)
    if not qp:
        return {"ok": False, "msg": "这个源还没有问题清单，先导入一次再编辑"}

    qtext = (body.get("q") or "").strip()
    if not qtext:
        return {"ok": False, "msg": "问题不能为空"}
    if len(qtext) > 500:
        return {"ok": False, "msg": f"问题 {len(qtext)} 字太长了（上限 500）"}
    want = _clamp_want(body.get("want"), want_default, want_max)

    rows = read_jsonl(qp)
    pid = (body.get("id") or "").strip()
    now_text = now()
    if pid:
        idx = next((i for i, r in enumerate(rows) if (r.get("id") or "") == pid), -1)
        if idx < 0:
            return {"ok": False, "msg": "这条已经不在了（可能被别处改过），刷新一下"}
        rows[idx] = dict(rows[idx], q=qtext, want=want)
        action = "改"
    else:
        pid = row_id(len(rows), qtext)
        while any((r.get("id") or "") == pid for r in rows):
            pid = hashlib.md5(f"{pid}|{now_text}".encode()).hexdigest()[:12]
        # 在哪个 tab 里加，就归哪个角色：回归测试库里新增的题 role=regression（只存不训）
        role = "regression" if kind == "regression" else "train"
        question_row = {
            "id": pid,
            "q": qtext,
            "src": "manual",
            "at": now_text,
            "want": want,
            "role": role,
        }
        rows.append(question_row)
        action = "加"
    write_jsonl(qp, rows)
    log(f"{label[kind]} {action}了 1 个问题（要 {want} 个答案）", tag)
    message = f"已{action}：{qtext[:20]}" + ("…" if len(qtext) > 20 else "")
    return _source_mutation_result(message, summary, id=pid, want=want)


def source_answer_save(
    body,
    *,
    editable,
    qfile_path,
    read_jsonl,
    write_jsonl,
    summary,
    best_book,
    answer_aid,
    answer_fingerprint,
    answer_entry,
    now,
    basename,
    label,
    tag,
    log,
):
    """给某个问题写一条答案：不带 aid = 新增，带 aid = 改那一条。"""
    kind = (body.get("kind") or "").strip()
    if kind not in editable:
        return {"ok": False, "msg": "没有这个源"}
    lib = (body.get("lib") or "").strip()
    qp, d = qfile_path(kind, lib)
    if not qp:
        return {"ok": False, "msg": "这个源还没有可编辑的问题清单"}

    pid = (body.get("id") or "").strip()
    atext = (body.get("a") or "").strip()
    if not pid:
        return {"ok": False, "msg": "没指定是哪条问题"}
    if not atext:
        return {"ok": False, "msg": "答案不能为空（不想要这条就点删除）"}
    if len(atext) > 2000:
        return {"ok": False, "msg": f"答案 {len(atext)} 字太长了（上限 2000）"}

    qrow = next((r for r in read_jsonl(qp) if (r.get("id") or "") == pid), None)
    if not qrow:
        return {"ok": False, "msg": "这条问题已经不在了，刷新一下"}
    qtext = (qrow.get("q") or "").strip()

    book = (body.get("book") or "").strip() or best_book(kind, lib) or "manual.jsonl"
    if not book.endswith(".jsonl"):
        book += ".jsonl"
    book = basename(book)
    bp = os.path.join(d, "answers", book)
    old = read_jsonl(bp)
    aid = (body.get("aid") or "").strip()
    now_text = now()
    ph, sh = answer_fingerprint(
        (body.get("persona_prompt") or "").strip(),
        (body.get("style_system") or "").strip(),
    )
    row = answer_entry(pid, qtext, atext, ph, sh)
    row["aid"] = (
        aid or hashlib.md5(f"{pid}|{now_text}|{atext[:20]}".encode()).hexdigest()[:12]
    )
    row["edited"] = 1  # 手写的，重答也不许覆盖
    row["teacher"] = "manual"  # 谁写的记谁，别记到答案本名下

    kept, replaced = [], False
    for i, r in enumerate(old):
        if r.get("_head"):
            kept.append(r)
            continue
        # 只替换第一条命中的：同 aid 的重复行为数不多，但连带覆盖等于一次改两条
        if (
            not replaced
            and aid
            and (r.get("id") or "") == pid
            and answer_aid(r, i) == aid
        ):
            kept.append(dict(row, aid=aid))  # 编号沿用原来的，别改成新算的
            replaced = True
        else:
            kept.append(r)
    if not replaced:
        kept.append(row)
    if not any(r.get("_head") for r in kept):
        book_header = {
            "_head": 1,
            "teacher": book[:-6],
            "adopted_from": "manual",
            "written_at": now_text,
        }
        kept.insert(0, book_header)
    write_jsonl(bp, kept)
    log(f"{label[kind]} 答案{'改' if replaced else '加'}了 1 条（{book}）", tag)
    message = "已改答案" if replaced else "已加答案"
    return _source_mutation_result(message, summary, id=pid, aid=row["aid"])


def answer_book_ensure(
    kind,
    lib,
    book,
    teacher,
    *,
    source_dir,
    isfile,
    makedirs,
    write_jsonl,
    now,
    basename,
    label,
    tag,
    log,
):
    """答案本不存在就先建一个只有头行的空本 —— 由训练按 teacher 建，不再手点。"""
    d = source_dir(kind, lib)
    if not d or not book:
        return ""
    bp = os.path.join(d, "answers", basename(book))
    if isfile(bp):
        return bp
    makedirs(os.path.dirname(bp), exist_ok=True)
    head = {
        "_head": 1,
        "teacher": teacher,
        "ph": "",
        "sh": "",
        "written_at": "",
        "created_at": now(),
    }
    write_jsonl(bp, [head])
    log(f"{label[kind]} 按 teacher 新建答案本 {basename(book)}（{teacher}）", tag)
    return bp


def source_book_delete(
    body,
    *,
    editable,
    source_dir,
    isfile,
    replace,
    read_jsonl,
    summary,
    basename,
    label,
    tag,
    log,
):
    """删掉一整本答案本（某个老师写的全部答案），改名成 `.bak` 留着。"""
    kind = (body.get("kind") or "").strip()
    if kind not in editable:
        return {"ok": False, "msg": "没有这个源"}
    lib = (body.get("lib") or "").strip()
    d = source_dir(kind, lib)
    if not d:
        return {"ok": False, "msg": "这个源还没建目录"}
    book = basename((body.get("book") or "").strip())
    if not book.endswith(".jsonl"):
        return {"ok": False, "msg": "没指定要删哪本答案本"}
    bp = os.path.join(d, "answers", book)
    if not isfile(bp):
        return {"ok": False, "msg": "这本答案本已经不在了"}
    n = len([r for r in read_jsonl(bp) if not r.get("_head")])
    try:
        replace(bp, bp + ".bak")
    except OSError as e:
        return {"ok": False, "msg": f"改名失败：{e}"}
    log(f"{label[kind]} 删了答案本 {book}（{n} 条，改名成 .bak 留着）", tag)
    return _source_mutation_result(
        f"已删答案本 {book}（{n} 条，文件改名 .bak 留着）", summary
    )


def source_answer_delete(
    body,
    *,
    editable,
    qfile_path,
    read_jsonl,
    write_jsonl,
    summary,
    best_book,
    books,
    answer_aid,
    basename,
    label,
    tag,
    log,
):
    """删一条答案。问题留着 —— 这是「这条答得不好」，不是「这个问题不要了」。"""
    kind = (body.get("kind") or "").strip()
    if kind not in editable:
        return {"ok": False, "msg": "没有这个源"}
    lib = (body.get("lib") or "").strip()
    qp, d = qfile_path(kind, lib)
    if not qp:
        return {"ok": False, "msg": "这个源还没有可编辑的问题清单"}
    pid = (body.get("id") or "").strip()
    aid = (body.get("aid") or "").strip()
    if not pid or not aid:
        return {"ok": False, "msg": "没指定删哪条答案"}

    book = (body.get("book") or "").strip() or best_book(kind, lib)
    names = [book] if book else [b["book"] for b in books(kind, lib)]
    n = 0
    for b in names:
        bp = os.path.join(d, "answers", basename(b))
        old = read_jsonl(bp)
        if not old:
            continue
        new = []
        for i, r in enumerate(old):
            if r.get("_head"):
                new.append(r)
                continue
            # 只删**第一条**命中的：一字不差的重复答案算同一个编号，
            # 不拦一下会把两条一起删掉（界面只让删一条，删两条就是越界）。
            if n == 0 and (r.get("id") or "") == pid and answer_aid(r, i) == aid:
                n += 1
                continue
            new.append(r)
        if len(new) != len(old):
            write_jsonl(bp, new)
        if n:
            break
    if not n:
        return {"ok": False, "msg": "这条答案已经不在了"}
    log(f"{label[kind]} 删了 1 条答案", tag)
    return _source_mutation_result("已删这条答案", summary)


def source_item_delete(
    body,
    *,
    editable,
    source_dir,
    qfile,
    isfile,
    isdir,
    listdir,
    read_jsonl,
    write_jsonl,
    summary,
    label,
    tag,
    log,
):
    """删条目：问题和答案一起删，不留孤儿行。"""
    kind = (body.get("kind") or "").strip()
    if kind not in editable:
        return {"ok": False, "msg": "没有这个源"}
    lib = (body.get("lib") or "").strip()
    d = source_dir(kind, lib)
    qp = os.path.join(d, qfile) if d else ""
    if not qp or not isfile(qp):
        return {"ok": False, "msg": "这个源还没有可编辑的问题清单"}
    ids = [str(x) for x in (body.get("ids") or []) if str(x).strip()]
    if not ids:
        return {"ok": False, "msg": "没指定删哪几条"}
    rows = read_jsonl(qp)
    keep = [r for r in rows if (r.get("id") or "") not in ids]
    n = len(rows) - len(keep)
    if n <= 0:
        return {"ok": False, "msg": "这几条已经不在了"}
    write_jsonl(qp, keep)
    ad = os.path.join(d, "answers")
    for b in listdir(ad) if isdir(ad) else []:
        if not b.endswith(".jsonl"):
            continue
        bp = os.path.join(ad, b)
        old = read_jsonl(bp)
        new = [r for r in old if r.get("_head") or (r.get("id") or "") not in ids]
        if len(new) != len(old):
            write_jsonl(bp, new)
    log(f"{label[kind]} 删了 {n} 条", tag)
    return _source_mutation_result(f"已删 {n} 条", summary)


def corpus_merge_questions(
    *,
    source_dir,
    qfile,
    isfile,
    read_jsonl,
    write_jsonl,
    summary,
    row_id,
    want_default,
    tag,
    log,
):
    """把 daily.jsonl（汇总产物）里还没进来的真人提问并进 questions.jsonl。"""
    d = source_dir("corpus")
    if not d:
        return {"ok": False, "msg": "这个源还没建目录"}
    qp = os.path.join(d, qfile)
    existed = list(read_jsonl(qp)) if isfile(qp) else []
    have_q = {re.sub(r"\s+", "", r["q"]) for r in existed}
    merged = list(existed)
    added = 0
    dj = os.path.join(d, "daily.jsonl")
    if isfile(dj):
        for i, row in enumerate(read_jsonl(dj)):
            q = (row.get("text") or "").strip()
            key = re.sub(r"\s+", "", q)
            if not q or key in have_q:
                continue
            merged_question = {
                "id": row_id(i, q),
                "q": q,
                "src": row.get("conf") or "",
                "at": row.get("ts") or "",
                "want": want_default,
            }
            merged.append(merged_question)
            have_q.add(key)
            added += 1
        if added or not isfile(qp):
            write_jsonl(qp, merged)
    if added:
        log(f"我说的话：并入 {added} 条", tag)
    message = f"并入 {added} 条" if added else "没有新条目可并入"
    return _source_mutation_result(message, summary)


def source_import_live(
    *,
    chat_hist_dir,
    live_dir,
    qfile,
    isdir,
    listdir,
    makedirs,
    isfile,
    read_jsonl,
    write_jsonl,
    summary,
    want_default,
    tag,
    log,
    open_file,
    loads,
):
    """把 chat_history 里所有真人发言扫成一份台账。"""
    root = chat_hist_dir
    if not isdir(root):
        return {"ok": False, "msg": f"找不到直播记录目录：{root}"}
    makedirs(live_dir, exist_ok=True)
    qp = os.path.join(live_dir, qfile)
    merged = read_jsonl(qp) if isfile(qp) else []
    have = {r.get("id") for r in merged}
    added = seen_files = 0
    for conf_name in sorted(listdir(root)):
        conf_dir = os.path.join(root, conf_name)
        if not isdir(conf_dir):
            continue
        for fn in sorted(listdir(conf_dir)):
            if not fn.endswith(".json"):
                continue
            path = os.path.join(conf_dir, fn)
            try:
                with open_file(path, encoding="utf-8") as f:
                    data = loads(f.read())
            except Exception:
                continue
            if not isinstance(data, list):
                continue
            seen_files += 1
            for i, msg in enumerate(data):
                if (msg.get("role") or "") != "human":
                    continue
                text = (msg.get("content") or "").strip()
                if len(text) < 2:
                    continue
                pid = hashlib.md5(f"{conf_name}|{fn}|{i}".encode()).hexdigest()[:12]
                if pid in have:
                    continue
                have.add(pid)
                imported_question = {
                    "id": pid,
                    "q": text,
                    "src": conf_name,
                    "at": (msg.get("timestamp") or "")[:16],
                    "extra": fn,
                    "want": want_default,
                }
                merged.append(imported_question)
                added += 1
    write_jsonl(qp, merged)
    log(f"直播历史：扫了 {seen_files} 个记录文件，新收 {added} 条真人发言", tag)
    message = f"扫了 {seen_files} 个记录文件，新收 {added} 条"
    return _source_mutation_result(message, summary)

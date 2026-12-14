"""训练素材三源的只读查询：问题清单、答案本、覆盖率、汇总卡与编辑器分页。

从 panel.py 的「训练素材源（三源同构）」段抽出，刻意不依赖 panel / panel_events：

- 目录解析、jsonl 读取、时间/文件系统函数、问题编号与 want 规则、源标签
  全部由调用方注入；
- 本模块只读素材、不写盘、不记日志、不启动任何服务。

关键行为（与旧 panel 逐字一致，勿改）：

- source_questions 同一编号只出一次；seeds 视图滤掉 role=regression，
  regression 视图只留 role=regression；corpus 缺 questions.jsonl 时回落
  daily.jsonl（按行号补编号）；
- source_books 的老师名优先取头行 `_head.teacher`，没有头行才退回文件名，
  条数只数非空答案，结果按 mtime 倒序；
- source_answer_aid 只由「问题编号 + 答案正文」决定，**不含行号**；
- source_answer_map 一个编号挂多行，跳过头行、空编号、空答案；
- source_best_book 取覆盖条目最多的本，平手保留 source_books 里靠前的（更新的）；
- answer_matches 有 q_hash 比指纹；无指纹比正文；两者都没有判「不过期」；
- source_coverage 的命中口径 = 编号对上 + 问句没改 + 答案非空，lack 累加
  「还差几条答案」，必须与 answer_assemble.py 逐字一致；
- source_page 的 book 失效时当「没选」回退到最佳本，size 夹在 10..200，
  page 夹在 1..pages，writable 只看 questions.jsonl 在不在。
"""

import hashlib
import os


def source_row_id(idx, question):
    """按行号 + 问句算编号。只在老数据没有 id 时兜底。"""
    return hashlib.md5(f"{idx}|{question}".encode()).hexdigest()[:12]


def source_want(row, *, want_default, want_max):
    """一条问题想要几个答案。没写过这个字段的老数据按默认值算。"""
    try:
        n = int(row.get("want") or want_default)
    except (TypeError, ValueError):
        n = want_default
    return max(1, min(want_max, n))


def source_questions(
    kind, lib="", *, source_dir, read_jsonl, qfile, want_default, row_id, want_of
):
    """某源的问题清单（还没合答案）。

    同一个问句在这里只会出现一次 —— 多个答案挂在答案本的同一个编号下，
    不再靠「复制一份问题、换个编号」来表达多答案。
    """
    d = source_dir(kind, lib)
    if not d:
        return []
    qp = os.path.join(d, qfile)
    if not os.path.isfile(qp):
        if kind == "corpus":
            # 语料汇总的老产物：只有 text，没有 id，先按行序号补一个
            dj = os.path.join(d, "daily.jsonl")
            if os.path.isfile(dj):
                out = []
                for i, row in enumerate(read_jsonl(dj)):
                    q = (row.get("text") or "").strip()
                    if q:
                        out.append(
                            {
                                "id": row_id(i, q),
                                "q": q,
                                "at": row.get("ts") or "",
                                "src": row.get("conf") or "",
                                "want": want_default,
                                "role": "train",
                            }
                        )
                return out
        return []
    out, seen = [], set()
    for i, row in enumerate(read_jsonl(qp)):
        q = (row.get("q") or "").strip()
        pid = row.get("id") or row_id(i, q)
        if not q or pid in seen:
            continue
        role = row.get("role") or "train"
        # regression 视图只看回归题；seeds 视图只看训练题（缺省即训练）。
        # 这样「训练库」和「回归测试库」两个 tab 共用一份文件，却各看各的。
        if kind == "regression" and role != "regression":
            continue
        if kind == "seeds" and role == "regression":
            continue
        seen.add(pid)
        out.append(
            {
                "id": pid,
                "q": q,
                "at": row.get("at") or "",
                "src": row.get("src") or "",
                "want": want_of(row),
                "role": role,
            }
        )
    return out


def source_books(
    kind,
    lib="",
    *,
    source_dir,
    read_jsonl,
    isdir,
    listdir,
    strftime,
    localtime,
    getmtime,
):
    """这个源下所有答案本（一个老师一本）。

    `teacher` 优先读头行记的真名（`qwen2.5:14b`），只有老本子没头行时才退回文件名
    （`qwen2.5-14b`）—— 文件名是把冒号换成短横之后的产物，拿它当老师名显示，
    会出现「下拉写 qwen2.5-14b、每条答案却写着 from qwen2.5:14b」这种对不上的怪相。
    """
    d = source_dir(kind, lib)
    ad = os.path.join(d, "answers") if d else ""
    if not ad or not isdir(ad):
        return []
    out = []
    for f in sorted(listdir(ad)):
        if not f.endswith(".jsonl"):
            continue
        p = os.path.join(ad, f)
        raw = read_jsonl(p)
        head = next((r for r in raw if r.get("_head")), None) or {}
        rows = [r for r in raw if not r.get("_head")]
        out.append(
            {
                "book": f,
                "teacher": (head.get("teacher") or "").strip() or f[:-6],
                "count": len([r for r in rows if (r.get("a") or "").strip()]),
                "at": strftime("%m-%d %H:%M", localtime(getmtime(p))),
                "mtime": getmtime(p),
            }
        )
    out.sort(key=lambda b: -b["mtime"])
    return out


def source_answer_aid(row, idx=0):
    """一条答案自己的编号。

    老答案本里一行只有「问题编号」，没有「答案编号」—— 一个问题想挂第二条答案时
    没法单独指定改哪一条。这里按「问题编号 + 答案正文」算一个编号，老数据不改盘、
    读出来就有编号；新写的行直接带 aid 落盘。

    **绝不能把行号算进去**：删掉中间一条之后，后面每一行的行号都会往前挪一格，
    界面手里那个 aid 立刻失效（表现是「这条答案已经不在了」），而且删一条会把
    邻行算成的另一个编号。代价是「同一个问题、一字不差的重复答案」会算出同一个
    编号 —— 那种重复本来就该合并，删除时也只删第一条。
    """
    aid = (row.get("aid") or "").strip()
    if aid:
        return aid
    seed = f"{row.get('id') or ''}|{row.get('a') or ''}"
    return hashlib.md5(seed.encode("utf-8")).hexdigest()[:12]


def source_answer_map(kind, lib, book, *, source_dir, read_jsonl, basename, aid_of):
    """一本答案本 → {条目编号: [行, 行...]}。没有答案的行不算命中。

    返回**列表**而不是单行：一个问题本来就允许有好几个答案（want 那个参数就是要这个）。
    以前返回单行，同编号的第二条会把第一条顶掉 —— 表现就是「明明存了、列表里只剩一条」。
    """
    d = source_dir(kind, lib)
    if not d or not book:
        return {}
    p = os.path.join(d, "answers", basename(book))
    out = {}
    for i, row in enumerate(read_jsonl(p)):
        if row.get("_head"):
            continue
        pid = row.get("id") or ""
        if not pid or not (row.get("a") or "").strip():
            continue
        row = dict(row, aid=aid_of(row, i))
        out.setdefault(pid, []).append(row)
    return out


def source_best_book(kind, lib="", *, books):
    """不指定老师时用哪本答案本：覆盖条目最多的那本，平手取最近改的。

    顺序上 `source_books` 已按修改时间倒序，所以 max 遇到平手会保留靠前的（更新的）。
    """
    best, best_n = "", -1
    for b in books(kind, lib):
        if b["count"] > best_n:
            best, best_n = b["book"], b["count"]
    return best


def answer_matches(row, question, *, qhash):
    """这条答案算不算「照着这版问题写的」。

    有问句指纹就比指纹；**没有指纹的行用问题正文兜底** —— 早期手写的行不带 q_hash，
    一律判过期会让它们每轮都被当成待重答，界面上也会显示成「问题改过」。
    """
    qh = row.get("q_hash")
    if qh:
        return qh == qhash(question)
    rq = (row.get("q") or "").strip()
    if not rq:
        # 既没指纹也没正文：没有任何依据说它过期，就别判过期。
        # 判过期会「每轮都重答一遍」，比偶尔漏一条旧答案更贵。
        return True
    return rq == (question or "").strip()


def source_coverage(
    kind, lib="", book="", *, questions, best_book, answer_map, matches
):
    """这个源有几条问题、其中几条已经有答案。界面上的「已答 / 总数」就是它。

    命中口径**必须和 answer_assemble.py 逐字一致**：编号对上、问句没被改过、答案非空。
    面板要是宽一点（只看编号），就会出现「界面显示答案齐了 → teacher 不选 →
    流水线第一步发现全是待答 → 直接退出」。这三处（界面 / 入口判定 / 装配）得说同一门话。

    回归测试库（kind=regression）按它自己的题算 —— source_questions 已经按 role 分好类：
    seeds 只出训练题、regression 只出回归题，所以这份统计天然就是「该源自己的」。
    """
    qs = questions(kind, lib)
    if not book:
        book = best_book(kind, lib)
    am = answer_map(kind, lib, book)
    hit = lack = 0
    for it in qs:
        rows = am.get(it["id"]) or []
        # 命中口径和装配一致：编号对上 + 问句没被改过 + 答案非空。
        # 数量也要对得上「答几次」—— 差几条就是 teacher 要补几条，
        # 只统计「有没有答案」会让界面说齐了、训练却说还差。
        good = sum(1 for r in rows if matches(r, it["q"]))
        want = it["want"]
        if good >= want:
            hit += 1
        else:
            lack += want - good
    return {
        "total": len(qs),
        "hit": hit,
        "todo": len(qs) - hit,
        "lack": lack,
        "book": book,
    }


def source_summary(
    *, sources_cfg, seeds_list, kinds, source_dir, books, coverage, label, hint, isdir
):
    """几个源各什么状态，塞进 /api/state 给训练页铺卡片。"""
    cfg = sources_cfg()
    libs = seeds_list()
    out = []
    seeds_lib = ""
    for kind in kinds:
        c = cfg[kind]
        lib = c["lib"]
        if kind == "seeds" and not lib and libs:
            lib = libs[0]["slug"]
        if kind == "seeds":
            seeds_lib = lib
        d = source_dir(kind, lib)
        book_list = books(kind, lib)
        cov = coverage(kind, lib)
        # 统计栏要说「这本是谁写的」。只给文件名（qwen2.5-14b.jsonl）会跟下拉里的
        # 老师名（qwen2.5:14b）对不上，看着像两个东西。
        book_teacher = next(
            (b["teacher"] for b in book_list if b["book"] == cov["book"]), ""
        )
        out.append(
            {
                "kind": kind,
                "label": label[kind],
                "hint": hint[kind],
                "on": c["on"] if d else False,
                "lib": lib,
                "dir": d,
                "exists": bool(d and isdir(d)),
                "total": cov["total"],
                "hit": cov["hit"],
                "todo": cov["todo"],
                "lack": cov.get("lack", 0),
                "book": cov["book"],
                "book_teacher": book_teacher,
                "books": book_list,
            }
        )
    # 回归测试库 = 训练库里 role=regression 的题，复用训练库目录和答案本，
    # 插在「我说的话」前面。它不是训练源（on 恒 False），只负责看和改回归题。
    if seeds_lib:
        d = source_dir("regression", seeds_lib)
        book_list = books("regression", seeds_lib)
        cov = coverage("regression", seeds_lib)
        book_teacher = next(
            (b["teacher"] for b in book_list if b["book"] == cov["book"]), ""
        )
        reg = {
            "kind": "regression",
            "label": label["regression"],
            "hint": hint["regression"],
            "on": False,
            "lib": seeds_lib,
            "dir": d,
            "exists": bool(d and isdir(d)),
            "total": cov["total"],
            "hit": cov["hit"],
            "todo": cov["todo"],
            "lack": cov.get("lack", 0),
            "book": cov["book"],
            "book_teacher": book_teacher,
            "books": book_list,
        }
        idx = next((i for i, x in enumerate(out) if x["kind"] == "corpus"), len(out))
        out.insert(idx, reg)
    return out


def source_page(
    q,
    *,
    source_dir,
    best_book,
    answer_map,
    questions,
    matches,
    books,
    qfile,
    editable,
    isfile,
    basename,
):
    """编辑器的一页。按源取条目、带上答案、按关键词过滤、分页。"""
    kind = (q.get("kind") or ["seeds"])[0] or "seeds"
    if kind not in editable:
        return {"ok": False, "msg": "没有这个源"}
    lib = (q.get("lib") or [""])[0].strip()
    book = (q.get("book") or [""])[0].strip()
    kw = ((q.get("q") or [""])[0] or "").strip()
    try:
        page = max(1, int((q.get("page") or ["1"])[0] or 1))
        size = min(200, max(10, int((q.get("size") or ["50"])[0] or 50)))
    except ValueError:
        page, size = 1, 50

    d = source_dir(kind, lib)
    if not d:
        return {"ok": False, "msg": "这个源还没有目录"}
    # 页面上记着的那本可能刚被删掉 / 改过名。这时候要当「没选」重新挑，
    # 不能拿一个不存在的文件名去读 —— 那样会显示成一整页「没有答案」，
    # 看着像答案全丢了，其实只是选中的本没了。
    if book and not isfile(os.path.join(d, "answers", basename(book))):
        book = ""
    if not book:
        book = best_book(kind, lib)
    am = answer_map(kind, lib, book)
    rows = questions(kind, lib)
    if kw:
        low = kw.lower()

        def _match(r):
            if low in r["q"].lower():
                return True
            return any(
                low in (a.get("a") or "").lower() for a in (am.get(r["id"]) or [])
            )

        rows = [r for r in rows if _match(r)]
    total = len(rows)
    pages = max(1, (total + size - 1) // size)
    page = min(page, pages)
    head = rows[(page - 1) * size : page * size]
    items = []
    for r in head:
        # 一个问题的所有答案挂在一起。界面一行一个问题，答案一人一行。
        raw_answers = am.get(r["id"]) or []
        answers = []
        stale = 0
        for a in raw_answers:
            is_stale = not matches(a, r["q"])
            if is_stale:
                stale += 1  # 问题改过、答案还是老问题的 —— 训练会判它过期
            answers.append(
                {
                    "aid": a.get("aid") or "",
                    "a": a.get("a") or "",
                    "edited": int(a.get("edited") or 0),
                    "from": a.get("teacher") or (book[:-6] if book else ""),
                    "at": a.get("at") or "",
                    "stale": is_stale,
                }
            )
        items.append(
            {
                "id": r["id"],
                "q": r["q"],
                "at": r["at"] or "",
                "src": r["src"],
                "want": r["want"],
                "answers": answers,
                "stale": stale,
            }
        )
    return {
        "ok": True,
        "kind": kind,
        "lib": lib,
        "book": book,
        "total": total,
        "page": page,
        "pages": pages,
        "size": size,
        "items": items,
        "books": books(kind, lib),
        "writable": isfile(os.path.join(d, qfile)),
    }


def source_qfile_path(kind, lib, *, source_dir, qfile, isfile):
    """可编辑源的问题清单路径；还没有问题清单的源返回空串。"""
    d = source_dir(kind, lib)
    if not d:
        return "", ""
    qp = os.path.join(d, qfile)
    if not isfile(qp):
        return "", d
    return qp, d

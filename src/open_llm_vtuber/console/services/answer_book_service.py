"""答案本：老师名 / 路径 / 指纹 / 一条答案 / jsonl 读取 / 状态摘要。

从 panel.py 的「答案本」段抽出，刻意不依赖 panel / panel_events：

- 库根目录、问题清单解析、档案查找、读写 / 时间 / md5 / basename 全部由调用方注入；
- 本模块只算字段与汇总，不读真实答案本、不写盘、不启动训练。

关键行为（与旧 panel 逐字一致，勿改）：

- answer_teacher_slug 把非 [A-Za-z0-9._-] 字符换成短横，空名回落 unknown；
- answer_book_path 落在 ``<seed_dir>/<lib>/answers/<slug>.jsonl``；
- 指纹与问句哈希都是 strip 后的 12 位 md5（必须和 answer_assemble.py 一致）；
- answer_entry 的字段名、edited=0、at 格式必须和训练侧 entry_of 一致；
- answer_read_jsonl 缺文件返回空，空行与坏 JSON 行跳过，OSError 吞掉；
- answer_state 空库 / 空老师返回空摘要；hit 只算「问题集里且有非空答案」的行，
  stale 按 ph/sh 比对，edited 取 int，orphan 是问题集外的行，written_at 取头行。
"""

import hashlib
import json
import re


def answer_teacher_slug(teacher):
    """老师名 → 合法文件名：qwen2.5:14b 的冒号在 Windows 文件名里非法。"""
    return re.sub(r"[^A-Za-z0-9._-]", "-", (teacher or "").strip()) or "unknown"


def answer_book_path(lib, teacher, *, seed_dir, teacher_slug, join):
    """一本答案 = 一个库 × 一个老师。放在库自己的目录里，删库时连带一起没。"""
    return join(seed_dir, lib, "answers", teacher_slug(teacher) + ".jsonl")


def answer_fingerprint(persona_text, style_text, *, md5=None):
    """人设 / 输出约束的指纹，各 12 位。改一个字就算换了另一版。"""
    digest = md5 or hashlib.md5
    return (
        digest((persona_text or "").strip().encode("utf-8")).hexdigest()[:12],
        digest((style_text or "").strip().encode("utf-8")).hexdigest()[:12],
    )


def answer_qhash(text, *, md5=None):
    """问句指纹。算法必须和 answer_assemble.py 的 qhash 一致。"""
    digest = md5 or hashlib.md5
    return digest((text or "").strip().encode("utf-8")).hexdigest()[:12]


def answer_entry(qid, question, answer, ph, sh, *, qhash, strftime):
    """一条答案。字段名必须和 LLM-Train/answer_assemble.py 的 entry_of 一致。"""
    return {
        "id": qid,
        "q_hash": qhash(question),
        "q": question or "",
        "a": answer or "",
        "ph": ph,
        "sh": sh,
        "edited": 0,
        "at": strftime("%Y-%m-%d %H:%M"),
    }


def answer_read_jsonl(path, *, isfile, open_file, loads):
    """读答案本 / 问题本；缺文件或读不了都返回空列表。"""
    rows = []
    if not isfile(path):
        return rows
    try:
        with open_file(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError:
        pass
    return rows


def answer_question_ids(lib_dir, *, question_path, read_jsonl):
    """库里每条问题的编号。"""
    p = question_path(lib_dir)
    if not p:
        return []
    ids = []
    for row in read_jsonl(p):
        pid = row.get("id") or ""
        if pid:
            ids.append(pid)
    return ids


def answer_state(
    lib,
    teacher,
    persona_name,
    *,
    seed_dir,
    join,
    question_path,
    read_jsonl,
    find_train,
    fingerprint,
    book_path,
    teacher_slug,
    basename,
):
    """这本答案现在什么状态 —— 界面靠它决定要不要提示「按新人设重答」。"""
    empty = {
        "book": "",
        "total": 0,
        "hit": 0,
        "todo": 0,
        "answered": 0,
        "stale": 0,
        "edited": 0,
        "orphan": 0,
        "written_at": "",
        "unknown": False,
    }
    if not lib or not teacher:
        return empty
    lib_dir = join(seed_dir, lib)
    persona_prompt, style_system = "", ""
    if persona_name:
        _d, hit = find_train(persona_name)
        if hit:
            persona_prompt = (hit.get("train_prompt") or "").strip()
            style_system = (hit.get("style_system") or "").strip()
    ph, sh = fingerprint(persona_prompt, style_system)

    qids = set(
        answer_question_ids(lib_dir, question_path=question_path, read_jsonl=read_jsonl)
    )
    rows = read_jsonl(book_path(lib, teacher))
    entries = [r for r in rows if not r.get("_head")]
    head_row = next((r for r in rows if r.get("_head")), {})
    hit_rows = [
        r for r in entries if r.get("id") in qids and (r.get("a") or "").strip()
    ]
    return {
        "book": basename(book_path(lib, teacher)),
        "total": len(qids),
        "hit": len(hit_rows),
        "todo": len(qids) - len({r["id"] for r in hit_rows}),
        "answered": len(entries),
        "stale": sum(1 for r in hit_rows if r.get("ph") != ph or r.get("sh") != sh),
        "edited": sum(1 for r in entries if int(r.get("edited") or 0)),
        "orphan": sum(1 for r in entries if r.get("id") not in qids),
        "written_at": head_row.get("written_at") or "",
        "unknown": teacher_slug(teacher) == "unknown",
    }

"""语料汇总：daily.jsonl 的状态统计与「重新汇总」的编排。

从 panel.py 的语料域抽出，刻意不依赖 panel / panel_events：
- 语料目录、抽取脚本、缓存容器、时间/文件系统读写、子进程与日志全部由调用方注入；
- 本模块只做统计与编排，不自行起脚本、不读真实语料、不启动任何服务。

关键行为（与旧 panel 逐字一致，勿改）：
- corpus_status 缓存 10 秒，force 绕过；首次调用 state["_at"]=0 不当作命中；
- 逐行统计 daily.jsonl，空行跳过；坏 JSON 行先算进 count，抛错后整个 try 退出，
  后续行不再计数，at 也保持空串；
- corpus_collect 先查脚本是否存在，再按 [python, script, --quiet] 起子进程，
  cwd 为训练工程、UTF-8 errors=replace、timeout=180、隐藏窗口；
- 非零退出把 stderr（空则 stdout）前 400 字记进 corpus 日志，不查状态、不合并；
- 成功后强制刷新状态、调用合并回调，返回「条数 / 字数；合并结果」并带 sources。
"""

import os

CACHE_TTL = 10


def corpus_status(
    force=False,
    *,
    state,
    now,
    corpus_dir,
    collect_py,
    isfile,
    open_file,
    loads,
    strftime,
    localtime,
    getmtime,
    join=os.path.join,
    cache_ttl=CACHE_TTL,
):
    """daily.jsonl 的条数与字数；state 缓存 10 秒，force 时强制重读。"""
    if not force and state.get("_at") and now - state["_at"] < cache_ttl:
        return state["_st"]
    jl = join(corpus_dir, "daily.jsonl")
    n = chars = 0
    mtime = ""
    if isfile(jl):
        try:
            for line in open_file(jl, encoding="utf-8"):
                line = line.strip()
                if line:
                    n += 1
                    chars += len(loads(line).get("text") or "")
            mtime = strftime("%m-%d %H:%M", localtime(getmtime(jl)))
        except Exception:  # noqa: BLE001
            pass
    st = {
        "dir": corpus_dir,
        "exists": isfile(jl),
        "count": n,
        "chars": chars,
        "at": mtime,
        "script": isfile(collect_py),
    }
    state["_at"], state["_st"] = now, st
    return st


def corpus_collect(
    *,
    collect_py,
    train_proj,
    status,
    merge_questions,
    summary,
    log,
    run,
    python,
    creationflags,
    isfile,
):
    """跑抽取脚本，刷新语料状态并顺手把新提问并进 questions.jsonl。"""
    if not isfile(collect_py):
        return {"ok": False, "msg": f"找不到抽取脚本：{collect_py}"}
    try:
        p = run(
            [python, collect_py, "--quiet"],
            cwd=train_proj,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
            creationflags=creationflags,
        )
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "msg": f"跑失败了：{e}"}
    if p.returncode != 0:
        log((p.stderr or p.stdout or "")[:400], "corpus")
        return {"ok": False, "msg": f"脚本返回 {p.returncode}，看日志"}
    st = status(force=True)
    # 汇总产物是 daily.jsonl（顺带出一份人看的 md）。训练和编辑器读的是 questions.jsonl，
    # 所以这里顺手并一次 —— 不然点完「重新汇总」，上面列表还是空的。
    norm = merge_questions()
    log(f"语料已汇总：{st['count']} 条 / {st['chars']} 字 → {st['dir']}", "corpus")
    return {
        "ok": True,
        "msg": f"共 {st['count']} 条 / {st['chars']} 字；{norm.get('msg') or ''}",
        "sources": summary(),
    }

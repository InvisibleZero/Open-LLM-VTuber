# -*- coding: utf-8 -*-
"""RAG 接线、知识库体检 / 重建 / 重试、记忆管理、RAG 预热。

从 panel.py 的「RAG 接线」段抽出，刻意不依赖 panel / panel_events：

- RAG_DB、降级状态 _RAG_DOWN、锁 _RAG_LOCK、日志 / 时钟 / 线程 / sqlite /
  路径判断全部由调用方注入；
- prompt_stack / rag 的导入由调用方给 loader 回调，服务本身不 import 这两层，
  也不自行读真实知识库、写真实记忆、加载模型、起线程或联网。

关键行为（与旧 panel 逐字一致，勿改）：

- rag_for_turn 两路召回分开取再拼 block；无 uid / 非「渠道:编号」返回 skipped；
  已降级直接返回 degraded 且不再调用检索层；检索异常把 ``类型: 消息`` 截到
  200 字写进降级标记并记 error 日志；检索层 memory/world 的 error 只写标记、
  不改变本次空召回；items 逐条保留 source，token 两路相加；
- rag_kb_status 只读 db / md 和内存标记，不加载模型；读表失败给 ok=False；
- rag_rebuild 缺 world.md 直接拒绝；loader 与建索引都在同一个 try 内，导入异常
  也按失败返回；ms 从 loader 返回后开始计时；有跳过行单独记 error 日志；
- rag_retry 先清降级标记，再调注入的 rag_for_turn 试一次；
- memory_note_local 用注入的线程启动器跑后台写入，成功记 model 日志、
  失败只记 warn；
- mem_list / mem_forget 的校验文案、返回键与异常格式不变；
- rag_warmup 调 self:warmup，日志带降级原因。
"""

import os


def rag_for_turn(
    uid, prompt, *, db_path, state, lock, load_layers, log_block, format_exc
):
    """返回 {block, memory, world, status, inject_tokens, items, dropped, latency, gate, sources, error}。

    两路召回**分开**取（记忆 / 世界观），再拼成 block 给快照看。
    status：ok（注入了）／empty（检索了但没有相关内容）／skipped（没 uid）／
    degraded（检索不可用，已降级为不注入）。

    以前走检索层的「合并块」接口一次拿两路，分层后必须分开 —— 否则
    「这轮为什么少了记忆那一层」在快照里看不出来。
    """
    base = {
        "block": None,
        "memory": "",
        "world": "",
        "status": "skipped",
        "inject_tokens": 0,
        "items": [],
        "dropped": [],
        "latency": {},
        "error": None,
        "gate": None,
        "sources": {"memory": 0, "world": 0},
    }
    if not uid or ":" not in str(uid):
        return base
    if state["reason"]:
        return dict(base, status="degraded", error=state["reason"])
    try:
        prompt_rag_layers = load_layers()
        r = prompt_rag_layers(uid, prompt, "on", db_path=db_path)
    except Exception as e:  # noqa: BLE001
        with lock:
            state["reason"] = f"{type(e).__name__}: {e}"[:200]
        log_block(format_exc(), "error")
        return dict(base, status="degraded", error=state["reason"])

    mem, w = r["memory"], r["world"]
    # 检索本身挂了（模型没下 / 库没建）才整场降级；「检索了没命中」不算挂，
    # 那种情况每轮都要照常再试一次。
    if mem.get("error") or w.get("error"):
        with lock:
            state["reason"] = (mem.get("reason") or w.get("reason"))[:200]
    block = "\n".join(x for x in (mem["text"], w["text"]) if x)
    return {
        "block": block or None,
        "memory": mem["text"],
        "world": w["text"],
        "status": "ok" if block else "empty",
        "inject_tokens": (mem.get("tokens") or 0) + (w.get("tokens") or 0),
        # source 必须逐条带：日志里「喂了 3 条」要能分清哪条是观众记忆、
        # 哪条是世界设定，否则「记忆到底有没有生效」只能靠猜。
        "items": [
            {
                "id": x.get("chunk_id") or x.get("item_id"),
                "tokens": x.get("tokens"),
                "source": x.get("source"),
            }
            for x in (mem.get("items") or []) + (w.get("items") or [])
        ],
        "sources": {
            "memory": len(mem.get("items") or []),
            "world": len(w.get("items") or []),
        },
        "dropped": [],
        # 可归因：哪条规矩放行/拒绝、四条规矩各是真是假、当时原始数字
        "gate": w.get("gate"),
        "latency": r.get("latency") or {},
        "error": None,
    }


def rag_kb_status(
    *, db_path, state, connect, exists, dirname, join, md_name="world.md"
):
    """知识库体检：多少条、什么时候建的、用的哪个模型、现在正常还是降级。

    日志页那张卡片读这个。**不加载任何模型**，只读 db 和内存里的降级标记，
    所以随便点刷新都不会卡。
    """
    md = join(dirname(db_path), md_name)
    out = {
        "ok": True,
        "db": db_path,
        "exists": exists(db_path),
        "md": md,
        "md_exists": exists(md),
        "chunks": 0,
        "meta_chunks": None,
        "model": None,
        "dim": None,
        "built_at": None,
        "hash": None,
        "source": None,
        "degraded": state["reason"],
    }
    if not out["exists"]:
        return out
    try:
        con = connect(db_path)
        try:
            out["chunks"] = con.execute("SELECT COUNT(*) FROM world_chunk").fetchone()[
                0
            ]
            row = con.execute(
                "SELECT chunk_count, model, dim, built_at, content_hash, source "
                "FROM recall_index_meta WHERE domain='world' LIMIT 1"
            ).fetchone()
        finally:
            con.close()
        if row:
            out.update(
                {
                    "meta_chunks": row[0],
                    "model": row[1],
                    "dim": row[2],
                    "built_at": row[3],
                    "hash": row[4],
                    "source": row[5],
                }
            )
    except Exception as e:  # noqa: BLE001
        out["ok"] = False
        out["error"] = f"{type(e).__name__}: {e}"[:200]
    return out


def rag_rebuild(
    *,
    db_path,
    exists,
    load_index_build,
    clock,
    log,
    log_block,
    format_exc,
    md_name="world.md",
    join=os.path.join,
    dirname=os.path.dirname,
):
    """重建世界观索引。

    改完 world.md 必须点这个才生效——索引是快照，不会自己跟文件同步。
    重建要加载 embedding 模型，冷启动约 15 秒，所以放在按钮后面，不进主流程。
    """
    md = join(dirname(db_path), md_name)
    if not exists(md):
        return {"ok": False, "msg": f"找不到语料：{md}"}
    try:
        rag_index_build = load_index_build()
        t0 = clock()
        meta = rag_index_build(md, db_path)
    except Exception as e:  # noqa: BLE001
        log_block(format_exc(), "error")
        return {"ok": False, "msg": f"{type(e).__name__}: {e}"[:300]}
    ms = int((clock() - t0) * 1000)
    log(f"重建世界观索引：{meta['chunk_count']} 条 / {ms}ms", "model")
    skipped = meta.get("skipped") or []
    if skipped:
        # 有行被跳过 = 语料格式写坏了。必须让人看见，不能只回一个 ok
        log(f"有 {len(skipped)} 行被跳过：{skipped[:3]}", "error")
    return {
        "ok": True,
        "chunks": meta["chunk_count"],
        "ms": ms,
        "hash": meta.get("content_hash"),
        "skipped": skipped,
    }


def rag_retry(*, state, lock, rag_for_turn, clock):
    """清掉降级标记，重新试一次检索。

    降级是一次性的：启动时模型没加载好，整场都不再检索。这里给一个人工恢复
    入口，免得为了恢复注入去重启整个控制台。
    """
    with lock:
        state["reason"] = None
    t0 = clock()
    r = rag_for_turn("live:ping", "你叫什么名字")
    return {
        "ok": r["status"] != "degraded",
        "status": r["status"],
        "error": r["error"],
        "items": len(r["items"]),
        "ms": int((clock() - t0) * 1000),
    }


def memory_note_local(uid, text, *, db_path, load_write, log, start_thread):
    """控制台对话测试也记一笔。

    和线上走同一个写入函数，只是不经过 agent——不然「按人记」这条链路
    在页面上根本没法验：只能等真直播。
    """

    def _run():
        try:
            rag_memory_write = load_write()
            r = rag_memory_write(uid, text, db_path=db_path, origin="console")
            if r.get("written"):
                log(f"记住 {uid}：{[w['text'] for w in r['written']]}", "model")
        except Exception as e:  # noqa: BLE001
            log(f"记忆写入跳过：{type(e).__name__}: {e}", "warn")

    start_thread(_run, "memory-note")


def mem_list(q, *, db_path, load_list):
    """看某个观众记了什么。"""
    uid = (q.get("uid") or [""])[0].strip()
    if not uid:
        return {"ok": False, "msg": "要给 uid，例如 bilibili:12345"}
    try:
        rag_memory_list = load_list()
        return {"ok": True, "uid": uid, "items": rag_memory_list(uid, db_path=db_path)}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "msg": f"{type(e).__name__}: {e}"[:200]}


def mem_forget(body, *, db_path, load_forget):
    item_id = ((body or {}).get("item_id") or "").strip()
    if not item_id:
        return {"ok": False, "msg": "要给 item_id"}
    try:
        rag_memory_forget = load_forget()
        return {"ok": True, **rag_memory_forget(item_id, db_path=db_path)}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "msg": f"{type(e).__name__}: {e}"[:200]}


def rag_warmup(*, rag_for_turn, state, clock, log):
    """启动时预热，别让第一条弹幕等 18 秒（embedding 15.5s + rerank 2.2s + jieba 0.3s）。"""
    t0 = clock()
    rag_for_turn("self:warmup", "预热")
    log(
        f"RAG 预热完成 {int((clock() - t0) * 1000)}ms"
        f"{'（降级：' + state['reason'] + '）' if state['reason'] else ''}",
        "model",
    )

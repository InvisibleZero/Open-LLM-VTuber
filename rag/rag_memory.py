"""记忆读取（第 14 条 M-1）：精确层按 uid 查表 + uid 内的语义补充。

和世界观检索的区别，就三条：

1. **必须先按 uid 过滤，再算相似度**。顺序反了就会串号——把别人的记忆算成候选，
   哪怕最终没注入，日志里也已经泄露了。
2. **精确层不打分**。偏好和约定命中就是命中，分数没有意义；它和模糊层的条数
   分开返回，由上层按预算合并，不在一个排序里混。
3. **状态是硬过滤**。`active` 之外的（过期、已兑现、已取消）一条都不返回，
   而且要把过滤掉的条数带出去——「为什么没想起来」常常是因为它已经过期了。

写入（M-2：从对话里抽记忆）还没做，这里只读。种子数据用 `memory_seed.jsonl`。
"""

import hashlib
import json
import os
import re
import time
from datetime import date

import numpy as np

from rag.rag_encode import rag_embed_texts
from rag.rag_sqlite import rag_db_connect, rag_db_write

EXACT_BUDGET = 3  # 精确层最多先占几条，避免约定一多就把 prompt 挤满
RAG_MEMORY_MIN_SCORE = 0.42
MAX_ITEMS_PER_UID = 20  # 每人上限：超了把最老的归档（不删，留证据）

_DDL = """
CREATE TABLE IF NOT EXISTS memory_item (
  item_id TEXT PRIMARY KEY, uid TEXT NOT NULL, kind TEXT, text TEXT,
  status TEXT, effective_from TEXT, effective_until TEXT, origin_trace TEXT,
  dim INTEGER, embedding BLOB);
CREATE INDEX IF NOT EXISTS idx_memory_uid ON memory_item(uid, status);
"""


def _ensure_schema(con):
    """表在就不跑 DDL。

    原来每次写都 executescript 一整段 DDL：DDL 要拿写锁，并发写时所有人抢同一把
    锁；而表只可能缺一次。先查一眼 sqlite_master，绝大多数写入省掉这次抢锁。
    """
    row = con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='memory_item'"
    ).fetchone()
    if not row:
        con.executescript(_DDL)


def _check_uid(uid):
    """uid 必须是「渠道:编号」。裸编号接第二个渠道就会串成一个人。"""
    uid = (uid or "").strip()
    channel, _, ident = uid.partition(":")
    if not channel or not ident:
        raise RuntimeError(f"uid 必须是「渠道:编号」，收到「{uid}」")
    return uid


def rag_memory_seed(db_path, seed_path, encoder=None):
    """把种子数据灌进库（整表替换 uid 前缀为 seed 的行不做，直接全表重建）。"""
    t0 = time.perf_counter()
    rows = [
        json.loads(seed_line)
        for seed_line in open(seed_path, encoding="utf-8")
        if seed_line.strip() and not json.loads(seed_line).get("_head")
    ]
    for r in rows:
        _check_uid(r["uid"])
    vecs = rag_embed_texts([f"{r['kind']}｜{r['text']}" for r in rows], encoder=encoder)

    con = rag_db_connect(db_path, wal=True)
    try:
        _ensure_schema(con)
        con.execute("DELETE FROM memory_item")
        for r, v in zip(rows, vecs):
            con.execute(
                "INSERT INTO memory_item VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    r["item_id"],
                    r["uid"],
                    r.get("kind"),
                    r["text"],
                    r.get("status", "active"),
                    r.get("effective_from"),
                    r.get("effective_until"),
                    r.get("origin_trace"),
                    int(v.shape[0]),
                    v.tobytes(),
                ),
            )
        con.commit()
    finally:
        con.close()
    return {
        "items": len(rows),
        "uids": len({r["uid"] for r in rows}),
        "ms": int((time.perf_counter() - t0) * 1000),
    }


# 写入用的规则。**宁可漏，不可错**——记错一条会跟着观众进每一轮对话，
# 所以只认这几种最稳的句式，其余一律不猜。
_WRITE_RULES = (
    (
        "pref",
        re.compile(r"(?:以后|今后|就)?叫我([\u4e00-\u9fffA-Za-z0-9_]{1,10})"),
        "希望被叫「{v}」",
    ),
    (
        "pref",
        re.compile(r"(?<![你他她])我叫([\u4e00-\u9fff]{2,6})(?![你的别吗呢吧啊])"),
        "自称「{v}」",
    ),
    (
        "pref",
        re.compile(r"我(?:很|最|超|特别|挺)?不喜欢([^\s，。！？、,!.?]{1,12})"),
        "不喜欢{v}",
    ),
    (
        "pref",
        re.compile(r"我(?:很|最|超|特别|挺)?讨厌([^\s，。！？、,!.?]{1,12})"),
        "讨厌{v}",
    ),
    (
        "pref",
        re.compile(r"我(?:很|最|超|特别|挺)?喜欢([^\s，。！？、,!.?]{1,12})"),
        "喜欢{v}",
    ),
    (
        "agreement",
        re.compile(r"(?:记住|记一下|别忘了|你答应我)([^\s，。！？、,!.?]{2,30})"),
        "约定：{v}",
    ),
)

# 抽出来带这些字的基本都是半句话（「我叫你别说了」「你是谁啊」），不记
_BAD_IN_VALUE = ("你", "他", "她", "它", "什么", "谁", "大家", "怎么")
# 否定词只对「称呼/喜好」敏感（「我叫你别说了」），约定里「周五不上线」是正常说法
_BAD_IN_PREF = _BAD_IN_VALUE + ("别", "不", "吗", "呢", "吧", "啊")


def rag_memory_extract(text):
    """从一句观众发言里抽「值得记的事」。返回 [{kind, text, raw}]。"""
    text = (text or "").strip()
    if not text or len(text) > 80:
        return []
    got, seen = [], set()
    for kind, rx, tpl in _WRITE_RULES:
        for m in rx.finditer(text):
            val = (m.group(1) or "").strip(" 　、，。！？!?.")
            if not val or len(val) < 2:
                continue
            bad = _BAD_IN_PREF if kind == "pref" else _BAD_IN_VALUE
            if any(b in val for b in bad):
                continue
            if val in seen:
                continue
            seen.add(val)
            got.append({"kind": kind, "text": tpl.format(v=val), "raw": val})
    return got


def rag_memory_write(
    uid,
    text,
    db_path=None,
    encoder=None,
    origin=None,
    max_items=MAX_ITEMS_PER_UID,
    today=None,
):
    """把一句话里抽到的记忆写进库。返回写了几条、归档了几条。

    去重靠 item_id（uid+kind+文本的哈希），所以同一句说两遍不会长出两条。
    超上限不是删除，是置成 archived——「为什么想不起来了」要能查出原因。
    """
    uid = _check_uid(uid)
    items = rag_memory_extract(text)
    out = {"uid": uid, "written": [], "archived": [], "reason": None}
    if not items:
        out["reason"] = "no_rule_hit"
        return out
    db_path = db_path or os.environ.get("RAG_WORLD_DB")
    if not db_path:
        raise RuntimeError("没给 db_path，也没设 RAG_WORLD_DB")
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"索引文件不存在：{db_path}")
    today = today or date.today().isoformat()

    vecs = rag_embed_texts(
        [f"{i['kind']}｜{i['text']}" for i in items], encoder=encoder
    )

    def _tx(con):
        # 重试会整段重来：上一次可能插了一半，先把输出清掉，免得重复计数
        out["written"] = []
        out["archived"] = []
        _ensure_schema(con)
        # 先拿写锁再改：延迟事务「先读后写」在并发下会撞升级死锁
        con.execute("BEGIN IMMEDIATE")
        cur = con.cursor()
        for it, v in zip(items, vecs):
            iid = (
                "m-"
                + hashlib.md5(f"{uid}|{it['kind']}|{it['text']}".encode()).hexdigest()[
                    :12
                ]
            )
            cur.execute(
                "INSERT OR IGNORE INTO memory_item "
                "(item_id,uid,kind,text,status,effective_from,effective_until,"
                "origin_trace,dim,embedding) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    iid,
                    uid,
                    it["kind"],
                    it["text"],
                    "active",
                    today,
                    None,
                    origin,
                    int(v.shape[0]),
                    v.tobytes(),
                ),
            )
            if cur.rowcount:
                out["written"].append(
                    {"item_id": iid, "kind": it["kind"], "text": it["text"]}
                )
        if out["written"]:
            alive = [
                r[0]
                for r in cur.execute(
                    "SELECT item_id FROM memory_item WHERE uid=? AND status='active' "
                    "ORDER BY rowid ASC",
                    (uid,),
                ).fetchall()
            ]
            over = alive[:-max_items] if len(alive) > max_items else []
            if over:
                cur.executemany(
                    "UPDATE memory_item SET status='archived' WHERE item_id=?",
                    [(x,) for x in over],
                )
                out["archived"] = over
        con.commit()

    # WAL 下并发写会偶发 readonly/locked，重试三次（实测 48/48 通过）
    rag_db_write(db_path, _tx)
    return out


def rag_memory_list(uid, db_path=None, include_inactive=False):
    """看某个观众记了什么。管理界面用，也是排查「为什么没想起来」的入口。"""
    uid = _check_uid(uid)
    db_path = db_path or os.environ.get("RAG_WORLD_DB")
    if not db_path or not os.path.exists(db_path):
        raise FileNotFoundError(f"索引文件不存在：{db_path}")
    sql = (
        "SELECT item_id,kind,text,status,effective_from,effective_until "
        "FROM memory_item WHERE uid=?"
    )
    if not include_inactive:
        sql += " AND status='active'"
    con = rag_db_connect(db_path)
    try:
        rows = con.execute(sql + " ORDER BY rowid DESC", (uid,)).fetchall()
    finally:
        con.close()
    return [
        {
            "item_id": r[0],
            "kind": r[1],
            "text": r[2],
            "status": r[3],
            "from": r[4],
            "until": r[5],
        }
        for r in rows
    ]


def rag_memory_forget(item_id, db_path=None):
    """删一条（真删）。管理界面用。"""
    db_path = db_path or os.environ.get("RAG_WORLD_DB")
    if not db_path or not os.path.exists(db_path):
        raise FileNotFoundError(f"索引文件不存在：{db_path}")
    con = rag_db_connect(db_path, wal=True)
    try:
        cur = con.execute("DELETE FROM memory_item WHERE item_id=?", (item_id,))
        con.commit()
        return {"ok": bool(cur.rowcount), "item_id": item_id}
    finally:
        con.close()


def rag_memory_recall(
    uid,
    query=None,
    db_path=None,
    top_k=3,
    exact_budget=EXACT_BUDGET,
    fuzzy_min=RAG_MEMORY_MIN_SCORE,
    encoder=None,
    use_fuzzy=True,
):
    """读某个 uid 的记忆。返回 exact / fuzzy 两段，不合并排序。

    `use_fuzzy=False` 省掉一次 embedding：精确层已经命中 3 条时，语义补充
    很少再被用上（装配层默认不开）。
    """
    uid = _check_uid(uid)
    db_path = db_path or os.environ.get("RAG_WORLD_DB")
    if not db_path:
        raise RuntimeError("没给 db_path，也没设 RAG_WORLD_DB")
    # 读路径不做 DDL、不建文件：表由 seed 建，库由 build 建
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"索引文件不存在：{db_path}")

    t = {}
    t0 = time.perf_counter()
    con = rag_db_connect(db_path)
    try:
        all_rows = con.execute(
            "SELECT item_id,status FROM memory_item WHERE uid=?", (uid,)
        ).fetchall()
        active = con.execute(
            "SELECT item_id,kind,text,status,dim,embedding FROM memory_item "
            "WHERE uid=? AND status='active'",
            (uid,),
        ).fetchall()
    finally:
        con.close()
    t["load_ms"] = round((time.perf_counter() - t0) * 1000, 2)

    # 状态是硬过滤：过期/已兑现的一条都不返回，但要把它数出来（排查「为什么没想起来」）
    dropped = [r[0] for r in all_rows if r[1] != "active"]

    # 精确层：命中即用，不打分。kind 优先 pref/agreement，其次 event
    prio = {"pref": 0, "agreement": 0, "event": 1}
    exact = sorted(active, key=lambda r: prio.get(r[1], 2))[:exact_budget]
    exact_out = [{"item_id": r[0], "kind": r[1], "text": r[2]} for r in exact]

    fuzzy_out = []
    if use_fuzzy and query and len(active) > len(exact_out):
        rest = [r for r in active if r[0] not in {e["item_id"] for e in exact_out}]
        t1 = time.perf_counter()
        qv = rag_embed_texts([query], encoder=encoder)[0]
        mat = np.vstack([np.frombuffer(r[5], dtype=np.float32) for r in rest])
        sims = mat @ qv
        t["embed_ms"] = round((time.perf_counter() - t1) * 1000, 2)
        for i in np.argsort(-sims):
            if float(sims[i]) < fuzzy_min:
                continue
            fuzzy_out.append(
                {
                    "item_id": rest[i][0],
                    "kind": rest[i][1],
                    "text": rest[i][2],
                    "score": round(float(sims[i]), 4),
                }
            )
            if len(fuzzy_out) >= top_k:
                break

    return {
        "uid": uid,
        "exact": exact_out,
        "fuzzy": fuzzy_out,
        "filtered_by_status": dropped,
        "empty": not exact_out and not fuzzy_out,
        "latency": t,
    }


# ---------------------------------------------------------------- 模块出口
#
# 和世界观模块对称：输入一句用户的话（加 uid），输出一段可以直接拼进
# prompt 的观众档案文本。它不碰世界观、不拼抬头、不管谁先谁后。

DEFAULT_MEMORY_BUDGET = 120


def rag_memory_context(
    uid,
    query,
    db_path=None,
    top_k=3,
    budget=DEFAULT_MEMORY_BUDGET,
    encoder=None,
    use_fuzzy=False,
):
    """记忆模块的唯一出口：用户输入 → prompt 片段。

    `text` 为空串表示这轮没有可注入的观众档案（新观众 / 都过期了 / 预算不够），
    三种情况在 `empty_reason` 里分开。

    `use_fuzzy` 默认关：精确层 3 条就够用，语义补充要额外一次 embedding（约 30ms），
    而装配层从来没把 fuzzy 结果拼进去过——算了不用等于白等。
    """
    from rag.rag_budget import rag_budget_pack

    recall = rag_memory_recall(
        uid, query, db_path=db_path, top_k=top_k, encoder=encoder, use_fuzzy=use_fuzzy
    )

    src = [
        {"item_id": x["item_id"], "text": x["text"], "kind": x.get("kind")}
        for x in recall["exact"]
    ]
    if use_fuzzy:
        src += [
            {"item_id": x["item_id"], "text": x["text"], "kind": x.get("kind")}
            for x in recall["fuzzy"]
        ]

    dropped = []
    packed, used = rag_budget_pack(src, budget, 0, dropped)
    for x in packed:
        x["source"] = "memory"

    lines = []
    if packed:
        lines.append("【这位观众】")
        lines += [f"- {x['text']}" for x in packed]
    text = "\n".join(lines)

    return {
        "text": text,
        "items": packed,
        "tokens": used,
        "dropped": dropped,
        "uid": uid,
        "query": query,
        "empty": not text,
        "empty_reason": ("no_memory" if not src else "all_dropped"),
        "filtered_by_status": recall["filtered_by_status"],
        "latency": {"memory_ms": round(sum(recall["latency"].values()), 2)},
    }

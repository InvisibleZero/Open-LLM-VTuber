"""活动记录：这一局提到过什么（游戏名 / 视频名 / 话题）。

**和观众记忆的区别（绝不同表）**
    `memory_item` 是「某个观众说过什么」，按 uid 隔离，检索强制 `WHERE uid=?`；
    `activity_item` 是「主播这一局提到/玩过什么」，**全局、没有 uid**。
    混进 memory_item 要么被「按观众查记忆」污染，要么给假 uid 后永远查不到。

**按作品名唯一，来源用 `source_programs` 标注（不是一局一条）**
    同一个作品既可能自己玩、也可能看别人玩（「翌日系列」在恐怖游戏和恐怖视频下都有）。
    这两种语境共用同一份记忆——**向量库按名字存一条**，召回时不该出现两条几乎一样的。
    「玩过 / 看过」的区别写在 `source_programs`（出现过的小类 id 列表）里，可查、可标注。
    真要从某个来源里摘掉，只去掉那个来源；一个来源都不剩才归档。

**当前指代不走这里**
    观众说「这个游戏」→ 直接读 live_program 的 subject（单值、0ms）。
    这里只负责历史回忆：「上次那个恐怖游戏」→ 向量召回。

对外：rag_activity_write() / rag_activity_list() / rag_activity_current() /
      rag_activity_recall() / rag_activity_remove_source() /
      rag_activity_archive_program()
"""

import hashlib
import os
import sqlite3
import time

import numpy as np
from loguru import logger

from rag.rag_encode import rag_embed_texts
from rag.rag_sqlite import rag_db_connect, rag_db_write

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_HERE)
# 和 prompt_stack/prompt_layers.py 的 WORLD_DIR 指向同一个库（角色名同为 shenqinghan）
_DEFAULT_DB = os.path.normpath(
    os.path.join(
        _PROJECT_ROOT,
        "..",
        "..",
        "..",
        "Workspaces",
        "World",
        "shenqinghan",
        "world.db",
    )
)

RAG_ACTIVITY_MIN_SCORE = 0.40

_COLS = (
    "item_id,program_id,keyword,keyword_kind,context,is_current_program,"
    "mention_count,status,created_at,last_seen,source_programs,scope"
)

_DDL = """
CREATE TABLE IF NOT EXISTS activity_item (
  item_id TEXT PRIMARY KEY, program_id TEXT, keyword TEXT NOT NULL,
  keyword_kind TEXT, context TEXT, is_current_program INTEGER DEFAULT 0,
  mention_count INTEGER DEFAULT 1, status TEXT DEFAULT 'active',
  created_at TEXT, last_seen TEXT, effective_from TEXT, effective_until TEXT,
  origin_trace TEXT, dim INTEGER, embedding BLOB,
  source_programs TEXT, scope TEXT DEFAULT 'live_session');
CREATE INDEX IF NOT EXISTS idx_activity_prog ON activity_item(program_id, status);
CREATE INDEX IF NOT EXISTS idx_activity_kw ON activity_item(keyword);
"""


def _db_path(db_path=None):
    return db_path or os.environ.get("RAG_WORLD_DB") or _DEFAULT_DB


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _src_split(raw):
    """`,a,b,` → ["a","b"]。用逗号包边是为了 LIKE '%,sid,%' 能精确匹配。"""
    return [x for x in str(raw or "").split(",") if x.strip()]


def _src_join(ids):
    ids = [str(x).strip() for x in (ids or []) if str(x or "").strip()]
    return ("," + ",".join(sorted(set(ids))) + ",") if ids else ""


def _ensure_schema(con):
    row = con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='activity_item'"
    ).fetchone()
    if not row:
        con.executescript(_DDL)
        return
    cols = {r[1] for r in con.execute("PRAGMA table_info(activity_item)")}
    if "source_programs" not in cols:
        # 老表加列：`source_programs` 是按作品名唯一之后才有的，用来标来源
        con.execute("ALTER TABLE activity_item ADD COLUMN source_programs TEXT")
        con.commit()
    if "scope" not in cols:
        # 2026-12-07 加列：区分「这一局临时记的」和「晋升成长久的」。
        #
        # **为什么不用 effective_until 表达临时**：那个字段现在的语义是
        # 「归档时刻」（见 rag_activity_write 里 archived 那两处 UPDATE），
        # 拿它兼作「临时记忆到期时间」会让一个字段两个含义 —— 查的时候
        # 分不清「已归档」和「本局临时」，正是 03 册说的「同一份数据两个副本」。
        #
        # 默认值给 live_session：现有记录都是直播里产生的，归为临时，
        # 下次 close_session 时按 mention_count 决定晋升还是归档。
        con.execute(
            "ALTER TABLE activity_item ADD COLUMN scope TEXT DEFAULT 'live_session'"
        )
        con.commit()
    # 回填：老记录只有 program_id，补成 `,program_id,`，否则按小类过滤会漏。
    # **必须 commit**：DML 会隐式开事务，不提交的话调用方随后的
    # `BEGIN IMMEDIATE` 会报 "cannot start a transaction within a transaction"。
    con.execute(
        "UPDATE activity_item SET source_programs=',' || program_id || ',' "
        "WHERE (source_programs IS NULL OR source_programs='') "
        "AND program_id IS NOT NULL AND program_id<>''"
    )
    con.commit()


def rag_activity_write(
    keyword,
    keyword_kind="",
    context="",
    program_id="",
    is_current_program=False,
    db_path=None,
    encoder=None,
    origin=None,
):
    """写一条「作品提及」。**按 keyword 唯一**（active 下），重复提及只累加次数。

    `source_programs` 记「在哪些小类出现过」：同一个作品既玩过也看过时，
    仍是**一条记忆**，只是来源有两个——召回不会返回两条几乎一样的。
    `is_current_program=True` = 这就是「主播当前在玩/在看的那个」，写入时把旧的归档。
    """
    kw = (keyword or "").strip()
    if not kw:
        return {"ok": False, "reason": "empty_keyword"}
    now = _now()
    vec = rag_embed_texts([f"{keyword_kind}｜{kw}｜{context}"], encoder=encoder)[0]
    db = _db_path(db_path)
    out = {
        "ok": True,
        "item_id": None,
        "created": False,
        "archived": [],
        "source_programs": "",
    }

    def _tx(con):
        # 重试会整段重来：先把输出清掉，免得重复计数
        out["item_id"] = None
        out["created"] = False
        out["archived"] = []
        _ensure_schema(con)
        # 先拿写锁再改：延迟事务「先读后写」在并发下会撞升级死锁
        con.execute("BEGIN IMMEDIATE")
        cur = con.cursor()
        row = cur.execute(
            "SELECT item_id,source_programs FROM activity_item "
            "WHERE keyword=? AND status='active' ORDER BY last_seen DESC",
            (kw,),
        ).fetchone()
        if row:
            # 已在别的局里记过：合并来源，不新增第二条
            src = _src_split(row[1])
            if program_id and program_id not in src:
                src.append(program_id)
            cur.execute(
                "UPDATE activity_item SET mention_count=mention_count+1, "
                "last_seen=?, is_current_program=?, program_id=?, "
                "source_programs=? WHERE item_id=?",
                (
                    now,
                    1 if is_current_program else 0,
                    program_id or "",
                    _src_join(src),
                    row[0],
                ),
            )
            out["item_id"] = row[0]
            out["source_programs"] = _src_join(src)
        else:
            if is_current_program:
                old = [
                    r[0]
                    for r in cur.execute(
                        "SELECT item_id FROM activity_item "
                        "WHERE status='active' AND is_current_program=1"
                    ).fetchall()
                ]
                if old:
                    cur.executemany(
                        "UPDATE activity_item SET status='archived', "
                        "is_current_program=0, effective_until=? WHERE item_id=?",
                        [(now, x) for x in old],
                    )
                    out["archived"] = old
            iid = "a-" + hashlib.md5(f"{kw}|{now}".encode()).hexdigest()[:12]
            src = _src_join([program_id])
            cur.execute(
                "INSERT INTO activity_item (item_id,program_id,keyword,"
                "keyword_kind,context,is_current_program,mention_count,status,"
                "created_at,last_seen,effective_from,origin_trace,dim,embedding,"
                "source_programs) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    iid,
                    program_id,
                    kw,
                    keyword_kind,
                    context,
                    1 if is_current_program else 0,
                    1,
                    "active",
                    now,
                    now,
                    now,
                    origin,
                    int(vec.shape[0]),
                    vec.tobytes(),
                    src,
                ),
            )
            out["item_id"] = iid
            out["created"] = True
            out["source_programs"] = src
        con.commit()

    # WAL 下并发写会偶发 readonly/locked，重试三次（和 rag_memory_write 同一套）
    rag_db_write(db, _tx)
    return out


def rag_activity_list(db_path=None, limit=100, status=None, program_id=None):
    """按最近出现排序的列表（控制台面板用）。表不存在返回空，不抛。

    `program_id` 传小类 id（如 game.play）就只列「来源里包含它」的对象——
    一条记录可能同时来自多个小类（既玩过也看过），所以查的是
    `source_programs` 而不是 `program_id`（后者只记住最后一次在哪个小类）。
    """
    db = _db_path(db_path)
    if not os.path.exists(db):
        return []
    con = rag_db_connect(db)
    where, args = [], []
    if status:
        where.append("status=?")
        args.append(status)
    if program_id:
        where.append("(source_programs LIKE ? OR program_id=?)")
        args.extend([f"%,{program_id},%", program_id])
    sql = f"SELECT {_COLS} FROM activity_item"
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY last_seen DESC LIMIT ?"
    args.append(limit)
    try:
        rows = con.execute(sql, tuple(args)).fetchall()
    except sqlite3.OperationalError as e:
        # 老库可能还没有 `source_programs` 列（加列只在写入时触发）。
        # 不能直接返回空——那会让人以为「数据丢了」，而其实是结构没升级。
        try:
            _ensure_schema(con)
            rows = con.execute(sql, tuple(args)).fetchall()
        except sqlite3.OperationalError as e2:
            logger.warning(f"活动列表读取失败（表结构异常）：{e2}")
            return []
        logger.info(f"活动表结构已就地升级（{e}）")
    finally:
        con.close()
    keys = _COLS.split(",")
    out = []
    for r in rows:
        d = dict(zip(keys, r))
        # 老库 ALTER 加列后，加列前的行 scope 是 NULL —— 它们都是直播里产生的，
        # 归为临时，别让调用方拿到 None 还得自己兜。
        if not d.get("scope"):
            d["scope"] = "live_session"
        out.append(d)
    return out


def rag_activity_current(db_path=None):
    """当前对象（is_current_program=1 且 active）。没有返回 None。"""
    db = _db_path(db_path)
    if not os.path.exists(db):
        return None
    con = rag_db_connect(db)
    try:
        r = con.execute(
            f"SELECT {_COLS} FROM activity_item "
            "WHERE status='active' AND is_current_program=1 "
            "ORDER BY last_seen DESC LIMIT 1"
        ).fetchone()
    except sqlite3.OperationalError:
        return None
    finally:
        con.close()
    if not r:
        return None
    d = dict(zip(_COLS.split(","), r))
    if not d.get("scope"):
        d["scope"] = "live_session"
    return d


def rag_activity_recall(
    query,
    db_path=None,
    top_k=5,
    encoder=None,
    min_score=RAG_ACTIVITY_MIN_SCORE,
    status="active",
):
    """按语义召回历史活动（「上次那个恐怖游戏」）。返回 top_k 条，带 score。"""
    db = _db_path(db_path)
    if not os.path.exists(db) or not (query or "").strip():
        return []
    con = rag_db_connect(db)
    try:
        rows = con.execute(
            "SELECT item_id,keyword,keyword_kind,context,is_current_program,"
            "mention_count,dim,embedding FROM activity_item "
            "WHERE status=? AND embedding IS NOT NULL",
            (status,),
        ).fetchall()
    except sqlite3.OperationalError:
        return []
    finally:
        con.close()
    if not rows:
        return []
    qv = rag_embed_texts([query], encoder=encoder)[0]
    mat = np.vstack([np.frombuffer(r[7], dtype=np.float32) for r in rows])
    sims = mat @ qv  # 向量已 normalize，点积即余弦
    out = []
    for i in np.argsort(-sims):
        if float(sims[i]) < min_score:
            continue
        r = rows[i]
        out.append(
            {
                "item_id": r[0],
                "keyword": r[1],
                "keyword_kind": r[2],
                "context": r[3],
                "is_current_program": bool(r[4]),
                "mention_count": r[5],
                "score": round(float(sims[i]), 4),
            }
        )
        if len(out) >= top_k:
            break
    return out


def rag_activity_remove_source(keyword, program_id, db_path=None):
    """从一条活动记录的来源里摘掉某个小类（面板手动删对象时用）。

    **按来源摘，不是整条删**：「翌日系列」既玩过也看过时是一条记录带两个来源，
    在恐怖游戏里删掉它，不该连带把「恐怖视频」那条来源也删掉。
    来源摘空了（一个都不剩）才整条归档。
    返回 `{"removed": 是否摘掉, "archived": 是否整条归档, "sources": [...]}`。
    """
    kw = (keyword or "").strip()
    sid = (program_id or "").strip()
    db = _db_path(db_path)
    out = {"removed": False, "archived": False, "sources": []}
    if not kw or not os.path.exists(db):
        return out
    now = _now()

    def _tx(con):
        out["removed"] = False
        out["archived"] = False
        out["sources"] = []
        _ensure_schema(con)
        con.execute("BEGIN IMMEDIATE")
        cur = con.cursor()
        rows = cur.execute(
            "SELECT item_id,source_programs FROM activity_item "
            "WHERE keyword=? AND status='active'",
            (kw,),
        ).fetchall()
        for iid, raw in rows:
            src = _src_split(raw)
            if sid and sid not in src:
                continue
            rest = [x for x in src if x != sid] if sid else []
            out["removed"] = True
            out["sources"] = rest
            if rest:
                # 还有别的来源：只更新来源，记录继续活着
                cur.execute(
                    "UPDATE activity_item SET source_programs=? WHERE item_id=?",
                    (_src_join(rest), iid),
                )
            else:
                cur.execute(
                    "UPDATE activity_item SET status='archived', "
                    "is_current_program=0, effective_until=?, source_programs='' "
                    "WHERE item_id=?",
                    (now, iid),
                )
                out["archived"] = True
        con.commit()

    rag_db_write(db, _tx)
    return out


def rag_activity_archive_program(program_id, db_path=None):
    """把某个小类从所有活动记录的**来源**里摘掉（删小类时用），返回整条归档的条数。

    不能直接按 `program_id` 整条归档：一个作品可能同时来自两个小类，
    删掉其中一个不该让作品从另一个小类里也消失。所以只摘来源，摘空了才归档。
    """
    sid = (program_id or "").strip()
    db = _db_path(db_path)
    if not sid or not os.path.exists(db):
        return 0
    now = _now()
    n = {"v": 0, "detached": 0}

    def _tx(con):
        n["v"] = 0
        n["detached"] = 0
        _ensure_schema(con)
        con.execute("BEGIN IMMEDIATE")
        cur = con.cursor()
        rows = cur.execute(
            "SELECT item_id,source_programs FROM activity_item WHERE status='active'"
        ).fetchall()
        for iid, raw in rows:
            src = _src_split(raw)
            if sid not in src:
                continue
            rest = [x for x in src if x != sid]
            n["detached"] += 1
            if rest:
                cur.execute(
                    "UPDATE activity_item SET source_programs=? WHERE item_id=?",
                    (_src_join(rest), iid),
                )
            else:
                cur.execute(
                    "UPDATE activity_item SET status='archived', "
                    "is_current_program=0, effective_until=?, source_programs='' "
                    "WHERE item_id=?",
                    (now, iid),
                )
                n["v"] += 1
        con.commit()

    rag_db_write(db, _tx)
    return n["v"]


# ---------------- 临时记忆收尾（2026-12-07）----------------
# 直播结束时调一次：把这一局临时记的东西，按「被提过几次」决定晋升还是归档。
#
# **为什么需要它**：直播里的活动记录默认全是临时的（scope='live_session'）。
# 不清理的话，下一场直播会召回上一场的无关话题；全删又会让「刚说完就忘」
# —— 所以分两步：mention_count 够的晋升成长久（scope='long_term'），
# 不够的归档（status='archived'，**不删**，复盘时还查得到）。
#
# 阈值 3 次的理由：聊一次可能是随口一提，聊三次才算这一场真正的话题。

ACTIVITY_PROMOTE_MIN_MENTIONS = 3


def rag_activity_close_session(db_path=None, promote_min_mentions=None):
    """直播收尾：临时记忆按提及次数晋升或归档。

    返回 {"promoted": N, "archived": M, "kept": K}
      promoted  mention_count >= 阈值 → scope='long_term'，status 保持 active
      archived  其余 live_session → status='archived'
      kept      已经是 long_term 的，不动
    """
    db = _db_path(db_path)
    min_n = int(
        promote_min_mentions
        if promote_min_mentions is not None
        else ACTIVITY_PROMOTE_MIN_MENTIONS
    )
    now = _now()
    n = {"promoted": 0, "archived": 0, "kept": 0}

    def _tx(con):
        _ensure_schema(con)
        con.execute("BEGIN IMMEDIATE")
        cur = con.cursor()

        # 已是长期的：不动，只计数
        n["kept"] = cur.execute(
            "SELECT COUNT(*) FROM activity_item WHERE scope='long_term'"
        ).fetchone()[0]

        # **按 mention_count 判，不看 status** —— 这一点是测试抓出来的：
        # `is_current_program` 会让「写新对象时把旧对象归档」，所以一场直播里
        # 聊过的前几个话题全是 archived 状态。只看 active 会把它们漏掉，
        # 结果是「聊了 5 次的明日方舟一次都没晋升」。
        #
        # 够次数的：晋升 + 重新激活（它确实还该被召回）
        rows = cur.execute(
            "SELECT item_id FROM activity_item "
            "WHERE scope='live_session' AND mention_count>=?",
            (min_n,),
        ).fetchall()
        for (iid,) in rows:
            cur.execute(
                "UPDATE activity_item SET scope='long_term', status='active' "
                "WHERE item_id=?",
                (iid,),
            )
        n["promoted"] = len(rows)

        # 其余的：归档（保留数据，复盘能查）。**幂等** —— 加 status 条件，
        # 不然跑两次会把已归档的再算一遍，计数虚高。
        cur.execute(
            "UPDATE activity_item SET status='archived', is_current_program=0, "
            "effective_until=? "
            "WHERE scope='live_session' AND mention_count<? "
            "AND status<>'archived'",
            (now, min_n),
        )
        n["archived"] = cur.rowcount
        con.commit()

    rag_db_write(db, _tx)
    return n


def rag_activity_session_stats(db_path=None):
    """看一眼当前临时/长期各多少条（控制台和日志用）。"""
    db = _db_path(db_path)
    out = {"live_session": 0, "long_term": 0, "archived": 0}
    con = rag_db_connect(db)
    try:
        _ensure_schema(con)
        for row in con.execute(
            "SELECT scope, COUNT(*) FROM activity_item "
            "WHERE status='active' GROUP BY scope"
        ):
            out[row[0] or "live_session"] = row[1]
        out["archived"] = con.execute(
            "SELECT COUNT(*) FROM activity_item WHERE status='archived'"
        ).fetchone()[0]
    finally:
        con.close()
    return out

"""统一 sqlite 连接：两个模块的读写都从这里走。

为什么值得单独一层：默认 `journal_mode=delete` 下，一次写会把整库锁住，
旁边所有读都要等；直播里「有人被记住」和「所有人还能查设定」是同时发生的，
用默认模式就是一人写、全场卡。

WAL 让读写不互斥；busy_timeout 把「锁冲突」变成「排队等一小会儿」而不是
默认的 5 秒干等。WAL 是写进库文件头的，切一次永久生效，所以只有写路径要设。
"""

import sqlite3
import time

# 2 秒够排队：正常一次写 < 50ms，能等到 2 秒说明真的有人卡死了，早点报错
DEFAULT_TIMEOUT = 2.0

# 这几类都是「等一下再来就好」，不是真的坏
_RETRYABLE = (
    "database is locked",
    "database table is locked",
    "attempt to write a readonly database",
)


def rag_db_connect(db_path, timeout=DEFAULT_TIMEOUT, wal=False):
    """连库并设好超时。`wal=True` 只给写路径（建索引 / 写记忆 / 删记忆）。"""
    con = sqlite3.connect(db_path, timeout=timeout)
    con.execute("PRAGMA busy_timeout=%d" % int(timeout * 1000))
    if wal:
        try:
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("PRAGMA synchronous=NORMAL")
        except sqlite3.Error:
            # 已经有别的连接在写，切不动——下次写再切，不影响本次
            pass
    return con


def rag_db_write(db_path, fn, retries=3, timeout=DEFAULT_TIMEOUT):
    """跑一次写事务，撞锁自动重试。`fn(con)` 里自己 BEGIN IMMEDIATE + commit。

    为什么必须重试：WAL 模式在 Windows 上多线程同时 `BEGIN IMMEDIATE` 会偶发
    `attempt to write a readonly database`（实测 16 线程 3 轮 17/48 失败），
    但**同一个错误立刻重试就成功**。这不是逻辑错误，是 sqlite 的瞬时状态，
    不重试就等于「有人同时说话时，随机某个人的名字没被记住」。
    """
    last = None
    for attempt in range(retries):
        con = None
        try:
            con = rag_db_connect(db_path, timeout=timeout, wal=True)
            fn(con)
            return
        except sqlite3.OperationalError as e:
            last = e
            if (
                not any(s in str(e).lower() for s in _RETRYABLE)
                or attempt == retries - 1
            ):
                raise
            time.sleep(0.02 * (attempt + 1))
        finally:
            if con is not None:
                try:
                    con.close()
                except sqlite3.Error:
                    pass
    if last is not None:
        raise last

"""RAG + 记忆模块并发压测（跑测用，产物落 logs/probe/）。

回答的是一个具体问题：**直播间 20 个人同时说话，检索会不会挂、会慢多少。**

四个阶段，各自回答一件事：

  1 cold   冷启动：N 个线程同时打第一枪，模型会不会被重复加载（各自吃 100MB）
  2 read   稳态读：多线程混合查（纯设定 / 纯记忆 / 两者都有），看延迟分位与错误率
  3 write  并发写：多人同时被记住，sqlite 会不会 database is locked
  4 mixed  读写混合：一边查一边写，读会不会被写的锁挡住
  5 failure 失败路径：库文件不存在时，是快速报错还是卡 5 秒

写阶段一律在副本上跑（--db-copy），不碰线上记忆表。

用法：
    python scripts/rag_concurrency.py                     # 默认 8/16 路，全阶段
    python scripts/rag_concurrency.py --workers 24 --rounds 15
    python scripts/rag_concurrency.py --phases read,mixed  # 只跑某几段
"""

import argparse
import json
import os
import shutil
import statistics
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

DATASET_DIR = os.environ.get(
    "VTUBER_WORLD_DIR", os.path.join(ROOT, "Workspaces", "World", "shenqinghan")
)
DB_MAIN = os.path.join(DATASET_DIR, "world.db")
PROBE_DIR = os.path.join(ROOT, "logs", "probe")

# 混合问句：事实题 / 情绪题 / 噪声，贴直播间实际分布
QUERIES = [
    "你今年多大", "你妈妈现在在哪", "你办公室在几楼", "你养的什么猫",
    "陈叙跟你几年了", "你晚上一般几点睡", "你手机里还存着谁的号码",
    "你一天喝几杯咖啡", "你为什么不喜欢下雨", "你妹妹在哪读书",
    "明天会下雨吗", "讲个笑话", "1+1 等于几", "推荐个电影",
]

# 有种子记忆的观众；其余是新观众（走「查不到」分支）
UIDS = ["bilibili:10001", "bilibili:10002", "qq:10001",
        "bilibili:20001", "bilibili:20002", "bilibili:20003"]


def _pct(values, p):
    if not values:
        return None
    vs = sorted(values)
    k = min(len(vs) - 1, max(0, round((p / 100.0) * (len(vs) - 1))))
    return round(vs[k], 1)


def _stats(rows, key="ms"):
    vals = [r[key] for r in rows if r.get(key) is not None]
    if not vals:
        return {"n": 0}
    return {
        "n": len(vals),
        "p50": _pct(vals, 50),
        "p95": _pct(vals, 95),
        "max": round(max(vals), 1),
        "mean": round(statistics.fmean(vals), 1),
    }


def _call(fn, *a, **kw):
    """统一计时 + 异常收敛。异常类型要留下来，否则只看到「失败了」不知哪一类。"""
    t0 = time.perf_counter()
    try:
        out = fn(*a, **kw)
        return {"ms": (time.perf_counter() - t0) * 1000, "ok": True, "err": None, "out": out}
    except Exception as e:
        return {"ms": (time.perf_counter() - t0) * 1000, "ok": False,
                "err": f"{type(e).__name__}: {e}",
                "trace": traceback.format_exc(limit=3), "out": None}


# ---------------------------------------------------------------- 各阶段

def phase_cold(workers, db):
    """冷启动竞态：所有线程在栅栏处等齐，再同时打第一枪。

    真实现象是「第一个人来了才开始加载模型」；如果没加锁，8 个线程会各自
    new 一个 SentenceTransformer，各吃 ~100MB 和 1 秒。
    """
    # 先 import rag 包（它会设离线开关），再 import sentence_transformers 做计数包装。
    # 反过来的话 huggingface_hub 会先被导入、把 OFFLINE 定成 False，于是每个
    # 加载都去连一次网络（实测被代理挡成 502，每次多等 33 秒）。
    import sentence_transformers

    import rag.rag_encode  # noqa: F401

    loads, rerank_loads = [], []
    lock = threading.Lock()
    original = sentence_transformers.SentenceTransformer
    original_ce = sentence_transformers.CrossEncoder

    class _Counting(original):
        def __init__(self, *a, **kw):
            with lock:
                loads.append(round(time.time(), 3))
            super().__init__(*a, **kw)

    class _CountingCE(original_ce):
        def __init__(self, *a, **kw):
            with lock:
                rerank_loads.append(round(time.time(), 3))
            super().__init__(*a, **kw)

    sentence_transformers.SentenceTransformer = _Counting
    sentence_transformers.CrossEncoder = _CountingCE
    try:
        from rag.rag_inject import rag_context_build

        barrier = threading.Barrier(workers)

        def one(i):
            barrier.wait()
            return _call(rag_context_build, UIDS[i % len(UIDS)], QUERIES[i % len(QUERIES)],
                         db_path=db, encoder=None)

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as ex:
            rows = list(ex.map(one, range(workers)))
        wall = (time.perf_counter() - t0) * 1000
    finally:
        sentence_transformers.SentenceTransformer = original
        sentence_transformers.CrossEncoder = original_ce

    return {
        "workers": workers,
        "model_loads": len(loads),
        "rerank_loads": len(rerank_loads),
        "load_times": loads,
        "wall_ms": round(wall, 1),
        "latency": _stats(rows),
        "errors": [r["err"] for r in rows if not r["ok"]],
        # 一次加载是设计意图；多次说明冷启动存在竞态
        "pass": len(loads) == 1 and len(rerank_loads) == 1 and all(r["ok"] for r in rows),
    }


def phase_read(workers, rounds, db):
    """稳态读：模型已加载，只看多线程下延迟与正确性。"""
    from rag.rag_inject import rag_context_build

    def one(i):
        q = QUERIES[(i * 7) % len(QUERIES)]
        uid = UIDS[i % len(UIDS)]
        r = _call(rag_context_build, uid, q, db_path=db, encoder=None)
        if r["ok"]:
            out = r["out"] or {}
            # 输出契约：block 可以是空串，但 sources/items 必须齐
            if "sources" not in out or "items" not in out:
                r["ok"] = False
                r["err"] = "契约缺失: sources/items"
        return r

    jobs = list(range(workers * rounds))
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(one, jobs))
    wall = (time.perf_counter() - t0) * 1000

    errs = [r["err"] for r in rows if not r["ok"]]
    return {
        "workers": workers, "rounds": rounds, "calls": len(rows),
        "wall_ms": round(wall, 1),
        "throughput_qps": round(len(rows) / (wall / 1000.0), 1),
        "latency": _stats(rows),
        "errors": errs[:20],
        "error_rate": round(len(errs) / len(rows), 4),
        "pass": len(errs) == 0,
    }


def phase_write(workers, rounds, db_copy):
    """并发写：每人各自一句「叫我X」，看 sqlite 是否 database is locked。"""
    from rag.rag_memory import rag_memory_list, rag_memory_write

    def one(i):
        uid = f"bilibili:{30000 + i}"
        text = f"以后叫我并发{i}号，我特别喜欢吃第{i}种口味"
        return _call(rag_memory_write, uid, text, db_path=db_copy)

    jobs = list(range(workers * rounds))
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(one, jobs))
    wall = (time.perf_counter() - t0) * 1000

    errs = [r["err"] for r in rows if not r["ok"]]
    written = sum(len((r["out"] or {}).get("written") or []) for r in rows if r["ok"])
    # 每个 uid 应该恰好 2 条（称呼 + 口味）；少了说明 INSERT 被吞
    per_uid = {}
    for i in range(workers * rounds):
        uid = f"bilibili:{30000 + i}"
        per_uid[uid] = len(rag_memory_list(uid, db_path=db_copy))

    missing = {k: v for k, v in per_uid.items() if v != 2}
    return {
        "workers": workers, "rounds": rounds, "calls": len(rows),
        "wall_ms": round(wall, 1),
        "written_total": written,
        "expect_total": len(rows) * 2,
        "latency": _stats(rows),
        "errors": errs[:20],
        "error_rate": round(len(errs) / len(rows), 4),
        "uids_incomplete": missing,
        "pass": len(errs) == 0 and written == len(rows) * 2 and not missing,
    }


def phase_mixed(readers, writers, rounds, db, db_copy):
    """读写混合：读者查设定+记忆，写者同时往里灌。重点是「读会不会被写锁挡」。

    读打在**副本**上（和写同一个文件），否则测不出锁竞争。
    """
    from rag.rag_inject import rag_context_build
    from rag.rag_memory import rag_memory_write

    stop = threading.Event()
    read_rows, write_rows = [], []
    lock = threading.Lock()

    def reader(i):
        j = 0
        while not stop.is_set():
            q = QUERIES[(i + j) % len(QUERIES)]
            uid = UIDS[(i + j) % len(UIDS)]
            r = _call(rag_context_build, uid, q, db_path=db_copy, encoder=None)
            with lock:
                read_rows.append(r)
            j += 1

    def writer(i):
        for j in range(rounds):
            uid = f"bilibili:{40000 + i * 100 + j}"
            r = _call(rag_memory_write, uid,
                      f"以后叫我混合{i}号第{j}个，我喜欢吃甜的第{j}种",
                      db_path=db_copy)
            with lock:
                write_rows.append(r)

    threads = [threading.Thread(target=reader, args=(i,), daemon=True)
               for i in range(readers)]
    for t in threads:
        t.start()
    wpool = ThreadPoolExecutor(max_workers=writers)
    futures = [wpool.submit(writer, i) for i in range(writers)]
    for f in futures:
        f.result()
    wpool.shutdown()
    stop.set()
    for t in threads:
        t.join(timeout=30)

    rerr = [r["err"] for r in read_rows if not r["ok"]]
    werr = [r["err"] for r in write_rows if not r["ok"]]
    return {
        "readers": readers, "writers": writers, "rounds": rounds,
        "reads": len(read_rows), "writes": len(write_rows),
        "read_latency": _stats(read_rows),
        "write_latency": _stats(write_rows),
        "read_errors": rerr[:20], "write_errors": werr[:20],
        "read_error_rate": round(len(rerr) / max(1, len(read_rows)), 4),
        "write_error_rate": round(len(werr) / max(1, len(write_rows)), 4),
        "pass": not rerr and not werr,
    }


def phase_failure(workers):
    """失败路径：库文件不存在时，必须快速报错，不能卡满 busy_timeout。"""
    from rag.rag_inject import rag_context_build

    bad = os.path.join(ROOT, "z_Temp", "_no_such_db_.db")
    if os.path.exists(bad):
        os.remove(bad)

    def one(i):
        return _call(rag_context_build, UIDS[i % len(UIDS)], QUERIES[i % len(QUERIES)],
                     db_path=bad, encoder=None)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(one, range(workers)))

    errs = [r["err"] for r in rows if not r["ok"]]
    slowest = max(r["ms"] for r in rows)
    return {
        "workers": workers,
        "all_failed": len(errs) == len(rows),
        "slowest_ms": round(slowest, 1),
        "latency": _stats(rows),
        "errors": errs[:3],
        # 快速失败（<500ms）算通过；卡 5 秒说明在等锁/磁盘
        "pass": len(errs) == len(rows) and slowest < 500,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8, help="冷启动/写阶段的线程数")
    ap.add_argument("--readers", type=int, default=16, help="稳态读的线程数")
    ap.add_argument("--rounds", type=int, default=10, help="每线程轮数")
    ap.add_argument("--db", default=DB_MAIN)
    ap.add_argument("--phases", default="cold,read,write,mixed,failure")
    ap.add_argument("--tag", default="", help="结果文件后缀，便于区分改前/改后")
    a = ap.parse_args()

    phases = [x.strip() for x in a.phases.split(",") if x.strip()]
    os.makedirs(PROBE_DIR, exist_ok=True)
    os.makedirs(os.path.join(ROOT, "z_Temp"), exist_ok=True)

    db_copy = os.path.join(ROOT, "z_Temp", "_conc_copy.db")
    for suffix in ("", "-wal", "-shm"):
        p = db_copy + suffix
        if os.path.exists(p):
            os.remove(p)
    shutil.copyfile(a.db, db_copy)

    result = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "db": a.db, "db_copy": db_copy,
        "workers": a.workers, "readers": a.readers, "rounds": a.rounds,
        "phases": {},
    }

    for name in phases:
        print(f"[{name}] ...", flush=True)
        if name == "cold":
            r = phase_cold(a.workers, a.db)
        elif name == "read":
            r = phase_read(a.readers, a.rounds, a.db)
        elif name == "write":
            r = phase_write(a.workers, a.rounds, db_copy)
        elif name == "mixed":
            r = phase_mixed(a.readers, max(2, a.workers // 4), a.rounds, a.db, db_copy)
        elif name == "failure":
            r = phase_failure(a.workers)
        else:
            raise SystemExit(f"未知阶段 {name}")
        result["phases"][name] = r

        bits = [f"{k}={v}" for k, v in r.items()
                if k in ("model_loads", "wall_ms", "throughput_qps", "error_rate",
                         "written_total", "expect_total", "slowest_ms")]
        print(f"  {'PASS' if r.get('pass') else 'FAIL'}  " + "  ".join(bits))
        if r.get("latency", {}).get("p95"):
            print(f"  latency p50={r['latency']['p50']}ms p95={r['latency']['p95']}ms "
                  f"max={r['latency']['max']}ms")
        for e in (r.get("errors") or [])[:3]:
            print(f"  err: {e}")

    result["pass"] = all(v.get("pass") for v in result["phases"].values())
    tag = ("_" + a.tag) if a.tag else ""
    out = os.path.join(PROBE_DIR, time.strftime("rag_concurrency_%Y-%m-%d_%H%M%S") + tag + ".json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)

    print()
    print("verdict:", "PASS" if result["pass"] else "FAIL")
    print("result:", out)
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())

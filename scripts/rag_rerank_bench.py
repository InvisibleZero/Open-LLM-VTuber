"""重排基准：只回答一个问题——CPU 上 5 个候选重排要多少毫秒，top1 会不会变好。

不做集成，先量。量不出来就不接，接了也是玄学。

用法：python scripts/rag_rerank_bench.py [--cands 5]
"""

import argparse
import json
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import rag.rag_world as rw

# rag_world 导入时会把 HF_HUB_OFFLINE 设成 1（它自己只需要本地缓存的 embedding 模型）。
# 这里要下载重排模型，必须显式解除，否则连 hf-mirror 都被禁掉。
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

DATA_DIR = os.path.normpath(
    os.path.join(ROOT, "..", "..", "..", "Workspaces", "World", "shenqinghan")
)
DB = os.path.join(DATA_DIR, "world.db")
CASES = os.path.join(DATA_DIR, "eval_cases.jsonl")
RERANKER = "BAAI/bge-reranker-base"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", type=int, default=5)
    a = ap.parse_args()

    from sentence_transformers import CrossEncoder

    t0 = time.perf_counter()
    ce = CrossEncoder(RERANKER, device="cpu")
    load_ms = (time.perf_counter() - t0) * 1000

    rows = [json.loads(case_line) for case_line in open(CASES, encoding="utf-8")]
    facts = [r for r in rows if r.get("type") != "negative" and not r.get("_head")]
    negs = [r for r in rows if r.get("type") == "negative"]

    lat, before1, after1, before3, after3 = [], 0, 0, 0, 0
    leak_before = leak_after = 0
    detail = []

    for c in facts + negs:
        base = rw.rag_world_search(c["q"], a.cands, db_path=DB)
        got = [x["chunk_id"] for x in base["results"]]
        if not got:
            lat.append(0.0)
            continue
        t = time.perf_counter()
        scores = ce.predict([(c["q"], x["text"]) for x in base["results"]])
        lat.append((time.perf_counter() - t) * 1000)
        order = [got[i] for i in sorted(range(len(got)), key=lambda i: -scores[i])]
        if c.get("want"):
            if got and got[0] == c["want"]:
                before1 += 1
            if order and order[0] == c["want"]:
                after1 += 1
            if c["want"] in got[:3]:
                before3 += 1
            if c["want"] in order[:3]:
                after3 += 1
        else:
            if got:
                leak_before += 1
            if order:
                leak_after += 1
        detail.append(
            {
                "id": c["id"],
                "q": c["q"],
                "want": c.get("want"),
                "before": got,
                "after": order,
                "scores": [round(float(s), 3) for s in scores],
            }
        )

    print(f"重排模型 {RERANKER} 加载 {load_ms:.0f}ms，候选 {a.cands} 条")
    print(f"重排耗时 p50 {statistics.median(lat):.0f}ms  max {max(lat):.0f}ms")
    print(f"top1  {before1}/{len(facts)} -> {after1}/{len(facts)}")
    print(f"top3  {before3}/{len(facts)} -> {after3}/{len(facts)}")
    print(f"负样本仍被注入 {leak_before}/{len(negs)} -> {leak_after}/{len(negs)}")
    for d in detail:
        if d["before"] != d["after"]:
            print(
                f"  {d['id']} {d['q'][:14]} {d['before']} -> {d['after']} {d['scores']}"
            )


if __name__ == "__main__":
    main()

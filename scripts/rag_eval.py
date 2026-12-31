"""RAG 离线评估：召回@k / MRR / 负样本返空率 / 检索延迟。

在线埋点答不了「该召回的有没有召回」——它不知道正确答案。这个脚本就是那把尺子：
改切分、改 embedding、改阈值、加重排，都用它量，不许拍脑袋说「感觉好点了」。

用法：

    python scripts/rag_eval.py
    python scripts/rag_eval.py --top 5 --json out.json

M3 以正样本前三召回率和负样本返空率等权统计；退出码只表示执行状态。
"""

import argparse
import json
import os
import statistics
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


DATA_DIR = os.path.normpath(
    os.path.join(ROOT, "..", "..", "..", "Workspaces", "World", "shenqinghan")
)
DB = os.path.join(DATA_DIR, "world.db")
CASES = os.path.join(DATA_DIR, "eval_cases.jsonl")


def read_cases(path):
    facts, negs, head = [], [], {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("_head"):
                head = row
                continue
            (negs if row.get("type") == "negative" else facts).append(row)
    return facts, negs, head


def main():
    sys.path.insert(0, ROOT)
    from rag.rag_world import rag_world_search
    from scripts.eval_decisions import dataset_id, knowledge_report
    from pathlib import Path
    import hashlib

    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=DB)
    ap.add_argument("--cases", default=CASES)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--json", default="")
    a = ap.parse_args()

    facts, negs, head = read_cases(a.cases)
    if not facts or not negs or a.top < 3:
        print("需要正负两类样本及至少三个检索位置")
        return 2

    index = hashlib.sha256(Path(a.db).read_bytes()).hexdigest()
    # 预热一次：模型加载和 jieba 建字典不该算进 p50
    rag_world_search(facts[0]["q"], a.top, db_path=a.db)

    rows, lat = [], []
    for c in facts + negs:
        r = rag_world_search(c["q"], a.top, db_path=a.db, with_detail=False)
        got = [x["chunk_id"] for x in r["results"]]
        lat.append(sum(r["latency"].values()))
        rows.append(
            {
                "id": c["id"],
                "q": c["q"],
                "want": c.get("want"),
                "got": got,
                "empty": r["empty"],
                "empty_reason": r.get("empty_reason"),
                "type": c.get("type"),
                "chapter": c.get("chapter"),
            }
        )

    if index != hashlib.sha256(Path(a.db).read_bytes()).hexdigest():
        raise ValueError("测量期间索引文件已变更")
    report = knowledge_report(
        rows, target="world:" + index, dataset=dataset_id(facts + negs)
    )
    print(report["summary"])

    def rank_of(row):
        w = row["want"]
        return row["got"].index(w) + 1 if w in row["got"] else None

    f_rows = [r for r in rows if r["type"] != "negative"]
    n_rows = [r for r in rows if r["type"] == "negative"]
    r1 = sum(1 for r in f_rows if rank_of(r) == 1)
    r3 = report["factors"]["recall"]["hits"]
    r5 = sum(1 for r in f_rows if (rank_of(r) or 99) <= 5)
    mrr = sum(1 / rank_of(r) for r in f_rows if rank_of(r)) / len(f_rows)
    neg_empty = report["factors"]["reject"]["hits"]
    covered = sorted({r["chapter"] for r in f_rows if (rank_of(r) or 99) <= 3})

    print(f"真问 {len(f_rows)} 条 ｜ 负样本 {len(n_rows)} 条 ｜ top={a.top}")
    print(f"  recall@1  {r1}/{len(f_rows)} = {r1 / len(f_rows):.0%}")
    print(f"  recall@3  {r3}/{len(f_rows)} = {r3 / len(f_rows):.0%}")
    print(f"  recall@5  {r5}/{len(f_rows)} = {r5 / len(f_rows):.0%}")
    print(f"  MRR       {mrr:.3f}")
    print(
        f"  负样本返空 {neg_empty}/{len(n_rows)} = {neg_empty / max(len(n_rows), 1):.0%}"
    )
    print(f"  检索 p50  {statistics.median(lat):.1f}ms（max {max(lat):.1f}）")
    print(f"  覆盖章节  {covered}")

    miss = [r for r in f_rows if (rank_of(r) or 99) > 3]
    if miss:
        print("\n未进 top3：")
        for r in miss:
            print(f"  {r['id']} {r['q']}  want={r['want']} got={r['got']}")
    leaked = [r for r in n_rows if not r["empty"]]
    if leaked:
        print("\n负样本被注入（重排该解决的就是这类）：")
        for r in leaked:
            print(f"  {r['id']} {r['q']}  -> {r['got']}")

    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "at": datetime.now().isoformat(timespec="seconds"),
                    "head": head,
                    "top": a.top,
                    "rows": rows,
                    "metrics": {
                        "recall@1": r1 / len(f_rows),
                        "recall@3": r3 / len(f_rows),
                        "recall@5": r5 / len(f_rows),
                        "mrr": mrr,
                        "neg_empty": neg_empty / max(len(n_rows), 1),
                        "p50_ms": statistics.median(lat),
                    },
                    "report": report,
                },
                f,
                ensure_ascii=False,
                indent=1,
            )
        print(f"结果：{a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""多套卷子横向对比 + 闸门参数扫描。

纪律写进代码里：**holdout（期末卷）没带 `--final` 一律拒跑**。
练习卷可以反复跑来扫参数，期末卷只在定稿后跑一次。

用法：

    python scripts/rag_matrix.py --scan
    python scripts/rag_matrix.py --suite dev regression --gap 0.05 --rerank 0.30
    python scripts/rag_matrix.py --suite holdout --gap 0.05 --rerank 0.30 --final

指标口径（都按「最终进 prompt 的世界观」算，不是只看检索排第几）：

- recall@3   ：正确答案在检索 top3 里（与闸门无关，作为排序基线）
- delivered ：闸门放行 且 正确答案在 top3（真正送进提示词的正确条目）
- false_block：真问被闸门误挡 ← 最不能容忍的
- neg_blocked：负样本没被塞进提示词（含本来就没候选）
"""

import argparse
import json
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from rag.rag_gate import rag_gate_decide_signals, rag_gate_extract_signals
from rag.rag_world import rag_world_search

EVAL_DIR = os.path.normpath(
    os.path.join(ROOT, "..", "..", "..", "Workspaces", "World", "shenqinghan", "eval")
)
DB = os.path.normpath(os.path.join(EVAL_DIR, "..", "world.db"))
SUITES = ("dev", "holdout", "regression", "live")


def read_suite(name):
    path = os.path.join(EVAL_DIR, name + ".jsonl")
    rows = [
        json.loads(case_line)
        for case_line in open(path, encoding="utf-8")
        if case_line.strip()
    ]
    return [r for r in rows if not r.get("_head")], rows[0] if rows else {}


def collect(cases):
    """每套卷子只真跑一次检索；之后所有参数组都在缓存的信号上判定。"""
    out = []
    for c in cases:
        q = c["q"]
        r = rag_world_search(q, top_k=3, db_path=DB, rerank=True)
        out.append(
            {
                "id": c.get("id"),
                "q": q,
                "want": c.get("want"),
                "type": c.get("type"),
                "kind": c.get("kind"),
                "top3": [x["chunk_id"] for x in r["results"]],
                "sig": rag_gate_extract_signals(r),
                "lat_ms": round(sum(r["latency"].values()), 2),
            }
        )
    return out


def evaluate(rows, gap, rerank, gate_on=True):
    facts = [r for r in rows if r["type"] != "negative"]
    # 口径修正：「库里没有答案」和「噪声」是两类，不能混进同一个分母。
    # 前者本该检索（只是没答案），拦掉它不算本事；混进来会把拦噪率刷虚高。
    negs = [
        r for r in rows if r["type"] == "negative" and r.get("kind") != "unanswerable"
    ]
    unans = [r for r in rows if r.get("kind") == "unanswerable"]
    hit3 = delivered = false_block = 0
    neg_blocked = unans_blocked = 0
    reasons = {}
    for r in facts + negs:
        d = (
            rag_gate_decide_signals(r["sig"], gap, rerank)
            if gate_on
            else {"inject": True, "reason": "gate_off"}
        )
        injected = d["inject"] and bool(r["top3"])
        reasons[d["reason"]] = reasons.get(d["reason"], 0) + 1
        if r["type"] != "negative":
            ok = r["want"] in r["top3"]
            hit3 += ok
            delivered += ok and injected
            false_block += not injected
        else:
            if r.get("kind") == "unanswerable":
                unans_blocked += not injected
            else:
                neg_blocked += not injected
    n_f, n_n = max(len(facts), 1), max(len(negs), 1)
    return {
        "recall@3": hit3 / n_f,
        "delivered": delivered / n_f,
        "false_block": false_block / n_f,
        "neg_blocked": neg_blocked / n_n,
        "unanswerable_n": len(unans),
        "unanswerable_blocked": unans_blocked,
        "p50_ms": statistics.median([r["lat_ms"] for r in rows]) if rows else 0,
        "n_fact": len(facts),
        "n_neg": len(negs),
        "reasons": reasons,
    }


def pct(x):
    return f"{x:.0%}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", nargs="+", default=["dev"], choices=SUITES)
    ap.add_argument("--gap", type=float, default=0.05)
    ap.add_argument("--rerank", type=float, default=0.30)
    ap.add_argument("--scan", action="store_true", help="只用 dev 扫参数网格")
    ap.add_argument(
        "--final", action="store_true", help="期末卷解锁，定稿后只允许跑一次"
    )
    ap.add_argument("--json", default="")
    a = ap.parse_args()

    if "holdout" in a.suite and not a.final:
        print("拒绝：期末卷（holdout）在定稿前不许看。确认定稿后加 --final。")
        return 2
    if a.scan and a.suite != ["dev"]:
        print("拒绝：--scan 只能在 dev 上跑。")
        return 2
    # 期末卷一旦跑过就**消耗掉了**：看过结果再拿它调参就是背答案。
    # 要再验，必须换一套新卷子（或把这套降级成练习卷并明确标注）。
    consumed = os.path.join(EVAL_DIR, "holdout_consumed.json")
    if "holdout" in a.suite and os.path.exists(consumed):
        print(
            "拒绝：期末卷已消耗（见 holdout_consumed.json）。"
            "看过结果的卷子不能再当期末卷，请换新卷再验。"
        )
        return 2

    data = {s: read_suite(s)[0] for s in a.suite}
    cache = {s: collect(rows) for s, rows in data.items() if rows}

    if a.scan:
        rows = cache["dev"]
        gaps = [0.01, 0.02, 0.03, 0.05, 0.08, 0.12]
        rrs = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        print(
            "只用练习卷扫参数（期末卷未运行）｜拦噪分母只含 easy+hard，unanswerable 单列"
        )
        print("gap    rr    误挡   拦噪   送对   score")
        best = []
        for g in gaps:
            for r in rrs:
                m = evaluate(rows, g, r)
                # 误挡权重 2 倍：真问答不上来比多塞一条噪声严重
                score = m["neg_blocked"] - 2 * m["false_block"]
                best.append((score, g, r, m))
        for score, g, r, m in sorted(best, key=lambda x: -x[0])[:10]:
            print(
                f"{g:<6} {r:<6} {pct(m['false_block']):<6} "
                f"{pct(m['neg_blocked']):<6} {pct(m['delivered']):<6} {score:+.3f}"
            )
        print("\n基线（关闸门）:", end=" ")
        m = evaluate(rows, a.gap, a.rerank, gate_on=False)
        print(
            f"误挡 {pct(m['false_block'])} 拦噪 {pct(m['neg_blocked'])} "
            f"送对 {pct(m['delivered'])}"
        )
        return 0

    print(f"参数 gap={a.gap} rerank={a.rerank} ｜ 卷子 {', '.join(a.suite)}")
    print("口径：拦噪只统计 easy+hard；「库里没有答案」另算，不进分母")
    print(
        f"{'卷子':<12}{'配置':<10}{'recall@3':<10}{'送对':<8}{'误挡':<8}{'拦噪':<8}{'p50':<8}"
    )
    result = {}
    for s, rows in cache.items():
        for label, on in (("关闸门", False), ("开闸门", True)):
            m = evaluate(rows, a.gap, a.rerank, gate_on=on)
            result[f"{s}/{label}"] = m
            print(
                f"{s:<12}{label:<10}{pct(m['recall@3']):<10}"
                f"{pct(m['delivered']):<8}{pct(m['false_block']):<8}"
                f"{pct(m['neg_blocked']):<8}{m['p50_ms']:.0f}ms"
            )
    print("\n开闸门后各判定理由分布：")
    for s, rows in cache.items():
        m = evaluate(rows, a.gap, a.rerank)
        print(f"  {s}: {m['reasons']}")
        if m["unanswerable_n"]:
            print(
                f"    库里没答案的 {m['unanswerable_n']} 条里，"
                f"被拦 {m['unanswerable_blocked']} 条（不进拦噪分母）"
            )
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "params": {"gap": a.gap, "rerank": a.rerank},
                    "suites": a.suite,
                    "metrics": result,
                },
                f,
                ensure_ascii=False,
                indent=1,
            )
        print(f"\n结果：{a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

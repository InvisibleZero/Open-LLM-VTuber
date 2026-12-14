"""新期末卷裁决：按题型逐格看，两套卷子同时过线才允许打开闸门。

这是**纪律，不是可选项**，脚本不提供任何覆盖开关：

1. 四类正经题，任何一类的误挡都必须是 0 —— 只要挡了人就不开。
2. 两类噪声，每类至少拦住一半。
3. 两套卷子结论冲突（一卷过一卷不过，或同一类一卷达标一卷不达标）
   → 判「信息不足，不开」。**不取平均、不挑好看的那次。**
4. 两卷都过 → 才允许把 `RAG_GATE_ENABLED` 改成 True。

另外做一次确定性自检：同一套卷子真跑两次检索，结果必须一模一样。
如果不一样，说明系统有随机性，那时候「两卷差异」才有资格怀疑系统而不是卷子。

这两套卷子跑过一次即消耗（`exam_consumed.json`），之后本脚本拒绝再运行。
想再验就出新卷，不许拿看过的卷子调参数。

用法：python scripts/rag_verdict.py
"""

import json
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from rag.rag_gate import (
    RAG_GATE_GAP_MIN,
    RAG_GATE_RERANK_MIN,
    rag_gate_decide_signals,
    rag_gate_extract_signals,
)
from rag.rag_world import rag_world_search

EVAL_DIR = os.path.normpath(
    os.path.join(ROOT, "..", "..", "..", "Workspaces", "World", "shenqinghan", "eval")
)
DB = os.path.join(EVAL_DIR, "..", "world.db")
CONSUMED = os.path.join(EVAL_DIR, "exam_consumed.json")
RESULT = os.path.join(EVAL_DIR, "verdict_exam_ab.json")

FACT_KINDS = ("plain", "number", "synonym", "near_miss")
NOISE_KINDS = ("noise_easy", "noise_hard")
RECIPE = {
    "plain": 8,
    "number": 4,
    "synonym": 4,
    "near_miss": 4,
    "noise_easy": 5,
    "noise_hard": 5,
}


def read_suite(name):
    rows = [
        json.loads(case_line)
        for case_line in open(os.path.join(EVAL_DIR, name + ".jsonl"), encoding="utf-8")
        if case_line.strip()
    ]
    head = rows[0] if rows and rows[0].get("_head") else {}
    return [r for r in rows if not r.get("_head")], head


def collect(cases):
    """真跑检索，缓存信号。一次裁决只跑一次模型。"""
    out = []
    for c in cases:
        r = rag_world_search(c["q"], top_k=3, db_path=DB, rerank=True)
        out.append(
            {
                "id": c.get("id"),
                "q": c["q"],
                "want": c.get("want"),
                "type": c.get("type"),
                "kind": c.get("kind"),
                "top3": [x["chunk_id"] for x in r["results"]],
                "sig": rag_gate_extract_signals(r),
            }
        )
    return out


def _fingerprint(rows):
    """把一次检索的结果压成可比对的指纹（top3 + 四个信号）。"""
    return json.dumps(
        [
            (
                r["id"],
                r["top3"],
                r["sig"]["bm25_hits"],
                r["sig"]["vec_gap"],
                r["sig"]["rerank_top1"],
                r["sig"]["alias_matched"],
            )
            for r in rows
        ],
        ensure_ascii=False,
        sort_keys=True,
    )


def by_kind(rows, gate_on=True):
    buckets = defaultdict(list)
    for r in rows:
        buckets[r["kind"]].append(r)
    out = {}
    for kind, rs in buckets.items():
        if not rs:
            out[kind] = {"n": 0, "rate": 0.0, "metric": "blocked"}
            continue
        n = len(rs)
        if kind in NOISE_KINDS:
            hit = 0
            for r in rs:
                d = (
                    rag_gate_decide_signals(
                        r["sig"], RAG_GATE_GAP_MIN, RAG_GATE_RERANK_MIN
                    )
                    if gate_on
                    else {"inject": True}
                )
                injected = d["inject"] and bool(r["top3"])
                hit += not injected
            out[kind] = {"n": n, "metric": "blocked", "rate": hit / n, "hit": hit}
        else:
            false_block = delivered = 0
            for r in rs:
                d = (
                    rag_gate_decide_signals(
                        r["sig"], RAG_GATE_GAP_MIN, RAG_GATE_RERANK_MIN
                    )
                    if gate_on
                    else {"inject": True}
                )
                injected = d["inject"] and bool(r["top3"])
                ok = r["want"] in r["top3"]
                delivered += ok and injected
                false_block += not injected
            out[kind] = {
                "n": n,
                "metric": "false_block",
                "rate": false_block / n,
                "delivered": delivered / n,
                "hit": false_block,
            }
    return out


def _kind_passes(kind, cell):
    if kind in FACT_KINDS:
        return cell["rate"] == 0  # 误挡必须是 0
    return cell["rate"] >= 0.5  # 拦住至少一半


def passes(metrics):
    return all(
        _kind_passes(k, metrics.get(k, {"rate": 1})) for k in FACT_KINDS + NOISE_KINDS
    )


def verdict(a, b):
    """硬规则：冲突即不开。没有任何取平均、挑好看、人工覆盖的口子。"""
    pa, pb = passes(a), passes(b)
    if pa and pb:
        return "open", "两套卷子四类误挡全 0、两类噪声各过半，允许打开闸门"
    # 逐类比对：同一类一卷达标一卷不达标，也算冲突
    conflicts = [
        k
        for k in FACT_KINDS + NOISE_KINDS
        if _kind_passes(k, a.get(k, {"rate": 1}))
        != _kind_passes(k, b.get(k, {"rate": 1}))
    ]
    if conflicts or pa != pb:
        return (
            "insufficient_evidence",
            "两套卷子结论冲突（"
            + ", ".join(conflicts)
            + "）。按纪律判信息不足，不许上线，也不许取平均",
        )
    return "keep_closed", "两套卷子一致未过线，闸门继续保持关闭"


def main():
    if os.path.exists(CONSUMED):
        print(
            "拒绝：这两套期末卷已消耗（见 exam_consumed.json）。"
            "看过结果的卷子不能再当期末卷，请出新卷。"
        )
        return 2

    # 先一次性把两卷都跑完，跑完之前不打印任何结果，杜绝「先看 A 再编 B」
    cases_a, head_a = read_suite("exam_a")
    cases_b, head_b = read_suite("exam_b")
    for name, cases, head in (("exam_a", cases_a, head_a), ("exam_b", cases_b, head_b)):
        counts = defaultdict(int)
        for c in cases:
            counts[c["kind"]] += 1
        if dict(counts) != RECIPE:
            print(f"拒绝：{name} 的题型配额不是公开配方 {RECIPE}，实际 {dict(counts)}")
            return 2

    rows_a = collect(cases_a)
    rows_b = collect(cases_b)
    # 确定性自检：同一套卷子真跑两次
    rows_a_again = collect(cases_a)
    deterministic = _fingerprint(rows_a) == _fingerprint(rows_a_again)

    off_a, on_a = by_kind(rows_a, False), by_kind(rows_a, True)
    off_b, on_b = by_kind(rows_b, False), by_kind(rows_b, True)
    decision, why = verdict(on_a, on_b)

    print(f"配方 {RECIPE} ｜ 参数 gap={RAG_GATE_GAP_MIN} rerank={RAG_GATE_RERANK_MIN}")
    print(
        f"确定性自检（同卷真跑两次）：{'一致 ✅' if deterministic else '不一致 ❌'}"
        " —— 不一致时才有资格怀疑系统，而不是先怀疑卷子"
    )
    print()
    print(f"{'题型':<12}{'A 关':<9}{'A 开':<9}{'B 关':<9}{'B 开':<9}{'要求'}")
    for k in FACT_KINDS + NOISE_KINDS:
        label = "误挡必须 0" if k in FACT_KINDS else "拦住 ≥50%"
        print(
            f"{k:<12}{off_a[k]['rate']:.0%}{'':<7}{on_a[k]['rate']:.0%}{'':<7}"
            f"{off_b[k]['rate']:.0%}{'':<7}{on_b[k]['rate']:.0%}{'':<7}{label}"
        )
    print()
    print("裁决：", decision)
    print("理由：", why)
    print("A 卷过线：", passes(on_a), "｜ B 卷过线：", passes(on_b))
    print("线上开关应保持：", "True（可开）" if decision == "open" else "False（关闭）")

    with open(RESULT, "w", encoding="utf-8") as f:
        json.dump(
            {
                "recipe": RECIPE,
                "deterministic": deterministic,
                "params": {"gap": RAG_GATE_GAP_MIN, "rerank": RAG_GATE_RERANK_MIN},
                "gate_off": {"exam_a": off_a, "exam_b": off_b},
                "gate_on": {"exam_a": on_a, "exam_b": on_b},
                "decision": decision,
                "why": why,
            },
            f,
            ensure_ascii=False,
            indent=1,
        )
    with open(CONSUMED, "w", encoding="utf-8") as f:
        json.dump(
            {
                "status": "consumed",
                "suites": ["exam_a", "exam_b"],
                "decision": decision,
                "why": why,
                "discipline": "已消耗。下一轮必须出新卷，不许拿这两套调参数。",
            },
            f,
            ensure_ascii=False,
            indent=1,
        )
    print("\n结果：", RESULT)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""RAG comparison over explicitly supplied data and reference. No file access."""

from scripts.eval_quality import _number, _measurement


def judge_rag_data(d, base, *, initialize=False):
    m = d.get("metrics") or {}
    th = base["thresholds"]
    if not all(_number(m.get(k)) for k in ("recall@3", "p50_ms", "neg_empty")):
        return False, "缺少有效的 RAG 指标", d
    r3, p50, ne = m["recall@3"], m["p50_ms"], m["neg_empty"]
    if p50 > th["p50_ms"]:
        return False, f"检索 p50 {p50:.0f}ms 超 {th['p50_ms']:.0f}ms（性能硬线）", d
    if initialize:
        return True, f"recall@3 {r3:.0%}／p50 {p50:.0f}ms（独立硬线通过）", d

    bm = _measurement(base)
    drop = (bm["recall@3"] - r3) * 100
    if drop > th["recall3_drop"] * 100:
        return (
            False,
            "recall@3 {:.0f}%（基线 {:.0f}%，掉 {:.0f} 点）".format(
                r3 * 100, bm["recall@3"] * 100, drop
            ),
            d,
        )
    warn = ""
    ne_drop = (bm["neg_empty"] - ne) * 100
    if ne_drop > th["neg_empty_drop"] * 100:
        # 负样本只有 5 条，1 条就是 20 点，所以只记账不拦 ——
        # 用 5 个样本判死，就是拿抖动当信号。
        warn = f"（neg_empty 掉 {ne_drop:.0f} 点，5 条样本粒度 20 点，只记不拦）"
    return (
        True,
        "recall@3 {:.0f}%（基线 {:.0f}%）／p50 {:.0f}ms{}".format(
            r3 * 100, bm["recall@3"] * 100, p50, warn
        ),
        d,
    )

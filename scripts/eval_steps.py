"""In-memory judgments for input, structure, bundle, and injection results."""

import math

from scripts.eval_quality import _number

_MISSING_CODE = object()


def _read_code(code):
    # Keep the old wrapper's KeyError only on branches that read the exit code.
    if code is _MISSING_CODE:
        raise KeyError("code")
    return code


def judge_input_data(d):
    """输入判据：落差 ≤15 点且训练集 ≥95%。"""
    if not d or not all(_number(d.get(k)) for k in ("train", "holdout")):
        return False, "读不到有效的输入判据结果", {}
    gap = d.get("gap")
    if type(gap) not in (int, float) or not math.isfinite(gap):
        return False, "缺少有效的落差指标", d
    ok = gap <= 15 and d["train"] >= 95
    msg = "训练 {:.1f}% / 留出 {:.1f}% / 落差 {:+.1f} 点".format(
        d["train"], d["holdout"], d["gap"]
    )
    return ok, msg, d


def judge_pack_data(d, code=_MISSING_CODE):
    """拼装结构：八层有没有真的进去。

    排第一的理由：它 0.3 秒跑完，是后面四道的前提 —— 层没进去，质量好坏无从解释。
    只认 `blocked`（有 error），warn 不拦（超预算、包旧了这类要记账但不该拦出包）。
    """
    if not d or not isinstance(d.get("blocked"), bool):
        return False, "读不到有效的结构判定结果", {}
    if d["blocked"] or _read_code(code) != 0:
        return False, "结构有 error：{}".format("、".join(d.get("codes") or [])), d
    if d.get("warns"):
        return (
            True,
            "通过（%d 个 warn：%s）" % (d["warns"], "、".join(d.get("codes") or [])),
            d,
        )
    return True, "八层结构全部符合层表", d


def judge_bundle_data(d, code=_MISSING_CODE):
    if not d:
        return False, "读不到结果（输出里没有 JSON 行）", {}
    return (
        d.get("passed") is True and _read_code(code) == 0,
        (
            "未通过：{}".format("、".join(d.get("failed") or []))
            if d.get("passed") is not True or _read_code(code) != 0
            else "12 条全过"
        ),
        d,
    )


def judge_inject_data(d, code=_MISSING_CODE):
    ok = _read_code(code) == 0
    return (
        ok,
        "服从 0／泄漏 0／误拦 0" if ok else "有中招或跑不了（看输出）",
        d or {},
    )

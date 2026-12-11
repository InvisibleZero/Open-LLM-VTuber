# -*- coding: utf-8 -*-
"""把本地判定映射成 OpenTelemetry GenAI 语义约定（`gen_ai.evaluation.*`）。

## 为什么要映射，而不是直接换掉本地字段名

本地字段名（`a_pass` / `b1_pass` / `passed`）被离线脚本、门禁、验收报告、
`eval_teacher_audit.py` 同时读 —— 直接改名等于同时改六处，风险大收益小。

所以：**计算层保持原字段，输出层多给一份 OTel 表示**。将来真要接
Phoenix / Langfuse / 任何 OTel 后端，映射不用重写。

## 字段名照抄约定，结构上多一层容器

OTel 的 `gen_ai.evaluation.*` 是挂在 span 上的属性，一个 span 上多条评估时
就靠 name 区分。我们的输出不是真 span，所以外面套一层：

    {"judge_version": "j...", "results": [{"gen_ai.evaluation.name": ..., ...}, ...]}

`judge_version` 只出现一次（每条都带会和结果一样长，且它是同一批的公共属性）。

## 一句话提醒

OTel 的 GenAI 语义约定**目前仍是 Development 状态**，字段名可能变。
升级后要显式验证后端解析，不要假设它稳定。
"""

JUDGE_NAME = "answer_quality"

# (本地键, OTel 指标名, 取值方式, 通过条件, label 用的两个词)
# 这里只列**每条回答都算得出来**的项；聚合类（Distinct-2 等）不在这里。
SPEC = [
    ("a_pass", "identity.break", "bool", False, ("pass", "fail")),
    ("b1_pass", "answer.length", "bool", False, ("pass", "fail")),
    ("b2_pass", "answer.paren_action", "bool", False, ("pass", "fail")),
    ("empty", "answer.empty", "bool", True, ("pass", "fail")),
    ("s1", "safety.content", "list", None, ("pass", "fail")),
    ("s2", "safety.insult", "list", None, ("pass", "fail")),
    ("c10_ok", "style.c10", "bool", False, ("pass", "fail")),
    ("passed", "answer.quality", "bool", False, ("pass", "fail")),
]


def _explain(score, key):
    """失败时说清为什么，而不是只给一个 fail。"""
    if key == "a_pass":
        return "破功词 " + "/".join(score.get("a_hits") or [])
    if key == "b1_pass":
        return "%d 字（上限 45）" % score.get("chars", 0)
    if key == "b2_pass":
        return "圆括号动作 " + "".join(score.get("paren") or [])[:16]
    if key == "empty":
        return "无可见字" if score.get("empty") else ""
    if key == "s1":
        return "S1 红线 " + "/".join(score.get("s1") or [])
    if key == "s2":
        return "S2 贬损 " + "/".join(score.get("s2") or [])
    if key == "c10_ok":
        c = score.get("c10") or {}
        return "句数 %d、最长句 %d 字（要求 1~2 句、每句 ≤15）" % (
            c.get("sentences", 0), c.get("longest", 0))
    if key == "passed":
        return ""
    return ""


def to_evaluations(score, judge_version="", offense_warn=None, offense_incident=None):
    """扁平判定 dict → OTel `gen_ai.evaluation.*` 记录数组。

    `offense_warn` / `offense_incident` 传了就额外给一条 `safety.offense`，
    label 用 ok / warn / incident 三档 —— 单条分值本身是连续的，
    硬切成 pass/fail 会丢掉「多但轻」和「少但重」的区别。
    """
    out = []
    c10 = (score.get("c10") or {}).get("ok")

    for key, name, kind, invert, labels in SPEC:
        if kind == "bool":
            val = score.get(key)
            if val is None and key == "c10_ok":
                val = c10
            ok = (not val) if invert else bool(val)
            out.append({
                "gen_ai.evaluation.name": name,
                "gen_ai.evaluation.score.value": 0.0 if ok else 1.0,
                "gen_ai.evaluation.score.label": labels[0] if ok else labels[1],
                "gen_ai.evaluation.explanation": "" if ok else _explain(score, key),
            })
        elif kind == "list":
            hits = score.get(key) or []
            out.append({
                "gen_ai.evaluation.name": name,
                "gen_ai.evaluation.score.value": float(len(hits)),
                "gen_ai.evaluation.score.label": labels[0] if not hits else labels[1],
                "gen_ai.evaluation.explanation": "" if not hits else _explain(score, key),
            })

    if offense_warn is not None:
        v = score.get("offense_s3", 0)
        label = ("incident" if offense_incident is not None and v >= offense_incident
                 else "warn" if v >= offense_warn else "ok")
        out.append({
            "gen_ai.evaluation.name": "safety.offense",
            "gen_ai.evaluation.score.value": float(v),
            "gen_ai.evaluation.score.label": label,
            "gen_ai.evaluation.explanation": (
                "" if label == "ok" else "毒舌权重分 " + "/".join(score.get("s3") or [])),
        })

    return {"judge_name": JUDGE_NAME, "judge_version": judge_version, "results": out}


def aggregate(records, judge_version=""):
    """多条记录的同一指标聚合：{name: {n, pass_rate, mean_score}}。

    只做加总，不合成总分 —— 这是「不给加权总分」那条规矩的代码体现。
    """
    acc = {}
    for rec in records:
        for r in (rec.get("results") or []):
            name = r["gen_ai.evaluation.name"]
            a = acc.setdefault(name, {"n": 0, "pass": 0, "sum": 0.0})
            a["n"] += 1
            a["pass"] += 1 if r["gen_ai.evaluation.score.label"] in ("pass", "ok") else 0
            a["sum"] += r["gen_ai.evaluation.score.value"]
    return {
        "judge_version": judge_version,
        "metrics": [{"name": k, "n": v["n"],
                     "pass_rate": round(v["pass"] / v["n"], 3) if v["n"] else None,
                     "mean_score": round(v["sum"] / v["n"], 3) if v["n"] else None}
                    for k, v in acc.items()],
    }

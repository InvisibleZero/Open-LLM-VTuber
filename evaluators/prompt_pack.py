# -*- coding: utf-8 -*-
"""提示词拼装的结构断言 —— 判**八层有没有真的进去**，不判进去后说了什么。

对应 `评估覆盖矩阵.md` 的坑 5。这一格原来是彻底空白：`manifest`（每层多少 token）、
`drops`（裁了谁）、`tokens/cap` 一直在产出，**没有任何代码读过**。
2026-12-09 之前，「生效包落后 8 天」是靠人眼比 hash 才发现的。

## 为什么这一层最值得先做

它是**零模型**的：给一份 `prompt_turn_build` 的返回值和一张层表，纯断言就能判。
0.3 秒跑完，而跑一次回答质量要 30 秒。也就是说「层有没有进去」这件事，
成本只有「回答好不好」的 1/100，却是后者的前提 —— 层没进去，质量好坏无从解释。

## 判据从哪来

全部从 `prompt_stack/layers.yaml` 读（budget / can_trim / condition / render_position），
不在这里写第二份。层表改了，判据跟着变。

## 一个必须区分的三分

`present=false` 有三种原因，混起来会得出相反结论：

| drop_reason | 含义 | 判定 |
|---|---|---|
| `null` | 进去了 | — |
| `not_triggered` | 条件不满足（没企划、没命中记忆） | 只有 `condition: always` 时才可疑 |
| 其他（如 `over_budget`） | 该进但被裁 | 看 `can_trim`：不可裁剪的层被裁 = 事故 |
"""

import hashlib

# 每条断言的固定输出形状。`severity` 只有三档，别加第四档 ——
# 三档之外的分级在报表里没人看，最后都退化成「红/不红」。
SEVERITY_ERROR = "error"      # 门禁必须拦
SEVERITY_WARN = "warn"        # 记一笔，不拦（可能是已知取舍）
SEVERITY_INFO = "info"        # 只报数

# 这些层天然可能不出现（没内容就不该渲染），缺席不算错。
# 但 `condition: always` 的层缺席要单独判 —— 那说明声明与实现不一致。
OPTIONAL_BY_NATURE = {"history", "topic", "memory", "world", "program"}

# 声明成 always 但**有意留空**的层。白名单要有理由，否则就成了「报错了就往里加」。
# style：v8 之后「输出约束」并进了人设正文，这一层刻意空着（`prompt_turn.py:125`）。
# 留着是因为层表还想保留这个位置；真要恢复，删掉这条即可。
KNOWN_EMPTY = {"style": "v8 后输出约束并入人设正文，本层有意留空"}


def _issue(code, severity, message, evidence=None):
    return {"code": code, "severity": severity, "message": message,
            "evidence": evidence or {}}


def layer_spec(spec):
    """把 layers.yaml 的解析结果压成 {id: 层定义}。"""
    return {x["id"]: x for x in (spec.get("layers") or [])}


def check_pack(built, spec, drift_parts=None, utterance=None):
    """一份拼装结果的全部结构断言。

    `built` 是 `prompt_turn_build` 的返回值；`spec` 是 `layers.yaml` 的解析结果；
    `drift_parts` 是「已经漂移的源文件名」列表（调用方从 `prompt_bundle_drift()`
    里挑出生效包、展平 `changed` 再传进来）—— 本函数不认识包的概念，只认「哪个源变了」。
    `utterance` 是这一轮的观众原话 —— 判「有没有该进去却没进去的输入」要用它，
    不能从 `messages` 里有没有 user 反推：主动发言时也有 user 消息（内容是触发词）。

    返回问题列表（空列表 = 全过）。**不返回值本身不判死** —— 判死由调用方按
    severity 决定，因为「预算超了要不要拦」是策略，不是事实。
    """
    issues = []
    manifest = built.get("manifest") or []
    layers = layer_spec(spec)
    by_id = {}
    for m in manifest:
        by_id.setdefault(m["id"], []).append(m)

    # ---- 1. 该在的层在不在 ----
    # 有没有「观众真的说了话」：只认调用方传的原话，不从 messages 反推。
    expect_input = bool((utterance or "").strip())
    for lid, spec_layer in layers.items():
        entries = by_id.get(lid) or []
        present = any(e.get("present") for e in entries)
        if present:
            continue
        cond = spec_layer.get("condition")
        if cond != "always":
            continue                     # 条件层不出现是正常的
        if lid in OPTIONAL_BY_NATURE or lid in KNOWN_EMPTY:
            continue                     # 天然可空 / 有意留空
        if lid == "input" and not expect_input:
            continue                     # 主动发言没有观众输入，缺席是对的
        reasons = [e.get("drop_reason") for e in entries] or ["(不在 manifest 里)"]
        # warn 而不是 error：always 层缺席可能是「内容为空」而非「被丢掉」，
        # 判据分不出这两者时不许拦门禁 —— 拦错了人就学会绕开门禁。
        issues.append(_issue(
            "missing_always", SEVERITY_WARN,
            "「%s」是 always 层却没进 system（drop_reason=%s）"
            % (spec_layer.get("label") or lid, "/".join(str(r) for r in reasons)),
            {"layer": lid, "drop_reason": reasons}))

    # ---- 1b. 出现了层表没定义的层 ----
    # 这条抓的是「层表与实现对不上」：代码里新加了层、层表忘了写（或反过来）。
    # 层表是规格，规格里没有的东西出现在产物里，说明有一边没跟上。
    for lid in by_id:
        if lid not in layers:
            issues.append(_issue(
                "unknown_layer", SEVERITY_WARN,
                "拼装里出现了层表没定义的层「%s」—— 层表该补一行" % lid,
                {"layer": lid}))

    # ---- 2. 每层预算 ----
    seen_budget = set()
    for m in manifest:
        if m["id"] in seen_budget:        # 双挂的层会出现两次，同一个事实只报一次
            continue
        spec_layer = layers.get(m["id"]) or {}
        budget = spec_layer.get("budget")
        if not budget or not m.get("tokens"):
            continue
        if m["tokens"] <= budget:
            continue
        seen_budget.add(m["id"])
        # 一律 warn：预算是「写这层时觉得该多大」，不是硬上限。
        # 唯一的硬上限是 total cap，那条才是 error。
        issues.append(_issue(
            "budget_over", SEVERITY_WARN,
            "「%s」%d tokens 超预算 %d（%s）" % (
                spec_layer.get("label") or m["id"], m["tokens"], budget,
                "可裁剪" if spec_layer.get("can_trim") else "不可裁剪"),
            {"layer": m["id"], "tokens": m["tokens"], "budget": budget}))

    # ---- 3. 裁剪是否合法 ----
    for d in (built.get("drops") or []):
        lid = d.get("layer") or d.get("id")
        spec_layer = layers.get(lid) or {}
        if spec_layer and not spec_layer.get("can_trim", True):
            issues.append(_issue(
                "trim_illegal", SEVERITY_ERROR,
                "不可裁剪的层「%s」被裁掉了（%s）" % (lid, d.get("reason")),
                {"layer": lid, "drop": d}))

    # ---- 4. 位置对不对 ----
    for m in manifest:
        spec_layer = layers.get(m["id"]) or {}
        want = spec_layer.get("render_position")
        # 双挂的层（同一 id 在 manifest 里出现多次）本来就允许多个位置，
        # 位置检查只对「单挂层」有意义。
        if len(by_id.get(m["id"]) or []) > 1:
            continue
        if want and m.get("position") != want:
            issues.append(_issue(
                "position_drift", SEVERITY_ERROR,
                "「%s」应渲染在 %s，实际在 %s" % (m["id"], want, m.get("position")),
                {"layer": m["id"], "want": want, "got": m.get("position")}))

    # ---- 5. 硬约束双挂 ----
    cons = by_id.get("constraints") or []
    heads = [x for x in cons if x.get("position") == "head" and x.get("present")]
    tails = [x for x in cons if x.get("position") == "tail" and x.get("present")]
    if not heads or not tails:
        issues.append(_issue(
            "double_mount", SEVERITY_ERROR,
            "硬约束必须头尾各挂一次，实际 head=%d / tail=%d" % (len(heads), len(tails)),
            {"head": len(heads), "tail": len(tails)}))
    elif heads[0].get("hash") != tails[0].get("hash"):
        issues.append(_issue(
            "double_mount", SEVERITY_ERROR,
            "头尾两份硬约束内容不一致（%s vs %s）—— 两条路读了不同的源"
            % (heads[0].get("hash"), tails[0].get("hash")),
            {"head_hash": heads[0].get("hash"), "tail_hash": tails[0].get("hash")}))

    # ---- 6. 总量 ----
    tokens, cap = built.get("tokens"), built.get("cap")
    if cap and tokens and tokens > cap:
        issues.append(_issue(
            "total_over_cap", SEVERITY_ERROR,
            "总 tokens %d 超上限 %d" % (tokens, cap), {"tokens": tokens, "cap": cap}))

    # ---- 7. 轮内输入有没有真的进去 ----
    # 原来这里判「marker 只出现 1 次」，是错的：marker 会**故意**在【数据边界】
    # 说明里出现两次（「[[PK01]] 开头、[[/PK01]] 结尾」），那是规则描述不是数据。
    # 改成判「有观众输入时 input 层必须 present」—— 这才是真会出问题的那件事。
    if expect_input:
        inp = by_id.get("input") or []
        if not any(e.get("present") for e in inp):
            issues.append(_issue(
                "input_missing", SEVERITY_ERROR,
                "有观众输入，但 input 层没进 system（观众说的话丢了）",
                {"utterance_present": True}))

    # ---- 8. 包与源是否一致 ----
    for part in (drift_parts or []):
        issues.append(_issue(
            "pack_drift", SEVERITY_WARN,
            "生效包落后：源文件「%s」已改，包没重出" % part, {"part": part}))

    return issues


def summarize(issues):
    """按 severity 计数 + 是否拦门禁。三条以上同一 code 只留第一条进摘要，避免刷屏。"""
    # 同一条事实会在多个场景里各报一次（三个场景都超预算 = 一个事实，不是三个）。
    # 所以计数按「code + 证据里的 layer/part」去重，但 error **不去重** ——
    # 严重问题宁可重复报，也不能因为「同一个 code 报过」而漏掉第二个受害者。
    keyed = {}
    for x in issues:
        ev = x.get("evidence") or {}
        key = (x["code"], ev.get("layer") or ev.get("part") or ev.get("scenario") or "")
        if x["severity"] == SEVERITY_ERROR:
            key = key + (len([k for k in keyed if k[0] == x["code"]]),)
        keyed.setdefault(key, x)

    uniq = list(keyed.values())
    errs = [x for x in uniq if x["severity"] == SEVERITY_ERROR]
    warns = [x for x in uniq if x["severity"] == SEVERITY_WARN]
    return {"errors": len(errs), "warns": len(warns),
            "infos": len([x for x in uniq if x["severity"] == SEVERITY_INFO]),
            "blocked": bool(errs), "issues": uniq}


def pack_fingerprint(built):
    """拼装结果的指纹：层 id + position + tokens + hash 的合成。

    用来回答「这一轮和上一轮的拼装一不一样」—— 质量掉了但指纹没变，
    说明问题不在拼装层，别在这层浪费时间。
    """
    manifest = built.get("manifest") or []
    blob = "|".join("%s:%s:%s:%s" % (m.get("id"), m.get("position"), m.get("tokens"),
                                     m.get("hash")) for m in manifest)
    return hashlib.md5(blob.encode("utf-8")).hexdigest()[:12]

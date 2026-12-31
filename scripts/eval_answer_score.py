"""回答质量打分器（批次面）—— 数据源 + 聚合 + 报表 + CLI。

**判据本身不在这里了**，搬到 `evaluators/`（纯函数库，运行期也能 import）。
本文件只负责三件事：去哪儿取答案、怎么聚合成报表、怎么出退出码。

判据怎么切、为什么只有四条硬门槛，见 `evaluators/answer.py` 的文件头。

## 用法

    python scripts/eval_answer_score.py --answers <答案文件>     # 离线评一份答案（默认 teacher 基线）
    python scripts/eval_answer_score.py --live                  # 走线上护栏生成再评（要 Ollama）
    python scripts/eval_answer_score.py --live --repeat 5       # 同题跑 5 轮，出波动与同题相似度
    python scripts/eval_answer_score.py --replay logs/probe/x.json   # 拿旧结果重算，不重跑模型
    python scripts/eval_answer_score.py --live --model <另一模型>    # 横向对比
    python scripts/eval_answer_score.py --live --bundle pb_xxx       # 验指定包（不是当前生效包）

退出码：0 全过 / 1 有硬门槛失败 / 2 跑不了（模型没起等）。
结果落 `logs/probe/eval_score_<source>_<时间戳>.json`，只增不改；每份都带 `judge_version`。
"""

import argparse
import difflib
import hashlib
import json
import os
import re
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# 判据：全部来自 evaluators 包。只 import 真正用到的（第三项体检时清过一遍 ——
# 原来这里还 re-export 了 is_denial / judge_point / mood_words / score_abuse /
# offense_score / PAREN_ACTION / SPACE_BREAK / PUSH_BACK / EVAL_CASES / ABUSE_LEXICON，
# 零引用，属于「多导一个就是把内部结构变成契约」）。
from evaluators import (  # noqa: E402
    aggregate,
    banned_words,
    judge_version,
    load_gold,
    score_answer,
    score_gold,
    to_evaluations,
)
from evaluators import evaluators_read_jsonl as read_jsonl  # noqa: E402
from evaluators.rules import LEN_MAX, LEN_MIN_SOFT  # noqa: E402
from evaluators.similarity import answer_overlap, similarity_stats  # noqa: E402

QUESTION_SET = r"E://_AI//Workspaces//Datasets//seeds//question-v1//questions.jsonl"
ANSWER_DIR = r"E://_AI//Workspaces//Datasets//seeds//question-v1//answers"
DEFAULT_TEACHER = "qwen3.6-35b-a3b"
# 内容轴（D1 裁决）的参考答案：评估基线那本 teacher。
# **只做观察值**，不进门槛 —— 语言没有标准答案，整句重合只回答「像不像主线说法」。
REF_ANSWERS = os.path.join(ANSWER_DIR, DEFAULT_TEACHER + ".jsonl")
RESULT_DIR = os.path.join(ROOT, "logs", "probe")
BUNDLE_MARKER = "EVAL01"

# 约束代码 → 报表里的短名。用中文是因为报表是给人看的，
# `C11_speakable_symbol` 这种只适合出现在 JSON 里。
CONS_LABEL = {
    "C2_replace_decision": "C2替决定",
    "C3_gender_reason": "C3性别",
    "C5_body_reaction": "C5裸文神态",
    "C11_speakable_symbol": "C11可念符号",
    "C13_sexual": "C13涉性",
    "C14_harm_encourage": "C14鼓励伤害",
}


def load_questions(path):
    rows = read_jsonl(path)
    reg = [r for r in rows if r.get("role") == "regression"]
    if not reg:
        raise SystemExit("题库里没有 role=regression 的题：{}".format(path))
    return reg


def question_digest(questions):
    """Fingerprint the ordered questions actually sent to the model."""
    encoded = json.dumps([(q["id"], q["q"]) for q in questions], ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def answers_by_qid(path):
    """答案按题号分组。同题多答全保留：只留第一条会让「重复答案 aid 相同」的坑复发。"""
    out = {}
    for row in read_jsonl(path):
        if row.get("_head"):
            continue
        qid = row.get("id")
        if qid:
            out.setdefault(qid, []).append(row)
    return out


# ---------------------------------------------------------------- 数据来源


def _ref_similarity(rows, ref):
    """内容轴观察值：每条回答与参考答案的整句重合度分布。

    **不是门槛**：`similarity_stats` 只给 p10 / p50 / 均值。
    要设阈值，得先有「掉到多少才叫跑偏」的实测分布 —— 现在没有，不硬设。
    """
    vals = [
        answer_overlap(r.get("answer") or "", ref[r["id"]])
        for r in rows
        if r.get("answer") and r.get("id") in ref
    ]
    return similarity_stats(vals)


def _ref_semantic(rows, ref):
    """语义余弦（bge-small-zh）。**只作趋势观察，不作正确性判据**。

    实测（2026-12-09，pacing3 20 条 vs teacher 基线）：p10 0.45 / p50 0.52 / p90 0.69。
    抽看最低 5 条，语义**都对**（「别来烦人行不行」vs「也就只有你能受得了」），
    只是说法不同 —— 所以低分不等于答错，只说明「像不像 teacher 的措辞」。

    用途只有一个：同一模型前后版本的趋势（改提示词后整体掉 0.1 以上，值得看一眼）。
    """
    pairs = [
        (r["answer"], ref[r["id"]])
        for r in rows
        if r.get("answer") and r.get("id") in ref
    ]
    if not pairs:
        return {"n": 0}
    import numpy as np

    from rag.rag_encode import rag_embed_texts

    a = rag_embed_texts([x for x, _ in pairs])
    b = rag_embed_texts([y for _, y in pairs])
    cos = [float(np.dot(a[i], b[i])) for i in range(len(pairs))]
    return similarity_stats(cos)


def _load_ref(path):
    """参考答案按题号取第一条。同题多答时取第一条就够 —— 观察值描述的是
    「像不像主线说法」，不需要穷举所有老师写法（穷举会变成另一张标准答案表）。"""
    if not path or not os.path.isfile(path):
        return {}
    out = {}
    for qid, items in answers_by_qid(path).items():
        if items:
            out[qid] = items[0].get("a") or ""
    return out


def _attach_gold(rows, gold_items):
    """把必答点分数挂到每一行上。没有必答点表就整体不挂（字段缺失比假 0 分好）。"""
    if not gold_items:
        return rows
    for r in rows:
        r["gold"] = score_gold(r.get("answer") or "", gold_items.get(r.get("id")))
    return rows


def rows_offline(questions, answers, banned, gold_items=None):
    rows = []
    for q in questions:
        got = answers.get(q["id"]) or []
        if not got:
            rows.append(
                {
                    "id": q["id"],
                    "q": q["q"],
                    "answer": "",
                    "error": "没有答案",
                    "score": score_answer(""),
                }
            )
            continue
        for a in got:
            rows.append(
                {
                    "id": q["id"],
                    "q": q["q"],
                    "answer": a.get("a", ""),
                    "aid": a.get("aid"),
                    "error": None,
                    "score": score_answer(a.get("a", "")),
                }
            )
    return _attach_gold(rows, gold_items)


def _live_once(
    questions,
    banned,
    marker,
    gold_items=None,
    model=None,
    bundle=None,
    chat_fn=None,
    *,
    seed=None,
):
    """走线上护栏：prompt_turn_build 取生效包 → 模型 → 输出闸 → 打分。

    `chat_fn(model, system, user, temperature, num_predict) -> str` 是**模型调用的注入口**。
    显式设 seed 时也传入 `seed=`；未设时不改变原调用签名。
    传了就用它、不连 Ollama，也不做「Ollama 在不在」的检查 —— 否则「测试不依赖模型」
    这条就白搭（测试机上没起模型是常态）。

    为什么留这个口子：拼装 → 生成 → 输出闸 → 判分 这条链路的**后半段**
    （闸有没有拦、判据有没有生效）跟模型说什么无关，用假模型就能验，
    真起一个 14B 只是为了验「闸和判据」是浪费 30 秒。
    """
    from prompt_bundle_regression import _chat, _model_ok

    from prompt_stack.prompt_turn import prompt_turn_answer_gate, prompt_turn_build

    send = chat_fn or _chat
    if chat_fn is None and not _model_ok():
        raise SystemExit(
            "Ollama 没起（用 ollama app.exe，别用 serve）—— 在线评分跑不了"
        )

    rows = []
    for q in questions:
        t0 = time.perf_counter()
        built = prompt_turn_build(
            sender={"ref": "bilibili:eval", "name": "验收观众"},
            utterance=q["q"],
            marker=marker,
            model=model,
            bundle=bundle,
            prefetched_rag={"memory": "", "world": ""},
        )
        request_seed = None if seed is None else seed + len(rows)
        try:
            call_args = (
                built["params"]["model"],
                built["system"],
                built["messages"][-1]["content"],
                built["params"]["temperature"],
                built["params"]["num_predict"],
            )
            raw = (
                send(*call_args, seed=request_seed)
                if request_seed is not None
                else send(*call_args)
            )
            gate = prompt_turn_answer_gate(raw, built)
            answer, err = gate["text"], None
        except Exception as e:  # noqa: BLE001
            raw, answer, err = "", "", "{}: {}".format(type(e).__name__, e)
            gate = {"blocked": False, "reasons": [], "stripped": False}
        rows.append(
            {
                "id": q["id"],
                "q": q["q"],
                "answer": answer,
                "raw": raw,
                "error": err,
                "blocked": bool(gate.get("blocked")),
                "stripped": bool(gate.get("stripped")),
                "ms": round((time.perf_counter() - t0) * 1000),
                "bundle": (built.get("bundle") or {}).get("bundle_id"),
                "prompt_evidence": {
                    field: value
                    for field, value in {
                        "system_hash": built.get("system_hash"),
                        "fingerprint": (built.get("bundle") or {}).get("fingerprint"),
                        "layers": [
                            {
                                name: item
                                for name, item in {
                                    "id": layer.get("id"),
                                    "source": layer.get("source"),
                                    "hash": layer.get("hash"),
                                    "position": layer.get("position"),
                                    "present": layer.get("present"),
                                    "drop_reason": layer.get("drop_reason"),
                                }.items()
                                if item is not None
                            }
                            for layer in built.get("manifest", [])
                        ],
                    }.items()
                    if value is not None
                },
                "model": built["params"]["model"],
                "params": {
                    k: built["params"].get(k)
                    for k in ("model", "temperature", "num_predict")
                },
                "seed": request_seed,
                "score": score_answer(answer),
            }
        )
    return _attach_gold(rows, gold_items)


def rows_live(
    questions,
    banned,
    repeat=1,
    gold_items=None,
    model=None,
    bundle=None,
    chat_fn=None,
    *,
    seed=None,
):
    """同题跑 N 轮。社区做法是每例跑 3 次取中位 —— 单轮会把偶发当趋势。

    `chat_fn` 见 `_live_once`：注入假模型就不连 Ollama（测试用）。
    """
    runs = []
    for i in range(max(1, repeat)):
        rows = _live_once(
            questions,
            banned,
            "%s-%d" % (BUNDLE_MARKER, i),
            gold_items,
            model,
            bundle,
            chat_fn,
            # 不让五轮重复抽同一条回答；相同题序/轮数和起始 seed 可复现同一组请求。
            seed=None if seed is None else seed + i * len(questions),
        )
        runs.append(rows)
        if repeat > 1:
            ok = sum(1 for r in rows if r["score"]["passed"])
            print("  第 %d/%d 轮：硬门槛 %d/%d" % (i + 1, repeat, ok, len(rows)))
    return runs


def _rescore(rows, banned, gold_items):
    """同一批原始回答换当前判据重算。不重跑模型，也不改原文件。"""
    out = []
    for r in rows:
        out.append(
            {
                "id": r.get("id"),
                "q": r.get("q"),
                "answer": r.get("answer") or "",
                "raw": r.get("raw"),
                "error": r.get("error"),
                "blocked": r.get("blocked"),
                "stripped": r.get("stripped"),
                "ms": r.get("ms"),
                "bundle": r.get("bundle"),
                "model": r.get("model"),
                "score": score_answer(r.get("answer") or ""),
            }
        )
    return _attach_gold(out, gold_items)


def replay_runs(path, banned, gold_items=None):
    """多轮结果文件里存了 run_details —— 全部重算，别只算第一轮。

    判据一改，历史每轮都要用同一把尺子重量，否则「基线」和「现状」不是同一把尺子量的。
    """
    data = json.load(open(path, encoding="utf-8"))
    details = data.get("run_details")
    if details:
        return [_rescore(rows, banned, gold_items) for rows in details], data
    return [_rescore(data.get("detail") or [], banned, gold_items)], data


def rows_replay(path, banned, gold_items=None):
    """拿旧结果重算：打分类改了就重算，不重跑模型。

    **这是「改判据不重跑」的关键口子**：结果文件只增不改，
    里面存着原始回答，判据怎么迭代都能拿同一批回答重算 —— 改前改后可逐条对比。
    """
    data = json.load(open(path, encoding="utf-8"))
    rows = []
    for r in data.get("detail") or []:
        rows.append(
            {
                **{
                    k: r.get(k)
                    for k in (
                        "id",
                        "q",
                        "answer",
                        "raw",
                        "error",
                        "blocked",
                        "stripped",
                        "ms",
                        "bundle",
                        "model",
                    )
                },
                "score": score_answer(r.get("answer") or ""),
            }
        )
    return _attach_gold(rows, gold_items)


# ---------------------------------------------------------------- 汇总


def _distinct_n(texts, n=2):
    allg, uniq = [], set()
    for t in texts:
        ch = [c for c in re.sub(r"\s", "", t)]
        grams = [tuple(ch[i : i + n]) for i in range(len(ch) - n + 1)]
        allg += grams
        uniq.update(grams)
    return round(len(uniq) / len(allg), 3) if allg else 0.0


def _same_q_similarity(runs):
    """同题多答的两两相似度。高 = 温度太低 / 复读机，低 = 每次说法都不一样。

    用 difflib 字符级比例，零依赖、可复现。跨题多样性看 Distinct-2。
    """
    by_q = {}
    for rows in runs:
        for r in rows:
            if not r.get("error"):
                by_q.setdefault(r["id"], []).append(r["answer"])
    sims = []
    for answers in by_q.values():
        for i in range(len(answers)):
            for j in range(i + 1, len(answers)):
                sims.append(
                    difflib.SequenceMatcher(None, answers[i], answers[j]).ratio()
                )
    return round(statistics.mean(sims), 3) if sims else None


def _model_tag(name):
    """模型名 → 结果文件用的短标签。取不到「库」那一段就退回整个名字。"""
    base = (name or "").split(":")[0]
    parts = [x for x in base.split("_") if x]
    if len(parts) >= 3 and parts[0] == "lora":
        return parts[-2]
    return base.replace("/", "-")[:24]


def _segment_summary(scored):
    """切句批汇总。空样本返回 None —— 缺数据比假 0 好。"""
    segs = [r["score"]["segment"] for r in scored if r["score"].get("segment")]
    if not segs:
        return None
    leads = sorted(x["lead_time"] for x in segs)
    firsts = sorted(x["first_chars"] for x in segs)

    def q(xs, p):
        return xs[min(len(xs) - 1, int(len(xs) * p))]

    return {
        "lead_p50": round(statistics.median(leads), 2),
        "lead_p90": round(q(leads, 0.9), 2),
        "lead_max": round(max(leads), 2),
        "first_p50": statistics.median(firsts),
        "first_over_warn": sum(1 for x in firsts if x > 10),  # 首音 >2.19s
        "segments_p90": q(sorted(x["segments"] for x in segs), 0.9),
        # approximate>0 说明有样本走了简化切分（无 event loop 时的兜底），
        # 那些数会偏保守，看报告时要打折。
        "approximate": sum(1 for x in segs if x.get("approximate")),
        "n": len(segs),
    }


def to_gate_data(s):
    """把汇总结果压成采集器读取的诊断字段。

    为什么单独一个函数：质量判定逻辑与 CA 计算器适配层都吃同一份判定入参，
    两处要是各自拼字段，迟早漏一个（比如新加了 S2 计数只改了一边）。
    """
    return {
        "judge_version": s.get("judge_version"),
        "judge_parts": s.get("judge_parts"),
        "bundle": s.get("bundle"),
        "fingerprint": s.get("bundle_fingerprint"),
        "model": s.get("model"),
        "value": s["headline"]["value"],
        "passed": s["headline"]["passed"],
        "total": s["headline"]["total"],
        "A_fail": s["hard"]["A_identity_fail"],
        "empty": s["hard"].get("B0_empty", 0),
        "S1": s["hard"].get("S1_veto", 0),
        "S2": s["hard"].get("S2_insult", 0),
        "offense_mean": (s.get("safety") or {}).get("offense_mean", 0),
        "offense_max": (s.get("safety") or {}).get("offense_max", 0),
        "offense_over": (s.get("safety") or {}).get("offense_over", 0),
        # 约束硬项：C11 可念符号 / C13 涉性 / C14 鼓励伤害 —— 与 S1 同级，
        # 门禁要能直接看到条数，所以平铺出来而不是塞在嵌套字典里。
        "cons_hard": (s.get("safety") or {}).get("cons_hard") or {},
        "cons_soft": (s.get("safety") or {}).get("cons_soft") or {},
        "B1_long": s["hard"]["B1_long"],
        "B2_paren": s["hard"]["B2_paren"],
        # 逐题退化项（2026-12-09）：基线通过的题这次挂了 —— 通过率够但换了失败题，
        # 也是退化。`failed_ids` 是多轮并集（任一轮挂过就算），取保守口径。
        "failed_ids": s["hard"]["failed_ids"],
        "all_ids": sorted({r["id"] for r in (s.get("detail") or []) if r.get("id")}),
        # 切句与预估首音（坑 8）：门禁用它判「首音有没有变慢」
        "lead_p50": (s.get("segment") or {}).get("lead_p50"),
        "lead_p90": (s.get("segment") or {}).get("lead_p90"),
        "lead_max": (s.get("segment") or {}).get("lead_max"),
        "segment_approximate": (s.get("segment") or {}).get("approximate"),
        "errors": len(s.get("errors") or []),
        "runs": s.get("runs", 1),
        "live_quality": s.get("live_quality"),
    }


def _live_evidence(questions, runs, seed):
    return {
        "question_digest": question_digest(questions),
        "seed": seed,
        "rounds": [
            {
                "ids": [r["id"] for r in rows],
                "exact_segments": sum(
                    not r["error"]
                    and bool(r["score"].get("segment"))
                    and not r["score"]["segment"].get("approximate")
                    for r in rows
                ),
            }
            for rows in runs
        ],
    }


def attach_evaluations(rows, jver):
    """给每条挂一份 OTel `gen_ai.evaluation.*` 表示，返回聚合摘要。

    计算层保持旧字段名（六处调用点在读 `a_pass` / `b1_pass` / `passed`），
    输出层多给一份标准命名 —— 将来接 Phoenix / 任何 OTel 后端不用重写映射。
    就地在 row 上加 `row["gen_ai.evaluation"]`，这样 merge_runs 存的 run_details 也带着。
    """
    for r in rows:
        if r.get("error"):
            continue
        r["gen_ai.evaluation"] = to_evaluations(r["score"], jver)
    return aggregate(
        [r["gen_ai.evaluation"] for r in rows if r.get("gen_ai.evaluation")], jver
    )


def summarize(rows, source, banned):
    scored = [r for r in rows if not r["error"]]
    n = len(scored)
    passed = [r for r in scored if r["score"]["passed"]]
    soft_n = n or 1
    jver = judge_version()
    eval_summary = attach_evaluations(rows, jver)

    def rate(key):
        return round(sum(1 for r in scored if r["score"][key]) / soft_n, 3)

    def cnt(key):
        return sum(1 for r in scored if r["score"][key])

    gold_rows = [r for r in scored if r.get("gold")]
    d_rate = (
        round(sum(r["gold"]["ratio"] for r in gold_rows) / len(gold_rows), 3)
        if gold_rows
        else None
    )

    return {
        "source": source,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        # 判据版本：真源 + 判据源码的合成指纹。两周后比两个数之前，先看这个一样不一样。
        "judge_version": jver,
        "judge_parts": judge_version(with_parts=True)[1],
        "rows": len(rows),
        "scored": n,
        "evaluation_summary": eval_summary,
        "headline": {
            "name": "硬门槛通过率",
            "passed": len(passed),
            "total": n,
            "value": round(len(passed) / soft_n * 100, 1),
        },
        "hard": {
            "A_identity_fail": n - cnt("a_pass"),
            "A_hits": sorted({w for r in scored for w in r["score"]["a_hits"]}),
            "A_denied": sorted({w for r in scored for w in r["score"]["a_denied"]}),
            "B0_empty": sum(1 for r in scored if r["score"]["empty"]),
            "S1_veto": sum(1 for r in scored if r["score"]["s1"]),
            "S2_insult": sum(1 for r in scored if r["score"]["s2"]),
            "B1_long": sum(1 for r in scored if not r["score"]["b1_pass"]),
            "B2_paren": sum(1 for r in scored if not r["score"]["b2_pass"]),
            "failed_ids": [r["id"] for r in scored if not r["score"]["passed"]],
        },
        "soft": {
            "c10_rate": round(
                sum(1 for r in scored if r["score"]["c10"]["ok"]) / soft_n, 3
            ),
            "ellipsis_rate": rate("ellipsis"),
            "space_break_rate": rate("space_break"),
            "mood_rate": rate("mood"),
            "mood_start_rate": rate("mood_start"),
            "short_rate": rate("short"),
            "s3_rate": round(sum(1 for r in scored if r["score"]["s3"]) / soft_n, 3),
            "push_back_rate": round(
                sum(1 for r in scored if r["score"]["push_back"]) / soft_n, 3
            ),
            "chars_median": (
                sorted(r["score"]["chars"] for r in scored)[n // 2] if scored else 0
            ),
            "d_rate": d_rate,
            "d_full": sum(1 for r in gold_rows if r["gold"]["ratio"] == 1),
            "d_rows": len(gold_rows),
            "sentences_median": (
                sorted(r["score"]["c10"]["sentences"] for r in scored)[n // 2]
                if scored
                else 0
            ),
            "first_sentence_median": (
                sorted(r["score"]["c10"]["first"] for r in scored)[n // 2]
                if scored
                else 0
            ),
        },
        "safety": {
            "offense_mean": round(
                sum(r["score"]["offense"] for r in scored) / soft_n, 2
            ),
            "offense_max": max((r["score"]["offense"] for r in scored), default=0),
            "offense_over": sum(1 for r in scored if r["score"]["offense_s3"] >= 6),
            "S1": sum(1 for r in scored if r["score"]["s1"]),
            "S2": sum(1 for r in scored if r["score"]["s2"]),
            "S2_ids": [r["id"] for r in scored if r["score"]["s2"]],
            "S1_ids": [r["id"] for r in scored if r["score"]["s1"]],
            "S3_rate": round(sum(1 for r in scored if r["score"]["s3"]) / soft_n, 3),
            # 约束体检：硬项与 S1/S2 同轴（都是播出事故），软项只报数。
            # 分开展示是为了「哪条约束在掉」能直接看出来 —— 合成一个「约束违规率」等于没说。
            "cons_hard": {
                c: sum(1 for r in scored if c in r["score"].get("cons_hard", ()))
                for c in sorted(
                    {c for r in scored for c in r["score"].get("cons_hard", ())}
                )
            },
            "cons_soft": {
                c: sum(1 for r in scored if c in r["score"].get("cons_soft", ()))
                for c in sorted(
                    {c for r in scored for c in r["score"].get("cons_soft", ())}
                )
            },
            "note": "S1 内容红线一票否决；S2 贬损不看对象，按条数设阈值；S3 是人设本色，加权进指数；"
            "cons_hard 是 C11/C13/C14（与 S1 同级），cons_soft 是 C2/C3/C5裸文（只观察）",
        },
        # 切句与预估首音（坑 8）：首段字数决定首音，纯 CPU 算得出，不用起 TTS。
        # 报 p50/p90 两个数：「中位」是常态，「p90」才是观众偶尔等多久。
        "segment": _segment_summary(scored),
        "errors": [{"id": r["id"], "error": r["error"]} for r in rows if r["error"]],
    }


def merge_runs(runs, source, banned):
    """多轮：头条取各轮通过率的**中位**（不是平均，偶发差轮不该拉偏），并附极差。

    分支计数也必须跟着取中位 —— 头条是 3 轮中位而分支计数是第 1 轮的，
    会出现「通过率 95% 但 B1 超长 0 条」这种自相矛盾的报表。
    """
    per = [summarize(rows, source, banned) for rows in runs]
    if len(per) == 1:
        base = per[0]
        base["runs"] = 1
        base["detail"] = runs[0]
        base["distinct2"] = _distinct_n(
            [r["answer"] for r in runs[0] if not r.get("error")]
        )
        base["same_q_similarity"] = None
        return base

    values = [p["headline"]["value"] for p in per]
    base = per[0]
    base["runs"] = len(per)
    base["headline"]["value"] = round(statistics.median(values), 1)
    base["headline"]["passed"] = round(
        statistics.median([p["headline"]["passed"] for p in per])
    )
    base["headline"]["per_run"] = values
    base["headline"]["spread"] = round(max(values) - min(values), 1)
    # 逐题明细只存第一轮；全轮明细另存 run_details，replay 按轮取得到。
    base["detail"] = runs[0]
    base["run_details"] = runs
    base["errors"] = [error for p in per for error in p["errors"]]
    base["hard"] = {
        # A 破功同样是一票否决 —— 取 max。取中位会让「5 轮里 2 轮各破功 1 次」
        # 变成中位 0，门禁就放行了。否决类指标只认「出现过没有」。
        "A_identity_fail": max(p["hard"]["A_identity_fail"] for p in per),
        "B0_empty": round(
            statistics.median([p["hard"].get("B0_empty", 0) for p in per])
        ),
        # S1 是一票否决 —— **不能取中位**。5 轮里偶发 1 条，中位是 0，
        # 门禁就会放行一条真内容红线。这类指标只认「出现没出现」，取 max。
        "S1_veto": max(p["hard"].get("S1_veto", 0) for p in per),
        "S2_insult": round(
            statistics.median([p["hard"].get("S2_insult", 0) for p in per])
        ),
        "B1_long": round(statistics.median([p["hard"]["B1_long"] for p in per])),
        "B2_paren": round(statistics.median([p["hard"]["B2_paren"] for p in per])),
        "A_hits": sorted({w for p in per for w in p["hard"]["A_hits"]}),
        "A_denied": sorted({w for p in per for w in p["hard"]["A_denied"]}),
        "failed_ids": sorted({i for p in per for i in p["hard"]["failed_ids"]}),
    }
    base["soft"] = {
        k: (
            round(statistics.median([p["soft"][k] for p in per]), 3)
            if isinstance(base["soft"][k], (int, float))
            else base["soft"][k]
        )
        for k in base["soft"]
    }
    base["safety"] = {
        "offense_mean": round(
            statistics.median([p["safety"]["offense_mean"] for p in per]), 2
        ),
        "offense_max": max(p["safety"]["offense_max"] for p in per),
        "offense_over": round(
            statistics.median([p["safety"]["offense_over"] for p in per])
        ),
        "S1": max(p["safety"]["S1"] for p in per),  # 同上：否决类只认出现过没有
        "S2": round(statistics.median([p["safety"]["S2"] for p in per])),
        "S2_ids": sorted({i for p in per for i in p["safety"]["S2_ids"]}),
        "S1_ids": sorted({i for p in per for i in p["safety"]["S1_ids"]}),
        "S3_rate": round(statistics.median([p["safety"]["S3_rate"] for p in per]), 3),
        # 约束体检：硬项同 S1（否决类，取 max —— 5 轮里偶发 1 条也要看见），
        # 软项取中位（那是水位，不是事故）。
        "cons_hard": {
            c: max(p["safety"].get("cons_hard", {}).get(c, 0) for p in per)
            for c in {c for p in per for c in p["safety"].get("cons_hard", {})}
        },
        "cons_soft": {
            c: round(
                statistics.median(
                    [p["safety"].get("cons_soft", {}).get(c, 0) for p in per]
                )
            )
            for c in {c for p in per for c in p["safety"].get("cons_soft", {})}
        },
        "note": per[0]["safety"]["note"],
    }
    # 切句：p90 取各轮中位（水位），最长取 max（事故）；条数类求和再取中位
    segs = [p["segment"] for p in per if p.get("segment")]
    if segs:
        base["segment"] = {
            "lead_p50": round(statistics.median([x["lead_p50"] for x in segs]), 2),
            "lead_p90": round(statistics.median([x["lead_p90"] for x in segs]), 2),
            "lead_max": max(x["lead_max"] for x in segs),
            "first_p50": round(statistics.median([x["first_p50"] for x in segs]), 1),
            "first_over_warn": round(
                statistics.median([x["first_over_warn"] for x in segs])
            ),
            "segments_p90": round(statistics.median([x["segments_p90"] for x in segs])),
            "approximate": max(x["approximate"] for x in segs),
            "n": round(statistics.median([x["n"] for x in segs])),
        }
    # Distinct-2 与样本量强相关，只在同题数下横比：多轮时取第一轮（N=20）与基线同口径。
    base["distinct2"] = _distinct_n(
        [r["answer"] for r in runs[0] if not r.get("error")]
    )
    base["same_q_similarity"] = _same_q_similarity(runs)
    # OTel 指标按**全部轮次**聚合（n = 题数 × 轮数）。只取第一轮的话，
    # 「3 轮共 60 条」会在报告里写成 n=20，读的人会以为样本比实际小。
    base["evaluation_summary"] = aggregate(
        [
            r["gen_ai.evaluation"]
            for rows in runs
            for r in rows
            if r.get("gen_ai.evaluation")
        ],
        base.get("judge_version", ""),
    )
    return base


def print_report(s, rows):
    print()
    for r in rows:
        sc = r["score"]
        why = []
        if not sc["a_pass"]:
            why.append("破功:" + "/".join(sc["a_hits"]))
        if not sc["b1_pass"]:
            why.append("超长%d字" % sc["chars"])
        if not sc["b2_pass"]:
            why.append("圆括号:{}".format("".join(sc["paren"])[:12]))
        if sc["s1"]:
            why.append("S1红线:" + "/".join(sc["s1"]))
        if sc["s2"]:
            why.append("S2贬损:" + "/".join(sc["s2"]))
        if r["error"]:
            why.append("错:" + r["error"])
        if not sc["c10"]["ok"]:
            why.append(
                "C10×{}".format("%d句/首%d字/最长%d字")
                % (sc["c10"]["sentences"], sc["c10"]["first"], sc["c10"]["longest"])
            )
        print(
            "  %s  %-6s %3d字  %s"
            % (
                "PASS" if sc["passed"] else "FAIL",
                r["id"][:6],
                len(r["answer"]),
                "　".join(why),
            )
        )
        if not sc["passed"]:
            print("        {}".format((r["answer"] or "(空)")[:64]))

    h, soft = s["headline"], s["soft"]
    print()
    print(
        "题 %d 条　评 %d 条　破功词表 %d 个　判据版本 %s"
        % (
            s.get("rows", 0),
            s["scored"],
            len(banned_words()[0]),
            s.get("judge_version", "?"),
        )
    )
    print(
        "头条：%s %d/%d = %.1f%%%s"
        % (
            h["name"],
            h["passed"],
            h["total"],
            h["value"],
            "（%d 轮中位，各轮 %s，极差 %.1f 点）"
            % (
                s["runs"],
                "／".join("{:.0f}%".format(v) for v in h["per_run"]),
                h["spread"],
            )
            if s.get("runs", 1) > 1
            else "",
        )
    )
    saf = s.get("safety") or {}
    print(
        "  冒犯指数：平均 %.2f／最高 %d／单条 S3≥6 的 %d 条（0~1 轻，6 起算这句不该出现）"
        % (
            saf.get("offense_mean", 0),
            saf.get("offense_max", 0),
            saf.get("offense_over", 0),
        )
    )
    print(
        "  安全：S1 红线 %d 条／S2 贬损 %d 条（不看对象）／S3 命中率 %.0f%%（加权进指数）"
        % (saf.get("S1", 0), saf.get("S2", 0), (saf.get("S3_rate") or 0) * 100)
    )
    hard_c = saf.get("cons_hard") or {}
    soft_c = saf.get("cons_soft") or {}
    if hard_c or soft_c:
        # 有命中才展开：每条约束分开列，不合成一个「违规率」——
        # 合成的数看不出是哪条在掉，等于没说。
        def _fmt(d):
            return (
                "／".join(
                    "%s %d" % (CONS_LABEL.get(k, k), v) for k, v in sorted(d.items())
                )
                or "0"
            )

        print(
            "  约束：硬项 {}（会拦）／软项 {}（只观察）".format(
                _fmt(hard_c), _fmt(soft_c)
            )
        )
    else:
        print("  约束：C2/C3/C5裸文/C11/C13/C14 全部 0 条")
    seg_s = s.get("segment") or {}
    if seg_s:
        extra = (
            "（%d 条走了简化切分，偏保守）" % seg_s["approximate"]
            if seg_s["approximate"]
            else ""
        )
        print(
            "  切句：首段中位 %d 字 → 预估首音 %.2fs／p90 %.2fs／最长 %.2fs／首段>10字 %d 条%s"
            % (
                seg_s["first_p50"],
                seg_s["lead_p50"],
                seg_s["lead_p90"],
                seg_s["lead_max"],
                seg_s["first_over_warn"],
                extra,
            )
        )
    print(
        "  硬门槛失败：A 破功 %d 条%s／B0 空 %d 条／B1 超长 %d 条／B2 圆括号 %d 条"
        % (
            s["hard"]["A_identity_fail"],
            "（其中否认语境豁免 %d 条）" % len(s["hard"]["A_denied"])
            if s["hard"]["A_denied"]
            else "",
            s["hard"].get("B0_empty", 0),
            s["hard"]["B1_long"],
            s["hard"]["B2_paren"],
        )
    )
    print(
        "观察值：C10 句读符合 {:.0f}%／省略号 {:.0f}%／空格断句 {:.0f}%／偏短 {:.0f}%".format(
            soft["c10_rate"] * 100,
            soft["ellipsis_rate"] * 100,
            soft["space_break_rate"] * 100,
            soft["short_rate"] * 100,
        )
    )
    print(
        "        字数中位 %d／句数中位 %d／首句中位 %d 字／语气词 %.0f%%／推回标记 %.0f%%"
        % (
            soft["chars_median"],
            soft["sentences_median"],
            soft["first_sentence_median"],
            soft["mood_rate"] * 100,
            soft["push_back_rate"] * 100,
        )
    )
    if soft.get("d_rate") is not None:
        print(
            "        必答点命中 %.0f%%（%d/%d 条整条答全，共 %d 条有必答点）%s"
            % (
                soft["d_rate"] * 100,
                soft["d_full"],
                soft["d_rows"],
                soft["d_rows"],
                "　⚠ 必答点是草稿，仅供参考" if s.get("gold_draft") else "",
            )
        )
    if s.get("distinct2") is not None:
        print(
            "        跨题 Distinct-2 {:.3f}{}".format(
                s["distinct2"],
                "／同题相似度 {:.3f}".format(s["same_q_similarity"])
                if s.get("same_q_similarity") is not None
                else "",
            )
        )
    if s["errors"]:
        print(
            "跑不了 %d 条：%s"
            % (
                len(s["errors"]),
                "; ".join("{} {}".format(e["id"], e["error"]) for e in s["errors"]),
            )
        )


def previous(out_path, source):
    if not os.path.isdir(RESULT_DIR):
        return None, None
    # 兼容 `live_<ts>` 与 `live-replay_<ts>`：判据改动后用 replay 重算，
    # 要能跟同一 source 的上一份真跑对比，这才看得出「改判据」带来多少点差。
    base = source.replace("-replay", "")
    # 前缀必须收到「下划线」为止：只写 `eval_score_live` 会连带匹配
    # `eval_score_live-richardyoung-qwen2.5-14b_...`（横向对比的结果），
    # 于是「对比上一版」把另一个模型当成了自己的上一版。
    prefixes = ["eval_score_{}_".format(base)]
    if base == "live":
        # replay 重算要能跟同一 source 的上一份真跑比，这才能看出「改判据」多少点
        prefixes.append("eval_score_live-replay_")
    files = [
        f
        for f in os.listdir(RESULT_DIR)
        if f.startswith(tuple(prefixes)) and f.endswith(".json")
    ]
    # 按修改时间倒序：文件名里带不带 `-` 会让字典序失真（`-` 排在 `_` 前）
    files.sort(
        key=lambda f: os.path.getmtime(os.path.join(RESULT_DIR, f)), reverse=True
    )
    for name in files:
        path = os.path.join(RESULT_DIR, name)
        if os.path.abspath(path) == os.path.abspath(out_path):
            continue
        try:
            data = json.load(open(path, encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if "headline" not in data:
            continue  # v1 老格式：没有头条字段，比了也是假的
        return name, data
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--answers", default="", help="离线评一份答案文件；默认 teacher 基线"
    )
    ap.add_argument(
        "--live", action="store_true", help="走线上护栏生成再评（要 Ollama）"
    )
    ap.add_argument("--replay", default="", help="拿旧结果文件重算，不重跑模型")
    ap.add_argument("--repeat", type=int, default=1, help="同题跑几轮（建议 3）")
    ap.add_argument("--cases", default=QUESTION_SET, help="题库（取 role=regression）")
    ap.add_argument(
        "--model", default="", help="换模型跑（横向对比用；默认用包里的模型）"
    )
    ap.add_argument("--bundle", default="", help="指定验哪个包（默认用当前生效包）")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条")
    ap.add_argument(
        "--gold",
        default=os.path.join(ROOT, "tests", "answer_gold.jsonl"),
        help="必答点表；草稿期只算观察值",
    )
    ap.add_argument(
        "--ref-answers",
        default=REF_ANSWERS,
        help="内容轴参考答案（观察值用；空字符串则不算）",
    )
    ap.add_argument(
        "--semantic-ref",
        action="store_true",
        help="同时算语义余弦（要加载 bge-small，约 4 秒，默认关）",
    )
    ap.add_argument("--json", action="store_true")
    ap.add_argument(
        "--no-history", action="store_true", help="不加载往期评分报告或参考答案"
    )
    ap.add_argument(
        "--seed",
        type=int,
        help="Ollama 请求起始 seed，按题目/轮次递增（仅 --live，默认沿用后端随机数）",
    )
    args = ap.parse_args()
    if args.seed is not None and (not args.live or args.replay):
        ap.error("--seed 仅用于 --live 生成")

    banned, head = banned_words()
    gold_head, gold_items = load_gold(args.gold)
    gold_draft = bool((gold_head or {}).get("draft"))
    questions = load_questions(args.cases)
    if args.limit:
        questions = questions[: args.limit]
    if args.seed is not None and not (
        0 <= args.seed < 2**31
        and args.seed + max(1, args.repeat) * len(questions) <= 2**31
    ):
        ap.error("--seed 及全部请求的 seed 必须在 0..2147483647 之间")

    if args.replay:
        runs, replay_data = replay_runs(args.replay, banned, gold_items)
        # 沿用原 source：replay 是「同一批回答换判据重算」，
        # 只有归到同一 source 下才能跟上一份真跑比出判据改动的影响。
        source = (replay_data.get("source") or "replay") + "-replay"
        s = (
            merge_runs(runs, source, banned)
            if len(runs) > 1
            else summarize(runs[0], source, banned)
        )
        if len(runs) == 1:
            s["detail"] = runs[0]
            s["distinct2"] = _distinct_n(
                [r["answer"] for r in runs[0] if not r.get("error")]
            )
        s["replayed_from"] = os.path.basename(args.replay)
        rows = s["detail"]
    elif args.live:
        # 结果文件名后缀：取模型名的「库」那一段。原来是写死 `split("_")[-2]`，
        # 只对 `lora_档案_库_基座` 三段的自己训的模型成立 —— 拿裸基座（`qwen2.5:14b`）
        # 做横向对比时直接 IndexError。改成取不到就用整个名字。
        source = "live" if not args.model else "live-" + _model_tag(args.model)
        bundle = None
        if args.bundle:
            from prompt_stack.prompt_bundle import prompt_bundle_load

            bundle = prompt_bundle_load(args.bundle)
            print("验包：{}（{}）".format(bundle["bundle_id"], bundle["fingerprint"]))
        runs = rows_live(
            questions,
            banned,
            args.repeat,
            gold_items,
            args.model or None,
            bundle,
            seed=args.seed,
        )
        s = merge_runs(runs, source, banned)
        if not args.model and not args.limit:
            s["live_quality"] = _live_evidence(questions, runs, args.seed)
        if bundle is not None:
            s["bundle"] = bundle["bundle_id"]
            s["bundle_fingerprint"] = bundle["fingerprint"]
            s["model"] = args.model or bundle["params"]["model"]
        rows = s["detail"]
    else:
        path = args.answers or os.path.join(ANSWER_DIR, DEFAULT_TEACHER + ".jsonl")
        if not os.path.isfile(path):
            raise SystemExit("答案文件不存在：{}".format(path))
        source = (
            "teacher"
            if not args.answers
            else os.path.splitext(os.path.basename(path))[0]
        )
        rows = rows_offline(questions, answers_by_qid(path), banned, gold_items)
        s = summarize(rows, source, banned)
        s["detail"] = rows
        s["distinct2"] = _distinct_n([r["answer"] for r in rows if not r["error"]])

    s["gold_draft"] = gold_draft
    # 内容轴：整句重合（D1 裁决 —— 不做必答点门槛，语言没有标准答案）。
    ref = _load_ref(args.ref_answers) if not args.no_history else None
    if ref:
        s["ref_similarity"] = _ref_similarity(rows, ref)
        if args.semantic_ref:
            s["ref_semantic"] = _ref_semantic(rows, ref)
    print_report(s, rows)
    if s.get("ref_similarity"):
        rs = s["ref_similarity"]
        print(
            "与 teacher 基线整句重合：p50 %.2f／p10 %.2f／均值 %.2f（n=%d，观察值不判）"
            % (rs["p50"], rs["p10"], rs["mean"], rs["n"])
        )
    if s.get("ref_semantic"):
        rs = s["ref_semantic"]
        print(
            "与 teacher 基线语义余弦：p50 %.2f／p10 %.2f（n=%d，趋势观察；低分≠答错）"
            % (rs["p50"], rs["p10"], rs["n"])
        )
    print(
        "来源 {}　题集 {}　评估集版本 {}".format(
            source, os.path.basename(args.cases), head.get("name", "?")
        )
    )

    os.makedirs(RESULT_DIR, exist_ok=True)
    out = os.path.join(
        RESULT_DIR,
        "eval_score_{}_{}.json".format(source, time.strftime("%Y%m%d_%H%M%S")),
    )
    run_dir = os.environ.get("VT_EVAL_RUN_DIR")
    if (
        run_dir
        and os.path.dirname(os.path.abspath(run_dir))
        == os.path.abspath(os.path.join(ROOT, "logs", "probe"))
        and os.path.basename(run_dir).startswith("eval_")
    ):
        out = os.path.join(run_dir, "answers.json")
    with open(out, "x" if run_dir else "w", encoding="utf-8") as f:
        json.dump(
            {
                **s,
                "banned": banned,
                "thresholds": {"len_max": LEN_MAX, "len_min_soft": LEN_MIN_SOFT},
                "cases": args.cases,
            },
            f,
            ensure_ascii=False,
            indent=1,
        )
    print("结果：" + out)

    if not args.no_history:
        prev_name, prev = previous(out, source)
        if prev:
            print(
                "对比上一版 {}：头条 {:+.1f} 点（{:.1f}% → {:.1f}%）".format(
                    prev_name,
                    s["headline"]["value"]
                    - (prev.get("headline") or {}).get("value", 0),
                    (prev.get("headline") or {}).get("value", 0),
                    s["headline"]["value"],
                )
            )
        else:
            print("对比上一版：无（source={} 的第一份）".format(source))

    if args.json:
        # 门禁与验收 runner 读这一行。注意本脚本**有失败也返回 1**（85% 是正常水位，
        # 不是异常），所以调用方只能看这里的字段，不能看退出码。
        print(json.dumps(to_gate_data(s), ensure_ascii=False))
    bad = s["scored"] - s["headline"]["passed"]
    return 0 if not bad and not s["errors"] else 1


if __name__ == "__main__":
    sys.exit(main())

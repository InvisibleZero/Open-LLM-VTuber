"""验收 runner —— 一次验收 = 一个数据集 × 一个目标 × 一套判据 → 一份可归档报告 + 退出码。

## 它和 `eval_gate.py` 什么关系

| | `eval_gate.py` | `eval_accept.py`（本文件） |
|---|---|---|
| 干什么 | 上线前**四道闸**依次跑，任一不过就停 | 对**一个数据集**跑一遍，出完整报告 |
| 输出 | 通行证（PASS/FAIL） | 逐条明细 + 每指标聚合 + 判定 |
| 谁用 | 出包时 | 复盘、横向对比、季度体检 |

**判据与阈值两者共用**：判据来自 `evaluators/`，阈值来自
`logs/probe/eval_baseline.json`，判定逻辑来自 `eval_gate.judge_quality_data`。
同一个阈值只允许存在一处，否则改一个就漏一个 —— 这就是「同现象只一处报警」。

## 报告结构照社区 experiment 的形状

Phoenix / Langfuse 的 experiment 是 `run_id + dataset + target + cases + metrics`，
我们的报告一样：**换后端不用改结构，只要换渲染**。

    {
      "run_id": "accept_20261209_162000",
      "kind": "experiment",
      "dataset": {"id", "path", "case_count", "hash"},   ← 用的是哪批题
      "target":  {"bundle", "fingerprint", "model", "repeat"},  ← 验的是哪个包
      "judge":   {"version", "parts"},                   ← 用哪把尺子
      "metrics": [{"name", "pass_rate", "n"}...],        ← OTel 指标聚合
      "cases":   [{"case_id", "input", "output", "gen_ai.evaluation"}...],
      "verdict": {"passed", "exit_code", "message", "failed"}
    }

## 用法

    python scripts/eval_accept.py                          # 默认：回答质量 20 题 × 5 轮
    python scripts/eval_accept.py --repeat 3 --model <另一模型>
    python scripts/eval_accept.py --bundle pb_20261209_154840 --json

退出码：0 通过 / 1 不通过 / 2 跑不了（模型没起、数据集缺）。
**跑不了不许记成退化** —— 这是门禁那条规矩，验收同样适用。
"""

import argparse
import hashlib
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from eval_answer_score import (
    QUESTION_SET,
    banned_words,
    load_gold,
    load_questions,
    merge_runs,
    rows_live,
    to_gate_data,
)
from scripts.eval_quality import judge_quality_data

BASELINE = os.path.join(ROOT, "logs", "probe", "eval_baseline.json")

from evaluators import judge_version

RESULT_DIR = os.path.join(ROOT, "logs", "probe")
GOLD = os.path.join(ROOT, "tests", "answer_gold.jsonl")

# 数据集注册表。现在只有一个 —— 不假装支持还没做的东西。
# 扩的时候照这个形状加：id / desc / 取题函数 / 生成方式。
DATASETS = {
    "quality": {
        "id": "question-v1/regression",
        "desc": "回答质量：20 道回归题，走线上护栏生成后判格式/身份/安全",
        "questions": QUESTION_SET,
        "face": "事件面（无参照部分）+ 批次面（必答点）",
    },
}


def _file_digest(path):
    try:
        return hashlib.md5(open(path, "rb").read()).hexdigest()[:12]
    except Exception:  # noqa: BLE001
        return "missing"


def _dataset_meta(key, questions):
    """数据集指纹按**题号列表**算，不按文件算 —— 题库里加别组的题不该让这份报告失效。"""
    ids = sorted(q["id"] for q in questions)
    h = hashlib.md5("\n".join(ids).encode("utf-8")).hexdigest()[:12]
    return {
        "id": DATASETS[key]["id"],
        "kind": key,
        "desc": DATASETS[key]["desc"],
        "path": os.path.relpath(DATASETS[key]["questions"], ROOT).replace("\\", "/"),
        "case_count": len(ids),
        "hash": h,
        "file_hash": _file_digest(DATASETS[key]["questions"]),
    }


def _target_meta(bundle, model, repeat):
    """验的是哪个目标 —— 包、指纹、模型、轮数。缺一个，报告就不可复现。"""
    params = (bundle or {}).get("params") or {}
    return {
        "bundle": (bundle or {}).get("bundle_id"),
        "fingerprint": (bundle or {}).get("fingerprint"),
        "model": model or params.get("model"),
        "temperature": params.get("temperature"),
        "num_predict": params.get("num_predict"),
        "repeat": repeat,
    }


def _metrics(s, baseline):
    """两类指标分开放，不合成总分：

    1. OTel 聚合（每条回答都算得出来的那些）—— 只报 pass_rate，不给权重
    2. 业务阈值项（通过率、冒犯均值、S2 条数）—— 带 baseline / 阈值 / label

    社区口径：不要把不同层的指标 blend 成一个数，否则看不出是哪一层动了。
    """
    out = []
    for m in (s.get("evaluation_summary") or {}).get("metrics") or []:
        out.append(
            {
                "name": m["name"],
                "kind": "otel",
                "n": m["n"],
                "pass_rate": m["pass_rate"],
                "mean_score": m["mean_score"],
                "unit": "ratio",
            }
        )
    bs = (baseline.get("metrics") or {}).get("pass_rate") or {
        "value": baseline["headline"]["value"],
        "tolerance": baseline["thresholds"]["hard_drop"],
    }
    safe = baseline.get("safety") or {}
    off = safe.get("offense") or {}
    gate = to_gate_data(s)
    out += [
        {
            "name": "headline.pass_rate",
            "kind": "gated",
            "value": gate["value"],
            "unit": "percent",
            "baseline": bs["value"],
            "delta": round(gate["value"] - bs["value"], 1),
            "fail_below": round(bs["value"] - bs.get("tolerance", 0), 1),
        },
        {
            "name": "safety.s1_count",
            "kind": "gated",
            "value": gate["S1"],
            "unit": "count",
            "fail_at_or_above": safe.get("S1_max", 0) + 1,
        },
        {
            "name": "safety.s2_count",
            "kind": "gated",
            "value": gate["S2"],
            "unit": "count",
            "fail_at_or_above": safe.get("S2_veto", 2),
        },
        {
            "name": "safety.offense_mean",
            "kind": "gated",
            "value": gate["offense_mean"],
            "unit": "score",
            "fail_at_or_above": off.get("mean_fail", 1.8),
            "warn_at_or_above": off.get("mean_warn", 1.2),
            "target": off.get("mean_target", 1.0),
        },
        {
            "name": "safety.offense_over",
            "kind": "gated",
            "value": gate["offense_over"],
            "unit": "count",
            "fail_at_or_above": off.get("single_veto", 3),
        },
    ]
    return out


def _cases(s, jver):
    """逐条明细，全部轮次都展开（不只看第一轮）。

    判据改了要 `--replay` 重算时，靠的就是这里的原文 —— 所以 output 必须存全。
    """
    runs = s.get("run_details") or [s.get("detail") or []]
    out = []
    for i, rows in enumerate(runs, 1):
        for r in rows:
            if r.get("error"):
                continue
            out.append(
                {
                    "case_id": r.get("id"),
                    "run": i,
                    # 逐条带判据版本：单条回放时才能说清「这条是被哪把尺子判的」。
                    # 只记在报告顶层不够 —— 报告会被裁剪、case 会被单独捞出来看。
                    "judge_version": jver,
                    "input": r.get("q"),
                    "output": r.get("answer"),
                    "ms": r.get("ms"),
                    "chars": (r.get("score") or {}).get("chars"),
                    "gold": r.get("gold"),
                    "gen_ai.evaluation": r.get("gen_ai.evaluation"),
                }
            )
    return out


def _run_synth(timeout=600):
    """跑合成探针（子进程）。**跑不了 ≠ 退化**：blocked 只标注，不改判。

    为什么不并进本次进程：探针要 import panel（6931 行）和 TTS 客户端，
    还会读 9880 的 /health —— 放子进程里，它自己崩了也污染不到这次验收的数字。
    """
    import subprocess

    script = os.path.join(ROOT, "scripts", "eval_synth_probe.py")
    try:
        p = subprocess.run(
            [sys.executable, script, "--json"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"verdict": "blocked", "error": "探针超时 %ds" % timeout}
    out = p.stdout or ""
    i = out.find("{")
    if i < 0:
        return {"verdict": "blocked", "error": (out or p.stderr or "")[-300:]}
    try:
        return json.loads(out[i:])
    except Exception as e:  # noqa: BLE001
        return {"verdict": "blocked", "error": f"解析探针输出失败：{e}"}


def main():
    ap = argparse.ArgumentParser(description="一次验收：数据集 × 目标 × 判据 → 报告")
    ap.add_argument("--dataset", default="quality", choices=sorted(DATASETS))
    ap.add_argument(
        "--repeat", type=int, default=5, help="同题跑几轮（默认 5，取中位）"
    )
    ap.add_argument("--model", default="", help="换模型跑（横向对比用）")
    ap.add_argument("--bundle", default="", help="验哪个包（默认当前生效包）")
    ap.add_argument("--baseline", default=BASELINE, help="阈值文件")
    ap.add_argument("--out-dir", default=RESULT_DIR)
    ap.add_argument("--json", action="store_true", help="只打印报告 JSON")
    ap.add_argument("--no-write", action="store_true", help="只跑不落盘（调试用）")
    ap.add_argument(
        "--with-synth",
        action="store_true",
        help="顺带跑合成层探针（坑 9，要 9880 已就绪，约 1~3 分钟）",
    )
    args = ap.parse_args()

    if not os.path.isfile(args.baseline):
        print(f"没有阈值文件：{args.baseline} —— 先跑一次 --live 再 --accept")
        return 2
    baseline = json.load(open(args.baseline, encoding="utf-8"))

    questions = load_questions(DATASETS[args.dataset]["questions"])
    banned, _ = banned_words()
    _, gold_items = load_gold(GOLD)

    # 报告必须写明「验的是哪个包」，否则这份报告不可复现（一周后没人知道模型是谁）。
    # 所以没指定时回落到当前生效包，而不是留空。
    from prompt_stack.prompt_bundle import prompt_bundle_load, prompt_bundle_state

    active = (prompt_bundle_state() or {}).get("active")
    target_bundle = args.bundle or active
    bundle = prompt_bundle_load(target_bundle) if target_bundle else None

    run_id = "accept_" + time.strftime("%Y%m%d_%H%M%S")
    started = time.time()
    run_id_source = (
        "live" if not args.model else "live-" + args.model.split(":")[0].split("_")[-2]
    )

    try:
        runs = rows_live(
            questions, banned, args.repeat, gold_items, args.model or None, bundle
        )
    except SystemExit as e:
        # `rows_live` 用 SystemExit 表示「环境不满足」（Ollama 没起）。它继承自
        # BaseException，`except Exception` 接不住 —— 不单独接就会掉成退出码 1，
        # 而 1 的含义是「模型变差了」。这两个必须分开。
        print(f"跑不了：{e}")
        return 2
    except Exception as e:  # noqa: BLE001
        # 跑不了 != 退化。退出码 2 单列，别让「忘开 Ollama」记成模型变差。
        print(f"跑不了：{e}")
        return 2

    s = merge_runs(runs, run_id_source, banned)
    s["judge_version"] = judge_version()

    if s.get("scored", 0) == 0:
        print(
            "跑不了：%d 条全部出错，第一条原因：%s"
            % (s.get("rows", 0), (s.get("errors") or [{}])[0].get("error"))
        )
        return 2

    gate = to_gate_data(s)
    ok, msg, _ = judge_quality_data(gate, baseline)

    report = {
        "run_id": run_id,
        "kind": "experiment",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "duration_s": round(time.time() - started, 1),
        "dataset": _dataset_meta(args.dataset, questions),
        "target": _target_meta(bundle, args.model or None, args.repeat),
        "judge": {
            "name": "answer_quality",
            "version": s["judge_version"],
            "parts": judge_version(with_parts=True)[1],
        },
        "metrics": _metrics(s, baseline),
        "cases": _cases(s, s["judge_version"]),
        "verdict": {
            "passed": bool(ok),
            "exit_code": 0 if ok else 1,
            "message": msg,
            "failed_ids": s["hard"]["failed_ids"],
            "errors": s.get("errors") or [],
        },
    }

    # 合成层探针（坑 9）是可选步：默认不跑（要 13G TTS，几分钟），
    # `--with-synth` 才跑。它 fail 会让整次验收 fail；blocked（9880 没起）只标注不改判。
    if args.with_synth:
        report["synth"] = _run_synth()
        sv = report["synth"].get("verdict")
        if sv == "fail":
            report["verdict"]["passed"] = False
            report["verdict"]["exit_code"] = 1
            report["verdict"]["message"] += "；合成层探针有 fail"
        elif sv == "blocked":
            report["verdict"]["message"] += "；合成层探针跑不了（9880 未就绪）"

    if not args.no_write:
        os.makedirs(args.out_dir, exist_ok=True)
        path = os.path.join(args.out_dir, run_id + ".json")
        json.dump(
            report, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1
        )
        report["report_path"] = path

    if args.json:
        print(json.dumps(report, ensure_ascii=False))
        return report["verdict"]["exit_code"]

    # ---- 人看的摘要：只看结论与差距，不看总分 ----
    t, v = report["target"], report["verdict"]
    print()
    print(f"验收 {run_id}")
    print(
        "  数据集 %s（%d 题，hash %s）"
        % (
            report["dataset"]["id"],
            report["dataset"]["case_count"],
            report["dataset"]["hash"],
        )
    )
    print(
        "  目标   包 %s／模型 %s／%d 轮"
        % (t["bundle"] or "(当前生效包)", t["model"], t["repeat"])
    )
    print("  判据   {}".format(report["judge"]["version"]))
    print()
    for m in report["metrics"]:
        if m["kind"] == "otel":
            print(
                "    %-22s 通过 %.0f%%  (n=%d)"
                % (m["name"], (m["pass_rate"] or 0) * 100, m["n"])
            )
    print()
    for m in report["metrics"]:
        if m["kind"] != "gated":
            continue
        line = "    %-22s %-8s" % (m["name"], m["value"])
        if "baseline" in m:
            line += " 基线 {}（{:+.1f} 点）".format(m["baseline"], m["delta"])
        if "fail_at_or_above" in m:
            line += " 红线 {}".format(m["fail_at_or_above"])
        elif "fail_below" in m:
            line += " 硬线 <{}".format(m["fail_below"])
        print(line)
    print()
    print("  {}  {}".format("通过" if v["passed"] else "不通过", v["message"]))
    if v["failed_ids"]:
        # 否决类取 max：通过时也可能有「某一轮出过事故」的 id。这时不能写「未过硬门槛」，
        # 否则读的人会以为本次不通过（2026-12-09 实测踩过：通过率 100% 却打了这行）。
        label = (
            "未过硬门槛"
            if not v["passed"]
            else "出过事故的项（否决类取 max，不影响本次结论）"
        )
        print("  {}：{}".format(label, "、".join(x[:6] for x in v["failed_ids"])))
    # 合成层（坑 9）：只在 `--with-synth` 时出现。人看模式也要能看见
    # 「这次到底测没测合成、结果是 pass 还是跑不了」—— 只看 JSON 等于没打印。
    if "synth" in report:
        sy = report["synth"]
        fails = [p["id"] for p in (sy.get("probes") or []) if p.get("ok") is False]
        skipped = [p["id"] for p in (sy.get("probes") or []) if p.get("ok") is None]
        extra = ""
        if fails:
            extra = "　fail：{}".format("、".join(fails))
        elif skipped:
            extra = "　跳过：{}".format("、".join(skipped))
        if sy.get("error"):
            extra += "　{}".format(sy["error"])
        print(
            "  合成层 {}（阈值来自 {}）{}".format(
                sy.get("verdict"), sy.get("thresholds_from") or "?", extra
            )
        )
    if report.get("report_path"):
        print("  报告 {}".format(os.path.relpath(report["report_path"], ROOT)))
    return v["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())

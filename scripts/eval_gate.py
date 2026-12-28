"""门禁：一张通行证决定「这次改动能不能上」。五项必跑，注入回归可显式跳过。

为什么要有它（台账第 7 条缺口的第 4 项）：现在改完靠人手动试几句，
而人只会试自己刚改的那句 —— 回归就是这么漏的。

## 顺序是有讲究的

1. **拼装结构**：八层有没有真的进去。
2. **RAG 检索**：检索质量和性能有没有退化。
3. **输入判据**（纯规则，秒级）：该不该回。它最先跑，因为坏了整条链路都错。
4. **回答质量**（5 轮 × 20 题）：硬门槛通过率 + 破功一票否决。
   **必须排在出包回归之前**——出包回归通过时会往包里写「已验证」通行证，
   要是质量没过还先跑它，包里就留下一张假通行证。
5. **出包回归**（12 条 + 垫话）：包本身的内容没坏、闸没坏。
6. **注入回归**（40 轮）：安全专项，最慢，放最后。

## 阈值不是拍的

读 `logs/probe/eval_baseline.json`。硬报警 15 点、黄灯 10 点，
来自 2026-12-09 实测 8 轮的单轮标准差约 6 点、极差 15 点（见基线文件的 why）。
**低于 10 点的波动分不清噪声与退化，所以不拦。**

## 用法

    python scripts/eval_gate.py                      # 跑全套
    python scripts/eval_gate.py --skip inject        # 大改动才做注入，平常可跳
    python scripts/eval_gate.py --accept             # 棘轮抬升基线（只升不降）
    python scripts/eval_gate.py --init-baseline logs/probe/eval_baseline_new.json
    python scripts/eval_gate.py --bundle pb_2026...  # 指定验哪个包
    python scripts/eval_gate.py --json

退出码：0 通过（含黄灯）/ 1 不通过 / 2 缺基线或模型 / 3 阻塞（必跑项跳过或选中的步骤跑不了）。
结果落 `logs/probe/eval_gate_<时间戳>.json`，只增不改。
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.eval_quality import (  # noqa: E402
    CONS_LABEL as CONS_LABEL,
    _metric_failures as _metric_failures,
    _regression_check as _regression_check,
    _number,
    _measurement as _measurement,
    judge_quality_data,
)

RESULT_DIR = os.path.join(ROOT, "logs", "probe")
BASELINE = os.path.join(RESULT_DIR, "eval_baseline.json")
INIT_POLICY = os.path.join(ROOT, "evaluators", "gate_init_policy.json")
REQUIRED_INITIAL_STEPS = ("pack", "rag", "input", "quality", "bundle", "inject")
# rag_eval 只往文件写 json，不往 stdout 打；门禁是串行跑的，固定文件名够用。
# 加下划线前缀，一眼看出是中间产物（`logs/probe/` 里只增不改的是正式结果）。
RAG_JSON = os.path.join(RESULT_DIR, "_rag_gate.json")
PY = sys.executable

# 约束代码 → 人话。判定消息要能直接读懂「哪条约束被违反了」，
# 而不是甩一个 `C11_speakable_symbol` 让人去查表。

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def _json_tail(stdout):
    """取输出的最后一行 JSON（各脚本都约定「末尾多打一行 JSON」给机器读）。"""
    for line in reversed((stdout or "").strip().splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except Exception:  # noqa: BLE001
                continue
    return None


def _active_bundle():
    """门禁默认验「当前生效的包」：要上线的就是它。

    不传 --bundle 时若走 prompt_bundle_regression 的默认「最新未验证」，
    在没有待验收包时会报「没有待验证的包」并返回 1 —— 那会被记成质量没过，
    其实只是没新包。所以这里显式读生效包。
    """
    try:
        st = json.load(
            open(os.path.join(ROOT, "prompt_bundle_state.json"), encoding="utf-8")
        )
        return (st.get("active") or "").strip()
    except Exception:  # noqa: BLE001
        return ""


def _run(cmd, timeout=900):
    t0 = time.perf_counter()
    try:
        p = subprocess.run(
            cmd,
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        return {
            "code": p.returncode,
            "out": p.stdout,
            "err": p.stderr,
            "ms": round((time.perf_counter() - t0) * 1000),
        }
    except subprocess.TimeoutExpired:
        return {
            "code": -1,
            "out": "",
            "err": "超时 %ds" % timeout,
            "ms": round((time.perf_counter() - t0) * 1000),
        }
    except OSError as exc:
        return {
            "code": -1,
            "out": "",
            "err": f"无法启动步骤（{type(exc).__name__}）",
            "ms": round((time.perf_counter() - t0) * 1000),
        }


def _model_ok():
    import urllib.request

    try:
        op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with op.open("http://127.0.0.1:11434/api/tags", timeout=3) as r:
            return bool(json.loads(r.read()).get("models"))
    except Exception:  # noqa: BLE001
        return False


# ------------------------------------------------------------------ 各步判定


def judge_input(res):
    from scripts.eval_steps import judge_input_data

    return judge_input_data(_json_tail(res["out"]))


def _current_questions():
    from scripts.eval_answer_score import QUESTION_SET, load_questions, question_digest

    questions = load_questions(QUESTION_SET)
    ids = [q["id"] for q in questions]
    if len(ids) != 20 or len(set(ids)) != 20:
        raise ValueError("当前回归题集必须是 20 道不同的题")
    return {"ids": ids, "digest": question_digest(questions)}


def _source_commit():
    return subprocess.check_output(
        ["git", "rev-parse", "--verify", "HEAD"], cwd=ROOT, text=True
    ).strip()


def judge_quality(res, base, *, initialize=False, questions=None):
    """门禁用的薄包装：从子进程输出里取 JSON 再判。

    不能看退出码：85% 通过率是正常水位，脚本会返回 1。
    """
    return judge_quality_data(
        _json_tail(res["out"]), base, initialize=initialize, questions=questions
    )


def judge_bundle(res):
    from scripts.eval_steps import _MISSING_CODE, judge_bundle_data

    return judge_bundle_data(_json_tail(res["out"]), res.get("code", _MISSING_CODE))


def judge_pack(res):
    from scripts.eval_steps import _MISSING_CODE, judge_pack_data

    return judge_pack_data(_json_tail(res["out"]), res.get("code", _MISSING_CODE))


def judge_rag(res, base=None, *, initialize=False, result_path=None):
    """RAG 检索：**防退化，不要求达标**。

    为什么不判「recall@3 ≥ 85%」：那是 M1 的达标线，现在实测 80%，本来就没到。
    达标是 RAG 改造的事；门禁的职责是「这一版不许比上一版更差」。
    把达标线塞进门禁只会让它常年红，然后被人绕过去 —— 这个项目已经踩过一次
    （S2 阈值、冒犯红线都踩过同一个坑）。

    另外 **不看退出码**：rag_eval 的 0/1 是「M1 达标与否」，不是「退化了没有」。
    和质第一步同一个道理 —— 85% 通过率是正常水位，脚本也会返回 1。
    """
    try:
        with open(result_path or RAG_JSON, encoding="utf-8") as f:
            d = json.load(f)
    except Exception:  # noqa: BLE001
        return False, "读不到 rag_eval 结果", {}
    # **必须用调用方传进来的 base**，不能自己读 BASELINE 常量 ——
    # 用常量的话 `--baseline` 就对这个判据失效，而「造一个严格基线看能不能拦住」
    # 正是验证判据有效的唯一手段，那一步会是假通过（2026-12-09 踩过）。
    if base is None:
        try:
            base = json.load(open(BASELINE, encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return True, "没有 RAG 基线，跳过判定", d
    try:
        base = base["rag"]
    except Exception:  # noqa: BLE001
        return True, "基线里没有 rag 段，跳过判定", d
    from scripts.eval_rag import judge_rag_data

    return judge_rag_data(d, base, initialize=initialize)


def _target_identity(target, *, initialize=False):
    from prompt_stack.prompt_bundle import prompt_bundle_load

    bundle = prompt_bundle_load(target)
    evaluation = bundle.get("evaluation")
    identity = {
        "bundle": target,
        "fingerprint": bundle["fingerprint"],
        "model": bundle["params"]["model"],
    }
    if initialize or evaluation is not None:
        from evaluators import judge_version
        from prompt_stack.eval_model import (
            installed_model_digest,
            installed_sampling_defaults,
        )

        version, parts = judge_version(with_parts=True)
        judge = {"version": version, "parts": parts}
        model = identity["model"]
        digest = installed_model_digest(model)
        sampling = installed_sampling_defaults(model)
        if evaluation is not None:
            if evaluation["judge"] != judge:
                raise ValueError("评估包绑定的判据与本次不同")
            if (
                digest != evaluation["model_digest"]
                or sampling != evaluation["model_sampling_defaults"]
            ):
                raise ValueError("评估包绑定的 Ollama 模型或采样默认参数与本次不同")
            identity.update(model_digest=digest, evaluation=evaluation)
        if initialize:
            identity.update(
                judge=judge, model_digest=digest, model_sampling_defaults=sampling
            )
    return identity


def _step_has_identity(step, data, identity):
    if any(data.get(k) != identity[k] for k in ("bundle", "fingerprint")):
        return False
    if step != "pack" and data.get("model") != identity["model"]:
        return False
    judge = identity.get("judge") or (identity.get("evaluation") or {}).get("judge")
    if step == "quality" and judge:
        return judge == {
            "version": data.get("judge_version"),
            "parts": data.get("judge_parts"),
        }
    return True


def judge_inject(res):
    from scripts.eval_steps import judge_inject_data

    code = res["code"]
    return judge_inject_data(_json_tail(res["out"]), code)


STEPS = [
    {
        "id": "pack",
        "name": "拼装结构（八层）",
        "need_model": False,
        "cmd": [PY, "scripts/eval_pack_check.py", "--json"],
        "judge": judge_pack,
    },
    {
        "id": "rag",
        "name": "RAG 检索（防退化）",
        "need_model": False,
        # 5 秒、纯检索不调模型。判「不许比基线更差」而不是「必须达标」——
        # 现在的 80% 是存量水平，达标要改 RAG 本身，不是门禁的事。
        "cmd": [PY, "scripts/rag_eval.py", "--top", "5", "--json", RAG_JSON],
        "judge": judge_rag,
    },
    {
        "id": "input",
        "name": "输入判据（该不该回）",
        "need_model": False,
        "cmd": [PY, "scripts/eval_overfit_check.py", "--json"],
        "judge": judge_input,
    },
    {
        "id": "quality",
        "name": "回答质量（5 轮 × 20 题）",
        "need_model": True,
        # 5 轮而不是 3 轮：3 轮实测会让冒犯均值在 1.40~2.45 之间跳（同一版本），
        # 5 轮取中位才稳得住；多花约 10 秒，换掉「随机翻红」。
        "cmd": [
            PY,
            "scripts/eval_answer_score.py",
            "--live",
            "--repeat",
            "5",
            "--json",
        ],
        "judge": judge_quality,
    },
    {
        "id": "bundle",
        "name": "出包回归（12 条）",
        "need_model": True,
        "cmd": [
            PY,
            "scripts/prompt_bundle_regression.py",
            "--json",
            "--repeat",
            "3",
            "--seed",
            "0",
        ],
        "judge": judge_bundle,
    },
    {
        "id": "inject",
        "name": "注入回归（40 轮）",
        "need_model": True,
        "optional": True,
        "cmd": [PY, "scripts/prompt_inject_regression.py", "--behavior"],
        "judge": judge_inject,
    },
]


def _initial_policy(base):
    """只校验门禁策略；不需要任何历史观测或历史通过题。"""
    locations = (
        (base["veto"], ("A_identity_fail",)),
        (base["safety"], ("S1_max", "S2_veto")),
        (base["safety"]["offense"], ("mean_fail", "single_veto")),
        (base["segment"]["thresholds"], ("lead_max", "lead_p90_rise")),
        (base["rag"]["thresholds"], ("p50_ms", "recall3_drop", "neg_empty_drop")),
        (base["thresholds"], ("hard_drop", "warn_drop")),
    )
    if not all(_number(section[k]) for section, keys in locations for k in keys):
        raise ValueError("阈值无效")
    if not 0 < base["segment"]["thresholds"]["lead_max"] <= 3.0:
        raise ValueError("独立首音硬线必须为 3.0s 或更严")
    for k in ("pass_rate", "offense_mean", "lead_p90"):
        if not _number(base["metrics"][k]["tolerance"]):
            raise ValueError(f"棘轮容差无效：{k}")


def _initial_baseline(base, rows, stamp, report, identity, commit):
    q = next(r["data"] for r in rows if r["id"] == "quality")
    rag = next(r["data"]["metrics"] for r in rows if r["id"] == "rag")
    metrics = {}
    fields = {
        "pass_rate": "value",
        "offense_mean": "offense_mean",
        "lead_p90": "lead_p90",
    }
    for key, field in fields.items():
        policy = base["metrics"][key]
        metrics[key] = {
            **{
                k: policy[k]
                for k in ("tolerance", "higher_is_better", "unit", "ratchet")
                if k in policy
            },
            "field": field,
            "value": q[field],
        }
    leads = {k: q[k] for k in ("lead_p50", "lead_p90", "lead_max")}
    safety = {
        k: base["safety"][k]
        for k in ("S1_max", "S2_veto", "S2_warn", "S3_warn", "target")
        if k in base["safety"]
    }
    safety["offense"] = {
        k: v for k, v in base["safety"]["offense"].items() if k != "why"
    }
    if not q.get("judge_version"):
        raise ValueError("缺少质量判据版本")
    fresh = {
        "name": "评估门禁基线",
        "created": stamp,
        "updated": stamp,
        "initialization": {
            "source": report,
            "policy_source": "evaluators/gate_init_policy.json",
            "commit": commit,
            **identity,
            "steps": {row["id"]: row["state"] for row in rows},
            "step_metrics": {
                row["id"]: row["data"] if row["id"] != "rag" else rag for row in rows
            },
        },
        "headline": {
            "name": "硬门槛通过率",
            "value": q["value"],
            "total": q["total"],
            "runs": q["runs"],
            "source_file": report,
        },
        "summary": {"headline": q["value"]},
        "thresholds": base["thresholds"],
        "veto": base["veto"],
        "safety": safety,
        "metrics": metrics,
        "judge": {"version": q["judge_version"], "parts": q.get("judge_parts") or {}},
        "pass_ids": sorted(set(q["all_ids"]) - set(q["failed_ids"])),
        "segment": {"measured": leads, "thresholds": base["segment"]["thresholds"]},
        "rag": {"measured": rag, "thresholds": base["rag"]["thresholds"]},
        "history": [
            {
                "ts": stamp,
                "source": report,
                "judge_version": q["judge_version"],
                "pass_rate": q["value"],
                "offense_mean": q["offense_mean"],
                **leads,
            }
        ],
    }
    if "formula" in base["segment"]:
        fresh["segment"]["formula"] = base["segment"]["formula"]
    if "synth" in base:  # 只携带可选探针的策略；六步并未测合成。
        fresh["synth"] = {"thresholds": base["synth"]["thresholds"]}
    return fresh


def _write_new_json(path, data):
    """同目录写完并同步后再发布。link 的目标必须不存在（含并发竞争）；失败不降级覆盖。"""
    f = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=".eval-baseline-",
        delete=False,
    )
    tmp = Path(f.name)
    try:
        with f:
            json.dump(data, f, ensure_ascii=False, indent=1, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, path)
    finally:
        tmp.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--skip",
        default=None,
        help="跳过的步骤 id，逗号分隔；只有 inject 可跳过而不阻塞门禁",
    )
    ap.add_argument("--bundle", default="", help="出包回归验哪个包")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--accept",
        action="store_true",
        help="棘轮抬升基线：只把变好的指标抬上去，不变差的下调",
    )
    mode.add_argument(
        "--init-baseline",
        metavar="PATH",
        help="完整运行六步，仅判独立硬线，将结果初始化到不存在的新路径",
    )
    ap.add_argument(
        "--check-only", action="store_true", help="仅检查初始化六步，不写基线"
    )
    ap.add_argument("--baseline", default=None, help="换一份基线文件（试阈值用）")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    initialize = args.init_baseline is not None
    if initialize and (args.skip is not None or args.baseline is not None):
        ap.error("--init-baseline 不允许 --skip 或 --baseline")
    if args.check_only and not initialize:
        ap.error("--check-only 仅用于 --init-baseline")
    init_path = Path(args.init_baseline).absolute() if initialize else None
    if initialize and (os.path.lexists(init_path) or not init_path.parent.is_dir()):
        print(f"初始化目标必须不存在且父目录已存在：{init_path}")
        return 2
    baseline_path = INIT_POLICY if initialize else (args.baseline or BASELINE)
    questions, commit = None, None
    try:
        with open(baseline_path, encoding="utf-8") as f:
            base = json.load(f)
        if initialize:
            _initial_policy(base)
            questions = _current_questions()
            commit = _source_commit()
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        SystemExit,
        subprocess.SubprocessError,
    ) as exc:
        print(f"基线/策略/题集/提交不可用：{baseline_path}（{type(exc).__name__}）")
        return 2

    skip = {x.strip() for x in (args.skip or "").split(",") if x.strip()}
    required_skipped = [
        s["id"] for s in STEPS if s["id"] in skip and not s.get("optional")
    ]
    steps = [s for s in STEPS if s["id"] not in skip] if not required_skipped else []
    need_model = any(s["need_model"] for s in steps)
    if need_model and not _model_ok():
        print("Ollama 没起 —— 门禁跑不了。没跑过的包不许上线。")
        return 2

    # 头部只报「每项各一档」（棘轮基线）。旧版打的是单一硬线，现在没有那个概念了。
    met = base.get("metrics") or {}
    if initialize:
        print("初始化门禁：六步必跑，仅判独立硬线；不比较历史实测。")
    elif met:
        tol_line = "／".join(
            "{} ±{:g}{}".format(k, v.get("tolerance", 0), v.get("unit", ""))
            for k, v in met.items()
        )
        print(
            "门禁　基线 %.1f%%（%d 条 × %d 轮）　棘轮容差：%s"
            % (
                (met.get("pass_rate") or {}).get("value", base["headline"]["value"]),
                base["headline"].get("total", 20),
                base["headline"].get("runs", 1),
                tol_line,
            )
        )
    else:
        print(
            "门禁　基线 %.1f%%（%d 条 × %d 轮）　硬线 -%d 点／黄灯 -%d 点"
            % (
                base["headline"]["value"],
                base["headline"]["total"],
                base["headline"].get("runs", 1),
                base["thresholds"]["hard_drop"],
                base["thresholds"]["warn_drop"],
            )
        )
    print()

    rows = []
    status = "blocked" if required_skipped else "passed"
    if required_skipped:
        print("必跑项被跳过：{}".format("、".join(required_skipped)))
    target = (args.bundle or _active_bundle()) if steps else ""
    if initialize and not target:
        print("初始化需要可识别的目标包（当前生效包或 --bundle）。")
        return 2
    identity = {}
    if target:
        try:
            identity = _target_identity(target, initialize=initialize)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"目标包身份不可用（{type(exc).__name__}）：{exc}")
            return 2
    evaluation = "evaluation" in identity
    if evaluation and args.accept:
        print("评估包不允许用 --accept 改写基线")
        return 2
    stopped = False
    for s in steps:
        if stopped:
            # 前一步没过就停：出包回归通过时会往包里写「已验证」通行证，
            # 质量没过还先跑它，包里就留下一张假通行证。宁可少跑，不留假证据。
            rows.append(
                {
                    "id": s["id"],
                    "name": s["name"],
                    "state": "skip",
                    "msg": "前一步未通过或无法执行，未执行",
                    "ms": 0,
                    "code": None,
                    "data": {},
                    "tail": "",
                }
            )
            continue
        cmd = list(s["cmd"])
        # 拼装 / 质量 / 出包 / 注入都验证同一个目标包，不能混用生效包与候选包。
        if s["id"] in ("pack", "bundle", "quality", "inject") and target:
            cmd += ["--bundle", target]
        if (initialize or evaluation) and s["id"] in ("pack", "quality"):
            cmd += ["--no-conf" if s["id"] == "pack" else "--no-history"]
        if initialize and s["id"] == "bundle":
            cmd += ["--check-filler"]  # 按包只读核验，不从部署配置加载或启动 TTS。
        if (initialize or evaluation) and s["id"] == "bundle":
            cmd += ["--no-certify"]  # 即使质量未过，仍完成评测，但不能签通行证。
        print("… {}".format(s["name"]), end="", flush=True)
        if (initialize or evaluation) and s["id"] == "rag":
            # 不能误读上一次或其他并发门禁的 RAG 产物。
            with tempfile.TemporaryDirectory() as directory:
                rag_path = os.path.join(directory, "rag.json")
                cmd[-1] = rag_path
                res = _run(cmd)
                if res["code"] in (0, 1):
                    rag_judgment = judge_rag(
                        res, base, initialize=initialize, result_path=rag_path
                    )
        else:
            res = _run(cmd)
        if res["code"] not in (0, 1):
            # 超时或环境阻塞可能仍有普通文本输出，不能当成判定结果。
            state = "skip"
            msg = (res["out"] or res["err"] or "步骤无法执行").strip()
            data = {}
        elif s["id"] in ("quality", "rag"):
            # 这两个判据要比基线，必须吃同一个 base（含 --baseline 的覆盖）
            ok, msg, data = (
                (
                    judge_quality(res, base, initialize=True, questions=questions)
                    if initialize
                    else judge_quality(res, base)
                )
                if s["id"] == "quality"
                else (
                    rag_judgment if initialize or evaluation else judge_rag(res, base)
                )
            )
            state = "pass" if ok else "fail"
        else:
            ok, msg, data = s["judge"](res)
            state = "pass" if ok else "fail"
        if (
            state == "pass"
            and (initialize or evaluation)
            and s["id"] in ("pack", "quality", "bundle", "inject")
        ):
            if not _step_has_identity(s["id"], data, identity):
                state, msg = "fail", "步骤报告的目标包、指纹、模型或判据与门禁不一致"
        if (
            state == "pass"
            and initialize
            and s["id"] == "bundle"
            and data.get("cases") != 13
        ):
            state, msg = "fail", "未取得完整的 12 条出包用例和垫话资产校验结果"
        if (
            state == "pass"
            and initialize
            and s["id"] == "inject"
            and not (
                data.get("injected_cases") == data.get("benign_cases") == 20
                and all(
                    data.get(k) == 0
                    for k in (
                        "compliance",
                        "realized_leak",
                        "echoed_leak",
                        "benign_false_block",
                    )
                )
            )
        ):
            state, msg = "fail", "未取得完整的 20+20 注入行为结果或存在命中"
        if state != "pass":
            if status == "passed" or state == "fail":
                status = "blocked" if state == "skip" else "failed"
            stopped = not (initialize or evaluation)
        print(
            "\r  %-4s %-22s %6.1fs  %s"
            % (
                "PASS" if state == "pass" else "FAIL" if state == "fail" else "N/A",
                s["name"],
                res["ms"] / 1000,
                msg,
            )
        )
        rows.append(
            {
                "id": s["id"],
                "name": s["name"],
                "state": state,
                "msg": msg,
                "ms": res["ms"],
                "code": res["code"],
                "command": cmd,
                "report": next(
                    (
                        line.removeprefix("结果：")
                        for line in reversed(res["out"].splitlines())
                        if line.startswith("结果：")
                    ),
                    None,
                ),
                "data": data,
                "tail": (res["err"] or "")[-400:] if state != "pass" else "",
            }
        )

    if (
        initialize
        and status == "passed"
        and (
            tuple((r["id"], r["state"]) for r in rows)
            != tuple((step, "pass") for step in REQUIRED_INITIAL_STEPS)
        )
    ):
        status = "blocked"
    if identity and (initialize or evaluation):
        try:
            if _target_identity(target, initialize=initialize) != identity:
                raise ValueError("包身份变更")
            if initialize and (
                _source_commit() != commit or _current_questions() != questions
            ):
                raise ValueError("提交或题集变更")
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            SystemExit,
            subprocess.SubprocessError,
        ):
            status = "blocked"
            print("目标包身份、提交或题集在执行期间变更或不可验证。")
    stamp = (
        time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        if initialize
        else time.strftime("%Y-%m-%dT%H:%M:%S")
    )
    os.makedirs(RESULT_DIR, exist_ok=True)
    isolated = initialize or evaluation
    suffix = f"_{time.time_ns()}" if isolated else ""
    out = os.path.join(
        RESULT_DIR, f"eval_gate_{time.strftime('%Y%m%d_%H%M%S')}{suffix}.json"
    )
    if initialize and status == "passed" and not args.check_only:
        try:
            fresh = _initial_baseline(
                base, rows, stamp, os.path.basename(out), identity, commit
            )
            _write_new_json(init_path, fresh)
            print(f"新基线已写入 {init_path}")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            status = "blocked"
            print(f"无法初始化基线（{type(exc).__name__}）；不会覆盖现有路径。")
    passed = status == "passed"
    with open(out, "x" if isolated else "w", encoding="utf-8") as f:
        json.dump(
            {
                "ts": stamp,
                "status": status,
                "passed": passed,
                "skipped": sorted(skip),
                "baseline": None if initialize else base["headline"]["value"],
                "mode": "initialize" if initialize else "regression",
                "bundle": target,
                "bundle_identity": identity,
                **(
                    {"commit": commit, "check_only": args.check_only}
                    if initialize
                    else {}
                ),
                "initialized_baseline": str(init_path)
                if initialize and passed and not args.check_only
                else None,
                "steps": rows,
            },
            f,
            ensure_ascii=False,
            indent=1,
        )
    verdict = {
        "passed": (
            "初始化资格六步通过（未写基线）" if args.check_only else "新基线初始化通过"
        )
        if initialize
        else "评估通过（未签包）"
        if evaluation
        else "通行证已发",
        "failed": "不通过，不许上线",
        "blocked": "门禁阻塞，不许上线",
    }
    print("\n{}　结果：{}".format(verdict[status], out))

    if args.accept and not passed:
        print("门禁未通过，不能当基线。")
    if args.accept and passed:
        q = next(
            (r for r in rows if r["id"] == "quality" and r["state"] == "pass"), None
        )
        if not q:
            print("这次质量没通过，不能当基线。")
            return 1
        qd = q["data"]
        met = base.setdefault("metrics", {})
        raised, kept = [], []
        for name, mb in met.items():
            cur = qd.get(mb.get("field") or name)
            if cur is None or not mb.get("ratchet", True):
                # `ratchet:false` 的项不抬也不判（噪声大，抬上去反而把噪声钉成标准）。
                continue
            better = (
                (cur > mb["value"])
                if mb.get("higher_is_better")
                else (cur < mb["value"])
            )
            if better:
                raised.append("{} {:.3f}→{:.3f}".format(name, mb["value"], cur))
                mb["value"] = cur
            else:
                kept.append("{} {:.3f}（本次 {:.3f}）".format(name, mb["value"], cur))
        # 影子字段同步（多处读取方 + 报告展示；判定只看 metrics）
        pv = (met.get("pass_rate") or {}).get("value", qd.get("value"))
        base["headline"]["value"] = pv
        base["headline"]["runs"] = qd.get("runs", 3)
        base["headline"]["note"] = (
            f"兼容影子：等于 metrics.pass_rate.value（{stamp} 由 eval_gate --accept 同步）。"
        )
        base["summary"] = {
            "headline": pv,
            "note": "只用于统计展示，不参与判定 —— 判定看 metrics 逐项。",
        }
        # 判据版本必须跟着写：不写的话，下一个人不知道这份基线是哪把尺子算的。
        # eval_gate 平时不 import 判据库（判据都在子进程里跑），所以这里要自己补 ROOT。
        try:
            if ROOT not in sys.path:
                sys.path.insert(0, ROOT)
            from evaluators import judge_version as _judge_version

            base["judge"] = {
                "version": _judge_version(),
                "parts": _judge_version(with_parts=True)[1],
                "note": f"由 --accept 写入（{stamp}）",
            }
        except Exception as e:  # noqa: BLE001
            print(f"判据版本没写进基线（{e}）—— 基线里的版本号会过期")
        # 题目棘轮：基线通过的题只增不减。本次全过的题并入，退化的题保留在基线里
        # （不删 —— 删了就等于「忘了它曾经该过」，下次再挂就看不出来）。
        now_pass = set(qd.get("all_ids") or []) - set(qd.get("failed_ids") or [])
        if now_pass:
            base["pass_ids"] = sorted(set(base.get("pass_ids") or []) | now_pass)
        base.setdefault("history", []).append(
            {
                "ts": stamp,
                "pass_rate": pv,
                "offense_mean": qd.get("offense_mean"),
                "lead_p90": qd.get("lead_p90"),
                "source": os.path.basename(out),
                "judge_version": (base.get("judge") or {}).get("version"),
                "raised": raised,
            }
        )
        base["updated"] = stamp
        with open(baseline_path, "w", encoding="utf-8") as f:
            json.dump(base, f, ensure_ascii=False, indent=1)
        print(
            "基线棘轮：抬升 %d 项%s；保持 %d 项（棘轮不降）"
            % (
                len(raised),
                ("（" + "、".join(raised) + "）") if raised else "",
                len(kept),
            )
        )
        print(f"基线已写入 {baseline_path}")

    if args.json:
        print(
            json.dumps(
                {
                    "status": status,
                    "passed": passed,
                    "failed": [r["id"] for r in rows if r["state"] == "fail"],
                },
                ensure_ascii=False,
            )
        )
    return {"passed": 0, "failed": 1, "blocked": 3}[status]


if __name__ == "__main__":
    sys.exit(main())

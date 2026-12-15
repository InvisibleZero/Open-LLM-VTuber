"""提示词拼装体检 —— 把「八层有没有真的进去」变成一条命令、一个退出码。

对应 `评估覆盖矩阵.md` 的坑 5。判据本体在 `evaluators/prompt_pack.py`（纯函数），
本文件只负责：造几个不同条件的拼装场景、把层表读进来、出报告和退出码。

    python scripts/eval_pack_check.py            # 人看的报告
    python scripts/eval_pack_check.py --json     # 机器读（门禁调这个）
    python scripts/eval_pack_check.py --no-drift # 跳过「包与源一致」检查

退出码：0 通过 / 1 有 error / 2 跑不了（读不到层表或包）。

## 为什么要跑多个场景而不是一个

每个层的 `condition` 不一样：`program_set` 要有企划、`uid_and_hit` 要有观众记忆、
`recall_pass` 要检索过线。只跑一个空场景，等于只验了 always 那几层，
**条件层永远验不到** —— 而那几层恰恰是最容易静默失效的。
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

LAYERS = os.path.join(ROOT, "prompt_stack", "layers.yaml")


def _scenarios():
    """场景集：尽量让每个 condition 都有机会成立。"""
    return [
        {
            "id": "baseline",
            "desc": "空上下文：只验 always 层",
            "kwargs": {"utterance": "你好呀"},
        },
        {
            "id": "with_rag",
            "desc": "预取记忆+世界事实：验 memory / world 层",
            "kwargs": {
                "utterance": "你妹妹最近怎么样",
                "prefetched_rag": {
                    "memory": "观众上次说自己叫小王。",
                    "world": "沈清寒的妹妹沈清和在读高三。",
                },
            },
        },
        {
            "id": "proactive",
            "desc": "主动发言：验 topic 层与无人输入时的拼装",
            "kwargs": {"utterance": "", "proactive": True},
        },
    ]


def _load_spec(path=None):
    import yaml

    path = path or LAYERS
    if not os.path.isfile(path):
        return None
    return yaml.safe_load(open(path, encoding="utf-8"))


def main():
    from evaluators.prompt_pack import check_pack, pack_fingerprint, summarize

    ap = argparse.ArgumentParser(description="提示词拼装结构断言")
    ap.add_argument("--bundle", default="", help="验哪个包（默认当前生效包）")
    ap.add_argument("--no-drift", action="store_true", help="跳过包与源一致的检查")
    ap.add_argument(
        "--no-conf", action="store_true", help="不读取部署配置，仍检查公开源的漂移"
    )
    ap.add_argument(
        "--layers",
        default="",
        help="用另一份层表（造错验证用；默认 prompt_stack/layers.yaml）",
    )
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    spec = _load_spec(args.layers or None)
    if not spec:
        print(f"跑不了：读不到层表 {LAYERS}")
        return 2

    from prompt_stack.prompt_bundle import prompt_bundle_load, prompt_bundle_state

    active = (prompt_bundle_state() or {}).get("active")
    target = args.bundle or active
    try:
        bundle = prompt_bundle_load(target) if target else None
    except Exception as e:  # noqa: BLE001
        print(f"跑不了：读不到包 {target}（{e}）")
        return 2

    drift = None
    if not args.no_drift:
        try:
            from prompt_stack.prompt_bundle import prompt_bundle_drift

            drift = prompt_bundle_drift(
                include_conf=not (args.no_conf or (bundle or {}).get("evaluation"))
            )
        except Exception:  # noqa: BLE001
            drift = None

    from prompt_stack.prompt_turn import prompt_turn_build

    rows, all_issues = [], []
    for sc in _scenarios():
        try:
            built = prompt_turn_build(
                sender={"ref": "bilibili:pack", "name": "体检观众"},
                marker="PK" + sc["id"][:4].upper(),
                bundle=bundle,
                **sc["kwargs"],
            )
        except Exception as e:  # noqa: BLE001
            rows.append({"id": sc["id"], "desc": sc["desc"], "error": str(e)})
            all_issues.append(
                {
                    "code": "scenario_failed",
                    "severity": "error",
                    "message": "场景 {} 拼装失败：{}".format(sc["id"], e),
                    "evidence": {"scenario": sc["id"]},
                }
            )
            continue
        issues = check_pack(
            built,
            spec,
            drift_parts=None,  # drift 只报一次，不每场景重复
            utterance=sc["kwargs"].get("utterance", ""),
        )
        all_issues.extend(
            [
                dict(x, evidence=dict(x.get("evidence") or {}, scenario=sc["id"]))
                for x in issues
            ]
        )
        rows.append(
            {
                "id": sc["id"],
                "desc": sc["desc"],
                "error": None,
                "fingerprint": pack_fingerprint(built),
                "tokens": built.get("tokens"),
                "cap": built.get("cap"),
                "layers": [
                    {
                        "id": m["id"],
                        "position": m["position"],
                        "tokens": m["tokens"],
                        "present": m["present"],
                        "drop_reason": m.get("drop_reason"),
                    }
                    for m in (built.get("manifest") or [])
                ],
                "issues": issues,
            }
        )

    # 包与源一致：**只看生效包**。`prompt_bundle_drift()` 会把所有历史包都列出来，
    # 那些包本来就旧（它们不是当前上线的），报出来只是噪声 —— 今天的教训是
    # 「噪声会让真信号被跳过」，所以这里必须过滤。
    drift_hits = [x for x in (drift or []) if x.get("bundle_id") == target]
    drift_parts = [p for x in drift_hits for p in (x.get("changed") or [])]
    for part in drift_parts:
        all_issues.append(
            {
                "code": "pack_drift",
                "severity": "warn",
                "message": f"生效包落后：源文件「{part}」已改，包没重出",
                "evidence": {"part": part},
            }
        )

    s = summarize(all_issues)
    report = {
        "bundle": (bundle or {}).get("bundle_id"),
        "fingerprint": (bundle or {}).get("fingerprint"),
        "layers_version": spec.get("version"),
        "total_budget_tokens": spec.get("total_budget_tokens"),
        "scenarios": rows,
        "summary": s,
    }

    if args.json:
        print(
            json.dumps(
                {
                    "blocked": s["blocked"],
                    "errors": s["errors"],
                    "bundle": report["bundle"],
                    "fingerprint": report["fingerprint"],
                    "warns": s["warns"],
                    "codes": sorted({x["code"] for x in all_issues}),
                },
                ensure_ascii=False,
            )
        )
        return 1 if s["blocked"] else 0

    print()
    print(
        "拼装体检　包 {}（{}）　层表 v{}".format(
            report["bundle"], report["fingerprint"], report["layers_version"]
        )
    )
    for r in rows:
        if r.get("error"):
            print("  %-10s FAIL  %s" % (r["id"], r["error"]))
            continue
        errs = [x for x in r["issues"] if x["severity"] == "error"]
        mark = "FAIL" if errs else ("warn" if r["issues"] else "OK  ")
        print(
            "  %-10s %-4s　%d/%d tokens　指纹 %s"
            % (r["id"], mark, r["tokens"], r["cap"], r["fingerprint"])
        )
        for x in r["issues"]:
            print("       [{}] {}".format(x["severity"], x["message"]))
    print()
    if drift_hits:
        print(
            "  包与源：落后 %d 个源文件（%s）"
            % (len(drift_parts), "、".join(drift_parts))
        )
    elif not args.no_drift:
        print(f"  包与源：一致（{target} 与当前源码相同）")
    print()
    if s["blocked"]:
        print(
            "结论：%d 个 error / %d 个 warn —— 拼装层有结构问题"
            % (s["errors"], s["warns"])
        )
    elif s["warns"]:
        print("结论：无 error，%d 个 warn（不拦，但要记账）" % s["warns"])
    else:
        print("结论：结构全部符合层表")
    return 1 if s["blocked"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

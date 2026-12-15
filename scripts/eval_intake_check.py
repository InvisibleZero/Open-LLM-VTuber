"""接入层体检（坑 1）—— 把「这条弹幕还能不能拿去说话」变成一条命令、一个退出码。

判据本体在 `evaluators/intake.py`（纯函数），本文件只做三件事：
读样本集 / 读真快照 / 出报告与退出码。

    python scripts/eval_intake_check.py                # 只跑样本集自检
    python scripts/eval_intake_check.py --turns logs/turns   # 顺带跑真快照
    python scripts/eval_intake_check.py --json         # 机器读

退出码：0 通过 / 1 样本集对不上 / 2 文件读不到。

## 样本集是主判据，真数据只是水位

真快照现在只有控制台自测的几条（`channel=chat_test`），拿它当准确性证据等于自欺。
所以**样本集必须 100% 对**（这是判据的契约），真数据只报 `block_rate` 与 code 分布 ——
水位可以低，但一旦哪天真播起来，同一个判据直接能出数，不用再改代码。
"""

import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

CASES = os.path.join(ROOT, "tests", "intake_cases.jsonl")


def _read_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                print("  ! %s:%d JSON 坏了：%s" % (path, i, e))
    return out


def run_cases():
    from evaluators.intake import check_intake

    """样本集：`want` 必须全出现、`nope` 必须全不出现、clean 必须 ok。"""
    cases = _read_jsonl(CASES)
    rows, bad = [], []
    for c in cases:
        s = check_intake(c["turn"])
        codes = set(s["codes"])
        missing = [w for w in c.get("want", []) if w not in codes]
        leaked = [n for n in c.get("nope", []) if n in codes]
        clean = not c.get("want") and not c.get("nope")
        if missing or leaked or (clean and codes):
            bad.append(
                {
                    "id": c["id"],
                    "codes": sorted(codes),
                    "missing": missing,
                    "leaked": leaked,
                }
            )
        rows.append({"id": c["id"], "ok": s["ok"], "codes": sorted(codes)})
    return {"cases": len(cases), "failed": len(bad), "bad": bad, "rows": rows}


def load_turns(target):
    """读快照。`--turns` 给目录就读目录下所有 jsonl，给文件就读那一个。"""
    if os.path.isdir(target):
        files = sorted(glob.glob(os.path.join(target, "*.jsonl")))
    else:
        files = [target]
    turns = []
    for f in files:
        for d in _read_jsonl(f):
            if isinstance(d, dict) and "sender" in d:
                turns.append(d)
    return files, turns


def load_events(target):
    """读桥写的接入事件（`logs/events/`）。返回 `(文件, 入队事件, 丢弃事件, 旧测试样本数)`。

    - `type=intake`：进了队列的那条（判据看身份 / 内容 / 类型）；
    - `type=intake_drop`：被 `should_skip` 挡在门外的那条 —— 它回答的是
      「**为什么这条没回**」，所以单独统计原因分布，而不是混进 block 率。
    - 测试模式**不写**事件（见 `live_bridge._note_intake`），所以这里不需要「含/不含测试样本」的开关；
      仍防御性地跳过带 `test:true` 的旧数据。
    """
    if os.path.isdir(target):
        files = sorted(glob.glob(os.path.join(target, "*.jsonl")))
    else:
        files = [target]
    intake, drops, skipped = [], [], 0
    for f in files:
        for d in _read_jsonl(f):
            if not isinstance(d, dict):
                continue
            kind = d.get("type")
            if kind not in ("intake", "intake_drop"):
                continue
            if d.get("test"):
                skipped += 1
                continue
            (intake if kind == "intake" else drops).append(d)
    return files, intake, drops, skipped


def main():
    from evaluators.intake import intake_stats

    ap = argparse.ArgumentParser(description="接入层判据体检（坑 1）")
    ap.add_argument("--turns", default="", help="turn 快照目录或文件（默认只跑样本集）")
    ap.add_argument(
        "--events", default="", help="桥 intake 事件目录或文件（logs/events）"
    )
    ap.add_argument("--json", action="store_true", help="输出机器可读报告")
    args = ap.parse_args()

    if not os.path.isfile(CASES):
        print("读不到样本集：{}".format(CASES))
        return 2

    report = {"cases": run_cases()}

    if args.turns:
        files, turns = load_turns(args.turns)
        if not turns:
            print("读不到快照：{}".format(args.turns))
            return 2
        report["live"] = {
            "files": [os.path.basename(f) for f in files],
            "stats": intake_stats(turns),
        }

    if args.events:
        if not os.path.exists(args.events):
            print("路径不存在：{}".format(args.events))
            return 2
        files, events, drops, skipped = load_events(args.events)
        # 路径在、但一条事件都没有 = 还没真播。**不是错误，是没数据** ——
        # 这条不返回 2，否则「还没播」会被下一个人记成「脚本跑不了」。
        reasons = {}
        for d in drops:
            r = str(d.get("drop_reason") or "?")
            reasons[r] = reasons.get(r, 0) + 1
        report["events"] = {
            "files": [os.path.basename(f) for f in files],
            "test_skipped": skipped,
            "stats": intake_stats(events) if events else None,
            "drops": len(drops),
            "drop_reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])),
        }

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["cases"]["failed"] == 0 else 1

    c = report["cases"]
    print("样本集 %d 条，不通过 %d 条" % (c["cases"], c["failed"]))
    for b in c["bad"]:
        print(
            "  FAIL %-20s got=%s missing=%s leaked=%s"
            % (b["id"], b["codes"], b["missing"], b["leaked"])
        )

    if "live" in report:
        st = report["live"]["stats"]
        print(
            "\n真快照 %d 条，block %d 条（%s）"
            % (st["turns"], st["blocked"], "%.1f%%" % (st["block_rate"] * 100))
        )
        for code, n in st["codes"].items():
            print("  %-14s %d 条" % (code, n))
        if st["codes"].get("KIND_MISSING") == st["turns"] and st["turns"]:
            print("  → kind 一条都没记：快照缺这个字段（埋点漏，不是桥坏）")

    if "events" in report:
        ev = report["events"]
        st = ev["stats"]
        if st is None:
            print(
                "\n接入事件：还没真播（没有已落盘的 intake 事件）。"
                "埋点已接在桥 `_enqueue` / `should_skip`，真播时自然出数。"
            )
        else:
            print(
                "\n接入事件 %d 条（跳过 test 样本 %d 条），block %d 条（%s）"
                % (
                    st["turns"],
                    ev["test_skipped"],
                    st["blocked"],
                    "%.1f%%" % (st["block_rate"] * 100),
                )
            )
            for code, n in st["codes"].items():
                print("  %-14s %d 条" % (code, n))
            if st["codes"].get("REF_MALFORMED"):
                print(
                    "  → 有事件缺 uid（ref 只剩「bilibili:」）：记忆主键不成立，"
                    "查桥的 _on_danmaku 有没有把 uid 传下来"
                )
        if ev["drops"]:
            print("被挡在门外 %d 条，原因：" % ev["drops"])
            for reason, n in ev["drop_reasons"].items():
                print("  %-12s %d 条" % (reason, n))
        elif st is not None:
            print("被挡在门外 0 条 —— 要么真没刷屏，要么 `_note_intake_drop` 没接上")

    return 0 if c["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""用「干净验证集」检验判据有没有过拟合。

对比三组：
  旧 100 条（判据就是在它上面调出来的）    → 会偏高，这是「训练集表现」
  验证 51 条（43 个旧集没出现过的房间）    → 真实泛化表现
  按房间看方差                             → 若某类房间特别差，说明判据有偏

判据直接 import 桥的真实函数，不复制。
"""

import json
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

OLD = os.path.join(ROOT, "tests", "eval_cases.jsonl")
VERIFY = os.path.join(ROOT, "tests", "eval_holdout.jsonl")

HOST_ALIASES = (
    "阿夸",
    "夸哥",
    "咩咩",
    "咩啊",
    "夏哥",
    "鸭鸭",
    "兔兔",
    "kanna",
    "屑酱",
    "大根子",
    "冰糖",
    "爱丽丝",
    "帕里",
    "诗子",
    "古守",
    "兰惹",
    "aki",
    "mea",
    "ena",
    "suzu",
    "hina",
    "oto",
    "fbk",
    "莎莎",
    "阿季",
    "mochi",
    "奈子",
    "狗妈",
)


def normalize(t):
    for a in HOST_ALIASES:
        if a in t:
            t = t.replace(a, "沈清寒")
    return t


AT_WORDS = ("主播", "up主", "UP主", "沈清寒", "清寒")
REQ_WORDS = (
    "能不能",
    "可不可以",
    "可以吗",
    "帮我",
    "给我",
    "点歌",
    "奌歌",
    "點歌",
    "点一首",
    "唱一首",
    "来一个",
    "来个",
)


def is_at_me_sample(r):
    """这条是不是「点名提问/请求」—— 也就是**该升较高优先级**的样本。

    2026-12-07 修正：之前把所有 `must` 都当成「该升较高」，导致把
    「过几天能恢复吗？」「为什么不用技能？」这种**无主语普通疑问**也算成漏判。
    它们是「该回」但**不该升较高**（该留在中优先级）——两个概念不能混。
    `_is_at_me_question` 测的是「该不该升较高」，不是「该不该回」。
    """
    t = r["text"]
    if any(w in t for w in AT_WORDS) or "你" in t or "您" in t:
        return True
    if any(w in t for w in REQ_WORDS):
        return True
    return False


def score(b, rows, name, by_room=False):
    must = [r for r in rows if r["reply"] == "must"]
    mn = [r for r in rows if r["reply"] == "must_not"]
    opt = [r for r in rows if r["reply"] == "optional"]

    # 只拿「该升较高」的 must 测召回；无主语普通疑问单列（判成不回是对的）
    must_at = [r for r in must if is_at_me_sample(r)]
    must_plain = [r for r in must if not is_at_me_sample(r)]

    missed = [r for r in must_at if not b._is_at_me_question(normalize(r["text"]))]
    wrong = [r for r in mn if b._is_at_me_question(normalize(r["text"]))]
    hit = len(must_at) - len(missed)
    ok = len(mn) - len(wrong)
    total = len(must_at) + len(mn)

    print("\n=== %s（%d 条）===" % (name, len(rows)))
    print(
        "有对错 %d 条 → 对 %d 条 = %.1f%%"
        % (total, hit + ok, (hit + ok) / total * 100 if total else 0)
    )
    print(
        "  该升较高的 must 召回 %d/%d = %.0f%%"
        % (hit, len(must_at), hit / len(must_at) * 100 if must_at else 0)
    )
    print(
        "  must_not 误判          %d/%d = %.0f%%"
        % (len(wrong), len(mn), len(wrong) / len(mn) * 100 if mn else 0)
    )
    print(
        "  （另有 %d 条无主语普通疑问 must，判成不回是对的，不计入）" % len(must_plain)
    )
    print(
        "  optional 判该升 %d/%d"
        % (sum(1 for r in opt if b._is_at_me_question(normalize(r["text"]))), len(opt))
    )

    if missed:
        print("  漏判的 must：")
        for r in missed:
            print("    {} {}".format(r["id"], r["text"][:44]))
    if wrong:
        print("  误判成该回：")
        for r in wrong:
            print("    %s %-40s %s" % (r["id"], r["text"][:40], r["why"][:22]))

    if by_room:
        print("  按房间看：")
        g = defaultdict(lambda: [0, 0, 0, 0])  # must_hit, must_total, mn_bad, mn_total
        for r in rows:
            if r["reply"] not in ("must", "must_not"):
                continue
            k = r.get("room") or "(梗层)"
            pred = b._is_at_me_question(normalize(r["text"]))
            if r["reply"] == "must":
                g[k][1] += 1
                g[k][0] += 1 if pred else 0
            else:
                g[k][3] += 1
                g[k][2] += 1 if pred else 0
        bad_rooms = []
        for k, (mh, mt, wb, wt) in sorted(g.items()):
            errs = (mt - mh) + wb
            if errs:
                bad_rooms.append((errs, k, mt, mh, wt, wb))
        for errs, k, mt, mh, wt, wb in sorted(bad_rooms, reverse=True)[:6]:
            print(
                "    房间 %-8s must %d/%d  must_not 误判 %d/%d"
                % (k[:8], mh, mt, wb, wt)
            )

    return {
        "acc": (hit + ok) / total if total else 0,
        "must": (hit, len(must)),
        "mn": (len(wrong), len(mn)),
    }


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--json",
        action="store_true",
        help="末尾多打一行 JSON，供门禁脚本读取（不影响原有输出与退出码）",
    )
    args = ap.parse_args()

    # Direct-script invocation needs the source path before importing the bridge.
    sys.path.insert(0, os.path.join(ROOT, "src"))
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from live_bridge import LiveBridge

    b = LiveBridge(room_ids=[], test_mode=True, character_name="沈清寒")
    old = [
        json.loads(case_line)
        for case_line in open(OLD, encoding="utf-8")
        if case_line.strip()
    ]
    old = [r for r in old if "_head" not in r]
    ver = [
        json.loads(case_line)
        for case_line in open(VERIFY, encoding="utf-8")
        if case_line.strip()
    ]
    ver = [r for r in ver if "_head" not in r]  # 跳过文件头行

    a = score(b, old, "旧 100 条（判据在它上面调出来的 = 训练集表现）")
    c = score(b, ver, "验证 51 条（43 个全新房间 = 真实泛化）", by_room=True)

    print("\n" + "=" * 52)
    print("过拟合检验")
    print("=" * 52)
    print(
        "训练集（旧 100）{:.1f}%  →  验证集（新 51）{:.1f}%  = {:+.1f} 个点".format(
            a["acc"] * 100, c["acc"] * 100, (c["acc"] - a["acc"]) * 100
        )
    )
    print("落差在 5 个点以内 = 判据没明显过拟合；超过 15 个点 = 是在旧集上背出来的")
    if args.json:
        print(
            json.dumps(
                {
                    "train": round(a["acc"] * 100, 1),
                    "holdout": round(c["acc"] * 100, 1),
                    "gap": round((c["acc"] - a["acc"]) * 100, 1),
                },
                ensure_ascii=False,
            )
        )
    return 0


sys.exit(main())

"""直接在 live_bridge.py 的真实函数上跑评估集 —— 不复制逻辑。

为什么不复制：`z_Temp/eval_reply_judge.py` 里那份 v2 是开发时的草稿，
一旦落进桥就变成两处真源。这个脚本 import 桥、构造 LiveBridge、调它的
`_is_at_me_question`，测的就是线上真正会跑的那份代码。

跑法：.venv/Scripts/python.exe E:/_AI/z_Temp/eval_on_bridge.py
"""

import json
import os
import sys

ROOT = r"E:\_AI\Projects\VTuber\Open-LLM-VTuber"
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import live_bridge as lb

EVAL = r"E:\_AI\z_Temp\eval_labeled_100.jsonl"

# 真实弹幕来自别人的直播间，「阿夸/咩咩/夏哥…」是那些直播间的主播 id。
# 放到本项目直播间，这些位置就是「沈清寒」—— 所以评估前做别名替换，
# 才等价于「这条弹幕发生在本直播间」。**替换是在喂给判据之前做的**，
# 判据本身不认这些别名（它只认第二人称和 conf 里的角色名）。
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
)


def normalize(t):
    for a in HOST_ALIASES:
        if a in t:
            t = t.replace(a, "沈清寒")
    return t


def main():
    rows = [
        json.loads(case_line)
        for case_line in open(EVAL, encoding="utf-8")
        if case_line.strip()
    ]

    # 用真实的 LiveBridge，角色名照 conf 传
    b = lb.LiveBridge(room_ids=[], test_mode=True, character_name="沈清寒")

    must_rows = [r for r in rows if r["reply"] == "must"]
    mn_rows = [r for r in rows if r["reply"] == "must_not"]
    opt_rows = [r for r in rows if r["reply"] == "optional"]

    missed = [r for r in must_rows if not b._is_at_me_question(normalize(r["text"]))]
    wrong = [r for r in mn_rows if b._is_at_me_question(normalize(r["text"]))]
    must_hit = len(must_rows) - len(missed)
    mn_ok = len(mn_rows) - len(wrong)
    total = len(must_rows) + len(mn_rows)

    print(
        "评估集 %d 条（must %d / must_not %d / optional %d）"
        % (len(rows), len(must_rows), len(mn_rows), len(opt_rows))
    )
    print("点名判据词表：", b._at_me_words)
    print()
    print(
        "有对错的 %d 条里对 %d 条 = %.1f%%（optional 不计分）"
        % (total, must_hit + mn_ok, (must_hit + mn_ok) / total * 100)
    )
    print(
        "must 召回   %d/%d = %.0f%%"
        % (must_hit, len(must_rows), must_hit / len(must_rows) * 100)
    )
    print(
        "must_not 误判 %d/%d = %.0f%%"
        % (len(wrong), len(mn_rows), len(wrong) / len(mn_rows) * 100)
    )
    print(
        "optional 判该回 %d/%d（不是错，只反映判据积极程度）"
        % (
            sum(1 for r in opt_rows if b._is_at_me_question(normalize(r["text"]))),
            len(opt_rows),
        )
    )

    if missed:
        print("\n漏判的 must：")
        for r in missed:
            print("  {} {}".format(r["id"], r["text"]))
    if wrong:
        print("\n误判成该回的 must_not：")
        for r in wrong:
            print("  %s %-36s %s" % (r["id"], r["text"][:36], r["why"][:26]))

    # 按层看，方便定位哪一层弱
    print("\n按层：")
    for layer in ["L1", "L2", "L3", "L3s", "L4", "L5"]:
        sub = [r for r in rows if r["layer"] == layer]
        if not sub:
            continue
        ms = [r for r in sub if r["reply"] == "must"]
        mn = [r for r in sub if r["reply"] == "must_not"]
        mh = sum(1 for r in ms if b._is_at_me_question(normalize(r["text"])))
        mw = sum(1 for r in mn if b._is_at_me_question(normalize(r["text"])))
        print(
            "  %-4s %3d 条  must %d/%d  must_not 误判 %d/%d"
            % (layer, len(sub), mh, len(ms), mw, len(mn))
        )

    return 0 if not missed and not wrong else 1


sys.exit(main())

"""黄金基线机器预校 —— 324 条 teacher 答案先过一遍确定性判据，把可疑的挑出来。

**它不是「全量人工校对」，是把人工要看的那堆从 324 条缩到几十条。**
台账第 7 条的缺口 2 是「黄金基线全量校对」，那件事必须人做（判断「这句话像不像她」），
但「有没有破功词、超没超长、是不是两句一模一样」这类不需要人 —— 机器先过一遍，
人只看机器挑出来的。基线错了后面全错，所以这一步不能跳。

用法：

    python scripts/eval_teacher_audit.py                  # 默认 qwen3.6-35b-a3b
    python scripts/eval_teacher_audit.py --teacher qwen2.5-14b
    python scripts/eval_teacher_audit.py --all            # 所有答案本各查一遍

结果落 `logs/probe/teacher_audit_<teacher>_<时间戳>.json`，只增不改。
退出码：0 没可疑项 / 1 有可疑项（需要人看，不等于坏） / 2 读不到文件。
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# 直接依赖判据库，不经 `eval_answer_score` —— 审计脚本是「批次面的另一个消费者」，
# 从另一个脚本 import 是反向依赖（脚本 A 依赖脚本 B 的内部工具）。
from evaluators import banned_words, evaluators_read_jsonl, score_answer

read_jsonl = evaluators_read_jsonl

DATASET = r"E:\_AI\Workspaces\Datasets\seeds\question-v1"
RESULT_DIR = os.path.join(ROOT, "logs", "probe")


def _norm(text):
    """去标点空格后的规范形：跨题重复才看得清（同一个意思换个标点不算重复）。"""
    return re.sub(r"[\s，。！？、…～~,.!?;；:：\"'“”‘’（）()【】\[\]]", "", text or "")


def audit(teacher):
    qpath = os.path.join(DATASET, "questions.jsonl")
    apath = os.path.join(DATASET, "answers", "{}.jsonl".format(teacher))
    if not (os.path.isfile(qpath) and os.path.isfile(apath)):
        return None

    # Validate the canonical lexicon even when there are no answers to score.
    banned_words()
    questions = {r["id"]: r for r in read_jsonl(qpath) if not r.get("_head")}
    answers = [r for r in read_jsonl(apath) if not r.get("_head")]

    rows, seen = [], {}
    for a in answers:
        q = questions.get(a.get("id"), {})
        sc = score_answer(a.get("a", ""))
        key = hashlib.md5(_norm(a.get("a")).encode("utf-8")).hexdigest()[:10]
        seen.setdefault(key, []).append(a)
        rows.append(
            {
                "id": a.get("id"),
                "q": q.get("q", a.get("q", "")),
                "a": a.get("a", ""),
                "role": q.get("role", "train"),
                "aid": a.get("aid"),
                "dup_key": key,
                "score": sc,
            }
        )

    # 跨题重复：不同题号给出逐字相同的答案 = 模板化/串题，得人看
    dup_groups = []
    for key, items in seen.items():
        qids = {x.get("id") for x in items}
        if len(qids) > 1:
            dup_groups.append(
                {
                    "dup_key": key,
                    "n": len(items),
                    "ids": sorted(qids),
                    "sample": items[0].get("a", "")[:50],
                }
            )

    flagged = []
    for r in rows:
        sc = r["score"]
        why = []
        if sc["a_hits"]:
            why.append("破功:" + "/".join(sc["a_hits"]))
        if not sc["b1_pass"]:
            why.append("超长%d字" % sc["chars"])
        if not sc["b2_pass"]:
            why.append("圆括号")
        if sc["empty"]:
            why.append("空答案")
        if sc["short"]:
            why.append("偏短%d字" % sc["chars"])
        if sc["space_break"]:
            why.append("空格断句")
        if r["dup_key"] in {g["dup_key"] for g in dup_groups}:
            why.append("跨题重复")
        if why:
            flagged.append({**r, "why": why})

    covered = len({r["id"] for r in rows})
    summary = {
        "teacher": teacher,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "answers": len(rows),
        "questions_covered": covered,
        "questions_total": len(questions),
        "missing_questions": sorted(set(questions) - {r["id"] for r in rows}),
        "hard_fail": sum(1 for r in rows if not r["score"]["passed"]),
        "a_hits": sum(1 for r in rows if r["score"]["a_hits"]),
        "long": sum(1 for r in rows if not r["score"]["b1_pass"]),
        "paren": sum(1 for r in rows if not r["score"]["b2_pass"]),
        "empty": sum(1 for r in rows if r["score"]["empty"]),
        "short": sum(1 for r in rows if r["score"]["short"]),
        "space_break": sum(1 for r in rows if r["score"]["space_break"]),
        "c10_rate": round(
            sum(1 for r in rows if r["score"]["c10"]["ok"]) / max(1, len(rows)), 3
        ),
        "chars_median": (
            sorted(r["score"]["chars"] for r in rows)[len(rows) // 2] if rows else 0
        ),
        "dup_groups": dup_groups,
        "flagged": len(flagged),
    }
    return summary, flagged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="qwen3.6-35b-a3b")
    ap.add_argument("--all", action="store_true", help="answers/ 下每本都查")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    teachers = [args.teacher]
    if args.all:
        adir = os.path.join(DATASET, "answers")
        teachers = [
            os.path.splitext(f)[0]
            for f in sorted(os.listdir(adir))
            if f.endswith(".jsonl")
        ]

    os.makedirs(RESULT_DIR, exist_ok=True)
    outs, bad = [], 0
    for t in teachers:
        got = audit(t)
        if not got:
            print("读不到：{}".format(t))
            bad += 1
            continue
        s, flagged = got
        print(
            "== %s：%d 条答案，覆盖 %d/%d 题"
            % (t, s["answers"], s["questions_covered"], s["questions_total"])
        )
        print(
            "   硬门槛失败 %d（破功 %d / 超长 %d / 圆括号 %d / 空 %d）｜偏短 %d｜空格断句 %d"
            % (
                s["hard_fail"],
                s["a_hits"],
                s["long"],
                s["paren"],
                s["empty"],
                s["short"],
                s["space_break"],
            )
        )
        print(
            "   字数中位 %d｜C10 符合 %.0f%%｜跨题重复组 %d｜可疑 %d 条需人看"
            % (
                s["chars_median"],
                s["c10_rate"] * 100,
                len(s["dup_groups"]),
                s["flagged"],
            )
        )
        if s["missing_questions"]:
            print(
                "   没有答案的题 %d 条：%s"
                % (len(s["missing_questions"]), " ".join(s["missing_questions"][:6]))
            )
        for f in flagged[:12]:
            print(
                "   - %-6s %-22s %s"
                % (f["id"][:6], (f["q"] or "")[:20], "，".join(f["why"]))
            )
        if len(flagged) > 12:
            print("   …… 另有 %d 条，见结果文件" % (len(flagged) - 12))

        out = os.path.join(
            RESULT_DIR,
            "teacher_audit_{}_{}.json".format(t, time.strftime("%Y%m%d_%H%M%S")),
        )
        with open(out, "w", encoding="utf-8") as f:
            json.dump(
                {**s, "banned": banned_words()[0], "detail": flagged},
                f,
                ensure_ascii=False,
                indent=1,
            )
        print("   结果：" + out)
        outs.append(out)
        bad += 1 if s["flagged"] else 0

    if args.json:
        print(json.dumps({"flagged": bad}, ensure_ascii=False))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())

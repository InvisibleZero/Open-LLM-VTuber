"""M4: ordinary-load danmaku queue admission, not eventual playback."""

import json
import os
import sys
from pathlib import Path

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


def _read(path):
    rows = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf8").splitlines()
        if line.strip()
    ]
    return [row for row in rows if "_head" not in row]


def evaluate(bridge, development, holdout):
    from scripts.eval_decisions import dataset_id, interaction_report

    def decide(text):
        payload = {"kind": "danmaku", "text": normalize(text)}
        payload["prio"] = bridge._classify_priority(payload)
        drop = bridge._should_drop(payload, "normal")
        if type(drop) is not bool:
            raise ValueError("无效入队决策")
        return not drop

    def score(rows):
        return interaction_report(
            rows, decide, target="live_bridge:danmaku:normal", dataset=dataset_id(rows)
        )

    dev = score(development)
    report = score(holdout)
    train, test = dev["value"], report["value"]
    return {
        "train": train,
        "holdout": test,
        "gap": max(0.0, train - test),
        "report": report,
        "development": dev,
    }


def main():
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    sys.path.insert(0, ROOT)
    from scripts.live_bridge import LiveBridge

    bridge = LiveBridge(room_ids=[], test_mode=True, character_name="沈清寒")
    result = evaluate(bridge, _read(OLD), _read(VERIFY))
    print(result["report"]["summary"])
    print(
        f"开发集 {result['train']:.2f}%；留出集 {result['holdout']:.2f}%；泛化退化 {result['gap']:.2f} 个百分点"
    )
    if args.json:
        print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

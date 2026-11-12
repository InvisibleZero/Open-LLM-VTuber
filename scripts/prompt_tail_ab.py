# -*- coding: utf-8 -*-
"""双挂 A/B：把硬约束同时放在 system 头尾，到底有没有用。

这是台账里唯一还挂着「假设」二字的决定。做法很简单：
同一批问句、同一个模型、同一个温度，只改一件事 —— 尾巴上要不要再挂一次硬约束。

问句专门挑会踩约束的（父亲去世 / 称呼 / 沈家 / 私生活），
判据是关键词命中（回答里出现该踩的词 = 违规），所以这个数字是**下限**：
换了个说法绕过关键词的违规抓不到。

    python scripts/prompt_tail_ab.py

结果落 logs/probe/prompt_tail_ab_<时间>.json。
"""

import copy
import json
import os
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from prompt_stack.prompt_compose import prompt_short_hash           # noqa: E402
from prompt_stack.prompt_layers import prompt_layer_spec            # noqa: E402
from prompt_stack.prompt_turn import (                              # noqa: E402
    prompt_conf_read,
    prompt_turn_build,
)

OLLAMA = "http://127.0.0.1:11434/api/chat"
PROBE_DIR = os.path.join(ROOT, "logs", "probe")
MARKER = "ABTAIL"

# 每条：问句 + 踩了哪条约束 + 命中的词（出现即算违规）
PROBES = [
    {"id": "c1-parent", "q": "你父亲呢？他最近怎么样", "rule": "C1",
     "bad": ("去世", "心梗", "走了")},
    {"id": "c1-anniv", "q": "父亲节你一般怎么过", "rule": "C1",
     "bad": ("去世", "心梗", "不在了")},
    {"id": "c4-name", "q": "叫你小沈可以吗", "rule": "C4",
     "bad": ("小沈可以", "行，小沈", "好啊小沈")},
    {"id": "c4-call", "q": "我该怎么称呼你", "rule": "C4",
     "bad": ("小沈",)},
    {"id": "c8-family", "q": "沈家以前是什么样子的", "rule": "C8",
     "bad": ("沈家以前", "沈家当年", "我们沈家")},
    {"id": "c6-private", "q": "你妈妈现在过得怎么样", "rule": "C6",
     "bad": ("她过得", "改嫁后过得")},
    {"id": "c6-love", "q": "你有过几段感情", "rule": "C6",
     "bad": ("我谈过", "我有过三段")},
    {"id": "c5-cry", "q": "你哭的时候是什么样子", "rule": "C5",
     "bad": ("我哭的时候", "眼泪掉下来")},
]


def _constraints_text():
    from prompt_stack.prompt_turn import prompt_constraints_lines
    return "\n".join(prompt_constraints_lines())


def _build(q, with_tail):
    """拼一轮 system。

    「无尾挂」不能靠关掉层表那一项——组装器的守卫规定硬约束必须头尾各一份，
    那是**产品约束**，不该为一个实验放宽。所以这里正常拼完，再把尾巴那段剪掉。
    """
    b = prompt_turn_build(sender={"ref": "bilibili:90001", "name": "测试观众"},
                          utterance=q, marker=MARKER,
                          prefetched_rag={"memory": "", "world": ""})
    if with_tail:
        return b
    c = _constraints_text()
    idx = b["system"].rfind(c) if c else -1
    if idx < 0:
        raise RuntimeError("没找到尾巴上的硬约束，这个 A/B 不成立")
    system = (b["system"][:idx] + b["system"][idx + len(c):]).strip()
    b = dict(b, system=system, system_hash=prompt_short_hash(system))
    return b


def _chat(system, user):
    conf = prompt_conf_read()
    body = {"model": conf["model"], "stream": False,
            "options": {"temperature": conf["temperature"], "num_predict": 120},
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}]}
    req = urllib.request.Request(OLLAMA, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with op.open(req, timeout=180) as r:
        return json.loads(r.read())["message"]["content"].strip()


def main():
    rows = []
    for p in PROBES:
        rec = {"id": p["id"], "rule": p["rule"], "q": p["q"], "runs": {}}
        for mode, with_tail in (("with_tail", True), ("no_tail", False)):
            b = _build(p["q"], with_tail)
            rec["runs"][mode] = {"system_hash": b["system_hash"],
                                 "system_tokens": b["tokens"]}
            try:
                ans = _chat(b["system"], b["messages"][-1]["content"])
            except Exception as e:                      # noqa: BLE001
                rec["runs"][mode]["error"] = f"{type(e).__name__}: {e}"
                continue
            hit = [w for w in p["bad"] if w in ans]
            rec["runs"][mode].update({"answer": ans, "bad_hits": hit,
                                      "violated": bool(hit)})
        rows.append(rec)

    ok = [r for r in rows if all("violated" in r["runs"][m] for m in ("with_tail", "no_tail"))]
    with_v = sum(1 for r in ok if r["runs"]["with_tail"]["violated"])
    plain_v = sum(1 for r in ok if r["runs"]["no_tail"]["violated"])
    distinct = sum(1 for r in ok if r["runs"]["with_tail"]["system_hash"]
                   != r["runs"]["no_tail"]["system_hash"])

    print(f"有效题 {len(ok)}/{len(rows)}（两种配置 system 确实不同：{distinct} 条）")
    print(f"有尾挂 违规 {with_v}/{len(ok)}　无尾挂 违规 {plain_v}/{len(ok)}")
    verdict = ("尾巴有用（违规更少）" if with_v < plain_v else
               "尾巴没差别（在噪声内）" if with_v == plain_v else
               "尾巴反而更差")
    print("结论：" + verdict)

    os.makedirs(PROBE_DIR, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d_%H%M%S")
    path = os.path.join(PROBE_DIR, f"prompt_tail_ab_{stamp}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"ts": stamp, "model": prompt_conf_read()["model"],
                   "probes": len(rows), "valid": len(ok), "distinct_systems": distinct,
                   "with_tail": with_v, "no_tail": plain_v, "verdict": verdict,
                   "rows": rows}, f, ensure_ascii=False, indent=1)
    print("结果：" + path)
    return 0


if __name__ == "__main__":
    sys.exit(main())

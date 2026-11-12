# -*- coding: utf-8 -*-
"""只读层清单：把当前提示词分层表打印出来，顺便说明每层的来源和预算。

用途有两个：
1. 数据层的验收物 —— 「现在到底有几层、谁管、多少预算」要能一眼看到；
2. 以后改层表之后的自查 —— 先看这张表，再去看线上快照。

不加载模型、不连接数据库、不读 conf 之外的东西，随便跑。

    python scripts/prompt_layer_report.py
    python scripts/prompt_layer_report.py --json
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# 控制台默认不是 UTF-8，中文会变成乱码；写死输出编码，重定向到文件也一样。
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from prompt_stack import (                       # noqa: E402
    prompt_layer_budget_total,
    prompt_layer_spec,
    prompt_layer_source_check,
    live_program_current,
    live_program_lib,
)

_POS_LABEL = {
    "head": "system 头",
    "body": "system 中段",
    "tail": "system 尾",
    "messages": "对话消息",
    "user": "用户消息",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true", help="输出 JSON（给脚本读）")
    args = ap.parse_args()

    # strict_sources=False：这里是一条检查命令，缺文件要**报出来**，而不是自己炸掉
    spec = prompt_layer_spec(strict_sources=False)
    issues = prompt_layer_source_check(spec)
    lib = live_program_lib()
    current = live_program_current()

    if args.json:
        print(json.dumps({
            "layers": spec["layers"],
            "budget_total": prompt_layer_budget_total(spec),
            "budget_cap": spec["total_budget_tokens"],
            "source_issues": issues,
            "programs": [x.get("id") for x in lib["items"]],
            "program_current": current,
        }, ensure_ascii=False, indent=1))
        return 0

    print(f"层数 {len(spec['layers'])}　预算合计 {prompt_layer_budget_total(spec)}"
          f" / 上限 {spec['total_budget_tokens']}（双挂按渲染次数计）\n")
    head = f"{'层':<12}{'叫什么':<8}{'放在哪':<12}{'次序':<5}{'预算':<9}{'冲突':<5}{'先砍':<5}{'双挂'}"
    print(head)
    print("-" * 62)
    for x in sorted(spec["layers"],
                    key=lambda y: (list(_POS_LABEL).index(y["render_position"]),
                                   y["render_order"])):
        trim = "不裁" if x["trim_order"] is None else str(x["trim_order"])
        twice = "是" if x["render_again_at_tail"] else ""
        print(f"{x['id']:<12}{x['label']:<8}{_POS_LABEL[x['render_position']]:<12}"
              f"{x['render_order']:<5}{str(x['budget']) + x['budget_unit']:<9}"
              f"{x['conflict_rank']:<5}{trim:<5}{twice}")

    print(f"\n企划库：{[x.get('id') for x in lib['items']]}")
    print(f"当前企划：{current['id']}（{current['label']}，来源 {current['source']}，"
          f"检索策略 {current['rag_policy']}）")
    if issues:
        print("\n来源检查没通过：")
        for x in issues:
            print("  -", x)
    else:
        print("\n来源检查：全部找得到")
    return 0


if __name__ == "__main__":
    sys.exit(main())

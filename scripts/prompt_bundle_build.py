"""出包：把当前原件冻成一个 bundle。

出包本身**不做回归**——出来的包是「未验包」，要跑
`scripts/prompt_bundle_regression.py` 通过后才拿到通行证、才能上线。
这个顺序是故意的：先冻住再验，验的就是要上线的那一份。

    python scripts/prompt_bundle_build.py --note "改了 C4 称呼"
"""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from prompt_stack.prompt_bundle import (  # noqa: E402
    prompt_bundle_build,
    prompt_bundle_drift,
    prompt_bundle_list,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--note", default="", help="这次改了什么，给未来的自己看")
    ap.add_argument(
        "--persona", default="", help="用哪份角色存档出包（默认：上播档案引用的那份）"
    )
    args = ap.parse_args()

    # 人设从**角色存档**读，不读 conf：走 conf 会冻进上播那一刻的旧正文。
    from panel import persona_for_bundle

    try:
        persona = persona_for_bundle(args.persona)
    except ValueError as e:
        print(f"出包失败：{e}")
        return 1
    print(f"人设来源：{persona['name']}（{len(persona['text'])} 字）")

    before = prompt_bundle_list()
    bundle = prompt_bundle_build(
        note=args.note, persona_text=persona["text"], persona_from=persona["name"]
    )
    print(f"已出包：{bundle['bundle_id']}")
    print(
        f"  指纹 {bundle['fingerprint']}　层 {len(bundle['layers']['layers'])}"
        f"　预算 {bundle['budget_total']}"
    )
    print(f"  参数 {bundle['params']}")
    print("  状态：未验包（回归未跑，不能上线）")
    print(
        "\n下一步：留存出包结果；项目已接入 CA，按 AGENTS.md 引导处理；"
        "完整 Eval 未配置，出包不代表验收或允许上线；本脚本不自动运行评估"
    )

    if before:
        drift = [
            x for x in prompt_bundle_drift() if x["bundle_id"] != bundle["bundle_id"]
        ]
        if drift:
            print(
                "\n注意：这些旧包的原件已经变了（不会自动生效，上线前确认要不要重出）："
            )
            for x in drift:
                print(f"  {x['bundle_id']}  变了：{', '.join(x['changed'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

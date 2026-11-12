# -*- coding: utf-8 -*-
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

from prompt_stack.prompt_bundle import (                     # noqa: E402
    prompt_bundle_build,
    prompt_bundle_drift,
    prompt_bundle_list,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--note", default="", help="这次改了什么，给未来的自己看")
    args = ap.parse_args()

    before = prompt_bundle_list()
    bundle = prompt_bundle_build(note=args.note)
    print(f"已出包：{bundle['bundle_id']}")
    print(f"  指纹 {bundle['fingerprint']}　层 {len(bundle['layers']['layers'])}"
          f"　预算 {bundle['budget_total']}")
    print(f"  参数 {bundle['params']}")
    print(f"  状态：未验包（回归未跑，不能上线）")
    print(f"\n下一步：python scripts/prompt_bundle_regression.py --bundle {bundle['bundle_id']}")

    if before:
        drift = [x for x in prompt_bundle_drift() if x["bundle_id"] != bundle["bundle_id"]]
        if drift:
            print("\n注意：这些旧包的原件已经变了（不会自动生效，上线前确认要不要重出）：")
            for x in drift:
                print(f"  {x['bundle_id']}  变了：{', '.join(x['changed'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# -*- coding: utf-8 -*-
"""表现层 smoke：只读分层视图 + 企划热切换 + 界面挂上了没有。

不启动控制台、不连模型：直接调用 panel.py 里那两个处理函数（也就是 HTTP 背后那段），
再检查 panel.html 里有没有对应的卡片与接口调用。

    python scripts/prompt_stack_smoke.py

通过标准（三项全过）：
1. 分层视图能读出 8 层、预算不超上限、来源检查 0 条不过；
2. 切企划后 system 指纹变化，切回后复原；
3. 界面里有卡片节点和三个接口路径 —— 否则后端能读、页面上看不见。
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from prompt_stack import live_program_current, live_program_set   # noqa: E402


def main():
    from panel import (prompt_layers_view, prompt_program_switch,       # noqa: WPS433
                       prompt_program_view)

    fails = []

    # 1) 分层视图
    layers = prompt_layers_view()
    print(f"层表：{len(layers['layers'])} 层，预算 {layers['budget_total']} / {layers['cap']}")
    if len(layers["layers"]) != 8:
        fails.append(f"层数不是 8：{len(layers['layers'])}")
    if layers["budget_total"] > layers["cap"]:
        fails.append("预算超上限")
    if layers["issues"]:
        fails.append(f"来源检查不过：{layers['issues']}")

    # 2) 企划热切换（切完一定切回去，别把正在播的那一局留在游戏局）
    original = live_program_current()["id"]
    before = prompt_program_view()
    print(f"当前企划：{original}，指纹 {before['probe_hash']}")
    try:
        r = prompt_program_switch({"id": "game"})
        if not r["changed"]:
            fails.append("切到 game 后 system 指纹没变（企划层可能没进 prompt）")
        mid = prompt_program_view()
        if mid["current"]["id"] != "game":
            fails.append("切完读回来不是 game")
    finally:
        prompt_program_switch({"id": original})
    after = prompt_program_view()
    if after["probe_hash"] != before["probe_hash"]:
        fails.append("切回原企划后指纹没复原")
    print(f"切换往返：{before['probe_hash']} → {mid['probe_hash']} → {after['probe_hash']}")

    # 3) 界面挂载
    html = open(os.path.join(ROOT, "panel.html"), encoding="utf-8").read()
    for needle in ("promptLayerList", "/api/prompt/layers", "/api/prompt/program/set"):
        if needle not in html:
            fails.append(f"界面里找不到 {needle}")

    # 4) 出包分发：出包 → 未验 → 不许上线
    # **出到临时目录**：smoke 每跑一次就往 prompt_bundles/ 塞一个未验包的话，
    # 真环境的包列表会被垃圾淹没。
    import tempfile
    from panel import (prompt_bundle_activate_view, prompt_bundle_build_view,   # noqa: WPS433
                       prompt_bundle_view)
    import prompt_stack.prompt_bundle as pb_mod
    tmp_root = os.path.join(ROOT, "tests", ".tmp")
    os.makedirs(tmp_root, exist_ok=True)
    tmp_bundles = tempfile.mkdtemp(prefix="smoke_bundles_", dir=tmp_root)
    view = prompt_bundle_view()
    print(f"出包：已有 {len(view['items'])} 个包，本场用 "
          f"{view['active']['bundle_id'] if view['active'] else '（无，读原件）'}")
    old_dir = pb_mod.BUNDLE_DIR
    pb_mod.BUNDLE_DIR = tmp_bundles
    try:
        built = prompt_bundle_build_view({"note": "smoke 出的包"})
        if not built.get("ok") or not built.get("bundle_id"):
            fails.append("出包失败")
        else:
            print(f"刚出包：{built['bundle_id']} 指纹 {built['fingerprint']}（未验，出在临时目录）")
            act = prompt_bundle_activate_view({"id": built["bundle_id"]})
            if act.get("ok"):
                fails.append("未验包居然能上线 —— 通行证没起作用")
            else:
                print(f"未验包上线被拒：{str(act.get('msg'))[:40]}…")
    finally:
        pb_mod.BUNDLE_DIR = old_dir
        import shutil
        shutil.rmtree(tmp_bundles, ignore_errors=True)
    if "promptBundleStat" not in html or "/api/prompt/bundle/build" not in html:
        fails.append("界面里找不到出包卡片")

    if fails:
        print("\nFAIL")
        for x in fails:
            print("  -", x)
        return 1
    print("\nPASS：分层视图可读、企划热切换可逆、界面已挂载、出包/上线门槛成立")
    return 0


if __name__ == "__main__":
    sys.exit(main())

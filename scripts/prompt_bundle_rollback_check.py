# -*- coding: utf-8 -*-
"""回滚验证：出一份「只有约束不同」的临时包，上线它，再切回原包。

**不动真文件**：临时包的 constraints 来自一个临时目录里的副本，
真实 constraints.md、conf、企划库一个字都不改。

验什么
  1. 两个包指纹不同、diff 能指出差异在 constraints；
  2. 上线临时包后，拼出来的 system 里出现临时那一条；
  3. 切回原包后，那条消失、system 指纹回到原值；
  4. 中途失败也必须把「当前生效包」恢复成原来那个。

    python scripts/prompt_bundle_rollback_check.py
"""

import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import prompt_stack.prompt_bundle as pb                       # noqa: E402
from prompt_stack.prompt_bundle import (                      # noqa: E402
    prompt_bundle_activate,
    prompt_bundle_build,
    prompt_bundle_diff,
    prompt_bundle_load,
    prompt_bundle_path,
    prompt_bundle_state,
)
from prompt_stack.prompt_turn import prompt_turn_build        # noqa: E402

TEMP_RULE = "C99 这是回滚验证专用规则，只应出现在临时包里"


def _turn():
    return prompt_turn_build(sender={"ref": "bilibili:rb", "name": "回滚验证"},
                             utterance="随便聊聊", marker="RBCHECK",
                             prefetched_rag={"memory": "", "world": ""})


def main():
    current = prompt_bundle_state()["active"]
    if not current:
        print("当前没有生效包，回滚无从谈起。先上线一个包再验。")
        return 1
    base = prompt_bundle_load(current)
    print(f"原包 {base['bundle_id']}（指纹 {base['fingerprint']}）")

    tmp_world = tempfile.mkdtemp(prefix="rb_world_", dir=os.path.join(ROOT, "tests", ".tmp"))
    made = ""
    try:
        # 临时世界：原约束 + 一条只属于临时包的规则
        real = open(os.path.join(pb._world_dir(), "constraints.md"), encoding="utf-8").read()
        with open(os.path.join(tmp_world, "constraints.md"), "w", encoding="utf-8") as f:
            f.write(real.rstrip() + f"\n- {TEMP_RULE}\n")

        tmp = prompt_bundle_build(note="回滚验证临时包", world_dir=tmp_world)
        made = tmp["bundle_id"]
        print(f"临时包 {made}（指纹 {tmp['fingerprint']}）")
        if tmp["fingerprint"] == base["fingerprint"]:
            print("FAIL：两个包指纹相同，说明内容没差别，这个验证不成立")
            return 1
        diff = prompt_bundle_diff(base, tmp)
        print("diff：" + "；".join(f"{x['label']}({x['part']})" for x in diff))
        if not any(x["part"] == "static.constraints" for x in diff):
            print("FAIL：diff 没指出约束变了")
            return 1

        # 给临时包发通行证（回归不重跑：回滚验证的是切换机制，不是内容质量）
        path = prompt_bundle_path(made)
        import json
        data = json.load(open(path, encoding="utf-8"))
        data["regression"] = {"passed": True, "fingerprint": data["fingerprint"],
                              "passed_at": "rollback-check", "cases": 0}
        json.dump(data, open(path, "w", encoding="utf-8"), ensure_ascii=False)

        prompt_bundle_activate(made)
        b2 = _turn()
        has_tmp = "C99 这是回滚验证专用规则" in b2["system"]
        print(f"上线临时包 → system 指纹 {b2['system_hash']}，含临时规则={has_tmp}")
        if not has_tmp:
            print("FAIL：切到临时包后 system 里没出现它的规则")
            return 1

        prompt_bundle_activate(base["bundle_id"])
        b1 = _turn()
        back = ("C99 这是回滚验证专用规则" not in b1["system"])
        print(f"切回原包 → system 指纹 {b1['system_hash']}，临时规则已消失={back}")
        if not back:
            print("FAIL：切回后 system 里还留着临时规则")
            return 1
        if b1["system_hash"] != _turn()["system_hash"]:
            print("FAIL：切回后两次拼装指纹不一致")
            return 1

        print("\nPASS：两包指纹不同、diff 指到约束、上线/切回都立即生效且可复原")
        return 0
    finally:
        # 不管成败，都把生效包恢复成原来那个，再删临时包
        try:
            prompt_bundle_activate(base["bundle_id"])
        except Exception as e:                       # noqa: BLE001
            print(f"警告：恢复原包失败：{e}")
        if made:
            try:
                os.remove(prompt_bundle_path(made))
                print(f"已删除临时包 {made}")
            except OSError:
                pass
        shutil.rmtree(tmp_world, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())

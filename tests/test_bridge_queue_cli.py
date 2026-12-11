# -*- coding: utf-8 -*-
"""坑 3（排队调度）进全套：43 项逻辑检查用子进程跑。

## 为什么用子进程而不是直接 import

`tests/bridge_queue_check.py` 是 standalone 脚本（顶层 `sys.exit`），
直接 import 会在 pytest 收集阶段就把进程退掉 —— 全套测试会静默少掉一整个文件。
子进程跑还能顺便验「这个脚本自己能不能跑起来」（它就是给人手跑的那条命令）。

## 判什么

43 项覆盖四档优先级的判定与插入位置、溢出时的清理顺序、过期移出的边界、
空队列 worker 存活。**不碰 ws、不碰抽词、不碰模型** —— 所以它不属于 57 秒门禁
（门禁管的是「模型这一版退没退化」，排队是纯逻辑，改坏了单测当场红）。
"""

import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "tests", "bridge_queue_check.py")


def test_bridge_queue_43():
    p = subprocess.run([sys.executable, SCRIPT],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=180)
    out = (p.stdout or "") + (p.stderr or "")
    assert p.returncode == 0, "队列逻辑检查失败：\n" + out[-4000:]
    # 只断言退出码不够 —— 脚本 43 项里若有一项 FAIL，退出码也是 1，
    # 但哪天有人把 FAIL 计数改成不返回码，这条断言仍然守着。
    assert "FAIL 0" in out, "队列检查没跑完或计数异常：\n" + out[-2000:]

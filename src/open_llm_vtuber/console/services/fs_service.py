# -*- coding: utf-8 -*-
"""文件读写基建：备份、原子写、UTF-8 读、最近 adapter 查找。

从 panel.py 的工具函数域抽出，刻意不依赖 panel / panel_events：
- 备份时间、目录列举 / 判定 / mtime、原子写前的备份动作都由调用方注入；
- 本模块只操作调用方给的路径，不 import 面板代码，不读真实配置。

关键行为（与旧 panel 逐字一致，勿改）：
- ``backup`` 目标不存在返回 None；命名 ``<path>.bak.<YYYYmmdd_HHMMSS>``；
  只保留最近 ``keep`` 个，删除失败静默忽略；
- ``atomic_write`` 先写 ``path + ".tmp"``，调用注入的 backup，再 ``os.replace``；
  编码固定 UTF-8、换行固定 ``\\n``，不额外清理 .tmp；
- ``read_text`` 用 ``errors="replace"``，坏字节变替换符；
- ``latest_adapter`` 只认目录，取 mtime 最大的名字；目录缺失或为空返回 None。
"""

import os
import shutil
import time


def backup(path, keep=10, *, now=time.strftime):
    if not os.path.exists(path):
        return None
    stamp = now("%Y%m%d_%H%M%S")
    dst = f"{path}.bak.{stamp}"
    shutil.copy2(path, dst)
    # 只保留最近 keep 个
    folder = os.path.dirname(path)
    name = os.path.basename(path)
    olds = sorted([f for f in os.listdir(folder) if f.startswith(name + ".bak.")])
    for f in olds[:-keep]:
        try:
            os.remove(os.path.join(folder, f))
        except OSError:
            pass
    return dst


def atomic_write(path, text, *, backup):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    backup(path)
    os.replace(tmp, path)


def read_text(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def latest_adapter(adapter_dir, *, listdir=os.listdir, isdir=os.path.isdir,
                   getmtime=os.path.getmtime):
    """ADAPTER_DIR 下最近改过的那份 adapter 名，给旧手动流水线兜底用。"""
    try:
        ds = [d for d in listdir(adapter_dir)
              if isdir(os.path.join(adapter_dir, d))]
    except Exception:
        return None
    if not ds:
        return None
    return max(ds, key=lambda d: getmtime(os.path.join(adapter_dir, d)))

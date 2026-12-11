# -*- coding: utf-8 -*-
"""panel 的三个 JSON 读写辅助函数。

从 panel.py 抽出，刻意不依赖 panel / panel_events：

- 严格读取只接受「顶层是 dict 且 items 是 list」的存档库；
- 宽松读取接受任意 JSON 结构（meta.json / model_dict.json / model_meta.json）；
- 原子写先写 ``.tmp`` 再 ``os.replace``，UTF-8、不转义中文、缩进 1。

严格读取在异常时写 error 日志，日志函数由调用方通过 ``log`` 回调注入
（panel 传自己的 ``log``），服务本身不 import panel、不启动服务、
不读写真实配置或模型文件。

关键行为与旧 panel 逐字一致，勿改：
- 缺文件 / 结构不合规一律原样返回 fallback，不写日志；
- 只有真正读取或解析抛异常时才写一条 ``("...读取失败，按空库处理：...", "error")``；
- 宽松读取失败时 ``default is None`` 返回 ``{}``，否则原样返回 ``default``；
- 写失败时 ``.tmp`` 的去留与旧实现一致（不额外清理）。
"""

import json
import os


def read_json(path, fallback, log):
    """严格读取带 ``items`` 的存档库；失败时返回 ``fallback``。

    ``log`` 是 ``log(text, tag)`` 形式的回调，异常时以 ``tag="error"`` 记录一条，
    消息格式与旧 panel 完全一致。
    """
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and isinstance(data.get("items"), list):
                return data
        except Exception as e:
            log(f"{os.path.basename(path)} 读取失败，按空库处理：{e}", "error")
    return fallback


def read_json_loose(path, default=None):
    """读任意结构的 JSON；失败时返回 ``default``（``None`` 时返回 ``{}``）。"""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {} if default is None else default


def write_json(path, data):
    """原子写 JSON：先写 ``path + ".tmp"``，再 ``os.replace`` 覆盖目标。"""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)

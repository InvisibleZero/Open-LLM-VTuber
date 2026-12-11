# -*- coding: utf-8 -*-
"""面板日志：结构化条目与按行展开。

从 panel.py 的日志域抽出，刻意不依赖 panel / panel_events：

- ``LOG`` / ``LOG_LOCK`` / ``_log_seq`` 由调用方持有并注入，服务不自己建全局；
- ``log_block`` 的逐行输出走调用方注入的 ``log``，所以 panel.log 被替换后，
  块日志也跟着走替换后的实现；
- 时间格式仍由调用方注入 ``clock``（panel 传 ``time.strftime``），
  服务本身不读系统时间以外的状态。

关键行为（与旧 panel 逐字一致，勿改）：
- 条目固定四字段 ``i / t / tag / s``，``i`` 在线程锁内自增；
- ``s`` 只去掉行尾换行（``rstrip("\\n")``），其它空白原样保留；
- 返回值就是写进 ``s`` 的那一行。
"""

import time


def log(text, tag="panel", *, store, lock, seq, clock=time.strftime):
    """追加一条日志；``seq`` 是单元素列表，调用方持有序号。"""
    line = str(text).rstrip("\n")
    with lock:
        seq[0] += 1
        store.append({"i": seq[0], "t": clock("%H:%M:%S"),
                      "tag": tag, "s": line})
    return line


def log_block(text, tag="panel", *, log):
    """把一个多行文本按行交给调用方的 ``log``。"""
    for ln in str(text).splitlines():
        log(ln, tag)

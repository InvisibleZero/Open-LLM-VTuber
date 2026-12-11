# -*- coding: utf-8 -*-
"""模型列表与模型元数据的工具函数。

从 panel.py 的模型域抽出，刻意不依赖 panel / panel_events：
- 名字判定 / 列表过滤是纯字符串处理，不碰文件系统；
- 元数据读写只收发路径与读写回调，不自己拼路径、不启动服务、不读写真实模型。

关键行为（与旧 panel 逐字一致，勿改）：
- 训练产物前缀是 ("lora_",)，判定大小写不敏感；
- None / 空串一律视为原型；
- proto_flags 返回原列表元素（保持输入顺序），不是布尔掩码，也不修改入参；
- 模型元数据的顶层是「模型名 → 出处」的扁平映射，没有 items 字段，只能走
  宽松读取；解析失败 / 顶层不是 dict 一律回退空字典；
- 写是「读回 → 塞一条 → 建目录 → 原子写 → 返回映射」，mkdir 失败照样抛出。
"""

import os

TRAINED_PREFIX = ("lora_",)


def is_proto(name, prefix=None):
    """True 表示原型（非训练产物）：名字不以 lora_ 开头，或名字缺失。

    ``prefix`` 可注入训练产物前缀；缺省时按模块级 ``TRAINED_PREFIX``（调用时读取），
    保持默认行为不变。
    """
    trained_prefix = TRAINED_PREFIX if prefix is None else prefix
    return not (name or "").lower().startswith(trained_prefix)


def proto_flags(models, predicate=None):
    """过滤出原型模型列表，保持输入顺序。

    ``predicate`` 可注入判定回调；缺省时按模块级 ``is_proto``（调用时读取），
    保持默认行为不变。
    """
    judge = is_proto if predicate is None else predicate
    return [m for m in models if judge(m)]


def model_meta_read(path, read_json):
    """读模型元数据（模型「出生证明」：teacher、数据条数、训练时间）。

    ``read_json`` 必须是宽松读取（旧 panel 的 ``_read_json_loose`` 语义）：这份文件的
    顶层就是「模型名 → 出处」的扁平映射，没有 items 字段，走要求 items 的严格读取
    会被判成空库。解析失败或顶层不是 dict 时回退空字典。
    """
    data = read_json(path, {})
    return data if isinstance(data, dict) else {}


def model_meta_write(path, model, info, read_meta, write_json):
    """写单条模型元数据，保留旧条目并返回写入后的映射。

    ``read_meta`` 是「读回当前映射」的回调（旧 panel 在调用时动态查找
    ``panel.model_meta_read``，替换后仍要生效）；``write_json`` 是原子写回调。
    目录缺失时按原行为自动创建，创建/写入失败原样抛出。
    """
    d = read_meta()
    d[model] = info
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_json(path, d)
    return d

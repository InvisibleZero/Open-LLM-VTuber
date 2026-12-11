# -*- coding: utf-8 -*-
"""训练素材三源的开关配置与目录解析。

从 panel.py 的「训练素材源（三源同构）」段抽出，刻意不依赖 panel / panel_events：

- 开关文件路径、宽松读取、写文件、库列表全部由调用方注入；
- 本模块只拼配置、校验库名、按源返回目录，不读真实素材、不启动任何服务。

关键行为（与旧 panel 逐字一致，勿改）：

- sources_cfg 的开关文件不存在时，才按 seeds_list() 给「训练库」补默认值
  （有库就勾上、库名取第一本），另外两个源保持关闭；
- 只有 body 里出现的源、出现的字段才覆盖，`on` 一律 bool()，`lib` 一律 strip()；
- 保存前先 makedirs 开关文件所在目录，写回后把 source_summary 一并返回；
- source_dir 对 seeds / regression 用 SLUG_RE 校验库名（不合法返回空串），
  corpus / live 各只有一份目录，未知源返回空串。
"""

import os


def sources_cfg(*, cfg_path, read_json_loose, isfile, kinds, seeds_list):
    """哪些源参与训练。开关存盘，刷新页面不丢。"""
    raw = read_json_loose(cfg_path) or {}
    out = {}
    for k in kinds:
        it = raw.get(k) or {}
        out[k] = {"on": bool(it.get("on")), "lib": (it.get("lib") or "").strip()}
    # 头一回打开时给个能用的默认：有库就把训练库勾上，另外两个默认不参与
    if not isfile(cfg_path):
        libs = seeds_list()
        out["seeds"]["lib"] = libs[0]["slug"] if libs else ""
        out["seeds"]["on"] = bool(libs)
    return out


def sources_cfg_save(body, *, cfg_path, current, kinds, makedirs, write_json, summary):
    """把页面传来的开关并进存盘的那份；只动 body 里出现的源与字段。"""
    cur = current()
    for k in kinds:
        if k not in (body or {}):
            continue
        it = body.get(k) or {}
        if "on" in it:
            cur[k]["on"] = bool(it.get("on"))
        if "lib" in it:
            cur[k]["lib"] = (it.get("lib") or "").strip()
    makedirs(os.path.dirname(cfg_path), exist_ok=True)
    write_json(cfg_path, cur)
    return {"ok": True, "msg": "已保存", "sources": summary()}


def source_dir(kind, lib="", *, slug_re, seed_dir, corpus_dir, live_dir):
    """某个源的目录。seeds 要指明是哪一本库，另外两个各只有一份。

    回归测试库（regression）复用训练库目录：回归题物理上就躺在训练库的
    questions.jsonl 里，只是 role=regression，目录完全一样，靠查询层按 role 过滤。
    """
    if kind in ("seeds", "regression"):
        if not slug_re.match(lib or ""):
            return ""
        return os.path.join(seed_dir, lib)
    if kind == "corpus":
        return corpus_dir
    if kind == "live":
        return live_dir
    return ""

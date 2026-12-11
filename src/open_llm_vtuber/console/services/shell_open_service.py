# -*- coding: utf-8 -*-
"""面板的「打开页面 / 目录 / 定位文件」动作。

从 panel.py 的 HTTP 适配段抽出，刻意不依赖 panel / panel_events：
- 语料状态、素材源目录解析、音色文件解析、文件系统、浏览器、Explorer
  子进程全部由调用方注入；
- 本模块只做目录创建与窗口打开，不读真实配置、不启动任何服务。

关键行为（与旧 panel 逐字一致，勿改）：
- 打开服务页固定 http://localhost:12393；
- 语料目录优先 status["dir"]，空值回落 fallback_dir；先建目录再打开；
- 有 os.startfile 用它，没有才回退 webbrowser.open；
- source_open 对 kind / lib 去两端空白，目录为空只回 ok:false、不做任何 IO；
- reveal_voice 命中文件走 explorer /select,<normpath>，未命中建 voices 根再打开；
- 返回键、布尔值与文案逐字保留。
"""

import os

SERVER_URL = "http://localhost:12393"


def open_server_page(*, browser, url=SERVER_URL):
    """在浏览器打开控制台主服务页（12393）。"""
    browser.open(url)
    return {"ok": True, "msg": "已在浏览器打开"}


def _open_dir(directory, *, os_module, browser):
    """建目录并用系统文件管理器打开；没有 startfile 的平台上回退浏览器。"""
    os_module.makedirs(directory, exist_ok=True)
    if hasattr(os_module, "startfile"):
        os_module.startfile(directory)
    else:
        browser.open(directory)


def open_corpus_dir(*, status, fallback_dir, os_module=os, browser):
    """打开真实语料目录；状态里没给目录时用常量兜底。"""
    d = status().get("dir") or fallback_dir
    _open_dir(d, os_module=os_module, browser=browser)
    return {"ok": True, "msg": f"已打开 {d}"}


def open_source_dir(body, *, dir_for, os_module=os, browser):
    """在资源管理器里打开某个素材源的目录（三个源都用这一个入口）。"""
    d = dir_for(((body or {}).get("kind") or "").strip(),
                ((body or {}).get("lib") or "").strip())
    if not d:
        return {"ok": False, "msg": "这个源还没有目录"}
    _open_dir(d, os_module=os_module, browser=browser)
    return {"ok": True, "msg": f"已打开 {d}"}


def reveal_voice(body, *, voice_file, fallback_dir, os_module=os, popen):
    """在资源管理器里定位音色文件；拿不到具体文件时退回 voices 根目录。"""
    p = voice_file((body or {}).get("name") or "")
    if p and os_module.path.isfile(p):
        popen(["explorer", "/select," + os_module.path.normpath(p)])
        return {"ok": True, "msg": f"已定位 {os_module.path.basename(p)}"}
    os_module.makedirs(fallback_dir, exist_ok=True)
    popen(["explorer", os_module.path.normpath(fallback_dir)])
    return {"ok": True, "msg": "没选中具体音色，已打开 voices 目录"}

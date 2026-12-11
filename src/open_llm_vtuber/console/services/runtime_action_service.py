# -*- coding: utf-8 -*-
"""面板的运行时动作：音色池刷新、线上模型重建、Ollama 重启。

从 panel.py 的 HTTP 适配段抽出，刻意不依赖 panel / panel_events：
- 缓存容器、音色列表、配置快照、模型重建与 Ollama 启停全部由调用方注入；
- 本模块只做编排与返回结构组装，不读写真实文件、不启动或停止任何进程。

关键行为（与旧 panel 逐字一致，勿改）：
- pack_cache_reset 原地 update 同一份缓存对象，不替换引用；
- refresh_voice_pool 先失效缓存再 force 刷新，按 source == "pack" 计数；
- rebuild_active_model 读当前配置的 llm.model 再交给重建函数；
- restart_ollama 先 stop 再 start，返回 start 的结果。
"""


def pack_cache_reset(cache):
    """原地清空素材库扫描缓存（保留对象身份，别的模块可能还持有它）。"""
    cache.update({"t": 0.0, "items": []})


def refresh_voice_pool(*, reset_cache, list_voices):
    """手动刷新音色池：先失效 60 秒缓存，再强制重扫并按来源统计。"""
    reset_cache()
    items = list_voices(force=True)
    n_pack = sum(1 for v in items if v["source"] == "pack")
    return {"ok": True,
            "msg": f"音色池已刷新：素材库 {n_pack} 个 + 本地 {len(items) - n_pack} 个"}


def rebuild_active_model(*, state_conf, rebuild_model):
    """按「上线模型」重建 Modelfile 对应模型。"""
    return rebuild_model(state_conf()["llm.model"])


def restart_ollama(*, stop, start):
    """重启 Ollama：先停（容忍本来没跑），再启。"""
    stop()
    return start()

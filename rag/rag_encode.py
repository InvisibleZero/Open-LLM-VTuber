# -*- coding: utf-8 -*-
"""句子编码：把文本变成向量。

**为什么单独成一个文件**：世界观（档案）和记忆（观众）是两个独立模块，
记忆不该 `from rag.rag_world import ...` —— 那等于把「用户档案」焊死在
「世界观检索」上，以后换掉世界观那一套，记忆跟着一起坏。
编码是两个模块都需要的能力，所以它谁也不属于。

模型缓存位置在这里统一设一次。必须**覆盖** HF_HOME 而不是 setdefault：
run_server.py 会把 HF_HOME 指到项目内的 models/，那是别的用途；指错就变成
「找不到缓存 → 去连 huggingface.co → 代理 502 → 两路检索全废」。
"""

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 模型不进程序目录；缓存位置可被 RAG_MODEL_HOME 覆盖
# 目录层级：<_AI>/Projects/VTuber/Open-LLM-VTuber → 往上三层才到 <_AI>
_HF_HOME = os.environ.get("RAG_MODEL_HOME") or os.path.normpath(
    os.path.join(ROOT, "..", "..", "..", "Models", "Embedding"))
os.environ["HF_HOME"] = _HF_HOME
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
# 本地已有权重就**强制**离线：启动时连 HF 会被代理挡成 502，一次加载要多等 33 秒。
# 这里必须覆盖而不是 setdefault —— 只要进程里别处先 import 过 huggingface_hub，
# 它的 constants 就把 OFFLINE 定死了，之后 setdefault 静默失效（实测踩过）。
_LOCAL_WEIGHTS = os.path.isdir(
    os.path.join(_HF_HOME, "hub", "models--BAAI--bge-small-zh-v1.5"))
if _LOCAL_WEIGHTS:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

import threading

import numpy as np

MODEL_NAME = "BAAI/bge-small-zh-v1.5"
MODEL_DIM = 512
# bge-zh 系列的 query 侧推荐前缀：只在查询时加，文档侧不加
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："

# 加载锁：8 个观众同时开口时，每个线程都会走到这里。没有锁就是各加载一遍
# 100MB 模型（实测 8 次），内存和启动时间都乘 8，冷启动直接失败。
# 两个模型（embedding / 重排）共用这一把：同时加载两块权重只会让内存峰值翻倍。
RAG_MODEL_LOAD_LOCK = threading.Lock()


def _rag_encode_model():
    """取模型，全局只加载一次。双重检查，锁只在首次加载时争用。"""
    global _MODEL
    try:
        return _MODEL
    except NameError:
        pass
    with RAG_MODEL_LOAD_LOCK:
        try:
            return _MODEL  # 等锁期间别人已经load好了
        except NameError:
            pass
        from sentence_transformers import SentenceTransformer
        if _LOCAL_WEIGHTS:
            # 常量在调用时才读，import 顺序不影响这里
            try:
                import huggingface_hub.constants as hf_const
                hf_const.HF_HUB_OFFLINE = True
            except Exception:
                pass
        _MODEL = SentenceTransformer(MODEL_NAME, device="cpu")
        return _MODEL


def rag_embed_texts(texts, encoder=None):
    """编码。模型只在第一次调用时加载（约 1 秒），之后复用。

    `encoder` 是测试钩子：传一个返回 float32 数组的可调用对象，就能在
    不加载 100MB 模型的情况下测边界（阈值、空索引、维度不符）。
    """
    if encoder is not None:
        vecs = encoder(texts)
        return np.asarray(vecs, dtype=np.float32)
    model = _rag_encode_model()
    vecs = model.encode(texts, normalize_embeddings=True,
                        batch_size=32, show_progress_bar=False)
    return np.asarray(vecs, dtype=np.float32)

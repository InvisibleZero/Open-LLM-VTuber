"""语音元数据 / 语音存档 / 情感参数的数据层。

从 panel.py 的 IndexTTS 语音域抽出，刻意不依赖 panel / panel_events：
- 元数据与存档路径、JSON 读写回调、目录创建、时间、日志、列表缓存失效
  全部由调用方注入；
- 本模块只做纯数据整形与存档读写，不扫描音频、不启动 IndexTTS、不读写真实文件。

关键行为（与旧 panel 逐字一致，勿改）：
- voice_meta 接受任意 JSON 结构，缺文件 / 坏 JSON 返回空字典；
- voice_store 只接受顶层 dict，其它结构一律按空存档处理；
- save_voice_store 先建目录，再用注入的原子写（UTF-8、不转义中文、indent=1）；
- _emo_sane 把任意前端输入洗成固定五字段：向量补/截到 8 位、全零归空、
  数值夹到范围内并保留两位、三个时长/长度字段取整；
- emo_conf 把存档翻成 conf 的扁平键值，向量去掉尾随 0；
- voice_emo 只认非空 dict；没有存档返回 None；
- set_voice_emo 只允许 voices\\blend\\ 里的混合音色，按文件名 stem 落盘，
  成功时刷新列表缓存并记一条 indextts 日志。
"""

import os

from . import json_io

EMO_VECTOR_SIZE = 8
EMO_SAVED_AT_FORMAT = "%Y-%m-%d %H:%M"


def voice_meta(path, *, read_json=None):
    """读批量导入元数据；任意结构原样返回，读取失败回退空字典。"""
    reader = json_io.read_json_loose if read_json is None else read_json
    return reader(path, {})


def voice_store(path, *, read_json=None):
    """读语音存档；只接受顶层 dict，缺文件 / 坏 JSON / 其它结构都回退空字典。"""
    reader = json_io.read_json_loose if read_json is None else read_json
    data = reader(path, {})
    return data if isinstance(data, dict) else {}


def save_voice_store(data, *, path, directory=None, write_json=None, makedirs=None):
    """写语音存档：先建目录，再用注入的原子写；目录缺省取存档所在目录。"""
    writer = json_io.write_json if write_json is None else write_json
    make_dir = os.makedirs if makedirs is None else makedirs
    make_dir(os.path.dirname(path) if directory is None else directory, exist_ok=True)
    writer(path, data)


def _emo_sane(raw, *, parse_vector):
    """把前端传来的情感数据洗成固定形状，别让脏值进存档。"""
    raw = raw if isinstance(raw, dict) else {}
    vec = raw.get("vector")
    if not isinstance(vec, list):
        vec = parse_vector(raw.get("emo_vector") or "") or []
    vec = [round(max(0.0, min(1.0, float(x or 0))), 2) for x in vec[:EMO_VECTOR_SIZE]]
    vec += [0.0] * (EMO_VECTOR_SIZE - len(vec))
    if not any(vec):
        vec = []

    def num(k, lo, hi, dflt):
        try:
            v = float(raw.get(k, dflt))
        except (TypeError, ValueError):
            v = dflt
        return round(max(lo, min(hi, v)), 2)

    return {
        "emo_vector": vec,
        "emo_alpha": num("emo_alpha", 0.0, 1.0, 1.0),
        "interval_silence": int(num("interval_silence", 0, 1000, 200)),
        "max_tokens": int(num("max_tokens", 40, 400, 120)),
        "timeout": int(num("timeout", 30, 600, 120)),
    }


def emo_conf(emo):
    """把存档里的情感数据翻成 write 给 conf 的扁平键值。"""
    emo = emo or {}
    vec = emo.get("emo_vector") or []
    return {
        "index.emo_vector": ",".join(
            f"{float(x):.2f}".rstrip("0").rstrip(".") for x in vec
        )
        if vec
        else "",
        "index.emo_alpha": float(emo.get("emo_alpha", 1.0)),
        "index.interval_silence": int(emo.get("interval_silence", 200)),
        "index.max_tokens": int(emo.get("max_tokens", 120)),
        "index.timeout": int(emo.get("timeout", 120)),
    }


def voice_emo(stem, *, store):
    """这个音色有没有情感存档；没有就返回 None（切换音色时保持 conf 原样）。"""
    if not stem:
        return None
    it = store().get(stem) or {}
    emo = it.get("emo")
    return emo if isinstance(emo, dict) and emo else None


def set_voice_emo(
    body,
    *,
    voice_file,
    blend_dir,
    read_store,
    write_store,
    sane_emo,
    now,
    invalidate_cache,
    log,
):
    """语音页的「保存」：只写语音存档，不碰 conf.yaml。

    body 是接口原始请求；name 可以是 stem 也可以是绝对路径（素材库音色），
    统一按 stem 落盘。voice_file / 存档读写 / 清洗 / 时间 / 缓存 / 日志全部注入。
    """
    ref = str(body.get("name") or "").strip()
    if not ref:
        return {"ok": False, "msg": "先在音色下拉里选一个音色，情感参数是跟着音色存的"}
    p = voice_file(ref)
    if not p:
        return {"ok": False, "msg": f"音色池里没有「{ref}」"}
    # 情感存档只对「能上线的音色」有意义：上播只认 voices\blend\ 里的文件，
    # 上传原件和素材库原件都上不了线。给它们存下去不但用不到，还会因为存档键是
    # 文件名（不含目录）而**覆盖掉同名混合音色的那份** —— 干脆拒掉。
    if os.path.dirname(os.path.abspath(p)) != os.path.abspath(blend_dir):
        return {
            "ok": False,
            "msg": "只有混合音色能存情感存档（也只有它能上线）：先到下面「混合音色」"
            "把它生成一遍，回来再存",
        }
    stem = os.path.splitext(os.path.basename(p))[0]
    emo = sane_emo(body.get("emo") or body)
    d = read_store()
    cur = d.get(stem) or {}
    ts = now(EMO_SAVED_AT_FORMAT)
    cur.update({"emo": emo, "saved_at": ts})
    d[stem] = cur
    write_store(d)
    invalidate_cache()  # 列表里带的 emo 变了，缓存作废
    label = stem
    log(
        f"语音存档 {label}: emo={emo['emo_vector'] or '无'} alpha={emo['emo_alpha']}",
        "indextts",
    )
    return {
        "ok": True,
        "msg": f"已保存「{label}」的音色存档（不写 conf，要上线去直播间页点「上播」）",
        "name": label,
        "emo": emo,
        "saved_at": ts,
    }

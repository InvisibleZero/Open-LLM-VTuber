"""音色文件层：扫描 voices / blend / voice-packs，上传、删除与 speaker 解析。

从 panel.py 的 IndexTTS 音色文件域抽出，刻意不依赖 panel / panel_events：
- 三处目录、音频扩展名、三份缓存、时钟、日志、音频时长、元数据与语音存档
  读写全部由调用方注入；
- 本模块只做扫描、命名、类型 / 大小校验与删除规则，不跑 ffmpeg、不启动
  IndexTTS、不读写 conf。

关键行为（与旧 panel 逐字一致，勿改）：
- dir_audio 只收本层普通文件、按文件名排序，目录读不了回空；
- pack_files 递归扫描，跳过以 . 开头的目录 / 文件与 _trash，60 秒缓存，
  force 绕过缓存；目录不存在直接回空且不碰缓存；
- pack_meta 用 _scan.json 的 mtime 做缓存键，缺文件 / 坏 JSON / 顶层非 dict
  回空，按 rel 建索引并丢掉没有 rel 的行；
- list_voices 的 sig = 三处（voices / blend / packs）的数量、首尾文件名与
  mtime，未变且非 force 时直接返回缓存；voices 以 stem 为 key、blend 与 pack
  以绝对路径为 key；voices 元数据里带 rel 的会遮掉素材库里同一份；
- save_voice 先建目录，扩展名必须在白名单内，原名先 basename 去目录、
  再洗非法字符、空 stem 落 "voice"，重名追加 _1/_2，超过 60MB 抛错且不落盘；
- delete_voice 只删 voices / blend，素材库原件与线上音色拒绝；删除成功后
  同步清掉语音存档里的 stem 并失效列表缓存；
- voice_file 认绝对路径、key / name / file 命中、blend 目录按 stem 兜底，
  不做跨目录路径拼接。
"""

import base64
import json
import os
import re
import time

MAX_UPLOAD_BYTES = 60 * 1024 * 1024
PACK_CACHE_TTL = 60
MTIME_FORMAT = "%m-%d %H:%M"


def dir_audio(directory, *, audio_ext, os_module=os):
    """目录下一层的音频文件名（子目录一律跳过）。"""
    try:
        return sorted(
            n
            for n in os_module.listdir(directory)
            if os_module.path.isfile(os_module.path.join(directory, n))
            and n.lower().endswith(audio_ext)
        )
    except OSError:
        return []


def pack_files(
    force=False, *, packs_dir, audio_ext, cache, os_module=os, time_module=time
):
    """voice-packs 下所有音频的绝对路径。1000+ 文件，60 秒缓存。"""
    if not os_module.path.isdir(packs_dir):
        return []
    if (
        not force
        and cache["items"]
        and time_module.time() - cache["t"] < PACK_CACHE_TTL
    ):
        return cache["items"]
    out = []
    for root, dirs, files in os_module.walk(packs_dir):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d != "_trash"]
        for fn in files:
            if fn.lower().endswith(audio_ext) and not fn.startswith("."):
                out.append(os_module.path.join(root, fn))
    cache.update({"t": time_module.time(), "items": out})
    return out


def pack_meta(*, scan_path, cache, getmtime=os.path.getmtime, os_module=os):
    """素材的基频 / 时长 / 分组（voice_pack_scan.py 产出），按 rel 索引。"""
    try:
        mt = getmtime(scan_path)
    except OSError:
        return {}
    if cache["mtime"] == mt:
        return cache["items"]
    try:
        with open(scan_path, "r", encoding="utf-8") as f:
            rows = json.load(f).get("items") or []
    except Exception:
        rows = []
    m = {r.get("rel"): r for r in rows if r.get("rel")}
    cache.update({"mtime": mt, "items": m})
    return m


def list_voices(
    force=False,
    *,
    voices_dir,
    blend_dir,
    packs_dir,
    audio_ext,
    voice_cache,
    pack_files,
    pack_meta,
    voice_meta,
    voice_store,
    wav_duration,
    os_module=os,
    time_module=time,
):
    """音色池 = voices 根 + voices/blend + voice-packs，三处合并、去重。"""
    vnames = dir_audio(voices_dir, audio_ext=audio_ext, os_module=os_module)
    bnames = dir_audio(blend_dir, audio_ext=audio_ext, os_module=os_module)
    packs = pack_files(force)
    try:
        vmtime = os_module.path.getmtime(voices_dir)
    except OSError:
        vmtime = 0
    try:
        bmtime = os_module.path.getmtime(blend_dir)
    except OSError:
        bmtime = 0
    try:
        pmtime = os_module.path.getmtime(packs_dir)
    except OSError:
        pmtime = 0
    sig = (
        len(vnames),
        vnames[0] if vnames else "",
        vnames[-1] if vnames else "",
        vmtime,
        len(bnames),
        bnames[0] if bnames else "",
        bnames[-1] if bnames else "",
        bmtime,
        len(packs),
        pmtime,
    )
    if not force and voice_cache["sig"] == sig:
        return voice_cache["items"]

    meta = voice_meta()
    pmeta = pack_meta()
    store = voice_store()
    out, covered = [], set()
    for name in vnames:
        p = os_module.path.join(voices_dir, name)
        stem = os_module.path.splitext(name)[0]
        m = meta.get(stem) or {}
        try:
            st = os_module.stat(p)
        except OSError:
            continue
        rel = (m.get("rel") or "").replace("\\", "/")
        if rel:
            covered.add(rel)
        out.append(
            {
                "key": stem,
                "name": stem,
                "path": p,
                "source": "voices",
                "file": name,
                "size": st.st_size,
                "mtime": time_module.strftime(
                    MTIME_FORMAT, time_module.localtime(st.st_mtime)
                ),
                "duration": wav_duration(p)
                if name.lower().endswith(".wav")
                else m.get("dur"),
                "group": ("本地 · 导入版 / " + str(m["group"]).replace("/", " / "))
                if m.get("bulk") and m.get("group")
                else "本地 · 手动上传",
                "rel": rel,
                "f0": m.get("f0"),
                "sex": m.get("sex") or "?",
                "blend": False,
                "bulk": bool(m.get("bulk")),
                "deletable": True,
                # 情感存档只属于混合音色（只有它能上线）。根目录的上传件即便和某个
                # 混合音色同名，也不该把后者的存档借来显示 —— 一律当没有。
                "emo": None,
                "emo_saved_at": None,
            }
        )

    # voices/blend/：这个目录里的都是混合音色（key = 绝对路径）
    for name in bnames:
        p = os_module.path.join(blend_dir, name)
        stem = os_module.path.splitext(name)[0]
        try:
            st = os_module.stat(p)
        except OSError:
            continue
        out.append(
            {
                "key": os_module.path.abspath(p),
                "name": stem,
                "path": os_module.path.abspath(p),
                "source": "blend",
                "file": name,
                "size": st.st_size,
                "mtime": time_module.strftime(
                    MTIME_FORMAT, time_module.localtime(st.st_mtime)
                ),
                "duration": wav_duration(p) if name.lower().endswith(".wav") else None,
                "group": "混合音色",
                "rel": "",
                "f0": None,
                "sex": "?",
                "blend": True,
                "bulk": False,
                "deletable": True,
                "emo": (store.get(stem) or {}).get("emo"),
                "emo_saved_at": (store.get(stem) or {}).get("saved_at"),
            }
        )

    base = os_module.path.abspath(packs_dir)
    for p in packs:
        rel_full = os_module.path.relpath(p, base).replace(os_module.sep, "/")
        # _scan.json / voices 的 _meta.json 里的 rel 都是相对「素材包根目录」的，
        # 这里去掉第一段对齐
        rel = rel_full.split("/", 1)[1] if "/" in rel_full else rel_full
        if rel in covered:
            continue
        fn = os_module.path.basename(p)
        stem = os_module.path.splitext(fn)[0]
        m = pmeta.get(rel) or {}
        try:
            size = os_module.path.getsize(p)
        except OSError:
            size = 0
        grp = os_module.path.dirname(rel).replace("/", " / ")
        out.append(
            {
                "key": os_module.path.abspath(p),
                "name": stem,
                "path": os_module.path.abspath(p),
                "source": "pack",
                "file": fn,
                "size": size,
                "mtime": "",
                "duration": m.get("dur")
                or (wav_duration(p) if fn.lower().endswith(".wav") else None),
                "group": "素材库 / " + (grp or "根目录"),
                "rel": rel,
                "f0": m.get("f0"),
                "sex": m.get("sex") or "?",
                "blend": False,
                "bulk": False,
                "deletable": False,
                # 素材库原件不能上线，情感存档对它没意义；存档键又只是文件名，
                # 同名素材会读到混合音色那份 —— 这里一律当没有（2026-10-21）
                "emo": None,
                "emo_saved_at": None,
            }
        )
    voice_cache.update({"sig": sig, "items": out})
    return out


def save_voice(
    filename, b64, *, voices_dir, audio_ext, log, b64decode=None, os_module=os
):
    """把上传的 base64 音频落进 voices 根，返回前端提示。"""
    os_module.makedirs(voices_dir, exist_ok=True)
    name = os_module.path.basename(filename or "voice.wav")
    stem, ext = os_module.path.splitext(name)
    ext = ext.lower()
    if ext not in audio_ext:
        raise ValueError(f"不支持的格式 {ext or '(无扩展名)'}，用 wav/mp3/flac/m4a/ogg")
    stem = re.sub(r"[^0-9A-Za-z_\-.\u4e00-\u9fff ]+", "_", stem).strip() or "voice"
    dst = os_module.path.join(voices_dir, stem + ext)
    n = 1
    while os_module.path.exists(dst):
        dst = os_module.path.join(voices_dir, f"{stem}_{n}{ext}")
        n += 1
    decode = base64.b64decode if b64decode is None else b64decode
    raw = decode(b64.split(",")[-1])
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError("文件太大了（>60MB）")
    with open(dst, "wb") as f:
        f.write(raw)
    log(
        f"新增音色 {os_module.path.basename(dst)} ({len(raw) / 1024:.0f} KB)",
        "indextts",
    )
    return {
        "ok": True,
        "msg": f"已保存 {os_module.path.basename(dst)}",
        "name": os_module.path.splitext(os_module.path.basename(dst))[0],
    }


def delete_voice(
    ref,
    *,
    load_conf,
    get_path,
    speaker_field,
    list_voices,
    read_store,
    write_store,
    voice_cache,
    log,
    os_module=os,
):
    """只删 voices/ 里的（上传的、混合的、老批量导入的）。素材库是社区原件。"""
    conf = load_conf()
    online = str(get_path(conf, speaker_field, "") or "")
    for v in list_voices():
        if v["key"] == ref or v["name"] == ref:
            if v["source"] not in ("voices", "blend"):
                raise ValueError(
                    "素材库里的文件不能从面板删（那是社区原件）；"
                    "真要删请到 voice-packs 目录里手动处理"
                )
            if online and (
                online == v["key"] or os_module.path.basename(online) == v["file"]
            ):
                raise ValueError(
                    f"「{v['name']}」是线上正在用的音色，先到概览切到别的音色再删"
                )
            os_module.remove(v["path"])
            stem = os_module.path.splitext(v["file"])[0]
            st = read_store()
            if st.pop(stem, None) is not None:
                write_store(st)
            voice_cache["sig"] = None
            log(f"删除音色 {v['file']}", "indextts")
            return {"ok": True, "msg": f"已删除 {v['file']}"}
    raise ValueError(f"音色不存在：{ref}")


def voice_file(ref, *, list_voices, blend_dir, audio_ext, os_module=os):
    """把 speaker 值解析成文件路径（绝对路径 / key / name / file / blend 兜底）。"""
    ref = str(ref or "")
    if not ref:
        return None
    if os_module.path.isabs(ref):
        return ref if os_module.path.isfile(ref) else None
    for v in list_voices():
        if v["key"] == ref or v["name"] == ref or v["file"] == ref:
            return v["path"]
    stem = os_module.path.splitext(os_module.path.basename(ref))[0]
    for ext in ("",) + tuple(audio_ext):
        p = os_module.path.join(blend_dir, stem + ext)
        if os_module.path.isfile(p):
            return os_module.path.abspath(p)
    for v in list_voices():
        if v["name"] == stem:
            return v["path"]
    return None

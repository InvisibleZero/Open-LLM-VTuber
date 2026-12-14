"""音色混音 / 试听文件层：ffmpeg 路径、试听清理、按时长拼接、混合音色迁移。

从 panel.py 的 IndexTTS 音色混音域抽出，刻意不依赖 panel / panel_events：
- ffmpeg 目录、试听 / 混合 / 源目录、临时根、清理常量、BASE_ENV、日志、
  语音解析、音频时长、缓存全部由调用方注入；
- 本模块只拼 ffmpeg 命令与读写临时清单，不自己启动 IndexTTS、不碰 conf。

关键行为（与旧 panel 逐字一致，勿改）：
- ffmpeg_exe 优先 FFMPEG_DIR/ffmpeg.exe，缺失回落 PATH 里的 "ffmpeg"；
- preview_cleanup 只扫 .wav，按 mtime 留最近 keep 个，超过 hours 小时的删除，
  目录读不了 / 单文件删不掉都静默；
- wav_duration_bytes 用 wave 读帧数 / 采样率，坏数据回 None；
- blend_voices 要求非空 list，逐条解析音色并裁剪到 1~15 秒；总时长 >15.5 秒、
  单段 <4 秒、多段 <5 秒均抛 ValueError（文案保持旧样）；
- blend_voices 的每段先走 CLEAN_AF + afade（fade 在最后），统一 24kHz 单声道
  pcm_s16le；读不出 >0.2 秒抛 RuntimeError；concat 用 list.txt 复制拼接；
  preview 落 _preview/preview_*，正式落 blend/blend_*；finally 删临时目录；
- blend_dir_migrate 只搬一次根目录的 blend_* 进 blend/（目标存在跳过），
  写 _blend_migrated 标记并失效调用方缓存。
"""

import io
import os
import re
import shutil
import time
import wave


def ffmpeg_exe(*, ffmpeg_dir, os_module=os):
    """优先项目自带的 ffmpeg.exe，找不到就用 PATH 里的 ffmpeg。"""
    p = os_module.path.join(ffmpeg_dir, "ffmpeg.exe")
    return p if os_module.path.exists(p) else "ffmpeg"


def preview_cleanup(*, preview_dir, keep=8, hours=6, os_module=os, time_module=time):
    """临时试听文件别堆着：留最近 keep 个，其余或超过 hours 小时的删掉。"""
    try:
        fs = [
            os_module.path.join(preview_dir, n)
            for n in os_module.listdir(preview_dir)
            if n.lower().endswith(".wav")
        ]
    except OSError:
        return
    now = time_module.time()
    fs.sort(key=lambda p: os_module.path.getmtime(p), reverse=True)
    for i, p in enumerate(fs):
        try:
            if i >= keep or now - os_module.path.getmtime(p) > hours * 3600:
                os_module.remove(p)
        except OSError:
            pass


def wav_duration_bytes(raw, *, wave_module=wave):
    """直接从 wav 字节读时长（秒，两位小数）；读不了回 None。"""
    try:
        with wave_module.open(io.BytesIO(raw), "rb") as w:
            return round(w.getnframes() / max(w.getframerate(), 1), 2)
    except Exception:
        return None


def blend_voices(
    items,
    preview=False,
    *,
    voice_file,
    ffmpeg_exe,
    wav_duration,
    log,
    clean_af,
    env,
    temp_root,
    preview_dir,
    blend_dir,
    run,
    mkdtemp,
    time_module,
    os_module=os,
    re_module=re,
    shutil_module=shutil,
):
    """按时长权重把多段参考音频拼成一个新音色。

    IndexTTS2 只吃一路参考音频，但它对整段做统计池化（CAMPPlus 的 style、
    w2v-bert 的语义嵌入都是整段平均），所以「给谁更多秒数」就等于「给它更高权重」，
    不需要额外的加权算法。模型内部只取前 15 秒，所以总时长卡在 15s 以内。

    2026-10-21 起只有混合音色能上线，所以**只选一个也允许**：单段的产物就是
    「这段音频走完整条清理链（降噪/响度对齐/裁时长/淡入淡出）之后的结果」，
    等于把素材库里带底噪的原件洗一遍再拿去当参考音频。

    preview=True：产物落到调用方给的 preview_dir（不进音色池、不写存档），
    用来「勾好组合先听效果，确认了再正式生成 blend_」。
    """
    if not isinstance(items, list) or not items:
        raise ValueError("至少选一个音色")
    srcs, names = [], []
    for it in items:
        it = it or {}
        key = it.get("key") or it.get("name") or ""
        nm = it.get("name") or key
        p = voice_file(key)
        if not p:
            raise ValueError(f"音色不存在：{key}")
        try:
            sec = float(it.get("seconds") or 6)
        except (TypeError, ValueError):
            sec = 6.0
        srcs.append((p, max(1.0, min(15.0, sec))))
        names.append(nm)

    total = sum(s for _, s in srcs)
    if total > 15.5:
        raise ValueError(f"总时长 {total:.1f}s 超过 15s，模型只取前 15 秒，权重会失真")
    # 单段时参考音频只按一段算，门槛放到 4s（本来就短的单条也能洗出来用）
    min_total = 4 if len(srcs) == 1 else 5
    if total < min_total:
        raise ValueError(
            f"总时长 {total:.1f}s 太短，建议 {min_total}~15 秒"
            if len(srcs) == 1
            else "总时长太短，建议 8~15 秒"
        )

    ff = ffmpeg_exe()
    tmpdir = mkdtemp(prefix="blend_", dir=os_module.path.join(temp_root, "z_Temp"))
    try:
        parts, actual = [], []
        for i, (p, sec) in enumerate(srcs):
            dst = os_module.path.join(tmpdir, f"p{i}.wav")
            fade = 0.05 if sec > 0.8 else 0.02
            # 顺序有讲究：fade 必须放最后，否则 loudnorm 会把淡入淡出的音量再抬回来
            af = (
                f"{clean_af},"
                f"afade=t=in:st=0:d={fade:.3f},"
                f"afade=t=out:st={max(0.0, sec - fade):.3f}:d={fade:.3f}"
            )
            r = run(
                [
                    ff,
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    p,
                    "-t",
                    f"{sec:.3f}",
                    "-ac",
                    "1",
                    "-ar",
                    "24000",
                    "-af",
                    af,
                    "-c:a",
                    "pcm_s16le",
                    dst,
                ],
                capture_output=True,
                text=True,
                errors="replace",
                env=env,
            )
            if r.returncode != 0 or not os_module.path.exists(dst):
                raise RuntimeError(
                    f"转码失败（{os_module.path.basename(p)}）："
                    f"{(r.stderr or '')[-300:]}"
                )
            d = wav_duration(dst) or 0
            if d <= 0.2:
                raise RuntimeError(f"{os_module.path.basename(p)} 读不出有效音频")
            parts.append(dst)
            actual.append({"name": names[i], "seconds": round(d, 2)})

        listfile = os_module.path.join(tmpdir, "list.txt")
        with open(listfile, "w", encoding="utf-8") as f:
            for p in parts:
                f.write("file '" + p.replace("\\", "/") + "'\n")

        short = [re_module.sub(r"[^\w\-]", "", n)[:6] or "v" for n in names]
        tail = "_".join(short) + "_" + time_module.strftime("%H%M%S")
        if preview:
            os_module.makedirs(preview_dir, exist_ok=True)
            preview_cleanup(
                preview_dir=preview_dir, os_module=os_module, time_module=time_module
            )
            stem = "preview_" + tail
            out = os_module.path.join(preview_dir, stem + ".wav")
        else:
            # 正式产物一律进 voices\blend\（这个目录里的音频就算混合音色）
            os_module.makedirs(blend_dir, exist_ok=True)
            stem = "blend_" + tail
            out = os_module.path.join(blend_dir, stem + ".wav")
        r = run(
            [
                ff,
                "-y",
                "-v",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                listfile,
                "-c",
                "copy",
                out,
            ],
            capture_output=True,
            text=True,
            errors="replace",
            env=env,
        )
        if r.returncode != 0 or not os_module.path.exists(out):
            raise RuntimeError(f"拼接失败：{(r.stderr or '')[-300:]}")

        dur = wav_duration(out) or 0
        kind = "混合音色" if len(actual) > 1 else "单段音色"
        log(
            f"{'临时试听 ' if preview else ''}{kind} {stem}.wav  {dur:.2f}s  "
            + " + ".join(f"{a['name']}:{a['seconds']}s" for a in actual),
            "indextts",
        )
        if preview:
            msg = f"临时组合已拼好（{dur:.1f}s），没进音色池；确认好用再点「生成混合音色」"
        else:
            msg = f"已生成{kind} {stem}.wav（{dur:.1f}s）"
        return {
            "ok": True,
            "name": stem,
            "key": os_module.path.abspath(out),
            "path": out,
            "preview": bool(preview),
            "duration": round(dur, 2),
            "parts": actual,
            "msg": msg,
        }
    finally:
        shutil_module.rmtree(tmpdir, ignore_errors=True)


def blend_dir_migrate(
    *,
    voices_dir,
    blend_dir,
    dir_audio,
    voice_cache,
    log,
    os_module=os,
    time_module=time,
):
    """一次性迁移（2026-10-21）：混合音色从 voices 根搬进 voices\\blend\\。

    一件事：根目录的 blend_*.wav 移进子目录（目标已存在就跳过，不覆盖）。

    不再顺带改写 conf 的 index.speaker —— 音色是「包内容」，写 conf 的唯一入口
    是直播间页「上播」，这里不碰。
    """
    os_module.makedirs(blend_dir, exist_ok=True)
    moved = []
    # 只搬一次：以后用户自己上传的 blend_xxx.wav 属于「原料」，留在根目录，
    # 不能被下次启动顺手搬进混合音色目录（那会改变它的身份）。
    mark = os_module.path.join(voices_dir, "_blend_migrated")
    if not os_module.path.exists(mark):
        for n in dir_audio(voices_dir):
            if not n.lower().startswith("blend_"):
                continue
            src = os_module.path.join(voices_dir, n)
            dst = os_module.path.join(blend_dir, n)
            if os_module.path.exists(dst):
                continue
            try:
                os_module.replace(src, dst)
                moved.append(n)
            except OSError as e:
                log(f"混合音色迁移失败 {n}: {e}", "indextts")
        try:
            with open(mark, "w", encoding="utf-8") as f:
                f.write(time_module.strftime("%Y-%m-%d %H:%M") + "\n")
        except OSError:
            pass
    if moved:
        voice_cache["sig"] = None
        log(f"混合音色搬进 voices\\blend\\：{len(moved)} 个", "indextts")

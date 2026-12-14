"""直播档案的快照与查询层：模型指纹 / 体积、人设、音色、模型、提示词包。

从 panel.py 的直播档案段抽出，刻意不依赖 panel / panel_events：
- Ollama 清单与 blob 目录、层类型表、显存常量、角色存档读写、音色池、
  模型元数据、prompt_stack 的包读函数与哈希函数全部由调用方注入；
- 本模块只做读取、校验与快照组装，不启动服务、不写 conf、不上播，
  也不顶层 import prompt_stack。

关键行为（与旧 panel 逐字一致，勿改）：
- model_layer_digests 只认 weight / params / template / system 四类层，
  名字里的 library/ 前缀只剥一层；清单解析失败记一条 error 日志后返回 {}；
- model_weight_bytes 找不到清单 / blob / 读取失败都返回 0，不抛；
- model_vram_info 的 fits=None 只表示「读不到权重，算不出」；
- persona_for_bundle 优先顺序：显式 persona → 上播档案引用 → 唯一存档；
- 音色只收 blend 目录，emo 只保留五个已知键；
- 模型快照必须拿得到 weight 指纹，否则拒绝建档；
- 包快照只绑已验包，只存 id / 指纹 / 两层哈希；
- 上播前核对依次判「有没有绑包 → 包能否加载 → 是否过门槛 → 指纹 → 模型」。
"""

import json
import os


def model_layer_digests(name, *, manifest_dirs, layer_kinds, log):
    """读 Ollama 清单，返回各层的 sha256；读不到返回 {}。

    为什么按层而不是整个模型的 digest：调一次参数包、重建一次 Modelfile，整个模型的
    digest 就变了，但权重一个字节没动。拿整体去比会把「重新打了个包」误判成「换了个人」，
    那种误判一多，人就会开始无视这个提示。所以只认 weight 那一层。
    """
    name = (name or "").strip()
    if not name:
        return {}
    repo, _, tag = name.partition(":")
    tag = tag or "latest"
    # 官方库的模型在 API 里不带命名空间，但清单落在 .../<库>/library/ 底下；
    # 已经带了 library/ 前缀的（别人推过来的）别再拼一层，否则路径变成 library/library/。
    repo = repo.removeprefix("library/")
    for base in manifest_dirs:
        p = os.path.join(base, *repo.split("/"), tag)
        if not os.path.isfile(p):
            continue
        try:
            with open(p, "r", encoding="utf-8") as f:
                man = json.load(f)
        except Exception as e:  # noqa: BLE001
            log(f"模型清单读不了（{name}）：{e}", "error")
            return {}
        out = {}
        for layer in man.get("layers") or []:
            kind = str(layer.get("mediaType") or "").rsplit(".", 1)[-1]
            key = layer_kinds.get(kind)
            if key and layer.get("digest"):
                out[key] = layer["digest"]
        return out
    return {}


def model_weight_bytes(name, *, digests_fn, blob_dirs):
    """模型权重那一层的字节数；读不到返回 0（不是错误，只说明算不出体积）。"""
    digest = (digests_fn(name) or {}).get("weight") or ""
    if not digest:
        return 0
    fn = digest.replace(":", "-")
    for d in blob_dirs:
        p = os.path.join(d, fn)
        if os.path.isfile(p):
            try:
                return os.path.getsize(p)
            except OSError:
                return 0
    return 0


def model_vram_info(name, *, weight_bytes_fn, vram_total_gb, tts_reserve_gb):
    """这个模型跟 IndexTTS 能不能共存。`fits=False` 只表示「一起跑大概率 OOM」。"""
    gb = weight_bytes_fn(name) / 1e9
    if not gb:
        return {
            "name": name,
            "weight_gb": None,
            "fits": None,
            "note": "读不到权重体积，无法判断显存",
        }
    need = gb + tts_reserve_gb
    fits = need <= vram_total_gb
    return {
        "name": name,
        "weight_gb": round(gb, 1),
        "fits": fits,
        "note": (
            f"权重 {gb:.1f}G + TTS 常驻 {tts_reserve_gb:.0f}G = {need:.1f}G，"
            f"卡上 {vram_total_gb}G" + ("，装得下" if fits else "，装不下")
        ),
    }


def live_profile_persona_snapshot(name, *, persona_find, num_params):
    """角色存档 → 快照。**只取「谁」，不取「怎么说话」**。

    人设正文的唯一权威是提示词包（`prompt_bundle.static.persona`）。
    以前这里存了整段正文，于是同一条链上出现四份副本（角色存档 → 直播档案 → conf → 包），
    改哪份都可能不生效。现在这里只留展示与写 conf 需要的三个字段：
    角色名、称呼、形象 —— 再加上 temperature 这类采样参数。
    """
    _data, it = persona_find(name)
    if not it:
        raise ValueError(f"角色存档里没有「{name}」")
    return {
        "from": it.get("name") or "",
        "character_name": it.get("character_name") or "",
        "human_name": it.get("human_name") or "",
        "live2d": it.get("live2d") or "",
        "params": num_params(it.get("params") or {}),
    }


def persona_for_bundle(
    preferred="",
    *,
    onair_fn,
    lib_fn,
    persona_lib_fn,
    persona_find,
    num_params,
    join_persona,
):
    """出包时要冻的那份人设：优先用上播档案引用的角色存档，其次唯一那份。

    返回 {"name", "text"}；取不到就抛 ValueError —— 出包没人设等于冻了个空身份。
    """
    name = (preferred or "").strip()
    if not name:
        pid = onair_fn()
        it = next((x for x in lib_fn()["items"] if (x.get("id") or "") == pid), None)
        name = ((it or {}).get("persona") or {}).get("from") or ""
    lib = persona_lib_fn()["items"]
    if not name:
        if len(lib) == 1:
            name = lib[0].get("name") or ""
        else:
            raise ValueError(
                "不知道该用哪份角色存档出包：先建一份直播档案，或在参数里指定 persona"
            )
    _data, rec = persona_find(name)
    if not rec:
        raise ValueError(f"角色存档里没有「{name}」")
    system = (rec.get("system_prompt") or "").strip()
    style = (rec.get("style_system") or "").strip()
    text = join_persona(system, style) if style else system
    if not text:
        raise ValueError(f"角色存档「{name}」的正文是空的")
    return {
        "name": name,
        "text": text,
        "character_name": rec.get("character_name") or "",
        "human_name": rec.get("human_name") or "",
        "live2d": rec.get("live2d") or "",
        "conf_uid": rec.get("conf_uid") or "",
        "params": num_params(rec.get("params") or {}),
    }


def live_profile_voice_snapshot(ref, *, voice_file, voice_emo, index_blend):
    """音色 → 快照。只收 voices\\blend\\ 里的混合音色。

    原件（上传的原声、素材库音频）在线上是播不出来的 —— 存进档案等于给了一个
    永远上不了场的音色。判定用「文件在哪个目录」，不是名字前缀（踩过这个坑）。
    """
    p = voice_file(ref)
    if not p:
        raise ValueError(f"音色池里没有「{ref}」")
    p = os.path.abspath(p)
    if os.path.dirname(p) != os.path.abspath(index_blend):
        raise ValueError("只有 voices\\blend\\ 里的混合音色能进档案（原件上不了线）")
    stem = os.path.splitext(os.path.basename(p))[0]
    emo = voice_emo(stem) or {}
    keep = ("emo_vector", "emo_alpha", "interval_silence", "max_tokens", "timeout")
    return {
        "speaker": p,
        "name": stem,
        "emo": {k: emo[k] for k in keep if emo.get(k) is not None},
    }


def live_profile_model_snapshot(name, *, ollama_models, layer_digests, model_meta_read):
    """模型 → 快照：名字 + 分层指纹 + 出处。

    名字是标签，指纹才是内容：重训一次、同名覆盖，名字不变而权重全换。
    没有指纹这一层，「人设不随便变」就只是口号。
    """
    name = (name or "").strip()
    if not name:
        raise ValueError("先选一个模型")
    local = ollama_models()
    if local and name not in local:
        raise ValueError(f"Ollama 里没有「{name}」（可能被删了或改了名）")
    layers = layer_digests(name)
    if not layers.get("weight"):
        raise ValueError(
            f"读不到「{name}」的模型清单，记不了权重指纹（先确认这个模型是完整的）"
        )
    meta = model_meta_read().get(name) or {}
    return {
        "name": name,
        "weight": layers.get("weight") or "",
        "params": layers.get("params") or "",
        "template": layers.get("template") or "",
        "system": layers.get("system") or "",
        "train_profile": meta.get("persona") or "",
        "lib": meta.get("lib") or "",
        "base": meta.get("base") or "",
        "quant": meta.get("quant") or "",
    }


def live_profile_bundle_snapshot(*, active_fn, short_hash_fn):
    """当前**已验**的提示词包 → 存档里那一栏。

    没通过回归的包不绑：绑了也上不了播，只会让人以为绑好了。
    只存 id + 指纹 + 两个层的哈希，不存正文 —— 正文在包里，存一份就是两份权威。
    """
    b = active_fn()
    if not b or not (b.get("regression") or {}).get("passed"):
        return None
    return {
        "bundle_id": b["bundle_id"],
        "fingerprint": b["fingerprint"],
        "persona_from": (b.get("static") or {}).get("persona_from") or "",
        "persona_hash": short_hash_fn(b["static"]["persona"]),
        "constraints_hash": short_hash_fn(b["static"]["constraints"]),
        "passed_at": (b.get("regression") or {}).get("passed_at") or "",
        "model": (b.get("params") or {}).get("model") or "",
    }


def live_profile_bundle_check(it, *, bundle_error, bundle_load):
    """上播前核对：档案绑的包能不能用、跟档案的模型对不对得上。

    返回 (bundle, error, warnings)。有 error 就不许上播 —— 这一条挡的是
    「测的那一份」和「播的那一份」不是同一个东西，而这正是出包分发存在的理由。
    """
    bound = it.get("prompt_bundle") or {}
    bid = (bound.get("bundle_id") or "").strip()
    if not bid:
        return (
            None,
            (
                "这份档案没绑提示词包（建包之前建的）。"
                "先在日志页出包并跑门槛，再复制一份档案重新绑定"
            ),
            [],
        )
    try:
        bundle = bundle_load(bid)
    except bundle_error as e:
        return None, f"档案绑的包用不了：{e}", []
    if not (bundle.get("regression") or {}).get("passed"):
        return None, f"包 {bid} 没通过回归门槛，不能上播", []
    if bound.get("fingerprint") and bound["fingerprint"] != bundle["fingerprint"]:
        return (
            None,
            "档案绑的包内容变了（指纹对不上）——包不可变，请重出包再重新绑定",
            [],
        )

    model = ((it.get("model") or {}).get("name") or "").strip()
    tested_with = ((bundle.get("params") or {}).get("model") or "").strip()
    if tested_with and model and tested_with != model:
        return (
            None,
            (
                f"包是用「{tested_with}」验的，这份档案用「{model}」——"
                f"测的和播的不是一个模型，不能上播。"
                f"要么把档案模型改成 {tested_with}，要么用 {model} 重新出包并回归"
            ),
            [],
        )

    warnings = []
    return bundle, None, warnings

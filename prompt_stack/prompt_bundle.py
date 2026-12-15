"""出包分发：把「拼好的提示词」冻成一个可上线的产物（bundle）。

要解决的问题：**「测过的」和「播出去的」不是同一个对象**。
直播存档只冻了人设快照，而硬约束每轮从 constraints.md 现读、企划从状态文件现读、
层表与参数从代码现读 —— 存档之后任何一处原件变动，线上就会悄悄偏离回归测过的东西。

原则：部署产物，不部署源码。

产物边界（写死，别扩张）：
    冻  硬约束 / 人设 / 风格 → 成品文本
    冻  企划 → 整个库 + 切换规则（不冻「当前是哪一局」，它天生局内热切换）
    冻  层表 / 预算 / 参数
    不冻 记忆 / 世界事实 / 历史 / 观众原话 / 随机标记 —— 逐轮生成，只冻装配规则

对外：
    prompt_bundle_build()     从当前原件生成一个包（回归之前它是「未验包」）
    prompt_bundle_load()      加载并校验指纹，被改过直接拒
    prompt_bundle_active()    当前生效的包（没有就返回 None，退回读原件）
    prompt_bundle_activate()  把某个包设为本场生效
    prompt_bundle_delete()    删一个包（拒删生效包；顺带清没人再引用的音色副本）
    prompt_bundle_diff()      两个包差在哪一层、差多少 token
    prompt_bundle_drift()     原件变了没、影响哪些包
"""

import copy
import hashlib
import json
import os
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(_HERE, ".."))

BUNDLE_DIR = os.path.join(PROJECT_ROOT, "prompt_bundles")
VOICE_DIR_NAME = "_voices"  # 音色按 sha256 存这里，多包共用一份
BUNDLE_STATE = os.path.join(PROJECT_ROOT, "prompt_bundle_state.json")

CONF_PATH = os.path.join(PROJECT_ROOT, "conf.yaml")

_BUNDLE_ID_RE = re.compile(r"pb_[0-9]{8}_[0-9]{6}(?:_[2-9]|_[1-9][0-9]+)?\Z")
_VOICE_FILE_RE = re.compile(
    r"^[0-9a-f]{16}\.wav$"
)  # _voices/ 里的副本名（sha256 前 16 位）


class PromptBundleError(ValueError):
    """包坏了 / 被改过 / 不存在。"""


def _read_json(path, fallback=None):
    if not os.path.isfile(path):
        return fallback
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return fallback


def _write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=1, sort_keys=True)
    os.replace(tmp, path)


def _file_hash(path):
    """文件不存在返回 None（表示「这一路源没有」），不抛错。"""
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:16]
    except OSError:
        return None


def _sha256_file(path):
    """整文件 sha256（音色按内容寻址用，要全长，不能截）。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _voice_store(speaker_path, bundle_dir=None):
    """把音色**复制进包目录**，按 sha256 命名，同音色多包共用一份。

    为什么复制而不是记路径：删掉源音色文件时，已上播的包不能跟着挂。
    为什么按内容命名：十个包用同一个音色只存一份；改名/复制同名文件都不会搞混。
    """
    speaker_path = os.path.abspath(str(speaker_path or ""))
    if not os.path.isfile(speaker_path):
        raise PromptBundleError(f"音色文件不存在：{speaker_path}")
    sha = _sha256_file(speaker_path)
    store = os.path.join(bundle_dir or BUNDLE_DIR, VOICE_DIR_NAME)
    os.makedirs(store, exist_ok=True)
    dest = os.path.join(store, sha[:16] + ".wav")
    if not os.path.isfile(dest) or _sha256_file(dest) != sha:
        tmp = dest + ".tmp"
        with open(speaker_path, "rb") as src, open(tmp, "wb") as out:
            out.writelines(iter(lambda: src.read(1024 * 1024), b""))
        os.replace(tmp, dest)
    return {
        "file": f"{VOICE_DIR_NAME}/{sha[:16]}.wav",
        "sha256": sha,
        "name": os.path.splitext(os.path.basename(speaker_path))[0],
        "from": speaker_path,
    }


def prompt_bundle_voice_check(bundle, bundle_dir=None):
    """校验包里引用的音色还在、且内容没被换过。返回问题描述，空串=通过。"""
    deploy = (bundle or {}).get("deploy") or {}
    voice = deploy.get("voice") or {}
    rel = voice.get("file") or ""
    if not rel:
        return ""  # 老包没有 deploy，不校验（兼容）
    path = os.path.join(bundle_dir or BUNDLE_DIR, rel.replace("/", os.sep))
    if not os.path.isfile(path):
        return f"包 {bundle.get('bundle_id')} 的音色文件不在了：{rel}"
    if voice.get("sha256") and _sha256_file(path) != voice["sha256"]:
        return f"包 {bundle.get('bundle_id')} 的音色被换过（指纹不符）：{rel}"
    return ""


def _world_dir():
    from prompt_stack.prompt_layers import WORLD_DIR

    return WORLD_DIR


def prompt_bundle_sources(world_dir=None, *, include_conf=True):
    """参与出包的所有源文件 → 指纹。少一个都不行：漏一个就等于那一层还能偷改。"""
    world_dir = world_dir or _world_dir()
    from prompt_stack.prompt_layers import LAYERS_PATH

    return {
        "constraints": _file_hash(os.path.join(world_dir, "constraints.md")),
        **({"conf": _file_hash(CONF_PATH)} if include_conf else {}),
        "programs": _file_hash(os.path.join(PROJECT_ROOT, "live_program_lib.json")),
        "layers": _file_hash(LAYERS_PATH),
        "compose": _file_hash(os.path.join(_HERE, "prompt_compose.py")),
        "turn": _file_hash(os.path.join(_HERE, "prompt_turn.py")),
    }


def _canonical(bundle):
    """算指纹用的规范形：只算「内容」。

    名称、备注、出包时间、回归结论都不进指纹 —— 指纹回答的是
    「这一版内容是什么」，不是「它叫什么名字、什么时候出的、验没验过」。
    这样同一个内容换个名字出包，回归结论依然认；改了内容则必然对不上。
    """
    body = {
        k: v
        for k, v in bundle.items()
        if k not in ("fingerprint", "regression", "created_at", "bundle_id", "note")
    }
    return json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def prompt_bundle_fingerprint(bundle):
    return hashlib.sha256(_canonical(bundle).encode("utf-8")).hexdigest()[:16]


def prompt_bundle_build(
    note="",
    world_dir=None,
    bundle_dir=None,
    persona_text="",
    persona_from="",
    deploy=None,
    model="",
    temperature=None,
    num_predict=None,
):
    """从当前原件生成一个包。这一步**不做回归** —— 出来的包带着 regression=None。

    `persona_text` 必须由调用方给（来自角色存档），不再自己读 conf：
    **人设正文的唯一权威是包**，而「角色存档 → conf → 包」那条链路上，
    conf 是上播才写的，跳过上播就出包会冻进上一份旧人设。给空值时退回读 conf，
    只是为了兼容老调用与测试。

    `deploy` = 上播要写进 conf 的其余键：conf_uid / character_name / human_name /
    live2d / voice_speaker / model_digest。给了就冻进包，音色会**复制进包目录**。
    """
    from live_program import live_program_lib
    from prompt_stack.prompt_layers import prompt_layer_budget_total, prompt_layer_spec
    from prompt_stack.prompt_turn import (
        NUM_PREDICT,
        prompt_conf_read,
        prompt_constraints_lines,
    )

    world_dir = world_dir or _world_dir()
    bundle_dir = bundle_dir or BUNDLE_DIR

    spec = prompt_layer_spec(strict_sources=False)
    conf = prompt_conf_read()
    lines = prompt_constraints_lines(os.path.join(world_dir, "constraints.md"))

    persona_text = (persona_text or "").strip()
    if not persona_text:
        persona_text = conf["persona"]
        persona_from = persona_from or "conf.yaml（兼容路径，未指定角色存档）"

    deploy = dict(deploy or {})
    voice_src = deploy.pop("voice_speaker", "")
    if voice_src:
        deploy["voice"] = _voice_store(voice_src, bundle_dir)

    bundle = {
        "version": 1,
        "bundle_id": time.strftime("pb_%Y%m%d_%H%M%S"),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "note": note,
        "source_hashes": prompt_bundle_sources(world_dir),
        "static": {
            "constraints": "\n".join(lines),
            "persona": persona_text,
            # 人设是从哪份角色存档来的：以后能回答「这个包基于哪版人设」
            "persona_from": persona_from,
            "style": "",  # v8 之后风格并进人设，留字段占位
        },
        # 层表整份冻进来：预算、顺序、双挂都跟着包走
        "layers": {
            "version": spec.get("version"),
            "total_budget_tokens": spec["total_budget_tokens"],
            "layers": copy.deepcopy(spec["layers"]),
        },
        "budget_total": prompt_layer_budget_total(spec),
        # 企划：冻全库，运行时仍可热切换「当前是哪一局」
        "programs": [copy.deepcopy(x) for x in live_program_lib()["items"]],
        "params": {
            "num_predict": int(num_predict or NUM_PREDICT),
            "temperature": float(
                temperature if temperature is not None else conf["temperature"]
            ),
            "model": (model or conf["model"]),
        },
        # 上播要写进 conf 的其余键：名字/形象/音色/会话域/模型指纹。
        # 有了它，上播才能「只认包」，不去读角色存档或音色池。
        "deploy": deploy,
        "regression": None,
    }
    bundle["fingerprint"] = prompt_bundle_fingerprint(bundle)
    return _publish_new_bundle(bundle, bundle_dir)


def _publish_new_bundle(bundle, bundle_dir):
    """Register a complete bundle by ID, atomically and without replacing a file."""
    directory = Path(bundle_dir)
    directory.mkdir(parents=True, exist_ok=True)
    base_id = bundle["bundle_id"]
    for n in range(1, 10000):
        bundle["bundle_id"] = base_id if n == 1 else f"{base_id}_{n}"
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", dir=directory, prefix=".pb-", delete=False, encoding="utf-8"
            ) as stream:
                tmp = Path(stream.name)
                json.dump(bundle, stream, ensure_ascii=False, indent=1, sort_keys=True)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.link(tmp, prompt_bundle_path(bundle["bundle_id"], bundle_dir))
            except FileExistsError:
                continue
            return bundle
        finally:
            if tmp is not None:
                tmp.unlink()
    raise PromptBundleError("无法分配未占用的包 id")


def prompt_bundle_build_evaluation(
    parent_id, model_bundle_id, provenance, *, persona_text: Optional[str] = None
):
    """Derive a registered evaluation-only bundle from two fingerprint-checked bundles.

    Keep the parent's frozen prompt (or replace only its persona), program library,
    budget and sampling overrides. Reuse its immutable voice reference without
    writing shared assets or pointers. The installed model identity lives under
    `evaluation`, not the deployment weight key.
    """
    if persona_text is not None:
        persona_text = persona_text.strip()
        if not persona_text:
            raise PromptBundleError("评估人设正文不能为空")
    parent = prompt_bundle_load(parent_id)
    model_bundle = prompt_bundle_load(model_bundle_id)
    model = model_bundle["params"]["model"]
    if not model or not parent["params"].keys() >= {"temperature", "num_predict"}:
        raise PromptBundleError("评估包需要完整的模型及采样参数")
    bundle = {k: copy.deepcopy(v) for k, v in parent.items() if k != "_path"}
    now = datetime.now(timezone.utc)
    bundle.update(
        bundle_id=now.astimezone().strftime("pb_%Y%m%d_%H%M%S"),
        created_at=now.isoformat(timespec="seconds"),
        note=f"评估候选 {provenance['experiment']}",
        evaluation={
            **copy.deepcopy(provenance),
            "created_at": now.isoformat(timespec="seconds"),
            "parent": {"bundle_id": parent_id, "fingerprint": parent["fingerprint"]},
            "model_from": {
                "bundle_id": model_bundle_id,
                "fingerprint": model_bundle["fingerprint"],
            },
        },
        regression=None,
    )
    bundle["params"]["model"] = model
    if persona_text is not None:
        bundle["static"].update(
            persona=persona_text, persona_from="evaluation override"
        )
        bundle["evaluation"]["persona_sha256"] = hashlib.sha256(
            persona_text.encode("utf-8")
        ).hexdigest()
    bundle.setdefault("deploy", {}).pop(
        "model_digest", None
    )  # parent's weight is NOT this model
    bundle["fingerprint"] = prompt_bundle_fingerprint(bundle)
    return _publish_new_bundle(bundle, BUNDLE_DIR)


def prompt_bundle_path(bundle_id, bundle_dir=None):
    bundle_dir = bundle_dir or BUNDLE_DIR
    if not _BUNDLE_ID_RE.match(bundle_id or ""):
        raise PromptBundleError(
            f"包 id 不合法：{bundle_id!r}（形如 pb_20261112_130000）"
        )
    return os.path.join(bundle_dir, bundle_id + ".json")


def prompt_bundle_load(bundle_id, bundle_dir=None):
    """加载并**校验指纹**。手改过任何一个字都直接拒 —— 产物不可变靠这一步兑现。"""
    path = prompt_bundle_path(bundle_id, bundle_dir)
    data = _read_json(path)
    if not data:
        raise PromptBundleError(f"包不存在或读不出来：{path}")
    if data.get("bundle_id") != bundle_id:
        raise PromptBundleError(f"包 {bundle_id} 的文件名和内嵌 id 不一致")
    want = data.get("fingerprint")
    got = prompt_bundle_fingerprint(data)
    if want != got:
        raise PromptBundleError(
            f"包 {bundle_id} 的指纹对不上（记的是 {want}，算出来 {got}）——"
            "文件被改过。产物不可变，改内容必须重新出包。"
        )
    issue = prompt_bundle_voice_check(data, bundle_dir)
    if issue:
        raise PromptBundleError(issue)
    data["_path"] = path
    return data


def pack_conf_payload(pack, bundle_dir=None):
    """Pack → 上播要写进 conf 的那组键。**纯函数**：不读任何外部文件。

    这一层是「上播只认 Pack」的落点：所有键都能在包里找到出处，
    没有一项来自角色存档、音色池或 conf 自己。
    """
    bundle_dir = bundle_dir or BUNDLE_DIR
    deploy = pack.get("deploy") or {}
    static = pack.get("static") or {}
    params = pack.get("params") or {}
    voice = deploy.get("voice") or {}

    payload = {
        # 会话标识：聊天历史目录名，也就是记忆域。它跟 pack id 无关，
        # 否则每出一次包就换一个记忆域，观众的记忆会跟着清零。
        "character.conf_uid": deploy.get("conf_uid") or "",
        "character.persona_prompt": static.get("persona") or "",
        "llm.model": params.get("model") or "",
    }
    if params.get("temperature") is not None:
        payload["llm.temperature"] = float(params["temperature"])
    for src, key in (
        ("character_name", "character.character_name"),
        ("human_name", "character.human_name"),
        ("live2d", "character.live2d_model_name"),
    ):
        if deploy.get(src):
            payload[key] = deploy[src]

    rel = voice.get("file") or ""
    if rel:
        payload["index.speaker"] = os.path.abspath(
            os.path.join(bundle_dir, rel.replace("/", os.sep))
        )

    emo = voice.get("emo") or {}
    if emo:
        vec = emo.get("emo_vector") or []
        payload.update(
            {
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
        )
    return payload


def prompt_bundle_list(bundle_dir=None):
    """包列表 + 详情摘要。界面要"一眼看全"，所以这里把它冻进去的东西都摊开：

    静态块长度与来源、层表规模、企划清单、参数、deploy（会话域/名字/音色/模型指纹）、
    回归通行证、源指纹。**只读**，不校验指纹（校验留给 load）。
    """
    bundle_dir = bundle_dir or BUNDLE_DIR
    if not os.path.isdir(bundle_dir):
        return []
    out = []
    for fn in sorted(os.listdir(bundle_dir), reverse=True):
        if not fn.endswith(".json"):
            continue
        data = _read_json(os.path.join(bundle_dir, fn))
        if not data:
            continue
        static = data.get("static") or {}
        layers = data.get("layers") or {}
        reg = data.get("regression") or {}
        deploy = data.get("deploy") or {}
        voice = deploy.get("voice") or {}
        params = data.get("params") or {}
        # 企划库在包**顶层**（不在 layers 里）：layers 只放层表与预算
        programs = data.get("programs") or []
        out.append(
            {
                "bundle_id": data.get("bundle_id"),
                "created_at": data.get("created_at"),
                "note": data.get("note"),
                "fingerprint": data.get("fingerprint"),
                "verified": bool(reg.get("passed")),
                "evaluation_only": data.get("evaluation") is not None,
                # —— 详情 ——
                "static": {
                    "persona_from": static.get("persona_from") or "",
                    "persona_chars": len(static.get("persona") or ""),
                    "constraints_chars": len(static.get("constraints") or ""),
                    "style_chars": len(static.get("style") or ""),
                },
                "layers": {
                    "count": len(layers.get("layers") or []),
                    "budget_total": layers.get("total_budget_tokens"),
                    "static_budget": sum(
                        int(x.get("budget") or 0) for x in (layers.get("layers") or [])
                    ),
                },
                "programs": [
                    {"id": p.get("id"), "label": p.get("label")} for p in programs
                ],
                "params": {
                    "model": params.get("model"),
                    "temperature": params.get("temperature"),
                    "num_predict": params.get("num_predict"),
                },
                "deploy": {
                    "conf_uid": deploy.get("conf_uid") or "",
                    "character_name": deploy.get("character_name") or "",
                    "human_name": deploy.get("human_name") or "",
                    "live2d": deploy.get("live2d") or "",
                    "voice_name": voice.get("name") or "",
                    "voice_file": voice.get("file") or "",
                    "voice_sha": (voice.get("sha256") or "")[:12],
                    "model_digest": (deploy.get("model_digest") or "")[:20],
                },
                "regression": {
                    "passed": bool(reg.get("passed")),
                    "passed_at": reg.get("passed_at") or "",
                    "cases": reg.get("cases"),
                    "fingerprint": (reg.get("fingerprint") or "")[:16],
                },
                "source_hashes": data.get("source_hashes") or {},
            }
        )
    return out


def prompt_bundle_state():
    st = _read_json(BUNDLE_STATE, {}) or {}
    return {"active": str(st.get("active") or "")}


def prompt_bundle_activate(bundle_id, bundle_dir=None):
    """把某个包设为本场生效。先校验：不存在的包不许激活，没通过回归的也不许。"""
    bundle = prompt_bundle_load(bundle_id, bundle_dir)
    if bundle.get("evaluation") is not None:
        raise PromptBundleError(f"包 {bundle_id} 仅供评估，不能激活")
    reg = bundle.get("regression") or {}
    if not reg.get("passed"):
        raise PromptBundleError(f"包 {bundle_id} 还没通过回归，不能上线")
    if reg.get("fingerprint") and reg["fingerprint"] != bundle["fingerprint"]:
        raise PromptBundleError("回归结论不是针对这个包做的（指纹不符），不能上线")
    _write_json(
        BUNDLE_STATE,
        {"active": bundle_id, "activated_at": time.strftime("%Y-%m-%dT%H:%M:%S")},
    )
    return {"active": bundle_id}


def _voice_refs(bundle_dir):
    """还剩哪些包引用哪些音色副本。返回 (文件名集合, 能不能安全清理)。

    「能不能安全清理」判得很保守：任何一个包读不出来、或老包没有 `deploy.voice.file`，
    都判为不能清 —— 漏算一个引用就会删掉别的包正在用的音色，代价远大于省下几 MB。
    """
    refs, safe = set(), True
    for fn in os.listdir(bundle_dir):
        if not fn.endswith(".json"):
            continue
        data = _read_json(os.path.join(bundle_dir, fn))
        if not data:
            safe = False
            continue
        rel = (((data.get("deploy") or {}).get("voice")) or {}).get("file") or ""
        if not rel:
            safe = False  # 不知道它引用什么，整轮不清理
            continue
        refs.add(os.path.basename(rel))
    return refs, safe


def _sweep_orphan_voices(bundle_dir):
    """删包之后清掉没人再引用的音色副本，返回删掉的文件名。

    只动 `_voices/` 下形如 `<16 位 hex>.wav` 的副本（`_voice_store` 自己造的那种）；
    源音色（voices/、voice-packs/）一个都不碰。
    """
    store = os.path.join(bundle_dir, VOICE_DIR_NAME)
    if not os.path.isdir(store):
        return []
    refs, safe = _voice_refs(bundle_dir)
    if not safe:
        return []
    dropped = []
    for fn in sorted(os.listdir(store)):
        if not _VOICE_FILE_RE.match(fn) or fn in refs:
            continue
        try:
            os.remove(os.path.join(store, fn))
            dropped.append(fn)
        except OSError:
            pass
    return dropped


def prompt_bundle_delete(bundle_id, bundle_dir=None):
    """删一个包：真删文件（产物不可变，没有回收站），顺带清孤立音色副本。

    只拒一种：**当前生效的包**。`prompt_bundle_state()` 还指着它，文件没了就成了坏引用
    —— 线上不会当场崩，而是静默退回读原件，只有 `prompt_bundle_health()` 才看得出来。
    指纹对不上的包不拦：坏包正是该删的那个，拦了就没法清理。
    """
    bundle_dir = bundle_dir or BUNDLE_DIR
    if prompt_bundle_state().get("active") == bundle_id:
        raise PromptBundleError(
            f"{bundle_id} 是当前生效的包，不能删 —— 先上播别的包（或等直播结束）再删"
        )
    path = prompt_bundle_path(bundle_id, bundle_dir)  # 顺带校验 id 形状
    if not os.path.isfile(path):
        raise PromptBundleError(f"包不存在：{path}")
    data = _read_json(path) or {}
    voice_rel = (((data.get("deploy") or {}).get("voice")) or {}).get("file") or ""
    try:
        os.remove(path)
    except OSError as e:
        raise PromptBundleError(f"删不掉 {bundle_id}：{e}")
    return {
        "bundle_id": bundle_id,
        "note": data.get("note") or "",
        "voice": voice_rel,
        "orphan_voices": _sweep_orphan_voices(bundle_dir),
    }


_bundle_state = {"active": None, "error": None}


def prompt_bundle_health():
    """上次「取当前生效包」发生了什么。

    黑盒排查第一跳：线上看着像在读原件，到底是「本来就没出包」还是
    「包坏了静默退回」——这两种必须分得开，所以失败原因要留住、进快照。
    """
    return dict(_bundle_state)


def prompt_bundle_active(bundle_dir=None):
    """当前生效的包；没有就 None（调用方退回读原件，行为与一期一致）。

    失败**不抛**，但一定记进 `prompt_bundle_health()`：静默降级是这里最危险的
    失败模式 —— 包被改坏、指纹对不上，线上就悄悄开始读原件，没人知道。
    """
    bid = prompt_bundle_state()["active"]
    if not bid:
        _bundle_state.update({"active": None, "error": None})
        return None
    try:
        bundle = prompt_bundle_load(bid, bundle_dir)
    except PromptBundleError as e:
        _bundle_state.update({"active": bid, "error": str(e)[:200]})
        return None
    _bundle_state.update({"active": bid, "error": None})
    return bundle


def prompt_bundle_spec(bundle):
    """包里的层表 → 组装器要的 spec 形状（带 by_id 索引）。"""
    layers = bundle["layers"]["layers"]
    return {
        "version": bundle["layers"].get("version"),
        "total_budget_tokens": bundle["layers"]["total_budget_tokens"],
        "layers": layers,
        "by_id": {x["id"]: x for x in layers},
    }


def prompt_bundle_diff(old, new):
    """两个包差在哪：静态块文本变没变、参数变没变、层表变没变、企划文案变没变。"""

    def h(s):
        return hashlib.sha256((s or "").encode("utf-8")).hexdigest()[:8]

    changes = []
    for key, label in (
        ("constraints", "硬约束"),
        ("persona", "人设"),
        ("style", "风格"),
    ):
        a, b = (old["static"].get(key) or ""), (new["static"].get(key) or "")
        if a != b:
            changes.append(
                {
                    "part": f"static.{key}",
                    "label": label,
                    "before": h(a),
                    "after": h(b),
                    "chars_delta": len(b) - len(a),
                }
            )
    if old["params"] != new["params"]:
        changes.append(
            {
                "part": "params",
                "label": "参数",
                "before": old["params"],
                "after": new["params"],
            }
        )
    if old["layers"] != new["layers"]:
        changes.append(
            {
                "part": "layers",
                "label": "层表",
                "before": old.get("budget_total"),
                "after": new.get("budget_total"),
            }
        )
    old_p = {x["id"]: x for x in old.get("programs") or []}
    new_p = {x["id"]: x for x in new.get("programs") or []}
    for pid in sorted(set(old_p) | set(new_p)):
        if old_p.get(pid) != new_p.get(pid):
            changes.append(
                {
                    "part": f"program.{pid}",
                    "label": f"企划 {pid}",
                    "before": (old_p.get(pid) or {}).get("task_text"),
                    "after": (new_p.get(pid) or {}).get("task_text"),
                }
            )
    return changes


def prompt_bundle_drift(bundle_dir=None, world_dir=None, *, include_conf=True):
    """原件变了没、影响哪些包。

    冻了之后原件改动**不会**自动生效，这正好会重演「我改了约束线上没变」的坑；
    所以必须有个地方主动报出来。只提示，不自动作废。
    """
    world_dir = world_dir or _world_dir()
    now = prompt_bundle_sources(world_dir, include_conf=include_conf)
    out = []
    for item in prompt_bundle_list(bundle_dir):
        try:
            bundle = prompt_bundle_load(item["bundle_id"], bundle_dir)
        except PromptBundleError:
            out.append({"bundle_id": item["bundle_id"], "changed": ["（包已损坏）"]})
            continue
        was = bundle.get("source_hashes") or {}
        changed = [k for k in now if was.get(k) != now.get(k)]
        if changed:
            out.append({"bundle_id": item["bundle_id"], "changed": changed})
    return out

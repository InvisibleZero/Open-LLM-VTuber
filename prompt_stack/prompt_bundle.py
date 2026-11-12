# -*- coding: utf-8 -*-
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
    prompt_bundle_diff()      两个包差在哪一层、差多少 token
    prompt_bundle_drift()     原件变了没、影响哪些包
"""

import copy
import hashlib
import json
import os
import re
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(_HERE, ".."))

BUNDLE_DIR = os.path.join(PROJECT_ROOT, "prompt_bundles")
BUNDLE_STATE = os.path.join(PROJECT_ROOT, "prompt_bundle_state.json")

CONF_PATH = os.path.join(PROJECT_ROOT, "conf.yaml")

_BUNDLE_ID_RE = re.compile(r"^pb_[0-9]{8}_[0-9]{6}$")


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


def _world_dir():
    from prompt_stack.prompt_layers import WORLD_DIR
    return WORLD_DIR


def prompt_bundle_sources(world_dir=None):
    """参与出包的所有源文件 → 指纹。少一个都不行：漏一个就等于那一层还能偷改。"""
    world_dir = world_dir or _world_dir()
    from prompt_stack.prompt_layers import LAYERS_PATH
    return {
        "constraints": _file_hash(os.path.join(world_dir, "constraints.md")),
        "conf": _file_hash(CONF_PATH),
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
    body = {k: v for k, v in bundle.items()
            if k not in ("fingerprint", "regression", "created_at", "bundle_id", "note")}
    return json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def prompt_bundle_fingerprint(bundle):
    return hashlib.sha256(_canonical(bundle).encode("utf-8")).hexdigest()[:16]


def prompt_bundle_build(note="", world_dir=None, bundle_dir=None):
    """从当前原件生成一个包。这一步**不做回归** —— 出来的包带着 regression=None。"""
    from prompt_stack.prompt_layers import prompt_layer_budget_total, prompt_layer_spec
    from prompt_stack.prompt_program import live_program_lib
    from prompt_stack.prompt_turn import (prompt_conf_read,
                                          prompt_constraints_lines, NUM_PREDICT)

    world_dir = world_dir or _world_dir()
    bundle_dir = bundle_dir or BUNDLE_DIR

    spec = prompt_layer_spec(strict_sources=False)
    conf = prompt_conf_read()
    lines = prompt_constraints_lines(os.path.join(world_dir, "constraints.md"))

    bundle = {
        "version": 1,
        "bundle_id": time.strftime("pb_%Y%m%d_%H%M%S"),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "note": note,
        "source_hashes": prompt_bundle_sources(world_dir),
        "static": {
            "constraints": "\n".join(lines),
            "persona": conf["persona"],
            "style": "",                 # v8 之后风格并进人设，留字段占位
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
        "params": {"num_predict": NUM_PREDICT,
                   "temperature": conf["temperature"],
                   "model": conf["model"]},
        "regression": None,
    }
    bundle["fingerprint"] = prompt_bundle_fingerprint(bundle)
    path = os.path.join(bundle_dir, bundle["bundle_id"] + ".json")
    _write_json(path, bundle)
    return bundle


def prompt_bundle_path(bundle_id, bundle_dir=None):
    bundle_dir = bundle_dir or BUNDLE_DIR
    if not _BUNDLE_ID_RE.match(bundle_id or ""):
        raise PromptBundleError(f"包 id 不合法：{bundle_id!r}（形如 pb_20261112_130000）")
    return os.path.join(bundle_dir, bundle_id + ".json")


def prompt_bundle_load(bundle_id, bundle_dir=None):
    """加载并**校验指纹**。手改过任何一个字都直接拒 —— 产物不可变靠这一步兑现。"""
    path = prompt_bundle_path(bundle_id, bundle_dir)
    data = _read_json(path)
    if not data:
        raise PromptBundleError(f"包不存在或读不出来：{path}")
    want = data.get("fingerprint")
    got = prompt_bundle_fingerprint(data)
    if want != got:
        raise PromptBundleError(
            f"包 {bundle_id} 的指纹对不上（记的是 {want}，算出来 {got}）——"
            "文件被改过。产物不可变，改内容必须重新出包。")
    data["_path"] = path
    return data


def prompt_bundle_list(bundle_dir=None):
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
        out.append({"bundle_id": data.get("bundle_id"),
                    "created_at": data.get("created_at"),
                    "note": data.get("note"),
                    "fingerprint": data.get("fingerprint"),
                    "verified": bool(((data.get("regression") or {}).get("passed")))},
                   )
    return out


def prompt_bundle_state():
    st = _read_json(BUNDLE_STATE, {}) or {}
    return {"active": str(st.get("active") or "")}


def prompt_bundle_activate(bundle_id, bundle_dir=None):
    """把某个包设为本场生效。先校验：不存在的包不许激活，没通过回归的也不许。"""
    bundle = prompt_bundle_load(bundle_id, bundle_dir)
    reg = bundle.get("regression") or {}
    if not reg.get("passed"):
        raise PromptBundleError(f"包 {bundle_id} 还没通过回归，不能上线")
    if reg.get("fingerprint") and reg["fingerprint"] != bundle["fingerprint"]:
        raise PromptBundleError("回归结论不是针对这个包做的（指纹不符），不能上线")
    _write_json(BUNDLE_STATE, {"active": bundle_id,
                               "activated_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    return {"active": bundle_id}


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
    return {"version": bundle["layers"].get("version"),
            "total_budget_tokens": bundle["layers"]["total_budget_tokens"],
            "layers": layers,
            "by_id": {x["id"]: x for x in layers}}


def prompt_bundle_diff(old, new):
    """两个包差在哪：静态块文本变没变、参数变没变、层表变没变、企划文案变没变。"""
    def h(s):
        return hashlib.sha256((s or "").encode("utf-8")).hexdigest()[:8]

    changes = []
    for key, label in (("constraints", "硬约束"), ("persona", "人设"), ("style", "风格")):
        a, b = (old["static"].get(key) or ""), (new["static"].get(key) or "")
        if a != b:
            changes.append({"part": f"static.{key}", "label": label,
                            "before": h(a), "after": h(b),
                            "chars_delta": len(b) - len(a)})
    if old["params"] != new["params"]:
        changes.append({"part": "params", "label": "参数",
                        "before": old["params"], "after": new["params"]})
    if old["layers"] != new["layers"]:
        changes.append({"part": "layers", "label": "层表",
                        "before": old.get("budget_total"),
                        "after": new.get("budget_total")})
    old_p = {x["id"]: x for x in old.get("programs") or []}
    new_p = {x["id"]: x for x in new.get("programs") or []}
    for pid in sorted(set(old_p) | set(new_p)):
        if old_p.get(pid) != new_p.get(pid):
            changes.append({"part": f"program.{pid}", "label": f"企划 {pid}",
                            "before": (old_p.get(pid) or {}).get("task_text"),
                            "after": (new_p.get(pid) or {}).get("task_text")})
    return changes


def prompt_bundle_drift(bundle_dir=None, world_dir=None):
    """原件变了没、影响哪些包。

    冻了之后原件改动**不会**自动生效，这正好会重演「我改了约束线上没变」的坑；
    所以必须有个地方主动报出来。只提示，不自动作废。
    """
    world_dir = world_dir or _world_dir()
    now = prompt_bundle_sources(world_dir)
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

"""训练流水线的前置纯逻辑：基座标签、权重体检、候选基座列表、线上档案段、
采样参数行、可执行文件探测。

从 panel.py 的训练流水线抽出，刻意不依赖 panel / panel_events：
- 目录、基座路径、缓存、时钟、标签函数都由调用方注入；
- 权重体检只读传入目录里的 config / 分片 / 权重文件，不自己拼真实 AI_ROOT；
- 不启动训练、不调用 Ollama、不写任何文件。

关键行为（与旧 panel 逐字一致，勿改）：
- base_tag 去掉 instruct/chat/base（不区分大小写，前导 -_ 空格与后随分隔符一并吃掉），
  其余非法字符折成 ``-``，全空回退 ``base``；
- train_base_check 先看 config.json，再看 index.json 的分片清单，缺分片直接判不完整；
  没有清单时按 .safetensors 或 pytorch_model*.bin 兜底；字节数只统计目录下现存文件；
- train_base_list 只列有 config.json 的目录，默认基座排最前，同档「能训 → 没下完」，
  再按名字；扫描签名 = (目录名, mtime)，60 秒内同签名直接复用缓存；
- slug_parts 只认 ``lora_`` 前缀且至少四段：``(基座, 档案, 库)``，库名里的 ``_`` 并回中间段；
- online_persona 取模型名第二段（训练档案），解析不出返回空串；
- mf_lines 先按 num_params 顺序，再按传入字典的插入顺序补未知参数；None / "" 跳过，0 保留；
- exe_ok 绝对路径看 isfile，相对名看 PATH（which）。

兼容替换点：panel 调用时会把自己的 HF_DIR / HF_BASE / _TRAIN_BASE_CACHE / time.time /
train_base_check / base_tag / TRAINED_PREFIX / NUM_PARAMS / os / shutil 注入进来，
外部 monkeypatch panel 上这些名字仍然生效。
"""

import json
import os
import re
import shutil
import time

from . import model_service
from .modelfile_service import NUM_PARAMS

TRAINED_PREFIX = model_service.TRAINED_PREFIX


def base_tag(path):
    """Qwen2.5-7B-Instruct → qwen2.5-7b，用来拼模型名。

    ``instruct``/``chat``/``base`` 这几个词只说明「这是指令版」，不区分任何能力差异，
    出现在哪一段都剥掉 —— 否则 Qwen2.5-7B-Instruct-abliterated-v2 会吐出
    qwen2.5-7b-instruct-abliterated-v2 这种 30 多字的尾巴，模型名很快撞 64 字上限。
    """
    name = os.path.basename(str(path).rstrip("\\/")) or "base"
    name = re.sub(r"(?i)[-_ ]?(instruct|chat|base)(?=[-_ ]|$)", "", name)
    return re.sub(r"[^a-z0-9._-]+", "-", name.lower()).strip("-") or "base"


def train_base_check(path):
    """这份权重能不能直接拿来训。返回 (ready, 原因, 字节数)。

    半份权重是最坑的：config 在、分片缺一个，训练要跑到加载模型才炸，
    前面 teacher 补答案那几十分钟全白花。所以这里按分片清单逐个点。
    """
    if not os.path.isfile(os.path.join(path, "config.json")):
        return False, "没有 config.json", 0
    shards = []
    idxp = os.path.join(path, "model.safetensors.index.json")
    if os.path.isfile(idxp):
        try:
            with open(idxp, encoding="utf-8") as f:
                wmap = (json.load(f) or {}).get("weight_map") or {}
            shards = sorted(set(wmap.values()))
        except (OSError, ValueError):
            return False, "分片清单读不出来", 0
        miss = [s for s in shards if not os.path.isfile(os.path.join(path, s))]
        if miss:
            return False, f"还缺 {len(miss)} 个分片（没下完）", 0
    if not shards:
        names = os.listdir(path)
        shards = [n for n in names if n.endswith(".safetensors")] or [
            n for n in names if n.startswith("pytorch_model") and n.endswith(".bin")
        ]
        if not shards:
            return False, "没有权重文件", 0
    size = 0
    for root, _dirs, files in os.walk(path):
        for fn in files:
            try:
                size += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return True, "", size


def train_base_list(hf_dir, hf_base, *, check, cache=None, now=None, tag=None):
    """hf 目录下所有候选基座。官方 7B 排最前，它是在用的默认。

    没下完的也列出来（前端标「没下完」）：正在下载时能看见进度，总比目录里
    多出一个东西却不显示好。真正开始训练时会被 train_lora_go 挡掉。

    cache 为 None 时只用一次性局部缓存（每次调用都重扫）；panel 把自己的
    _TRAIN_BASE_CACHE 传进来，跨请求复用。now / tag 缺省取本模块的实现。
    """
    now = time.time if now is None else now
    tag = base_tag if tag is None else tag
    if cache is None:
        cache = {"sig": None, "at": 0.0, "items": []}
    try:
        names = sorted(os.listdir(hf_dir))
    except OSError:
        return []
    dirs = [
        os.path.join(hf_dir, n) for n in names if os.path.isdir(os.path.join(hf_dir, n))
    ]
    if not dirs:
        return []
    sig = tuple((os.path.basename(p), os.path.getmtime(p)) for p in dirs)
    at = now()
    if cache["sig"] == sig and at - cache["at"] < 60:
        return cache["items"]
    default_key = os.path.normcase(os.path.abspath(hf_base))
    items = []
    for p in dirs:
        ready, reason, size = check(p)
        if not ready and reason == "没有 config.json":
            continue  # 不是模型目录，不进列表
        items.append(
            {
                "name": os.path.basename(p),
                "path": p,
                "tag": tag(p),
                "ready": ready,
                "reason": reason,
                "size_gb": round(size / 1024**3, 1),
                "default": os.path.normcase(os.path.abspath(p)) == default_key,
            }
        )
    # 默认基座 → 能训的 → 没下完的，同档按名字
    items.sort(key=lambda x: (not x["default"], not x["ready"], x["name"]))
    cache.update({"sig": sig, "at": at, "items": items})
    return items


def online_persona(model, *, parse=None):
    """线上模型名里的「训练档案」段，没有就返回空串。

    判断「这个模型是哪份档案训出来的」只认这里：输出约束/参数比对在两份档案写得差不多时
    会同时命中好几条，模型名不会。
    """
    parse = slug_parts if parse is None else parse
    ps = parse(model or "")
    return ps[1] if ps else ""


def slug_parts(model, *, trained_prefix=TRAINED_PREFIX):
    """lora_{档案}_{库}_{基座}:latest → (基座, 档案, 库)；解析不出返回 None。

    基座固定压在最末一段，档案固定第二段；库名里可能还有 ``_``，所以中间那段整体并回库名。
    返回顺序是 (基座, 档案, 库)，调用方按位取。老命名（mili_… / mili-…）解析不出，
    返回 None，调用方会退回原来的兜底逻辑。
    """
    s = re.sub(r":.*$", "", (model or "").strip())
    if not s.lower().startswith(trained_prefix):
        return None
    parts = s.split("_")
    if len(parts) < 4:
        return None
    return parts[-1], parts[1], "_".join(parts[2:-1])


def mf_lines(params, *, num_params=NUM_PARAMS):
    """把采样参数字典按固定顺序拍成 PARAMETER 行（空值跳过）。"""
    out = []
    for k in num_params + [x for x in (params or {}) if x not in num_params]:
        v = (params or {}).get(k)
        if v not in (None, ""):
            out.append(f"PARAMETER {k} {v}")
    return "\n".join(out)


def exe_ok(path, *, isabs=os.path.isabs, isfile=os.path.isfile, which=shutil.which):
    """绝对路径看文件在不在；相对名（PATH 里的 ollama）看能不能找到。"""
    return isfile(path) if isabs(path) else bool(which(path))

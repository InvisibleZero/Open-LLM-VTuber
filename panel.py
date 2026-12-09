# -*- coding: utf-8 -*-
"""Mili 控制台 —— 把 VTuber 全链路的可调项集中到一个网页里。

启动：
    uv run python panel.py
    然后浏览器打开 http://localhost:12394

设计原则
--------
1. conf.yaml 用 ruamel round-trip 写回，**保留全部注释和顺序**，只改目标字段。
2. Modelfile 只重建 FROM / TEMPLATE 之外的部分（SYSTEM + PARAMETER），模板原样保留。
3. live_bridge.py 的常量按「行首大写变量名」精确替换，注释同步保留。
4. 所有写文件操作先备份，再原子替换，写坏了能回退。
"""

import argparse
import ast
import base64
import functools
import hashlib
import io
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request
import wave
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs, unquote

import panel_events

# ---------------------------------------------------------------- 路径

ROOT = os.path.dirname(os.path.abspath(__file__))
CONF = os.path.join(ROOT, "conf.yaml")
BRIDGE_PY = os.path.join(ROOT, "scripts", "live_bridge.py")
# 桥启动时自己写、每 30 秒摸一次时间戳、退出时删。面板靠它认出「不是我起的桥」：
# 只认自己手里的进程句柄时，面板重启过之后就再也停不掉旧桥，两个桥会抢同一个直播间。
BRIDGE_PID = os.path.join(ROOT, "logs", "bridge.pid")
BRIDGE_PID_FRESH = 90          # 秒。大于心跳间隔的 3 倍，容忍一次卡顿
HTML = os.path.join(ROOT, "panel.html")
PERSONA_LIB = os.path.join(ROOT, "persona_lib.json")
TRAIN_LIB = os.path.join(ROOT, "train_lib.json")
LIVE2D_DIR = os.path.join(ROOT, "live2d-models")

AI_ROOT = r"E:\_AI"
MODELFILE_DIR = os.path.join(AI_ROOT, r"Models\LLM\merged")
MODELFILE = os.path.join(MODELFILE_DIR, "Modelfile.default")   # 兜底名，见 modelfile_path()
GGUF_DIR = os.path.join(AI_ROOT, r"Models\LLM\gguf")
ADAPTER_DIR = os.path.join(AI_ROOT, r"Models\LLM\adapters")
MERGED_DIR = os.path.join(AI_ROOT, r"Models\LLM\merged")
# 模型的「出生证明」：每个训练产物用了哪份档案、哪本库、多少个 teacher、多少条数据。
# 模型名受 Ollama 字符集限制（只允许 A-Za-z0-9 . _ - /）塞不下这些，只能另存一份。
MODEL_META = os.path.join(AI_ROOT, r"Models\LLM\model_meta.json")
TRAIN_DIR = os.path.join(AI_ROOT, r"Projects\LLM-Train")
DATASET_CLEAN = os.path.join(AI_ROOT, r"Workspaces\Datasets\clean")
# 训练库（训练素材）：seeds/<slug>/{meta.json, questions.jsonl, answers/<老师>.jsonl}
SEED_DIR = os.path.join(AI_ROOT, r"Workspaces\Datasets\seeds")
# 训练中间产物按模型名隔离，别再写死一个目录互相覆盖
BUILD_DIR = os.path.join(AI_ROOT, r"Workspaces\Datasets\build")
# 训练基座：hf 目录下每个子目录 = 一份候选（HF 原装权重，不是 Ollama 那个量化包）。
# 目录名就是能力标识，模型名最后一截由 base_tag() 从它推出来。
HF_DIR = os.path.join(AI_ROOT, r"Models\LLM\hf")
HF_BASE = os.path.join(HF_DIR, "Qwen2.5-7B-Instruct")
LLAMACPP_DIR = os.path.join(TRAIN_DIR, "llamacpp")
OLLAMA_EXE = os.path.join(AI_ROOT, r"Ollama\ollama.exe")
QUANTIZE_EXE = os.path.join(AI_ROOT, r"Ollama\lib\ollama\llama-quantize.exe")
QUANT_TAGS = ["Q4_K_M", "Q5_K_M", "Q8_0"]
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,31}$")
FFMPEG_DIR = os.path.join(AI_ROOT, r"z_Tools\FFmpeg")

# IndexTTS-2：独立环境 + 常驻 HTTP 服务，控制台只当客户端
INDEX_TTS_DIR = os.path.join(AI_ROOT, r"Projects\TTS\index-tts")
INDEX_PY = os.path.join(INDEX_TTS_DIR, r".venv\Scripts\python.exe")
INDEX_SERVER = os.path.join(INDEX_TTS_DIR, "tts_server.py")
INDEX_VOICES = os.path.join(AI_ROOT, r"Models\Audio\IndexTTS-2\voices")
INDEX_PACKS = os.path.join(AI_ROOT, r"Models\Audio\IndexTTS-2\voice-packs")
INDEX_SCAN = os.path.join(INDEX_PACKS, "_scan.json")
INDEX_META = os.path.join(AI_ROOT, r"Models\Audio\IndexTTS-2\voices\_meta.json")
# 「试听当前组合」的临时产物。放 voices 的子目录里 —— list_voices() 只扫一层
# 普通文件（os.listdir + isfile），子目录天然进不了音色池，不会污染下拉。
# IndexTTS 的 resolve_voice 接受绝对路径，所以临时文件放哪都能直接合成。
INDEX_PREVIEW = os.path.join(INDEX_VOICES, "_preview")
# 混合音色专用目录（2026-10-21）：**这个目录里的音频一律算混合音色**，
# `blend_` 只是生成时的命名约定、不再是判据。这样上传的原声和拼出来的产物
# 在磁盘上分开，声音听感出问题时能一眼看出是哪一类。
INDEX_BLEND = os.path.join(INDEX_VOICES, "blend")
INDEX_PORT = 9880
AUDIO_EXT = (".wav", ".mp3", ".flac", ".m4a", ".ogg")

# 参考音频统一预处理：去低频隆隆 → 抑制底噪 → 响度对齐。
# 音色库里一半素材是 mp3 转的、或从直播/短视频里截的，底噪和压缩痕迹会被
# CAMPPlus 当成「音色」学走，合成出来就带电音。这几步是实测差异最明显的一组。
DENOISE_AF = "highpass=f=70,afftdn=nr=12:nf=-30:tn=1"
LOUD_AF = "loudnorm=I=-20:TP=-2:LRA=11"
CLEAN_AF = DENOISE_AF + "," + LOUD_AF

OLLAMA_EXE = os.path.join(AI_ROOT, r"Ollama\ollama.exe")
if not os.path.exists(OLLAMA_EXE):
    OLLAMA_EXE = "ollama"
OLLAMA_MODELS = os.path.join(AI_ROOT, r"Models\LLM")
OLLAMA_BASE = "http://127.0.0.1:11434"

UV_EXE = shutil.which("uv") or os.path.expandvars(r"%USERPROFILE%\.local\bin\uv.exe")
PANEL_PORT = 12394

CREATE_NO_WINDOW = 0x08000000
CREATE_NEW_PROCESS_GROUP = 0x00000200
DETACHED_PROCESS = 0x00000008

# 子进程统一环境：本机调用绕过系统代理，ffmpeg 进 PATH
BASE_ENV = dict(os.environ)
BASE_ENV.update({
    "NO_PROXY": "localhost,127.0.0.1,::1",
    "no_proxy": "localhost,127.0.0.1,::1",
    "PATH": FFMPEG_DIR + ";" + BASE_ENV.get("PATH", ""),
    "OLLAMA_MODELS": OLLAMA_MODELS,
    "PYTHONIOENCODING": "utf-8",
    "PYTHONUNBUFFERED": "1",
})

# ---------------------------------------------------------------- 日志

LOG = deque(maxlen=5000)
LOG_LOCK = threading.Lock()
_log_seq = [0]


def log(text, tag="panel"):
    line = str(text).rstrip("\n")
    with LOG_LOCK:
        _log_seq[0] += 1
        LOG.append({"i": _log_seq[0], "t": time.strftime("%H:%M:%S"), "tag": tag, "s": line})
    return line


def log_block(text, tag="panel"):
    for ln in str(text).splitlines():
        log(ln, tag)


# ---------------------------------------------------------------- 埋点
# 一个分发点包一层，40 多个接口全部覆盖，不用逐个改函数。
# 首页和静态资源不记：没有信息量，浏览器每次刷新都会打一遍。
_QUIET_ROUTES = {"/", "/index.html"}
# 只记「用户点了什么」不够，还得知道「谁根本没被记」：favicon 这类浏览器
# 自动请求天天打，进了事件流只会让人在排查时多跳一次。
_UNRECORDED_ROUTES = {"/favicon.ico", "/robots.txt"}
# 轮询类接口只留慢的。/api/logs 一秒一条，全记的话一天几十万行，
# 真实操作全被淹掉；但「它是什么时候变慢的」必须有数据。
_POLL_ROUTES = {"/api/logs", "/api/state", "/api/index/status", "/api/selftest"}
POLL_SLOW_MS = 300
# 这些接口自己写轮次快照，输入原文在那里是权威副本。路由事件只记到没到、多久。
_SNAPSHOT_ROUTES = {"/api/chat/say"}


def _code_version():
    """取 git 短哈希。取不到就写 unknown —— 宁可不知道版本，也不要假装知道。"""
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, timeout=5)
        return (out.stdout or "").strip() or "unknown"
    except Exception:
        return "unknown"


def _config_hash():
    try:
        return hashlib.md5(read_text(CONF).encode("utf-8")).hexdigest()[:12]
    except Exception:
        return "unknown"


_CODE_VERSION = None
_CTX_MTIME = None


def _refresh_event_context():
    """把版本三元组（代码 / 模型 / 配置指纹）登记给埋点。

    每个请求都会调，但只在 conf.yaml 的修改时间变化时才真读一次文件 ——
    os.stat 的代价可以忽略，而 YAML 解析不能每个请求都来一遍。

    没有这三样，昨天的数据和今天的数据不能比：模型换了、人设换了、参数调了，
    数字一变你分不清是优化生效还是换了对象。
    """
    global _CODE_VERSION, _CTX_MTIME
    if _CODE_VERSION is None:
        _CODE_VERSION = _code_version()
        panel_events.panel_events_set_context(code=_CODE_VERSION)
    try:
        mtime = os.path.getmtime(CONF)
    except OSError:
        return
    if mtime == _CTX_MTIME:
        return
    _CTX_MTIME = mtime
    try:
        model = get_path(load_conf(), CONF_FIELDS["llm.model"], "") or ""
    except Exception:
        model = ""
    panel_events.panel_events_set_context(model=model, config=_config_hash())


def _route_span(path, method, payload=None):
    # 有快照的路由不再抄一份 payload：同一份输入在轮次快照里已经是权威副本，
    # 两处都存只会让「改口径」时漏改一边。跳级事件只留「到没到、多久」。
    if path in _SNAPSHOT_ROUTES:
        payload = None
    _refresh_event_context()
    # None 要整个字段省掉，不能留成 {"payload": null} —— 那和「记了但没值」分不开
    extra = {} if payload is None else {"payload": payload}
    sp = panel_events.panel_events_span(path, kind="route", method=method, **extra)
    if path in _POLL_ROUTES:
        sp.min_duration_ms = POLL_SLOW_MS
        sp.set("poll", True)
    return sp


def _mark_span(sp, result):
    """接口返回 {ok: False} 也算失败 —— 它没抛异常，但对用户就是没成功。"""
    if isinstance(result, dict) and result.get("ok") is False:
        sp.fail(result.get("msg") or "ok=False")


# ---------------------------------------------------------------- 工具函数


def no_proxy_open(url, data=None, timeout=10, method=None):
    """绕过系统代理访问本机服务。"""
    body = None
    headers = {}
    if data is not None:
        body = json.dumps(data).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace") or "{}")


def port_open(port, host="127.0.0.1", timeout=0.5):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        return s.connect_ex((host, port)) == 0


def port_pid(port):
    """找出监听指定端口的进程 PID（Windows netstat）。"""
    try:
        out = subprocess.run(["netstat", "-ano"], capture_output=True, text=True,
                             timeout=10, errors="replace").stdout
    except Exception:
        return None
    for line in out.splitlines():
        if f":{port} " in line and "LISTENING" in line:
            parts = line.split()
            if parts:
                try:
                    return int(parts[-1])
                except ValueError:
                    pass
    return None


def kill_tree(pid):
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)],
                   capture_output=True, timeout=20)


def backup(path, keep=10):
    if not os.path.exists(path):
        return None
    stamp = time.strftime("%Y%m%d_%H%M%S")
    dst = f"{path}.bak.{stamp}"
    shutil.copy2(path, dst)
    # 只保留最近 keep 个
    folder = os.path.dirname(path)
    name = os.path.basename(path)
    olds = sorted([f for f in os.listdir(folder) if f.startswith(name + ".bak.")])
    for f in olds[:-keep]:
        try:
            os.remove(os.path.join(folder, f))
        except OSError:
            pass
    return dst


def atomic_write(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    backup(path)
    os.replace(tmp, path)


def read_text(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def ollama_models():
    try:
        data = no_proxy_open(OLLAMA_BASE + "/api/tags", timeout=3)
        return [m.get("name") for m in data.get("models", [])]
    except Exception:
        return []


# 训练产物的命名规范：lora_{训练档案}_{训练库}_{基座tag}，跟 train_lora_go 的 slug 一致。
# 前缀对不上的，都是从 registry 下载的原始模型，界面上一律标「原型」。
# 前缀就是「这是我训的」这个标记：`lora_` 对应控制台的「LoRA 训练」页签，一眼能认。
TRAINED_PREFIX = ("lora_",)


def is_proto(name):
    return not (name or "").lower().startswith(TRAINED_PREFIX)


def proto_flags(models):
    return [m for m in models if is_proto(m)]


def latest_adapter():
    """ADAPTER_DIR 下最近改过的那份 adapter 名，给旧手动流水线兜底用。"""
    try:
        ds = [d for d in os.listdir(ADAPTER_DIR)
              if os.path.isdir(os.path.join(ADAPTER_DIR, d))]
    except Exception:
        return None
    if not ds:
        return None
    return max(ds, key=lambda d: os.path.getmtime(os.path.join(ADAPTER_DIR, d)))


# 模型的「出生证明」。Ollama 只允许 A-Za-z0-9 . _ - /，teacher、数据条数、
# 训练时间这些塞不进名字，只能另存一份映射；界面上和名字拼在一起显示。
def model_meta_read():
    # 用 loose 版：这份文件的顶层就是「模型名 → 出处」的扁平映射，没有 items 字段，
    # 走 _read_json 会被那个「必须是带 items 的库」的校验判成空。
    d = _read_json_loose(MODEL_META, {})
    return d if isinstance(d, dict) else {}


def model_meta_write(model, info):
    d = model_meta_read()
    d[model] = info
    os.makedirs(os.path.dirname(MODEL_META), exist_ok=True)
    _write_json(MODEL_META, d)
    return d


# ---------------------------------------------------------------- conf.yaml
#
# 关键点：**不做 YAML round-trip**。
# ruamel / PyYAML 整份 dump 会把 True 变 true、null 变空、注释重排，
# 一次保存就是几十行无意义 diff。这里改成「按行定位 + 只替换目标值」，
# 文件里其它字节一个都不动。

import yaml  # PyYAML：只用来读取


def load_conf():
    with open(CONF, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def get_path(conf, path, default=None):
    node = conf
    for k in path.split("."):
        try:
            node = node[k]
        except Exception:
            return default
    return node


RE_KEY = re.compile(r"^(\s*)([A-Za-z_][A-Za-z0-9_.-]*)\s*:\s*(.*)$")
RE_BLOCK = re.compile(r"^[|>][+-]?\d*$")


def _scan(lines):
    """扫成 [(行号, 路径元组, 缩进, 原始值)]，跳过注释和块文本内容。"""
    hits, stack, skip_to = [], [], -1
    for i, line in enumerate(lines):
        if i < skip_to:
            continue
        s = line.rstrip("\n")
        if not s.strip() or s.lstrip().startswith("#"):
            continue
        m = RE_KEY.match(s)
        if not m:
            continue
        indent, key, raw = len(m.group(1)), m.group(2), m.group(3).strip()
        while stack and stack[-1][0] >= indent:
            stack.pop()
        path = tuple(k for _, k in stack) + (key,)
        hits.append((i, path, indent, raw))
        if RE_BLOCK.match(raw.split("#")[0].strip()):
            skip_to = _block_end(lines, i, indent)
        stack.append((indent, key))
    return hits


def _split_comment(rest):
    """把「值 + 行内注释」拆开，引号里的 # 不算注释，注释前的空格保留。"""
    q = None
    for idx, ch in enumerate(rest):
        if q:
            if ch == q:
                q = None
        elif ch in "'\"":
            q = ch
        elif ch == "#" and idx > 0 and rest[idx - 1] in " \t":
            k = idx
            while k > 0 and rest[k - 1] in " \t":
                k -= 1
            return rest[:k], rest[k:]
    return rest, ""


def _block_end(lines, i, indent):
    """块文本结束位置：遇到同级或更浅的行就停，空行只在后面跟着同级行时才算结束。"""
    j = i + 1
    n = len(lines)
    while j < n:
        l = lines[j]
        if l.strip():
            if (len(l) - len(l.lstrip())) <= indent:
                break
        else:
            k = j
            while k < n and not lines[k].strip():
                k += 1
            if k >= n or (len(lines[k]) - len(lines[k].lstrip())) <= indent:
                break
        j += 1
    return j


def _fmt_scalar(value, old_raw=""):
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_fmt_scalar(x) for x in value) + "]"
    valpart = _split_comment(old_raw)[0].strip()
    q = valpart[0] if valpart[:1] in ("'", '"') else None
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, int):
        # 原来是 1.0 这种浮点写法就别缩成 1，免得产生无意义的 diff
        if re.fullmatch(r"-?\d+\.\d+", valpart or ""):
            return f"{value}.0"
        return str(value)
    if isinstance(value, float):
        s = f"{value:g}"
        return s if ("." in s or "e" in s) else s + ".0"
    s = str(value)
    if s == "":
        return '""' if q == '"' else "''"
    if q == '"':
        return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return "'" + s.replace("'", "''") + "'"


INT_FIELDS = {"tts.sid", "tts.num_threads", "tts.max_num_sentences", "llm.keep_alive",
              "index.interval_silence", "index.max_tokens", "index.timeout"}


CONF_FIELDS = {
    # 角色
    # conf_uid 同时是 chat_history/<目录名>，记忆以后按它分域；只有「上播」会写它
    "character.conf_uid": "character_config.conf_uid",
    "character.character_name": "character_config.character_name",
    "character.human_name": "character_config.human_name",
    "character.live2d_model_name": "character_config.live2d_model_name",
    "character.persona_prompt": "character_config.persona_prompt",
    # LLM
    "llm.provider": "character_config.agent_config.agent_settings.basic_memory_agent.llm_provider",
    "llm.faster_first_response": "character_config.agent_config.agent_settings.basic_memory_agent.faster_first_response",
    "llm.segment_method": "character_config.agent_config.agent_settings.basic_memory_agent.segment_method",
    "llm.use_mcpp": "character_config.agent_config.agent_settings.basic_memory_agent.use_mcpp",
    "llm.base_url": "character_config.agent_config.llm_configs.ollama_llm.base_url",
    "llm.model": "character_config.agent_config.llm_configs.ollama_llm.model",
    "llm.temperature": "character_config.agent_config.llm_configs.ollama_llm.temperature",
    "llm.keep_alive": "character_config.agent_config.llm_configs.ollama_llm.keep_alive",
    "llm.unload_at_exit": "character_config.agent_config.llm_configs.ollama_llm.unload_at_exit",
    # TTS
    "tts.tts_model": "character_config.tts_config.tts_model",
    # IndexTTS-2
    "index.api_url": "character_config.tts_config.index_tts.api_url",
    "index.speaker": "character_config.tts_config.index_tts.speaker",
    "index.emo_alpha": "character_config.tts_config.index_tts.emo_alpha",
    "index.emo_vector": "character_config.tts_config.index_tts.emo_vector",
    "index.emo_audio": "character_config.tts_config.index_tts.emo_audio",
    "index.use_emo_text": "character_config.tts_config.index_tts.use_emo_text",
    "index.interval_silence": "character_config.tts_config.index_tts.interval_silence",
    "index.max_tokens": "character_config.tts_config.index_tts.max_tokens",
    "index.timeout": "character_config.tts_config.index_tts.timeout",
    # 文本预处理
    "preproc.remove_special_char": "character_config.tts_preprocessor_config.remove_special_char",
    "preproc.ignore_brackets": "character_config.tts_preprocessor_config.ignore_brackets",
    "preproc.ignore_parentheses": "character_config.tts_preprocessor_config.ignore_parentheses",
    "preproc.ignore_asterisks": "character_config.tts_preprocessor_config.ignore_asterisks",
    "preproc.ignore_angle_brackets": "character_config.tts_preprocessor_config.ignore_angle_brackets",
    # 直播
    "live.room_ids": "live_config.bilibili_live.room_ids",
    "live.sessdata": "live_config.bilibili_live.sessdata",
}

BLOCK_FIELDS = {"character.persona_prompt"}


def _yaml_scalar(raw):
    """把 YAML 行里的原始文本还原成可比较的标量。

    不还原的话，「改前」是字符串 "True"、「改后」是布尔 false —— 同一条事件里
    两种类型，事后比对和统计都要额外抹平，而且看不出到底变没变。
    """
    s = (raw or "").strip()
    if s in ("True", "true"):
        return True
    if s in ("False", "false"):
        return False
    if s in ("", "None", "null", "~"):
        return None
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    if re.fullmatch(r"-?\d+\.\d*", s):
        return float(s)
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "'\"":
        return s[1:-1]
    return s


def apply_conf(payload):
    """只改目标行的值，其余字节原样保留。"""
    unknown = [k for k in payload if k not in CONF_FIELDS]
    if unknown:
        raise ValueError("未知配置项: " + ", ".join(unknown))
    if not payload:
        return 0
    # 空值一律拒。界面上数字框清空 = 「不改」（前端根本不提交这一项），
    # 走接口手写一个 null 却会被格式化成字符串 'None' 写进 YAML，
    # 主服务读到它就不是数字了 —— 这种坏值宁可不写。
    # 「不是数」（NaN / 无穷）算同一类：它会被写成 nan.0 这种没人认识的东西。
    def _blank(v):
        return v is None or (isinstance(v, float) and not math.isfinite(v))

    blank = [k for k, v in payload.items() if _blank(v)]
    if blank:
        raise ValueError("这些项不能为空（清空等于不改，请填回原值）: " + ", ".join(blank))

    lines = read_text(CONF).split("\n")
    index = {p: (i, ind, raw) for i, p, ind, raw in _scan(lines)}

    edits = []
    for key, val in payload.items():
        path = tuple(CONF_FIELDS[key].split("."))
        if path not in index:
            raise ValueError(f"conf.yaml 里找不到 {CONF_FIELDS[key]}")
        i, ind, raw = index[path]
        # 原来那一行是数字，就别让文字或空串顶上去（会写成 'None' / '' 这种坏值）。
        # 判「原来是数字」而不是维护一张类型表：清单以后增删字段也不用跟着改。
        old_raw = _split_comment(raw)[0].strip()
        if isinstance(val, str) and re.fullmatch(r"-?\d+(\.\d+)?", old_raw or ""):
            raise ValueError(f"「{key}」是数字项，不能填文字或留空（清空等于不改）")
        if key in INT_FIELDS and val is not None:
            try:
                val = int(float(val))
            except (TypeError, ValueError):
                pass
        is_block = key in BLOCK_FIELDS and isinstance(val, str)
        edits.append((is_block, i, ind, raw, val, key))

    # 从后往前改，避免行号位移
    changes = {}
    for is_block, i, ind, raw, val, key in sorted(edits, key=lambda e: e[1], reverse=True):
        if is_block:
            j = _block_end(lines, i, ind)
            before = "\n".join(lines[i + 1:j])
            pad = " " * (ind + 2)
            body = [(pad + ln) if ln.strip() else "" for ln in str(val).rstrip("\n").split("\n")]
            lines[i + 1:j] = body
            changes[key] = {"old": before, "new": str(val)}
        else:
            m = RE_KEY.match(lines[i])
            _, comment = _split_comment(m.group(3))
            before = _yaml_scalar(_split_comment(raw)[0])
            lines[i] = f"{m.group(1)}{m.group(2)}: {_fmt_scalar(val, m.group(3))}{comment}"
            changes[key] = {"old": before, "new": val}

    atomic_write(CONF, "\n".join(lines))
    # 配置变更单独记一条，记「哪个键、改前是什么、改后是什么」。
    # 以前上播只记「写了 conf n 项」，事后发现模型不对时仍要去翻配置文件比对。
    # 用字典不用列表：字典形式的摘要有 20 个键的余量，列表只留前 5 项，
    # 而上播一次能改十几项，靠后的会被悄悄截掉。
    panel_events.panel_events_span("conf", kind="config", changes=changes,
                                   count=len(changes)).finish()
    return len(payload)


def state_conf():
    conf = load_conf()
    out = {}
    for key, path in CONF_FIELDS.items():
        v = get_path(conf, path)
        if hasattr(v, "tolist"):  # ruamel CommentedSeq
            v = list(v)
        out[key] = v
    # 旧 conf 里还可能拼着「输出约束」哨兵块（v8 起界面上只剩一个「提示词」框）。
    # 这里把哨兵块拆掉、两段并回一整段下发 —— 谁拿这个字段去拼 system 都不会漏掉约束那半。
    persona, style = split_persona(out.get("character.persona_prompt") or "")
    out["character.persona_prompt"] = merge_prompt(persona, style)
    # 没拼过就是空（别拿 Modelfile 整段 SYSTEM 当初始值，那里面还含着人设，粘回去会重复）
    out["style_system"] = (style or "").strip()
    out["system.port"] = get_path(conf, "system_config.port")
    out["system.host"] = get_path(conf, "system_config.host")
    return out


# ---------------------------------------------------------------- 保存作用域（服务端白名单）
# 每个页签只能改自己那几张卡片对应的配置项。前端 SAVE_KEYS 决定「收哪些键」，
# 但那是 JS 里的自觉；真正能拦住「A 页写坏 B 页配置」的是这张表 —— 它由 /api/state 下发，
# 前端直接拿来当收集范围，所以这里就是唯一真源。
# 新增配置项时两处联动：CONF_FIELDS 加路径 → 这里挂到某个 scope（否则任何页面都存不了）。
CONF_SCOPES = {
    # 「char」作用域已删（2026-10-21）：角色基本信息页只写角色存档（persona_lib.json），
    # 不再写 conf —— 线上组合的唯一出口是直播间页「上播」。
    # 前端脏标记用的 char 键表在 panel.html 的 SAVE_KEYS_FALLBACK 里。
    # 语音页：语音只有 IndexTTS-2 一套引擎（2026-10-21 删掉 sherpa 备用引擎与引擎切换），
    # 所以 tts.tts_model 不再可由界面写入，index.api_url 只读展示。原来的 engine / tts 两个作用域已删。
    # 「index」作用域也已删（2026-10-21）：语音页改成纯编辑器，音色 + 情感参数只写
    # 语音存档（voices/_voice_store.json）；线上唯一出口是直播间页「上播」→
    # 上播时直接 apply_conf，不走这个泛型保存门。留着这作用域等于又开一个写入口。
    # 语音页：文本预处理开关
    "preproc": {"preproc.remove_special_char", "preproc.ignore_brackets",
                "preproc.ignore_parentheses", "preproc.ignore_asterisks",
                "preproc.ignore_angle_brackets"},
    # 直播间页（2026-11-02 合并了原「弹幕桥」页）：模型提供方卡
    # 两个作用域故意不合并 —— 它们写的地方不同：live 写 conf.yaml，bridge 写 live_bridge.py
    # 顶部常量。作用域名对应的是「存哪」，不是「在哪个页签」，别按页签去合并。
    # llm.model 2026-11-02 从白名单里摘掉了：模型属于直播档案，唯一写入口是「上播」。
    "llm": {"llm.provider", "llm.keep_alive",
            "llm.faster_first_response", "llm.unload_at_exit"},
    # 直播间页：B 站直播间（conf.yaml 的 live 段）
    "live": {"live.room_ids", "live.sessdata"},
}


def check_scope(kind, payload):
    """校验这次要写的键是否都属于 kind 这个页签。返回不在范围内的键（空 = 通过）。"""
    allowed = CONF_SCOPES.get(kind)
    if allowed is None:
        raise ValueError(f"未知的保存作用域 {kind!r}（可选：{', '.join(sorted(CONF_SCOPES))}）")
    extra = sorted(k for k in payload if k not in allowed)
    if extra:
        raise ValueError(f"「{kind}」页无权修改：{', '.join(extra)}")
    return extra


# ---------------------------------------------------------------- 线上输出约束的哨兵块
# 运行时走 /v1/chat/completions，openai_compatible_llm 每次都会把 system 塞进请求，
# Ollama 收到显式 system 就不再读 Modelfile 的 SYSTEM —— 所以 Modelfile 里那段配置在线上等于不存在。
# 想让「线上输出约束」每轮都生效，唯一可靠的办法是把它拼进 conf.yaml 的 persona_prompt。
# UI 上「系统提示词」和「输出约束」始终是两个框：保存时 join 成一段，读回来时 split 开。
# 老配置里可能残留 `MILI-STYLE` 标记（v4 前后用过），正则兼容两种写法，新写入一律 ONLINE-STYLE。
STYLE_BEGIN = "### >>> ONLINE-STYLE >>>"
STYLE_END = "### <<< ONLINE-STYLE <<<"
STYLE_RE = re.compile(
    r"\n*^### (?:>>>|<<<)[ \t]*(?:ONLINE|MILI)-STYLE[ \t]*(?:>>>|<<<)[ \t]*\n(.*?)^### (?:>>>|<<<)[ \t]*(?:ONLINE|MILI)-STYLE[ \t]*(?:>>>|<<<)[ \t]*\n?",
    re.S | re.M)


def split_persona(text):
    """拆成 (纯人设, 线上输出约束)。没找到哨兵块时后者返回 None，表示「还没配过线上约束」。"""
    t = text or ""
    m = STYLE_RE.search(t)
    if not m:
        return t.strip("\n"), None
    persona = (t[:m.start()] + t[m.end():]).strip("\n")
    return persona, m.group(1).strip("\n")


def join_persona(persona, style):
    """把线上输出约束拼回人设末尾。幂等：约束为空就返回原样的人设。"""
    p = split_persona(persona)[0]     # 万一传进来的已经带块，先剥掉再拼，避免嵌套
    s = (style or "").strip("\n")
    if not s:
        return p
    return f"{p}\n\n{STYLE_BEGIN}\n{s}\n{STYLE_END}\n"


def merge_prompt(persona, style):
    """把两段拼成一整段提示词（v8 起界面上只有一个框）。

    和 join_persona 的区别：这个**不加哨兵块**，纯粹两段文字接起来。
    空段直接跳过，所以两段都空时返回空串。"""
    parts = [(persona or "").strip("\n"), (style or "").strip("\n")]
    return "\n\n".join(p for p in parts if p).strip("\n")


# ---------------------------------------------------------------- 人设库
# 人设库存的是「整页快照」：角色基本信息（名字/称呼/Live2D/模型）+ 线上系统提示词。
# 训练层那三样（人设 / teacher输出约束 / 采样参数）在另一个库 train_lib，两边各存各的。
# 读取只填到面板输入框，真正生效还得点保存——
# 这样来回比较几版时，不会每点一次就把线上配置换掉。

PERSONA_MAX = 60

# 2026-10-21：DEFAULT_LLM_MODEL 已删。它当年是「人设各带一个模型，没指定就用它」的兜底，
# 现在模型归线上组合（conf 的 llm.model + 直播间页「上播」），存档不记模型，这个默认值没处可用了。


def lib_name_clean(name):
    """把名字里的连续空白压成一个空格（两侧去干净）。

    中性工具：角色存档和训练档案都用它做名字整形，不属于任何一边。"""
    return re.sub(r"\s+", " ", str(name or "")).strip()


def lib_name_key(name):
    """判重键：不管大小写、也不管空格落在哪 —— "Mili v2" / "mili  V2" / "miliV2" 算同一个。

    中性工具：两套存档库共用，跟库本身无关（以前挂在 _persona_ 前缀下，
    训练模块引用它 6 次，看上去像跨模块越界）。"""
    return re.sub(r"\s+", "", str(name or "")).casefold()


# 存档名同时是模型名的一段，而 Ollama 只收 A-Za-z0-9 . _ - /，
# 所以名字从源头就卡成 ASCII：英文写不进去的，训出来的模型名也拼不出来。
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$")


def _name_norm(name):
    """把名字收拾成能进模型名的形状：空格换连字符、砍掉首尾杂符。

    「init v2」→「init-v2」，用户不用记规则。"""
    s = re.sub(r"\s+", "-", lib_name_clean(name))
    s = re.sub(r"-{2,}", "-", s)
    return s.strip("-._")


def _name_check(name, what="档案名"):
    if NAME_RE.match(name or ""):
        return None
    return (f"{what}只能用 字母 / 数字 / . _ -，32 字以内，且不能以符号开头。"
            f"模型名会原样用它，Ollama 不接受中文；中文说明请写「备注」。")


def _read_json(path, fallback):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and isinstance(data.get("items"), list):
                return data
        except Exception as e:
            log(f"{os.path.basename(path)} 读取失败，按空库处理：{e}", "error")
    return fallback


def _write_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


# ---------------------------------------------------- 两个存档系统（v5）
# 角色存档 persona_lib.json —— 只放运行层：每轮拼进 system 的东西（conf.yaml）
# 训练档案 train_lib.json  —— 只放训练层：烧进权重 / 写 Modelfile 的东西
# 两边用「同名」关联，但**互不覆盖**：改角色不动训练档案，改训练档案也不动角色。
# 想同时存两套？两个页面各点一次，名字起一样的就行。

def persona_lib():
    return _persona_migrate(_read_json(PERSONA_LIB, {"version": 7, "items": []}))


def _v6_upgrade(data):
    """v5 → v6：输出约束与采样参数回到角色存档。

    初值从同名训练档案复制（那正是 v5 时它们在的地方），之后两边各管各的：
    训练档案只管 teacher 和样本，角色存档只管线上。
    """
    tdata = train_lib()
    tmap = {lib_name_key(x.get("name")): x for x in tdata["items"]}
    for it in data["items"]:
        src = tmap.get(lib_name_key(it.get("name"))) or {}
        if "style_system" not in it:
            it["style_system"] = (src.get("style_system") or "").strip()
        if "params" not in it:
            it["params"] = dict(src.get("params") or {})
    dropped = 0
    for x in tdata["items"]:
        if "params" in x:
            x.pop("params")
            dropped += 1
    if dropped:
        train_write(tdata)
    data["version"] = 6
    _write_json(PERSONA_LIB, data)
    log(f"存档升到 v6：输出约束和采样参数归角色存档（{len(data['items'])} 条）", "persona")
    return data


def _persona_v7(data):
    """v6 → v7：角色存档去掉「模型」字段。

    模型是**线上组合**的一部分（conf 里正在跑哪个权重），不是「这个人是谁」的一部分。
    存档里留一份模型名，等于同一个事实存两份：概览切一次模型就得反写一遍所有存档，
    而且「与当前配置一致」这种标记会因为模型名对不上而永远判错。
    现在要换模型只有一条路：直播间页「上播」。"""
    dropped = 0
    for it in data.get("items", []):
        if "llm_model" in it:
            it.pop("llm_model")
            dropped += 1
    data["version"] = 7
    _write_json(PERSONA_LIB, data)
    if dropped:
        log(f"角色存档升到 v7：去掉 {dropped} 条里的「模型」字段（模型归线上组合，不归存档）",
            "persona")
    return data


def _persona_v8(data):
    """v7 → v8：线上「系统提示词」和「输出约束」合并成一个「提示词」。

    界面上本来就是两段拼成一整段发出去的（哨兵块只是给程序留的切分口），
    分成两个框只会让人以为它们是两件事。这里把 style_system 的内容并到
    system_prompt 末尾，字段删掉；哨兵块解析保留，用来兼容 conf 里的旧配置。
    """
    merged = 0
    for it in data.get("items", []):
        style = (it.pop("style_system", None) or "").strip()
        if not style:
            continue
        base = (it.get("system_prompt") or "").rstrip()
        it["system_prompt"] = (base + "\n\n" + style).strip() + "\n"
        merged += 1
    data["version"] = 8
    _write_json(PERSONA_LIB, data)
    if merged:
        log(f"角色存档升到 v8：{merged} 条的「输出约束」并进「提示词」", "persona")
    return data


def _persona_migrate(data):
    """v1 只存提示词和名字/称呼；v2 补 Live2D、输出约束、采样参数；v3 曾补 LLM 模型；
    v4 拆成 system/train 两份；v5 把训练层整个搬去 train_lib.json；
    v6 把输出约束和采样参数搬回角色存档（训练档案只留人设 + teacher输出约束）；
    v7 把「模型」拿掉 —— 存档只描述这个人是谁，跑到哪个权重上是线上组合的事；
    **v8 把线上「系统提示词」和「输出约束」合成一个「提示词」**（界面上两个框合并）。

    ⚠ 唯一一处**故意保留的跨库写**：v5/v6 的搬迁必须动 train_lib（当年两套数据混在一起）。
    只对 version < 8 的老数据生效，当前库已是 v8，这条路走不到；
    新代码请一律不要在这里碰训练档案。
    """
    ver = data.get("version", 1)
    if ver >= 8:
        return data
    if ver >= 7:
        return _persona_v8(data)
    if ver >= 6:
        return _persona_v8(_persona_v7(data))
    if ver == 5:
        return _persona_v7(_v6_upgrade(data))
    snap = _chara_snapshot(load_conf())
    movers = []
    for it in data["items"]:
        if ver < 2:
            it.setdefault("live2d", snap["live2d"])
        p = it.get("prompt") or it.get("system_prompt") or ""
        it.setdefault("system_prompt", p)
        movers.append({
            "name": it.get("name") or "",
            "train_prompt": it.pop("train_prompt", None) or p,
            "style_system": it.pop("style_system", None) or "",
            "params": it.pop("params", None) or {},
            "saved_at": it.get("saved_at") or "",
            "ts": it.get("ts") or 0,
        })
        it.pop("prompt", None)          # v4 的兼容别名，v5 起彻底不要了
    data["version"] = 5
    _write_json(PERSONA_LIB, data)

    # 训练档案库：同名的已存在就不动，免得覆盖用户后来改过的那份
    tdata = train_lib()
    have = {lib_name_key(x.get("name")) for x in tdata["items"]}
    added = 0
    for m in movers:
        if not m["train_prompt"].strip() and not m["style_system"].strip():
            continue
        if lib_name_key(m["name"]) in have:
            continue
        tdata["items"].append({
            "name": m["name"],
            "train_prompt": m["train_prompt"],
            "style_system": m["style_system"],
            "params": m["params"],
            "saved_at": m["saved_at"] or time.strftime("%Y-%m-%d %H:%M"),
            "ts": m["ts"] or round(time.time(), 3),
            "note": f"从人设库 v{ver} 拆出来的训练层",
        })
        have.add(lib_name_key(m["name"]))
        added += 1
    if added:
        train_write(tdata)
    log(f"存档拆成两套：角色 {len(data['items'])} 条（persona_lib.json）、"
        f"训练 {added} 条搬进 train_lib.json", "persona")
    return _persona_v8(_persona_v7(_v6_upgrade(data)))


def persona_write(data):
    _write_json(PERSONA_LIB, data)


def train_lib():
    return _read_json(TRAIN_LIB, {"version": 1, "items": []})


def train_write(data):
    _write_json(TRAIN_LIB, data)


def _chara_snapshot(conf):
    """角色存档的快照：只看 conf.yaml 的运行层字段。

    v8 起「输出约束」并进了「提示词」，所以这里只给合并后的一整段：
    旧 conf 里如果还带着哨兵块，split 之后照样并回来 ——
    不这么干的话，存档里是纯文本、conf 里带哨兵块，比对会永远判成「没生效」。
    模型不在里面：那是线上组合，存档不记（v7 起）。"""
    raw = get_path(conf, CONF_FIELDS["character.persona_prompt"], "") or ""
    persona, style = split_persona(raw)
    return {
        "system_prompt": merge_prompt(persona, style),
        "character_name": get_path(conf, CONF_FIELDS["character.character_name"], "") or "",
        "human_name": get_path(conf, CONF_FIELDS["character.human_name"], "") or "",
        "live2d": get_path(conf, CONF_FIELDS["character.live2d_model_name"], "") or "",
    }


def _num_params(params):
    """Modelfile 里的参数是字符串，库里可能存的是数字，比较前统一成 float。"""
    out = {}
    for k, v in (params or {}).items():
        try:
            out[k] = round(float(v), 6)
        except (TypeError, ValueError):
            out[k] = str(v)
    return out


# 2026-10-20：`_strip_persona()` / `_train_snapshot()` 已删。
# 它们的存在前提是「训练档案的 style/params 就是线上 Modelfile 的值」，
# 现在这两样归角色存档，训练档案只剩人设 + teacher输出约束，读 Modelfile 反推毫无意义。


def persona_ensure():
    """第一次打开时，把现在这套配置备份成角色存档的「初始人设」，免得改乱了回不去。

    **只碰角色存档**：训练档案库是另一套库，它的初始内容由用户自己写/自己存，
    这里不代劳（2026-10-22 起）。"""
    data = persona_lib()
    if os.path.exists(PERSONA_LIB):
        return data
    snap = _chara_snapshot(load_conf())
    if not snap["system_prompt"]:
        return data
    entry = {"name": "初始人设", "saved_at": time.strftime("%Y-%m-%d %H:%M"),
             "ts": round(time.time(), 3), "note": "首次打开时从 conf.yaml 自动备份"}
    entry.update(snap)
    entry["params"] = _num_params(parse_modelfile().get("params") or {})
    data["items"].append(entry)
    persona_write(data)

    # 训练档案库不在这里初始化：两套库各管各的，角色存档的首次备份没有理由
    # 顺手往训练库里塞一条（以前会，于是「互不相干」只做到了写入层）。
    log("存档已初始化：当前配置存成「初始人设」（只写角色存档，训练档案库不碰）", "persona")
    return data


def persona_list(conf=None):
    data = persona_ensure()
    if conf is None:
        conf = load_conf()
    cur = _chara_snapshot(conf)
    onp = online_persona()
    out = []
    for it in data["items"]:
        system = it.get("system_prompt") or ""
        # v8 起只有一个「提示词」：active 只比它 + Live2D 两样。
        # 模型不参与（v7 起存档不记模型名）：它由直播间页「上播」决定，
        # 以前拿存档里的模型名去比 conf，切一次模型所有存档就集体变成「没生效」。
        active = (system.strip() == cur["system_prompt"].strip()
                  and (it.get("live2d") or "") == cur["live2d"])
        out.append({
            "name": it.get("name") or "",
            "system_chars": len(system.strip()),
            "style_chars": 0,          # v8 前是「输出约束」字数，已并进 system_chars
            "params": _num_params(it.get("params") or {}),
            "saved_at": it.get("saved_at") or "",
            "ts": it.get("ts") or 0,
            "note": it.get("note") or "",
            "character_name": it.get("character_name") or "",
            "human_name": it.get("human_name") or "",
            "live2d": it.get("live2d") or "",
            "conf_uid": it.get("conf_uid") or "",
            "active": bool(cur["system_prompt"]) and active,
            # 线上模型名里的档案段说了算：两份存档 system 只差一个换行时，上面那套比对会指错
            "online": bool(onp) and lib_name_key(it.get("name")) == lib_name_key(onp),
        })
    out.sort(key=lambda x: (x["ts"], x["saved_at"]), reverse=True)
    # 运行层完全相同的条目可能不止一条，只认最新的那条
    seen = False
    for it in out:
        if it["active"]:
            if seen:
                it["active"] = False
            seen = True
    return out


def train_list():
    data = train_lib()
    onp = online_persona()
    out = []
    for it in data["items"]:
        style = (it.get("style_system") or "").strip()
        out.append({
            "name": it.get("name") or "",
            "train_chars": len((it.get("train_prompt") or "").strip()),
            "style_chars": len(style),
            "saved_at": it.get("saved_at") or "",
            "ts": it.get("ts") or 0,
            "note": it.get("note") or "",
            # 「哪份训练档案正在用」只看模型名的档案段（online）。训练档案不参与线上配置，
            # 所以没有 active 这个字段 —— 以前恒发 False，前端还得写个永假分支兜着。
            "online": bool(onp) and lib_name_key(it.get("name")) == lib_name_key(onp),
        })
    out.sort(key=lambda x: (x["ts"], x["saved_at"]), reverse=True)
    return out


def persona_save(body):
    """存「角色存档」：只收运行层，训练字段一律忽略。

    前端就算还在 body 里带「模型」，这里也不收 —— v7 起存档不记模型（归线上组合）。"""
    name = _name_norm(body.get("name"))
    sp = body.get("system_prompt")
    if sp is None:
        sp = body.get("prompt")            # 旧前端兼容
    sp = (sp or "").strip()
    if not name:
        return {"ok": False, "msg": "先给这个存档起个名字，方便以后回溯"}
    err = _name_check(name, "角色存档名")
    if err:
        return {"ok": False, "msg": err}
    if len(name) > PERSONA_MAX:
        return {"ok": False, "msg": f"名字太长（{len(name)} 字），{PERSONA_MAX} 字以内"}
    if not sp:
        return {"ok": False, "msg": "系统提示词是空的，没什么可存的"}

    data = persona_ensure()
    key = lib_name_key(name)
    same = next((it for it in data["items"] if lib_name_key(it.get("name")) == key), None)
    if same and not body.get("overwrite"):
        return {"ok": False, "exists": True, "name": same.get("name"),
                "msg": f"角色存档里已经有个叫「{same.get('name')}」的（{same.get('saved_at')}），"
                       f"换个名字，或者确认覆盖"}

    # 覆盖时没带的字段保留原值，避免只改提示词却把角色名 / Live2D 清空
    def _field(k):
        v = body[k] if k in body else (same or {}).get(k)
        return (v or "").strip()

    # 采样参数不跟着上面那套「没带就留原值」：它是整组一起改的，
    # 传了空 dict 说明前端清空了，不该再找回旧值。
    ps = body.get("params")
    if isinstance(ps, dict):
        params = ps
    else:
        params = (same or {}).get("params") or {}

    # v8 起只剩一个「提示词」框。刷新前的旧页面还会带 style_system，
    # 有内容就并到末尾 —— 不然那段约束会随着这次保存凭空消失。
    sp = merge_prompt(sp, body.get("style_system"))

    # 会话标识（conf_uid）：决定聊天历史/记忆域，跟角色存档走。可留空（出包时会拦），
    # 但填了就得合格式；覆盖时没带就留原值，避免只改提示词却把记忆域清掉。
    conf_uid = body.get("conf_uid")
    if conf_uid is None:
        conf_uid = (same or {}).get("conf_uid") or ""
    conf_uid = (conf_uid or "").strip()
    if conf_uid and not re.match(r"^[a-z][a-z0-9_-]{2,23}$", conf_uid):
        return {"ok": False,
                "msg": "会话标识（conf_uid）只能是 3~24 位小写字母/数字/连字符（它同时是聊天历史目录名）"}

    entry = {
        "name": same.get("name") if same else name,
        "system_prompt": sp + "\n",
        # style_system 不再写入：这个字段只剩「读旧数据」一个用途（见 _persona_v8）
        "params": params,
        "character_name": _field("character_name"),
        "human_name": _field("human_name"),
        "live2d": _field("live2d"),
        "conf_uid": conf_uid,
        "saved_at": time.strftime("%Y-%m-%d %H:%M"),
        "ts": round(time.time(), 3),
    }
    if same:
        same.update(entry)
        msg = f"已覆盖角色存档「{entry['name']}」"
    else:
        data["items"].append(entry)
        msg = f"已保存角色存档「{name}」，库里共 {len(data['items'])} 条"
    persona_write(data)
    log(msg, "persona")
    return {"ok": True, "msg": msg, "name": entry["name"], "items": persona_list()}


def train_save(body):
    """存「训练档案」：只收训练层（人设 + teacher输出约束），不碰 conf.yaml、不碰角色存档。"""
    name = _name_norm(body.get("name"))
    tp = (body.get("train_prompt") or "").strip()
    style = (body.get("style_system") or "").strip()
    if not name:
        return {"ok": False, "msg": "先给这份训练档案起个名字（建议和角色存档同名）"}
    err = _name_check(name, "训练档案名")
    if err:
        return {"ok": False, "msg": err}
    if len(name) > PERSONA_MAX:
        return {"ok": False, "msg": f"名字太长（{len(name)} 字），{PERSONA_MAX} 字以内"}
    if not tp and not style:
        return {"ok": False, "msg": "人设和 teacher输出约束都是空的，没什么可存的"}

    data = train_lib()
    key = lib_name_key(name)
    same = next((it for it in data["items"] if lib_name_key(it.get("name")) == key), None)
    if same and not body.get("overwrite"):
        return {"ok": False, "exists": True, "name": same.get("name"),
                "msg": f"训练档案里已经有个叫「{same.get('name')}」的（{same.get('saved_at')}），"
                       f"换个名字，或者确认覆盖"}
    entry = {
        "name": same.get("name") if same else name,
        "train_prompt": tp + ("\n" if tp else ""),
        "style_system": style + ("\n" if style else ""),
        "saved_at": time.strftime("%Y-%m-%d %H:%M"),
        "ts": round(time.time(), 3),
    }
    if same:
        same.update(entry)
        msg = f"已覆盖训练档案「{entry['name']}」"
    else:
        data["items"].append(entry)
        msg = f"已保存训练档案「{name}」，库里共 {len(data['items'])} 份"
    train_write(data)
    log(msg, "persona")
    return {"ok": True, "msg": msg, "name": entry["name"], "items": train_list()}


def _persona_find(name):
    key = lib_name_key(name)
    if not key:
        return None, None
    data = persona_ensure()
    return data, next((x for x in data["items"] if lib_name_key(x.get("name")) == key), None)


def _train_find(name):
    key = lib_name_key(name)
    if not key:
        return None, None
    data = train_lib()
    return data, next((x for x in data["items"] if lib_name_key(x.get("name")) == key), None)


def _train_touch(data, it, changed, label):
    if not changed:
        return {"sync": True, "changed": False, "sync_name": it.get("name"),
                "sync_msg": f"训练档案「{it.get('name')}」没变"}
    it["saved_at"] = time.strftime("%Y-%m-%d %H:%M")
    it["ts"] = round(time.time(), 3)
    train_write(data)
    log(f"已把{label}同步回训练档案「{it.get('name')}」（{', '.join(changed)}）", "persona")
    return {"sync": True, "changed": True, "sync_name": it.get("name"),
            "sync_msg": f"已更新训练档案「{it.get('name')}」"}


# 2026-10-21：`persona_sync_chara()` / `_persona_touch()` 已删。
# 它们的活是「把刚写进 conf 的运行层反写回角色存档」。现在两件事都不成立了：
# · 保存角色页只写存档（save_chara → persona_save），不写 conf，没什么可回写的；
# · 直播间页「上播」只是换线上模型，存档里根本没有「模型」字段可同步（v7）。
# 留着只会让「存档只由编辑器写」这条不变量再破一次。


def train_sync(name, body):
    """保存训练档案后，只把训练层写回**训练档案库**。conf.yaml 一个字不碰。"""
    data, it = _train_find(name)
    if not it:
        return {"sync": False, "sync_msg": f"训练档案里没有「{name}」，这次改动没有落库" if name else ""}
    changed = []
    for field in ("train_prompt", "style_system"):
        if field not in body:
            continue
        v = (body.get(field) or "").strip()
        if (it.get(field) or "").strip() != v:
            it[field] = v + ("\n" if v else "")
            changed.append(field)
    return _train_touch(data, it, changed, "训练档案")


def _active_chara():
    """与当前 conf 一致的那条角色存档。

    直接复用 persona_list() 的判定，保证训练页默认档案和角色页那个「当前生效」是同一个名字
    （内容完全相同的两条存档，手写遍历会取到最早那条，对不上）。"""
    for p in persona_list():
        if p.get("active"):
            _d, it = _persona_find(p["name"])
            return it
    return None


def train_default():
    """训练页那两个框的初始值 —— **只从训练档案里取**。

    以前这里会去问角色存档（线上提示词是什么、线上正用哪份），结果是打开训练页
    看到的是角色页的内容，两套库看着像串在一起。现在彻底断开：
    ① 模型名反推出的那份训练档案（"线上模型是它训的"这个信息本来就属于训练侧）；
    ② 没有就取最近保存的一份；
    ③ 库里空着就返回空 —— 不拿线上的文字来凑，要写就自己写。
    """
    items = train_lib()["items"]
    hit = None
    onp = online_persona()
    if onp and items:
        hit = next((x for x in items if lib_name_key(x.get("name")) == lib_name_key(onp)), None)
    if hit is None and items:
        # 兜底：取最近保存的那份。用户刚点完「保存训练档案」，那就是他现在的意图。
        hit = max(items, key=lambda x: (x.get("ts") or 0))
    hit = hit or {}
    return {
        "name": hit.get("name") or "",
        "train_prompt": (hit.get("train_prompt") or "").strip(),
        "style_system": (hit.get("style_system") or "").strip(),
    }


def persona_load(name):
    key = lib_name_key(name)
    for it in persona_ensure()["items"]:
        if lib_name_key(it.get("name")) == key:
            return {"ok": True, "item": it}
    return {"ok": False, "msg": f"角色存档里没有「{name}」"}


def train_load(name):
    key = lib_name_key(name)
    for it in train_lib()["items"]:
        if lib_name_key(it.get("name")) == key:
            return {"ok": True, "item": it}
    return {"ok": False, "msg": f"训练档案里没有「{name}」"}


def persona_delete(name, force=False):
    """删一份角色存档。

    只拦一种：**这份的内容就是 conf 里正在用的那段提示词**（active）。删了线上照跑
    （文本还在 conf 里），但以后没法再用这份存档把配置切回来，而且存档里的采样参数
    （除温度外）只在存档和 Modelfile 里有。所以走「先拒一次 → 前端二次确认 → force」。

    `online`（模型名里那段档案名）**不拦**：它只说明「这个权重是哪份训出来的」，
    删掉存档不影响线上任何一个字节。以前连它一起拦，后果是线上「模型 A + 文本 B」
    混搭时两条都被锁死，一条都删不掉。
    """
    key = lib_name_key(name)
    data = persona_ensure()
    me = next((r for r in persona_list() if lib_name_key(r.get("name")) == key), None)
    if me and me.get("active") and not force:
        return {"ok": False, "need_force": True,
                "msg": f"「{me.get('name')}」的内容就是线上现在用的那段提示词。"
                       f"删掉它线上照跑（文本还在 conf 里），但以后没法再用这份存档切回来了，"
                       f"存档里的采样参数也会跟着没。"}
    keep = [it for it in data["items"] if lib_name_key(it.get("name")) != key]
    if len(keep) == len(data["items"]):
        return {"ok": False, "msg": f"角色存档里没有「{name}」"}
    data["items"] = keep
    persona_write(data)
    log(f"已删除角色存档「{name}」（配置和训练档案都没动）", "persona")
    return {"ok": True, "msg": f"已删除角色存档「{name}」", "items": persona_list()}


def train_delete(name):
    key = lib_name_key(name)
    data = train_lib()
    keep = [it for it in data["items"] if lib_name_key(it.get("name")) != key]
    if len(keep) == len(data["items"]):
        return {"ok": False, "msg": f"训练档案里没有「{name}」"}
    data["items"] = keep
    train_write(data)
    log(f"已删除训练档案「{name}」（配置和角色存档都没动）", "persona")
    return {"ok": True, "msg": f"已删除训练档案「{name}」", "items": train_list()}


# ---------------------------------------------------------------- Modelfile

# num_gpu 不在里面：PARAM_META 没有它的条目，前端渲染时会直接跳过，
# 也就永远改不到 —— 界面上看不见的字段不该留在契约里（2026-10-21 清掉）。
NUM_PARAMS = ["temperature", "top_p", "min_p", "repeat_penalty", "repeat_last_n",
              "num_predict", "num_ctx"]
PARAM_META = {
    "temperature":   {"label": "温度 temperature", "min": 0, "max": 1.5, "step": 0.05,
                      "hint": "越高越发散，0.7~0.9 适合闲聊，1.1+ 容易跑偏"},
    "top_p":         {"label": "top_p", "min": 0.1, "max": 1, "step": 0.01,
                      "hint": "采样候选范围，0.9 常用"},
    "min_p":         {"label": "min_p", "min": 0, "max": 0.3, "step": 0.01,
                      "hint": "过滤低概率词，防止说出离谱内容"},
    "repeat_penalty": {"label": "重复惩罚 repeat_penalty", "min": 1, "max": 1.6, "step": 0.01,
                       "hint": "越高越不爱复读；太高会让句子变得别扭"},
    "repeat_last_n": {"label": "重复检测窗口 repeat_last_n", "min": 0, "max": 512, "step": 16,
                      "hint": "往回看多少个 token 判断重复"},
    "num_predict":   {"label": "回复长度上限 num_predict", "min": 20, "max": 512, "step": 10,
                      "hint": "直播建议 80~150，太长会念很久"},
    "num_ctx":       {"label": "上下文窗口 num_ctx", "min": 2048, "max": 32768, "step": 1024,
                      "hint": "记忆长度。低于 16384 时，长直播里历史会顶满、把 system 整段挤掉（实测会忘记自己是谁）"},
}

MF_RE_SYSTEM = re.compile(r'SYSTEM\s+"""(.*?)"""', re.S)
MF_RE_TEMPLATE = re.compile(r'TEMPLATE\s+"""(.*?)"""', re.S)
MF_RE_FROM = re.compile(r"^\s*FROM\s+(.+)$", re.M)
MF_RE_PARAM = re.compile(r"^\s*PARAMETER\s+(\S+)\s+(.+?)\s*$")


def modelfile_path():
    """线上模型对应的 Modelfile。

    每个训练产物都有一份同名 Modelfile（Modelfile.lora_init_base-v2_qwen2.5-7b），
    所以路径跟模型名走、不能写死。顺序：当前线上模型同名文件 → 最近修改的那份 → 兜底名。
    模型改名/换模型后这里自动跟上，不用再手工同步一处常量。
    """
    slug = re.sub(r":.*$", "", get_path(load_conf(), CONF_FIELDS["llm.model"], "") or "")
    if slug:
        p = os.path.join(MODELFILE_DIR, f"Modelfile.{slug}")
        if os.path.isfile(p):
            return p
    if os.path.isdir(MODELFILE_DIR):
        ds = [os.path.join(MODELFILE_DIR, f) for f in os.listdir(MODELFILE_DIR)
              if f.startswith("Modelfile.") and os.path.isfile(os.path.join(MODELFILE_DIR, f))]
        if ds:
            return max(ds, key=os.path.getmtime)
    return MODELFILE


def parse_modelfile():
    p = modelfile_path()
    txt = read_text(p) if os.path.exists(p) else ""
    from_m = MF_RE_FROM.search(txt)
    tpl_m = MF_RE_TEMPLATE.search(txt)
    sys_m = MF_RE_SYSTEM.search(txt)
    params, stops = {}, []
    for line in txt.splitlines():
        m = MF_RE_PARAM.match(line)
        if not m:
            continue
        k, v = m.group(1), m.group(2)
        if k == "stop":
            stops.append(v)
        else:
            params[k] = v
    return {
        "from": from_m.group(1).strip() if from_m else "",
        "template": tpl_m.group(1) if tpl_m else "",
        "system": sys_m.group(1).strip("\n") if sys_m else "",
        "params": params,
        "stops": stops or ['"<|im_end|>"', '"<|im_start|>"'],
    }


def modelfile_target():
    """写入目标：优先线上模型同名文件；没有就按这个名字新建。

    和 modelfile_path() 的区别是「不往别的模型身上写」—— 当前模型还没自己的 Modelfile 时，
    新建 Modelfile.<模型名>，而不是把最近改过的那份覆盖掉。
    """
    slug = re.sub(r":.*$", "", get_path(load_conf(), CONF_FIELDS["llm.model"], "") or "")
    if slug:
        return os.path.join(MODELFILE_DIR, f"Modelfile.{slug}")
    return modelfile_path()


def write_modelfile(system, params, keep_stops=True):
    cur = parse_modelfile()
    lines = [f"FROM {cur['from']}", ""]
    if cur["template"]:
        lines += ['TEMPLATE """' + cur["template"] + '"""', ""]
    if system.strip():
        lines += ['SYSTEM """' + system.strip("\n") + '"""', ""]
    order = NUM_PARAMS + [k for k in params if k not in NUM_PARAMS]
    for k in order:
        if k in params and params[k] not in (None, ""):
            lines.append(f"PARAMETER {k} {params[k]}")
    if keep_stops:
        for s in cur["stops"]:
            lines.append(f"PARAMETER stop {s}")
    text = "\n".join(lines).rstrip() + "\n"
    atomic_write(modelfile_target(), text)
    return text


def coerce_param(k, v):
    if k in NUM_PARAMS or k in ("repeat_last_n", "num_predict", "num_ctx"):
        if isinstance(v, bool):
            return int(v)
        f = float(v)
        return int(f) if f == int(f) and k not in ("temperature", "top_p", "min_p", "repeat_penalty") else f
    return v


# ---------------------------------------------------------------- live_bridge 常量

BRIDGE_FIELDS = {
    "MIN_CHAR": {"type": int, "label": "最短字数", "min": 1, "max": 20,
                 "hint": "少于这个字数忽略（单个“啊”没意义）"},
    "MAX_CHAR": {"type": int, "label": "最长字数", "min": 10, "max": 200,
                 "hint": "超过这个字数忽略，防刷长文"},
    "USER_COOLDOWN": {"type": float, "label": "同用户冷却（秒）", "min": 0, "max": 120, "step": 1,
                      "hint": "同一个人的两条弹幕最小间隔"},
    "DANMAKU_COOLDOWN": {"type": float, "label": "两条回复最小间隔（秒）", "min": 0, "max": 30, "step": 0.5,
                         "hint": "太短会撞上服务端会话清理竞态，建议 ≥5"},
    "WAIT_REPLY_TIMEOUT": {"type": float, "label": "等回复超时（秒）", "min": 5, "max": 120, "step": 1,
                           "hint": "超过这个时间强制解阻塞"},
    "QUEUE_MAX": {"type": int, "label": "排队上限", "min": 1, "max": 50,
                  "hint": "队列满了丢最旧的"},
    "DUPLICATE_WINDOW": {"type": float, "label": "复读检测窗口（秒）", "min": 0, "max": 300, "step": 5,
                         "hint": "窗口内相同内容只处理一次"},
    "GIFT_MIN_INTERVAL": {"type": float, "label": "礼物致谢间隔（秒）", "min": 0, "max": 60, "step": 1,
                          "hint": "两次礼物致谢的最小间隔"},
}

BRIDGE_RE = re.compile(r"^(\s*)([A-Z][A-Z0-9_]*)\s*=\s*(.+?)\s*(#.*)?$")
BRIDGE_SENS_RE = re.compile(r"^DEFAULT_SENSITIVE\s*=\s*\[(.*?)^\]", re.S | re.M)


def live_bridge_sens_words(block):
    """把 DEFAULT_SENSITIVE 的中括号里面那段解析成词列表。

    写入走 json.dumps、读取以前用正则 `"([^"]*)"` 截引号之间的内容 ——
    两边不是同一套规则，遇到转义就断：`a"b` 读回来只剩 `a\\`，
    带反斜杠的词每存一次多一个反斜杠。块本身就是合法的 Python 列表，
    所以整段按字面量解析，解析不了才退回旧正则（保底读得到东西）。
    """
    if not block:
        return []
    try:
        got = ast.literal_eval("[" + block + "]")
    except (ValueError, SyntaxError):
        return re.findall(r'"([^"]*)"', block)
    return [str(x) for x in got if isinstance(x, str)]


def live_bridge_parse():
    txt = read_text(BRIDGE_PY)
    vals = {}
    for line in txt.splitlines():
        m = BRIDGE_RE.match(line)
        if m and m.group(2) in BRIDGE_FIELDS:
            raw = m.group(3).strip()
            try:
                vals[m.group(2)] = float(raw)
            except ValueError:
                pass
    m = BRIDGE_SENS_RE.search(txt)
    words = live_bridge_sens_words(m.group(1) if m else "")
    return {"values": vals, "sensitive": words}


def live_bridge_write(values=None, sensitive=None):
    txt = read_text(BRIDGE_PY)
    if values:
        for name, val in values.items():
            if name not in BRIDGE_FIELDS:
                raise ValueError(f"未知常量 {name}")
            spec = BRIDGE_FIELDS[name]
            # 范围校验放在写盘之前：滑块本身夹住了，但接口是公开的，
            # 手写请求能把 0 写成 999，界面上看不出异常、线上却再也不回话。
            try:
                num = float(val)
            except (TypeError, ValueError):
                raise ValueError(f"{spec['label']} 不是数字")
            lo, hi = spec.get("min"), spec.get("max")
            if lo is not None and num < lo:
                raise ValueError(f"{spec['label']} 不能小于 {lo}")
            if hi is not None and num > hi:
                raise ValueError(f"{spec['label']} 不能大于 {hi}")
            if spec["type"] is int:
                val = int(round(num))
            else:
                val = f"{num:g}" if num != int(num) else f"{num:.1f}"
            pat = re.compile(rf"^(\s*{name}\s*=\s*)(.+?)(\s*#.*)?$", re.M)

            def repl(m):
                return f"{m.group(1)}{val}{m.group(3) or ''}"

            new, n = pat.subn(repl, txt)
            if n == 0:
                raise ValueError(f"没找到常量 {name}")
            txt = new
    if sensitive is not None:
        items = [w.strip() for w in sensitive if w.strip()]
        m = BRIDGE_SENS_RE.search(txt)
        current = live_bridge_sens_words(m.group(1) if m else "")
        if current != items:  # 内容没变就不动，避免无意义的换行重排
            body = "\n".join('    ' + json.dumps(w, ensure_ascii=False) + "," for w in items)
            block = "DEFAULT_SENSITIVE = [\n" + body + "\n]"
            new, n = BRIDGE_SENS_RE.subn(lambda _: block, txt)
            if n == 0:
                raise ValueError("没找到 DEFAULT_SENSITIVE 列表")
            txt = new
    atomic_write(BRIDGE_PY, txt)


def live_bridge_pid_file():
    """读 pid 文件，返回 (进程号, 还在喘气吗)。

    桥每 30 秒摸一次文件时间戳，所以「时间戳新鲜」就等于它还活着。
    不用「按 PID 查进程」是因为被强杀时不删文件，PID 也可能被复用；
    而时间戳自己会过期，天然不会认错。
    """
    try:
        if time.time() - os.path.getmtime(BRIDGE_PID) > BRIDGE_PID_FRESH:
            return 0, False
        with open(BRIDGE_PID, encoding="utf-8") as f:
            pid = int((f.read() or "0").strip() or 0)
        return pid, pid > 0
    except (OSError, ValueError):
        return 0, False


def live_bridge_running():
    return bool(Ctl.bridge_proc and Ctl.bridge_proc.poll() is None)


def live_bridge_status():
    """一份完整状态，给 /api/state 和前端共用。

    running  有没有桥在跑（自己起的 + 外面起的都算）
    own      这次面板起的，句柄在手，停起来最干脆
    external 靠 pid 文件认出来的，也能停，只是不归这次启动管
    dirty    参数存了但桥还在跑旧值 —— 界面必须提醒重启，否则「改了没生效」
    """
    own = live_bridge_running()
    pid, alive = live_bridge_pid_file()
    ext = (not own) and alive
    return {
        "running": own or ext,
        "own": own,
        "external": ext,
        "pid": (Ctl.bridge_proc.pid if own else (pid if ext else 0)),
        "dirty": bool(Ctl.bridge_dirty) and (own or ext),
    }


def live_bridge_start():
    log('live.bridge.start')
    if live_bridge_status()["running"]:
        return {"ok": False, "msg": "弹幕桥已经在跑了"}
    if not port_open(12393):
        return {"ok": False, "msg": "主服务没启动，弹幕桥连不上"}
    # 没填直播间号时桥起来也会立刻自己退出。以前这里直接回「已启动」，
    # 用户看着绿灯几秒后自己灭，只能去翻日志找原因 —— 挡在门口更省事。
    try:
        rooms = get_path(load_conf(), CONF_FIELDS["live.room_ids"], [])
    except Exception:              # noqa: BLE001
        rooms = []
    if isinstance(rooms, str):
        rooms = re.split(r"[,，\s]+", rooms)
    if not [r for r in (rooms or []) if str(r).strip()]:
        return {"ok": False, "msg": "还没填直播间号，先到「直播间」页填上再启动"}
    Ctl.bridge_proc = _spawn([UV_EXE, "run", "python", "scripts/live_bridge.py"], ROOT, "bridge")
    Ctl.bridge_dirty = False       # 新起的进程读的就是刚存进去的值
    return {"ok": True, "msg": "弹幕桥已启动"}


def live_bridge_stop():
    log('live.bridge.stop')
    stopped = False
    if live_bridge_running():
        kill_tree(Ctl.bridge_proc.pid)
        Ctl.bridge_proc = None
        stopped = True
    else:
        pid, alive = live_bridge_pid_file()
        if alive:
            log(f"停止外部启动的弹幕桥（进程 {pid}）", "bridge")
            kill_tree(pid)
            stopped = True
    if not stopped:
        return {"ok": False, "msg": "弹幕桥没在运行"}
    try:
        os.remove(BRIDGE_PID)      # 留着新鲜时间戳会让下一次误判成「还在跑」
    except OSError:
        pass
    log("已停止弹幕桥", "bridge")
    return {"ok": True, "msg": "已停止"}


# ---------------------------------------------------------------- 进程管理

class Ctl:
    server = None
    bridge = None
    bridge_proc = None
    bridge_dirty = False           # 参数存过但桥还没重启（界面要标黄提醒）
    index = None
    ollama = None


def _spawn(cmd, cwd, tag, detached=False):
    """detached=True 用于 Ollama：脱离控制台，关面板窗口 / Ctrl+C 不会把它一起带走。"""
    log(f"$ {' '.join(cmd)}  (cwd={cwd})", tag)
    flags = CREATE_NEW_PROCESS_GROUP
    if detached:
        flags |= DETACHED_PROCESS
    p = subprocess.Popen(cmd, cwd=cwd, env=BASE_ENV, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                         errors="replace", bufsize=1, creationflags=flags)

    def pump():
        for line in p.stdout:
            log(line, tag)
        p.wait()
        log(f"[进程退出] returncode={p.returncode}", tag)

    threading.Thread(target=pump, daemon=True).start()
    return p


def server_status():
    """主播进程（12393）的状态 —— **概览「运行状态」卡的唯一数据源**。

    以前这里只有 running/pid/port，而更全的那份探测（`server_probe`：启动时间、
    conf 有没有在启动后被改过）被塞进了 `/api/index/status` 的返回里。结果
    「重启主服务」按钮的提示语得去 **IndexTTS 的接口**里拿 **主服务**的数据 ——
    一个块的状态挂在另一个块的接口上，看代码永远猜不到数据从哪来。
    2026-10-22 合并：这里给全，`index_status()` 不再代发。

    `running` 仍按端口判断（不是按 PID）：PID 偶尔拿不到，但端口开着就是能连，
    换成 PID 会让「停止」按钮在边缘情况下变灰。
    """
    running = port_open(12393)
    pid = port_pid(12393) if running else None
    started = proc_start_time(pid)
    try:
        conf_mtime = os.path.getmtime(CONF)
    except OSError:
        conf_mtime = None
    # 启动时间 +5 秒的容差：进程起来那几秒自己也会写一次 conf，别把那次当成用户改动
    stale = bool(started and conf_mtime and conf_mtime > started + 5)
    return {
        "running": running,
        "pid": pid,
        "port": 12393,
        "started": round(started, 0) if started else None,
        "started_at": time.strftime("%H:%M", time.localtime(started)) if started else None,
        "conf_changed_at": time.strftime("%H:%M", time.localtime(conf_mtime)) if conf_mtime else None,
        "stale": stale,
    }


def start_server():
    if port_open(12393):
        return {"ok": False, "msg": "12393 已在运行，先停止再启动"}
    Ctl.server = _spawn([UV_EXE, "run", "run_server.py"], ROOT, "server")
    # 等端口起来（最多 40 秒）
    for _ in range(80):
        time.sleep(0.5)
        if port_open(12393):
            return {"ok": True, "msg": "服务已启动 http://localhost:12393"}
    return {"ok": True, "msg": "已启动，但端口还没就绪，看日志确认"}


def stop_server():
    if Ctl.server and Ctl.server.poll() is None:
        kill_tree(Ctl.server.pid)
        Ctl.server = None
        log("已停止服务（本面板启动的进程）", "server")
    else:
        pid = port_pid(12393)
        if pid:
            kill_tree(pid)
            log(f"已停止占用 12393 的进程 PID={pid}", "server")
    time.sleep(1)
    return {"ok": True, "msg": "已停止" if not port_open(12393) else "仍在运行，可能被别的进程拉起"}


# ---------------- 桌宠客户端（官方 Electron 版） ----------------
# 网页控制台点按钮 → 带调试端口拉起客户端 → 通过 CDP 往渲染进程注入 setMode('pet')。
# 为什么要绕这一道：客户端里 mode 是 useState("window") 起步、不落盘，主进程也不解析
# 命令行参数，所以「启动即桌宠」只能靠注入 window.api.setMode —— 不改它源码的唯一办法。
DESK_CDP = 9222
DESK = {"proc": None, "mode": "", "_at": 0, "_st": None}


def desk_exe():
    """找客户端 exe：先看约定安装目录，再扫 %LOCALAPPDATA%\\Programs。"""
    fixed = r"E:\_AI\z_Tools\open-llm-vtuber\open-llm-vtuber-electron.exe"
    if os.path.isfile(fixed):
        return fixed
    base = os.path.expandvars(r"%LOCALAPPDATA%\Programs")
    if os.path.isdir(base):
        for d in sorted(os.listdir(base)):
            if "vtuber" not in d.lower():
                continue
            sub = os.path.join(base, d)
            for f in sorted(os.listdir(sub)):
                if f.lower().endswith(".exe") and "vtuber" in f.lower():
                    return os.path.join(sub, f)
    return ""


def desk_proc_running():
    # 不能用 /FI 过滤：Image Name 列会截断到 25 字符（open-llm-vtuber-electron.），
    # 完整名匹配反而查不到，所以拉全量再按片段比对。
    try:
        # 中文 Windows 下 tasklist 输出是 GBK，遇到解不了的字节会抛 UnicodeDecodeError，
        # 不带 errors 的话整段被 except 吞掉，永远返回 False（踩过）。
        out = subprocess.run(["tasklist"], capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=8,
                             creationflags=CREATE_NO_WINDOW)
        txt = (out.stdout or "").lower()
        if not txt:
            out = subprocess.run(["tasklist"], capture_output=True, timeout=8,
                                 creationflags=CREATE_NO_WINDOW)
            txt = (out.stdout or b"").decode("gbk", "replace").lower()
        return "vtuber-electron" in txt
    except Exception:
        return False


def desk_cdp(expr, timeout=8):
    """在客户端渲染进程里执行一段 JS（客户端需带 --remote-debugging-port 启动）。"""
    import urllib.request as _ur
    try:
        op = _ur.build_opener(_ur.ProxyHandler({}))
        tabs = json.loads(op.open(f"http://127.0.0.1:{DESK_CDP}/json/list", timeout=3).read())
    except Exception as e:
        return {"ok": False, "msg": f"调试端口没开（{type(e).__name__}）"}
    page = next((t for t in tabs if t.get("type") == "page" and t.get("webSocketDebuggerUrl")), None)
    if not page:
        return {"ok": False, "msg": "客户端里没有可注入的页面"}
    try:
        import websocket
        ws = websocket.create_connection(
            page["webSocketDebuggerUrl"], timeout=timeout,
            http_proxy_host="", http_no_proxy=["127.0.0.1", "localhost"])
    except Exception as e:
        return {"ok": False, "msg": f"连不上调试通道：{e}"}
    try:
        ws.send(json.dumps({"id": 1, "method": "Runtime.evaluate",
                            "params": {"expression": expr, "returnByValue": True}}))
        for _ in range(30):
            msg = json.loads(ws.recv())
            if msg.get("id") != 1:
                continue
            res = msg.get("result") or {}
            if res.get("exceptionDetails"):
                desc = ((res["exceptionDetails"].get("exception") or {}).get("description") or "")
                return {"ok": False, "msg": "JS 抛错：" + desc[:120].replace("\n", " ")}
            return {"ok": True, "value": (res.get("result") or {}).get("value")}
        return {"ok": False, "msg": "CDP 没回包"}
    except Exception as e:
        return {"ok": False, "msg": f"注入失败：{e}"}
    finally:
        try:
            ws.close()
        except Exception:
            pass


def desk_status(force=False):
    now = time.time()
    if not force and DESK.get("_at") and now - DESK["_at"] < 5:
        return DESK["_st"]
    exe = desk_exe()
    st = {"installed": bool(exe), "exe": exe, "name": os.path.basename(exe) if exe else "",
          "running": desk_proc_running(), "debug": port_open(DESK_CDP), "mode": DESK.get("mode") or ""}
    DESK["_at"], DESK["_st"] = now, st
    return st


def desk_start(mode="pet"):
    if mode not in ("pet", "window"):
        return {"ok": False, "msg": "mode 只能是 pet 或 window"}
    exe = desk_exe()
    if not exe:
        return {"ok": False, "msg": "没找到桌宠客户端。先装 open-llm-vtuber-1.2.1-setup.exe，"
                                    "装到 E:\\_AI\\z_Tools\\open-llm-vtuber 最省事"}
    pre = ""
    if not port_open(12393):
        r = start_server()
        pre = f"，{r['msg']}"
        log(f"桌宠要连主服务，先拉起 12393：{r['msg']}", "desk")
    if desk_proc_running() and not port_open(DESK_CDP):
        return {"ok": False, "msg": "客户端已经在跑，但不是从面板启动的（没开调试端口），注入不进去。"
                                    "用右下角托盘 → Pet Mode 切，或先退出客户端再点这里"}
    if not desk_proc_running():
        env = dict(BASE_ENV)
        env["NO_PROXY"] = env["no_proxy"] = "localhost,127.0.0.1,::1"
        # 这两个会把 Electron 拖进 Node 模式，启动直接报 bad option 退出（实测 rc=9）
        for k in ("ELECTRON_RUN_AS_NODE", "NODE_OPTIONS"):
            env.pop(k, None)
        args = [exe, f"--remote-debugging-port={DESK_CDP}", "--remote-allow-origins=*",
                "--no-sandbox", "--disable-gpu-sandbox"]
        p = subprocess.Popen(args, cwd=os.path.dirname(exe), env=env,
                             creationflags=CREATE_NEW_PROCESS_GROUP | DETACHED_PROCESS,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        DESK["proc"] = p
        log(f"已启动桌宠客户端 PID={p.pid}（调试端口 {DESK_CDP}）", "desk")
        for _ in range(60):
            time.sleep(0.5)
            if port_open(DESK_CDP):
                break
    else:
        log("客户端已在跑，直接切模式", "desk")
    # 等前端真正就绪：window.api 挂上还不够，React 的 useEffect 要等首帧渲染完才注册
    # pre-mode-changed 监听。注入早了事件石沉大海，窗口会卡在 opacity=0 的中间态（踩过）。
    r = {"msg": "超时"}
    ok_api = False
    ready_js = ("!!(window.api && window.api.setMode"
                " && document.querySelector('canvas')"
                " && document.querySelector('canvas').width > 0)")
    for _ in range(50):
        r = desk_cdp(ready_js)
        if r.get("ok") and r.get("value"):
            ok_api = True
            break
        time.sleep(0.5)
    if not ok_api:
        return {"ok": False, "msg": f"客户端起来了，但页面没渲染完（{r.get('msg')}）。用托盘菜单切，或关掉客户端重试"}
    time.sleep(1.2)
    r = desk_cdp(f"window.api.setMode('{mode}'); 'ok'")
    if not r.get("ok"):
        return {"ok": False, "msg": f"切模式失败：{r.get('msg')}"}
    # 校验真切过去了；万一没成，退回窗口模式，别留个看不见的透明窗口
    time.sleep(1.0)
    chk = desk_cdp("JSON.stringify({w: innerWidth, sw: screen.availWidth})")
    try:
        info = json.loads(chk.get("value") or "{}")
        if mode == "pet" and info.get("w", 0) < info.get("sw", 1) * 0.9:
            desk_cdp("window.api.setMode('window'); 'ok'")
            return {"ok": False, "msg": "桌宠模式没生效（窗口没铺满），已退回窗口模式，再点一次试试"}
    except Exception:
        pass
    DESK["mode"] = mode
    DESK["_at"] = 0
    log(f"已切到{'桌宠' if mode == 'pet' else '窗口'}模式", "desk")
    return {"ok": True, "msg": f"已切到{'桌宠' if mode == 'pet' else '窗口'}模式{pre}"}


# ---------------- 我说的话（真实语料） ----------------
# 对话本身每条都实时落盘（chat_history），这里只是把「人说的」抽出来汇总。
# 只留提问不留回答：回答是当前模型生成的，拿去训练属于自我蒸馏。
CORPUS_DIR = r"E:\_AI\Workspaces\Datasets\corpus"
TRAIN_PROJ = os.path.normpath(os.path.join(ROOT, "..", "..", "LLM-Train"))
COLLECT_PY = os.path.join(TRAIN_PROJ, "collect_corpus.py")
CORPUS = {"_at": 0, "_st": None}


def corpus_status(force=False):
    now = time.time()
    if not force and CORPUS.get("_at") and now - CORPUS["_at"] < 10:
        return CORPUS["_st"]
    jl = os.path.join(CORPUS_DIR, "daily.jsonl")
    n = chars = 0
    mtime = ""
    if os.path.isfile(jl):
        try:
            for line in open(jl, encoding="utf-8"):
                line = line.strip()
                if line:
                    n += 1
                    chars += len(json.loads(line).get("text") or "")
            mtime = time.strftime("%m-%d %H:%M", time.localtime(os.path.getmtime(jl)))
        except Exception:
            pass
    st = {"dir": CORPUS_DIR, "exists": os.path.isfile(jl), "count": n,
          "chars": chars, "at": mtime, "script": os.path.isfile(COLLECT_PY)}
    CORPUS["_at"], CORPUS["_st"] = now, st
    return st


def corpus_collect():
    if not os.path.isfile(COLLECT_PY):
        return {"ok": False, "msg": f"找不到抽取脚本：{COLLECT_PY}"}
    try:
        p = subprocess.run([sys.executable, COLLECT_PY, "--quiet"], cwd=TRAIN_PROJ,
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=180, creationflags=CREATE_NO_WINDOW)
    except Exception as e:
        return {"ok": False, "msg": f"跑失败了：{e}"}
    if p.returncode != 0:
        log((p.stderr or p.stdout or "")[:400], "corpus")
        return {"ok": False, "msg": f"脚本返回 {p.returncode}，看日志"}
    st = corpus_status(force=True)
    # 汇总产物是 daily.jsonl（顺带出一份人看的 md）。训练和编辑器读的是 questions.jsonl，
    # 所以这里顺手并一次 —— 不然点完「重新汇总」，上面列表还是空的。
    norm = corpus_merge_questions()
    log(f"语料已汇总：{st['count']} 条 / {st['chars']} 字 → {st['dir']}", "corpus")
    return {"ok": True,
            "msg": f"共 {st['count']} 条 / {st['chars']} 字；{norm.get('msg') or ''}",
            "sources": source_summary()}


# ---------------- 训练素材源（三源同构） ----------------
#
# 能喂给训练的东西有三种，以前只有「训练库」进得了流水线，「我说的话」只是张统计卡。
# 现在三者同构 —— 一个源 = 一个目录：
#
#     <目录>/questions.jsonl        只存问题（id / q / src / at）
#     <目录>/answers/<老师>.jsonl   答案本（同一个问题可以有好几本，不同老师各写一份）
#
#   seeds  训练库    Workspaces\Datasets\seeds\<库>\
#   corpus 我说的话  Workspaces\Datasets\corpus\     从直播历史汇总去重后的真人提问
#   live   直播历史  Workspaces\Datasets\live\       原始台账，一条不落，自己去挑
#
# 同构的好处：编辑器一套代码通吃三个源；训练时对每个勾选的源跑同一段装配再合并去重。
# 「用不用这个源」落在 Workspaces\Datasets\train_sources.json，不写 conf.yaml ——
# 它是训练页自己的状态，跟线上跑什么无关。

SOURCE_KINDS = ("seeds", "corpus", "live")
# regression 不是训练源（不参与训练），但和另外三个一样可编辑、可看 ——
# 它是训练库的 role=regression 子集，复用训练库目录，只按 role 过滤题目。
SOURCE_EDITABLE = ("seeds", "corpus", "live", "regression")
SOURCE_LABEL = {"seeds": "训练库", "corpus": "我说的话", "live": "直播历史",
                "regression": "回归测试库"}
SOURCE_HINT = {
    "seeds": "人工或 teacher 造的问答对，有答案、质量最高",
    "corpus": "从直播历史汇总去重后的真人提问，还没答案",
    "live": "原始对话台账，一条不落，自己挑哪些能用",
    "regression": "只存不训的题（role=regression），teacher 答过当黄金基线，装配被门禁跳过",
}
LIVE_DIR = os.path.join(AI_ROOT, r"Workspaces\Datasets\live")
SOURCE_CFG = os.path.join(AI_ROOT, r"Workspaces\Datasets\train_sources.json")
CHAT_HIST_DIR = os.path.join(ROOT, "chat_history")
SOURCE_QFILE = "questions.jsonl"
SOURCE_TAG = "train"
# 一个问题想要几个答案。存进 questions.jsonl 的 want 字段，缺省按这个来。
# 3 = 同一个问题给三种说法：模型不会只学会一句模板，又不会把 teacher 的时间
# 花在「第 4、第 5 种说法」上（多出来的那几条对训练几乎没有新增信息）。
# 必须和 answer_assemble.py 的 WANT_DEFAULT 一致 —— 两边不一样，界面说答够了、
# 训练却说还差，第一条命令就退出。
SOURCE_WANT_DEFAULT = 3
SOURCE_WANT_MAX = 10


def sources_cfg():
    """哪些源参与训练。开关存盘，刷新页面不丢。"""
    raw = _read_json_loose(SOURCE_CFG) or {}
    out = {}
    for k in SOURCE_KINDS:
        it = raw.get(k) or {}
        out[k] = {"on": bool(it.get("on")), "lib": (it.get("lib") or "").strip()}
    # 头一回打开时给个能用的默认：有库就把训练库勾上，另外两个默认不参与
    if not os.path.isfile(SOURCE_CFG):
        libs = seeds_list()
        out["seeds"]["lib"] = libs[0]["slug"] if libs else ""
        out["seeds"]["on"] = bool(libs)
    return out


def sources_cfg_save(body):
    cur = sources_cfg()
    for k in SOURCE_KINDS:
        if k not in (body or {}):
            continue
        it = body.get(k) or {}
        if "on" in it:
            cur[k]["on"] = bool(it.get("on"))
        if "lib" in it:
            cur[k]["lib"] = (it.get("lib") or "").strip()
    os.makedirs(os.path.dirname(SOURCE_CFG), exist_ok=True)
    _write_json(SOURCE_CFG, cur)
    return {"ok": True, "msg": "已保存", "sources": source_summary()}


def source_dir(kind, lib=""):
    """某个源的目录。seeds 要指明是哪一本库，另外两个各只有一份。

    回归测试库（regression）复用训练库目录：回归题物理上就躺在训练库的 questions.jsonl 里，
    只是 role=regression，所以目录完全一样，靠 source_questions 按 role 过滤。
    """
    if kind in ("seeds", "regression"):
        if not SLUG_RE.match(lib or ""):
            return ""
        return os.path.join(SEED_DIR, lib)
    if kind == "corpus":
        return CORPUS_DIR
    if kind == "live":
        return LIVE_DIR
    return ""


def _source_write_jsonl(path, rows):
    """整份重写 jsonl。写临时文件再换，中途崩了不会留下半份。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def _source_row_id(idx, question):
    return hashlib.md5(f"{idx}|{question}".encode("utf-8")).hexdigest()[:12]


def source_want(row):
    """一条问题想要几个答案。没写过这个字段的老数据按默认值算。"""
    try:
        n = int(row.get("want") or SOURCE_WANT_DEFAULT)
    except (TypeError, ValueError):
        n = SOURCE_WANT_DEFAULT
    return max(1, min(SOURCE_WANT_MAX, n))


def source_questions(kind, lib=""):
    """某源的问题清单（还没合答案）。

    同一个问句在这里只会出现一次 —— 多个答案挂在答案本的同一个编号下，
    不再靠「复制一份问题、换个编号」来表达多答案。
    """
    d = source_dir(kind, lib)
    if not d:
        return []
    qp = os.path.join(d, SOURCE_QFILE)
    if not os.path.isfile(qp):
        if kind == "corpus":
            # 语料汇总的老产物：只有 text，没有 id，先按行序号补一个
            dj = os.path.join(d, "daily.jsonl")
            if os.path.isfile(dj):
                out = []
                for i, row in enumerate(_answer_read_jsonl(dj)):
                    q = (row.get("text") or "").strip()
                    if q:
                        out.append({"id": _source_row_id(i, q), "q": q,
                                    "at": row.get("ts") or "",
                                    "src": row.get("conf") or "",
                                    "want": SOURCE_WANT_DEFAULT,
                                    "role": "train"})
                return out
        return []
    out, seen = [], set()
    for i, row in enumerate(_answer_read_jsonl(qp)):
        q = (row.get("q") or "").strip()
        pid = row.get("id") or _source_row_id(i, q)
        if not q or pid in seen:
            continue
        role = row.get("role") or "train"
        # regression 视图只看回归题；seeds 视图只看训练题（缺省即训练）。
        # 这样「训练库」和「回归测试库」两个 tab 共用一份文件，却各看各的。
        if kind == "regression" and role != "regression":
            continue
        if kind == "seeds" and role == "regression":
            continue
        seen.add(pid)
        out.append({"id": pid, "q": q, "at": row.get("at") or "",
                    "src": row.get("src") or "", "want": source_want(row),
                    "role": role})
    return out


def source_books(kind, lib=""):
    """这个源下所有答案本（一个老师一本）。

    `teacher` 优先读头行记的真名（`qwen2.5:14b`），只有老本子没头行时才退回文件名
    （`qwen2.5-14b`）—— 文件名是把冒号换成短横之后的产物，拿它当老师名显示，
    会出现「下拉写 qwen2.5-14b、每条答案却写着 from qwen2.5:14b」这种对不上的怪相。
    """
    d = source_dir(kind, lib)
    ad = os.path.join(d, "answers") if d else ""
    if not ad or not os.path.isdir(ad):
        return []
    out = []
    for f in sorted(os.listdir(ad)):
        if not f.endswith(".jsonl"):
            continue
        p = os.path.join(ad, f)
        raw = _answer_read_jsonl(p)
        head = next((r for r in raw if r.get("_head")), None) or {}
        rows = [r for r in raw if not r.get("_head")]
        out.append({
            "book": f,
            "teacher": (head.get("teacher") or "").strip() or f[:-6],
            "count": len([r for r in rows if (r.get("a") or "").strip()]),
            "at": time.strftime("%m-%d %H:%M", time.localtime(os.path.getmtime(p))),
            "mtime": os.path.getmtime(p),
        })
    out.sort(key=lambda b: -b["mtime"])
    return out


def source_answer_aid(row, idx=0):
    """一条答案自己的编号。

    老答案本里一行只有「问题编号」，没有「答案编号」—— 一个问题想挂第二条答案时
    没法单独指定改哪一条。这里按「问题编号 + 答案正文」算一个编号，老数据不改盘、
    读出来就有编号；新写的行直接带 aid 落盘。

    **绝不能把行号算进去**：删掉中间一条之后，后面每一行的行号都会往前挪一格，
    界面手里那个 aid 立刻失效（表现是「这条答案已经不在了」），而且删一条会把
    邻行算成的另一个编号。代价是「同一个问题、一字不差的重复答案」会算出同一个
    编号 —— 那种重复本来就该合并，删除时也只删第一条。
    """
    aid = (row.get("aid") or "").strip()
    if aid:
        return aid
    seed = f"{row.get('id') or ''}|{row.get('a') or ''}"
    return hashlib.md5(seed.encode("utf-8")).hexdigest()[:12]


def source_answer_map(kind, lib, book):
    """一本答案本 → {条目编号: [行, 行...]}。没有答案的行不算命中。

    返回**列表**而不是单行：一个问题本来就允许有好几个答案（want 那个参数就是要这个）。
    以前返回单行，同编号的第二条会把第一条顶掉 —— 表现就是「明明存了、列表里只剩一条」。
    """
    d = source_dir(kind, lib)
    if not d or not book:
        return {}
    p = os.path.join(d, "answers", os.path.basename(book))
    out = {}
    for i, row in enumerate(_answer_read_jsonl(p)):
        if row.get("_head"):
            continue
        pid = row.get("id") or ""
        if not pid or not (row.get("a") or "").strip():
            continue
        row = dict(row, aid=source_answer_aid(row, i))
        out.setdefault(pid, []).append(row)
    return out


def source_best_book(kind, lib=""):
    """不指定老师时用哪本答案本：覆盖条目最多的那本，平手取最近改的。

    顺序上 `source_books` 已按修改时间倒序，所以 max 遇到平手会保留靠前的（更新的）。
    """
    best, best_n = "", -1
    for b in source_books(kind, lib):
        if b["count"] > best_n:
            best, best_n = b["book"], b["count"]
    return best


def answer_matches(row, question):
    """这条答案算不算「照着这版问题写的」。

    有问句指纹就比指纹；**没有指纹的行用问题正文兜底** —— 早期手写的行不带 q_hash，
    一律判过期会让它们每轮都被当成待重答，界面上也会显示成「问题改过」。
    """
    qh = row.get("q_hash")
    if qh:
        return qh == answer_qhash(question)
    rq = (row.get("q") or "").strip()
    if not rq:
        # 既没指纹也没正文：没有任何依据说它过期，就别判过期。
        # 判过期会「每轮都重答一遍」，比偶尔漏一条旧答案更贵。
        return True
    return rq == (question or "").strip()


def source_coverage(kind, lib="", book=""):
    """这个源有几条问题、其中几条已经有答案。界面上的「已答 / 总数」就是它。

    命中口径**必须和 answer_assemble.py 逐字一致**：编号对上、问句没被改过、答案非空。
    面板要是宽一点（只看编号），就会出现「界面显示答案齐了 → teacher 不选 →
    流水线第一步发现全是待答 → 直接退出」。这三处（界面 / 入口判定 / 装配）得说同一门话。

    回归测试库（kind=regression）按它自己的题算 —— source_questions 已经按 role 分好类：
    seeds 只出训练题、regression 只出回归题，所以这份统计天然就是「该源自己的」。
    """
    qs = source_questions(kind, lib)
    if not book:
        book = source_best_book(kind, lib)
    am = source_answer_map(kind, lib, book)
    hit = lack = 0
    for it in qs:
        rows = am.get(it["id"]) or []
        # 命中口径和装配一致：编号对上 + 问句没被改过 + 答案非空。
        # 数量也要对得上「答几次」—— 差几条就是 teacher 要补几条，
        # 只统计「有没有答案」会让界面说齐了、训练却说还差。
        good = sum(1 for r in rows if answer_matches(r, it["q"]))
        want = it["want"]
        if good >= want:
            hit += 1
        else:
            lack += want - good
    return {"total": len(qs), "hit": hit, "todo": len(qs) - hit,
            "lack": lack, "book": book}


def source_summary():
    """几个源各什么状态，塞进 /api/state 给训练页铺卡片。"""
    cfg = sources_cfg()
    libs = seeds_list()
    out = []
    seeds_lib = ""
    for kind in SOURCE_KINDS:
        c = cfg[kind]
        lib = c["lib"]
        if kind == "seeds" and not lib and libs:
            lib = libs[0]["slug"]
        if kind == "seeds":
            seeds_lib = lib
        d = source_dir(kind, lib)
        books = source_books(kind, lib)
        cov = source_coverage(kind, lib)
        # 统计栏要说「这本是谁写的」。只给文件名（qwen2.5-14b.jsonl）会跟下拉里的
        # 老师名（qwen2.5:14b）对不上，看着像两个东西。
        book_teacher = next((b["teacher"] for b in books if b["book"] == cov["book"]), "")
        out.append({
            "kind": kind,
            "label": SOURCE_LABEL[kind],
            "hint": SOURCE_HINT[kind],
            "on": c["on"] if d else False,
            "lib": lib,
            "dir": d,
            "exists": bool(d and os.path.isdir(d)),
            "total": cov["total"],
            "hit": cov["hit"],
            "todo": cov["todo"],
            "lack": cov.get("lack", 0),
            "book": cov["book"],
            "book_teacher": book_teacher,
            "books": books,
        })
    # 回归测试库 = 训练库里 role=regression 的题，复用训练库目录和答案本，
    # 插在「我说的话」前面。它不是训练源（on 恒 False），只负责看和改回归题。
    if seeds_lib:
        d = source_dir("regression", seeds_lib)
        books = source_books("regression", seeds_lib)
        cov = source_coverage("regression", seeds_lib)
        book_teacher = next((b["teacher"] for b in books if b["book"] == cov["book"]), "")
        reg = {
            "kind": "regression",
            "label": SOURCE_LABEL["regression"],
            "hint": SOURCE_HINT["regression"],
            "on": False,
            "lib": seeds_lib,
            "dir": d,
            "exists": bool(d and os.path.isdir(d)),
            "total": cov["total"],
            "hit": cov["hit"],
            "todo": cov["todo"],
            "lack": cov.get("lack", 0),
            "book": cov["book"],
            "book_teacher": book_teacher,
            "books": books,
        }
        idx = next((i for i, x in enumerate(out) if x["kind"] == "corpus"), len(out))
        out.insert(idx, reg)
    return out


def source_page(q):
    """编辑器的一页。按源取条目、带上答案、按关键词过滤、分页。"""
    kind = (q.get("kind") or ["seeds"])[0] or "seeds"
    if kind not in SOURCE_EDITABLE:
        return {"ok": False, "msg": "没有这个源"}
    lib = (q.get("lib") or [""])[0].strip()
    book = (q.get("book") or [""])[0].strip()
    kw = ((q.get("q") or [""])[0] or "").strip()
    try:
        page = max(1, int((q.get("page") or ["1"])[0] or 1))
        size = min(200, max(10, int((q.get("size") or ["50"])[0] or 50)))
    except ValueError:
        page, size = 1, 50

    d = source_dir(kind, lib)
    if not d:
        return {"ok": False, "msg": "这个源还没有目录"}
    # 页面上记着的那本可能刚被删掉 / 改过名。这时候要当「没选」重新挑，
    # 不能拿一个不存在的文件名去读 —— 那样会显示成一整页「没有答案」，
    # 看着像答案全丢了，其实只是选中的本没了。
    if book and not os.path.isfile(os.path.join(d, "answers", os.path.basename(book))):
        book = ""
    if not book:
        book = source_best_book(kind, lib)
    am = source_answer_map(kind, lib, book)
    rows = source_questions(kind, lib)
    if kw:
        low = kw.lower()

        def _match(r):
            if low in r["q"].lower():
                return True
            return any(low in (a.get("a") or "").lower() for a in (am.get(r["id"]) or []))

        rows = [r for r in rows if _match(r)]
    total = len(rows)
    pages = max(1, (total + size - 1) // size)
    page = min(page, pages)
    head = rows[(page - 1) * size: page * size]
    items = []
    for r in head:
        # 一个问题的所有答案挂在一起。界面一行一个问题，答案一人一行。
        raw_answers = am.get(r["id"]) or []
        answers = []
        stale = 0
        for a in raw_answers:
            is_stale = not answer_matches(a, r["q"])
            if is_stale:
                stale += 1          # 问题改过、答案还是老问题的 —— 训练会判它过期
            answers.append({
                "aid": a.get("aid") or "",
                "a": a.get("a") or "",
                "edited": int(a.get("edited") or 0),
                "from": a.get("teacher") or (book[:-6] if book else ""),
                "at": a.get("at") or "",
                "stale": is_stale,
            })
        items.append({
            "id": r["id"], "q": r["q"], "at": r["at"] or "",
            "src": r["src"], "want": r["want"],
            "answers": answers, "stale": stale,
        })
    return {"ok": True, "kind": kind, "lib": lib, "book": book,
            "total": total, "page": page, "pages": pages, "size": size,
            "items": items, "books": source_books(kind, lib),
            "writable": os.path.isfile(os.path.join(d, SOURCE_QFILE))}


def _source_qfile_path(kind, lib):
    """可编辑源的问题清单路径；还没有问题清单的源返回空串。"""
    d = source_dir(kind, lib)
    if not d:
        return "", ""
    qp = os.path.join(d, SOURCE_QFILE)
    if not os.path.isfile(qp):
        return "", d
    return qp, d


def source_item_save(body):
    """新增或改一条**问题**（含「答几次」）。答案不在这里写 —— 见 source_answer_save。

    一个问题和它的答案分开落盘：问题进 questions.jsonl，答案进答案本。
    这样同一个问题挂几个答案都能单独改删，不用为了加个答案复制一份问题。
    """
    kind = (body.get("kind") or "").strip()
    if kind not in SOURCE_EDITABLE:
        return {"ok": False, "msg": "没有这个源"}
    lib = (body.get("lib") or "").strip()
    qp, d = _source_qfile_path(kind, lib)
    if not qp:
        return {"ok": False, "msg": "这个源还没有问题清单，先导入一次再编辑"}

    qtext = (body.get("q") or "").strip()
    if not qtext:
        return {"ok": False, "msg": "问题不能为空"}
    if len(qtext) > 500:
        return {"ok": False, "msg": f"问题 {len(qtext)} 字太长了（上限 500）"}
    try:
        want = int(body.get("want") or SOURCE_WANT_DEFAULT)
    except (TypeError, ValueError):
        want = SOURCE_WANT_DEFAULT
    want = max(1, min(SOURCE_WANT_MAX, want))

    rows = _answer_read_jsonl(qp)
    pid = (body.get("id") or "").strip()
    now = time.strftime("%Y-%m-%d %H:%M")
    if pid:
        idx = next((i for i, r in enumerate(rows) if (r.get("id") or "") == pid), -1)
        if idx < 0:
            return {"ok": False, "msg": "这条已经不在了（可能被别处改过），刷新一下"}
        rows[idx] = dict(rows[idx], q=qtext, want=want)
        action = "改"
    else:
        pid = _source_row_id(len(rows), qtext)
        while any((r.get("id") or "") == pid for r in rows):
            pid = hashlib.md5(f"{pid}|{now}".encode("utf-8")).hexdigest()[:12]
        # 在哪个 tab 里加，就归哪个角色：回归测试库里新增的题 role=regression（只存不训）
        role = "regression" if kind == "regression" else "train"
        rows.append({"id": pid, "q": qtext, "src": "manual", "at": now,
                     "want": want, "role": role})
        action = "加"
    _source_write_jsonl(qp, rows)
    log(f"{SOURCE_LABEL[kind]} {action}了 1 个问题（要 {want} 个答案）", SOURCE_TAG)
    return {"ok": True,
            "msg": f"已{action}：{qtext[:20]}" + ("…" if len(qtext) > 20 else ""),
            "id": pid, "want": want, "sources": source_summary()}


def source_answer_save(body):
    """给某个问题写一条答案：不带 aid = 新增，带 aid = 改那一条。

    答案本一行一条，同一问题可以有很多行。行里带 aid 是给「单独改删」用的编号，
    老行没有就现算（source_answer_aid），不改老文件也能定位到具体哪一条。
    """
    kind = (body.get("kind") or "").strip()
    if kind not in SOURCE_EDITABLE:
        return {"ok": False, "msg": "没有这个源"}
    lib = (body.get("lib") or "").strip()
    qp, d = _source_qfile_path(kind, lib)
    if not qp:
        return {"ok": False, "msg": "这个源还没有可编辑的问题清单"}

    pid = (body.get("id") or "").strip()
    atext = (body.get("a") or "").strip()
    if not pid:
        return {"ok": False, "msg": "没指定是哪条问题"}
    if not atext:
        return {"ok": False, "msg": "答案不能为空（不想要这条就点删除）"}
    if len(atext) > 2000:
        return {"ok": False, "msg": f"答案 {len(atext)} 字太长了（上限 2000）"}

    qrow = next((r for r in _answer_read_jsonl(qp) if (r.get("id") or "") == pid), None)
    if not qrow:
        return {"ok": False, "msg": "这条问题已经不在了，刷新一下"}
    qtext = (qrow.get("q") or "").strip()

    book = (body.get("book") or "").strip() or source_best_book(kind, lib) or "manual.jsonl"
    if not book.endswith(".jsonl"):
        book += ".jsonl"
    book = os.path.basename(book)
    bp = os.path.join(d, "answers", book)
    old = _answer_read_jsonl(bp)
    aid = (body.get("aid") or "").strip()
    now = time.strftime("%Y-%m-%d %H:%M")
    ph, sh = answer_fingerprint((body.get("persona_prompt") or "").strip(),
                                (body.get("style_system") or "").strip())
    row = answer_entry(pid, qtext, atext, ph, sh)
    row["aid"] = aid or hashlib.md5(f"{pid}|{now}|{atext[:20]}".encode("utf-8")).hexdigest()[:12]
    row["edited"] = 1          # 手写的，重答也不许覆盖
    row["teacher"] = "manual"  # 谁写的记谁，别记到答案本名下

    kept, replaced = [], False
    for i, r in enumerate(old):
        if r.get("_head"):
            kept.append(r)
            continue
        # 只替换第一条命中的：同 aid 的重复行为数不多，但连带覆盖等于一次改两条
        if (not replaced and aid and (r.get("id") or "") == pid
                and source_answer_aid(r, i) == aid):
            kept.append(dict(row, aid=aid))   # 编号沿用原来的，别改成新算的
            replaced = True
        else:
            kept.append(r)
    if not replaced:
        kept.append(row)
    if not any(r.get("_head") for r in kept):
        kept.insert(0, {"_head": 1, "teacher": book[:-6],
                        "adopted_from": "manual", "written_at": now})
    _source_write_jsonl(bp, kept)
    log(f"{SOURCE_LABEL[kind]} 答案{'改' if replaced else '加'}了 1 条（{book}）", SOURCE_TAG)
    return {"ok": True, "msg": ("已改答案" if replaced else "已加答案"),
            "id": pid, "aid": row["aid"], "sources": source_summary()}


def answer_book_ensure(kind, lib, book, teacher):
    """答案本不存在就先建一个只有头行的空本 —— 由训练按 teacher 建，不再手点。

    以前素材卡上挂着一个「创建答案本」按钮：名字要自己填，填得跟训练时选的 teacher
    不是同一个就建出两本（`manual.jsonl` + `qwen2.5-14b.jsonl`），训练读的还是后者，
    那本手建的白建。现在本名只由 teacher 推出来（`answer_teacher_slug`），头行记真名
    （`source_books` 显示的是这个真名，不是文件名），两边不可能再各说一套。
    """
    d = source_dir(kind, lib)
    if not d or not book:
        return ""
    bp = os.path.join(d, "answers", os.path.basename(book))
    if os.path.isfile(bp):
        return bp
    os.makedirs(os.path.dirname(bp), exist_ok=True)
    head = {"_head": 1, "teacher": teacher, "ph": "", "sh": "",
            "written_at": "", "created_at": time.strftime("%Y-%m-%d %H:%M")}
    _source_write_jsonl(bp, [head])
    log(f"{SOURCE_LABEL[kind]} 按 teacher 新建答案本 {os.path.basename(book)}（{teacher}）",
        SOURCE_TAG)
    return bp


def source_book_delete(body):
    """删掉一整本答案本（某个老师写的全部答案）。

    不直接删文件，改名成 `.bak` —— 一本可能是几百条现答攒出来的，手滑一次就没了查不回来。
    改名后 `.jsonl` 后缀没了，读答案本的逻辑自然不会再看见它。
    """
    kind = (body.get("kind") or "").strip()
    if kind not in SOURCE_EDITABLE:
        return {"ok": False, "msg": "没有这个源"}
    lib = (body.get("lib") or "").strip()
    d = source_dir(kind, lib)
    if not d:
        return {"ok": False, "msg": "这个源还没建目录"}
    book = os.path.basename((body.get("book") or "").strip())
    if not book.endswith(".jsonl"):
        return {"ok": False, "msg": "没指定要删哪本答案本"}
    bp = os.path.join(d, "answers", book)
    if not os.path.isfile(bp):
        return {"ok": False, "msg": "这本答案本已经不在了"}
    n = len([r for r in _answer_read_jsonl(bp) if not r.get("_head")])
    try:
        os.replace(bp, bp + ".bak")
    except OSError as e:
        return {"ok": False, "msg": f"改名失败：{e}"}
    log(f"{SOURCE_LABEL[kind]} 删了答案本 {book}（{n} 条，改名成 .bak 留着）", SOURCE_TAG)
    return {"ok": True, "msg": f"已删答案本 {book}（{n} 条，文件改名 .bak 留着）",
            "sources": source_summary()}


def source_answer_delete(body):
    """删一条答案。问题留着 —— 这是「这条答得不好」，不是「这个问题不要了」。"""
    kind = (body.get("kind") or "").strip()
    if kind not in SOURCE_EDITABLE:
        return {"ok": False, "msg": "没有这个源"}
    lib = (body.get("lib") or "").strip()
    qp, d = _source_qfile_path(kind, lib)
    if not qp:
        return {"ok": False, "msg": "这个源还没有可编辑的问题清单"}
    pid = (body.get("id") or "").strip()
    aid = (body.get("aid") or "").strip()
    if not pid or not aid:
        return {"ok": False, "msg": "没指定删哪条答案"}

    book = (body.get("book") or "").strip() or source_best_book(kind, lib)
    books = [book] if book else [b["book"] for b in source_books(kind, lib)]
    n = 0
    for b in books:
        bp = os.path.join(d, "answers", os.path.basename(b))
        old = _answer_read_jsonl(bp)
        if not old:
            continue
        new = []
        for i, r in enumerate(old):
            if r.get("_head"):
                new.append(r)
                continue
            # 只删**第一条**命中的：同一个问题里一字不差的重复答案会算成同一个编号，
            # 不拦一下会把两条一起删掉（界面只让删一条，删两条就是越界）。
            if n == 0 and (r.get("id") or "") == pid and source_answer_aid(r, i) == aid:
                n += 1
                continue
            new.append(r)
        if len(new) != len(old):
            _source_write_jsonl(bp, new)
        if n:
            break
    if not n:
        return {"ok": False, "msg": "这条答案已经不在了"}
    log(f"{SOURCE_LABEL[kind]} 删了 1 条答案", SOURCE_TAG)
    return {"ok": True, "msg": "已删这条答案", "sources": source_summary()}


def source_item_delete(body):
    """删条目：问题和答案一起删，不留孤儿行。"""
    kind = (body.get("kind") or "").strip()
    if kind not in SOURCE_EDITABLE:
        return {"ok": False, "msg": "没有这个源"}
    lib = (body.get("lib") or "").strip()
    d = source_dir(kind, lib)
    qp = os.path.join(d, SOURCE_QFILE) if d else ""
    if not qp or not os.path.isfile(qp):
        return {"ok": False, "msg": "这个源还没有可编辑的问题清单"}
    ids = [str(x) for x in (body.get("ids") or []) if str(x).strip()]
    if not ids:
        return {"ok": False, "msg": "没指定删哪几条"}
    rows = _answer_read_jsonl(qp)
    keep = [r for r in rows if (r.get("id") or "") not in ids]
    n = len(rows) - len(keep)
    if n <= 0:
        return {"ok": False, "msg": "这几条已经不在了"}
    _source_write_jsonl(qp, keep)
    for b in os.listdir(os.path.join(d, "answers")) if os.path.isdir(os.path.join(d, "answers")) else []:
        if not b.endswith(".jsonl"):
            continue
        bp = os.path.join(d, "answers", b)
        old = _answer_read_jsonl(bp)
        new = [r for r in old if r.get("_head") or (r.get("id") or "") not in ids]
        if len(new) != len(old):
            _source_write_jsonl(bp, new)
    log(f"{SOURCE_LABEL[kind]} 删了 {n} 条", SOURCE_TAG)
    return {"ok": True, "msg": f"已删 {n} 条", "sources": source_summary()}


def corpus_merge_questions():
    """把 daily.jsonl（汇总产物）里还没进来的真人提问并进 questions.jsonl。

    训练和编辑器读的都是 questions.jsonl，而「重新汇总」产的是 daily.jsonl ——
    不并一次，点完「重新汇总」上面列表还是空的（这条以前踩过：fallback 把
    daily.jsonl 的内容吞掉，have_q 非空 → 一个新条目都并不进来）。
    已经并入过的不重复干，只把新出现的条目并进去。
    """
    d = source_dir("corpus")
    if not d:
        return {"ok": False, "msg": "这个源还没建目录"}
    qp = os.path.join(d, SOURCE_QFILE)
    existed = list(_answer_read_jsonl(qp)) if os.path.isfile(qp) else []
    have_q = {re.sub(r"\s+", "", r["q"]) for r in existed}
    merged = list(existed)
    added = 0
    dj = os.path.join(d, "daily.jsonl")
    if os.path.isfile(dj):
        for i, row in enumerate(_answer_read_jsonl(dj)):
            q = (row.get("text") or "").strip()
            key = re.sub(r"\s+", "", q)
            if not q or key in have_q:
                continue
            merged.append({"id": _source_row_id(i, q), "q": q,
                           "src": row.get("conf") or "", "at": row.get("ts") or "",
                           "want": SOURCE_WANT_DEFAULT})
            have_q.add(key)
            added += 1
        if added or not os.path.isfile(qp):
            _source_write_jsonl(qp, merged)
    if added:
        log(f"我说的话：并入 {added} 条", SOURCE_TAG)
    return {"ok": True, "msg": f"并入 {added} 条" if added else "没有新条目可并入",
            "sources": source_summary()}


def source_import_live():
    """把 chat_history 里所有真人发言扫成一份台账。

    只收 human 行 —— ai 的回答是当前模型自己生成的，拿去训练等于自我蒸馏，
    毛病会被焊死在权重里。「我说的话」是同一批数据的去重汇总版，这里是**原始台账**：
    一条不落、带出处，自己挑哪些能用。
    """
    root = CHAT_HIST_DIR
    if not os.path.isdir(root):
        return {"ok": False, "msg": f"找不到直播记录目录：{root}"}
    os.makedirs(LIVE_DIR, exist_ok=True)
    qp = os.path.join(LIVE_DIR, SOURCE_QFILE)
    merged = _answer_read_jsonl(qp) if os.path.isfile(qp) else []
    have = {r.get("id") for r in merged}
    added = seen_files = 0
    for conf_name in sorted(os.listdir(root)):
        conf_dir = os.path.join(root, conf_name)
        if not os.path.isdir(conf_dir):
            continue
        for fn in sorted(os.listdir(conf_dir)):
            if not fn.endswith(".json"):
                continue
            path = os.path.join(conf_dir, fn)
            try:
                data = json.loads(open(path, encoding="utf-8").read())
            except Exception:
                continue
            if not isinstance(data, list):
                continue
            seen_files += 1
            for i, msg in enumerate(data):
                if (msg.get("role") or "") != "human":
                    continue
                text = (msg.get("content") or "").strip()
                if len(text) < 2:
                    continue
                pid = hashlib.md5(f"{conf_name}|{fn}|{i}".encode("utf-8")).hexdigest()[:12]
                if pid in have:
                    continue
                have.add(pid)
                merged.append({"id": pid, "q": text, "src": conf_name,
                               "at": (msg.get("timestamp") or "")[:16],
                               "extra": fn, "want": SOURCE_WANT_DEFAULT})
                added += 1
    _source_write_jsonl(qp, merged)
    log(f"直播历史：扫了 {seen_files} 个记录文件，新收 {added} 条真人发言", SOURCE_TAG)
    return {"ok": True, "msg": f"扫了 {seen_files} 个记录文件，新收 {added} 条",
            "sources": source_summary()}


# ---------------------------------------------------------------- IndexTTS-2
#
# IndexTTS-2 跑在独立 venv 里的常驻服务（9880），VTuber 主服务和控制台都只是客户端。
# 控制台负责：启停服务、管音色、调情感、试听、把参数写回 conf.yaml。

EMO_NAMES = ["喜", "怒", "哀", "惧", "厌恶", "低落", "惊", "平静"]


def index_health(timeout=1.5):
    try:
        return no_proxy_open(f"http://127.0.0.1:{INDEX_PORT}/health", timeout=timeout)
    except Exception:
        return None


def proc_start_time(pid):
    """进程启动的 unix 时间戳（ctypes，比 powershell 快且不用装 psutil）。"""
    if not pid:
        return None
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        h = k32.OpenProcess(0x1000, False, int(pid))   # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return None
        try:
            c, e, k, u = (wintypes.FILETIME() for _ in range(4))
            ok = k32.GetProcessTimes(h, ctypes.byref(c), ctypes.byref(e),
                                     ctypes.byref(k), ctypes.byref(u))
            if not ok:
                return None
            ticks = (c.dwHighDateTime << 32) | c.dwLowDateTime
            return ticks / 1e7 - 11644473600      # FILETIME -> unix
        finally:
            k32.CloseHandle(h)
    except Exception:
        return None


def wav_duration(path):
    try:
        with wave.open(path, "rb") as w:
            return round(w.getnframes() / max(w.getframerate(), 1), 2)
    except Exception:
        return None


_VOICE_CACHE = {"sig": None, "items": []}
_PACK_CACHE = {"t": 0.0, "items": []}
_SCAN_CACHE = {"mtime": None, "items": {}}

def index_status():
    """语音页 / 概览卡要的 TTS 状态。

    2026-10-21 清掉四个没人读的字段：`voice_dir` / `pack_dir` / `venv` / `alive`
    都只是「地址和目录」的重复，前端一个都没引用；`last_any` / `last_vtuber`
    （服务端上报的最近一次合成）同样零引用 —— 真正的归属展示走 conf_speaker。
    """
    running = port_open(INDEX_PORT)
    h = index_health() if running else None
    ready = bool(h and h.get("ok"))
    return {
        "running": running,
        "ready": ready,
        "loading": running and not ready,
        "port": INDEX_PORT,
        "device": (h or {}).get("device"),
        "load_time": (h or {}).get("load_time"),
        # 加载完服务会自己跑一次热身。首次推理比之后慢 20 秒左右，这段状态必须
        # 让界面看得见，否则「就绪」二字会骗人（点了才发现要等半分钟）。
        "warm": (h or {}).get("warm") or {},
        "calls": (h or {}).get("calls", 0),
        "voices": list_voices(),
        # 当前线上音色（conf 里的值），概览「线上音色」那行和语音页的对照都用它
        "conf_speaker": get_path(load_conf(), CONF_FIELDS["index.speaker"], "") or "",
        # 以前这里还带一份主服务的 server_probe()，只为让概览「重启主服务」按钮
        # 拿 stale 标提示语。主服务状态归 status.server（/api/state 里已有），
        # IndexTTS 的接口只回 IndexTTS 的事（2026-10-22）。
    }


def start_index():
    if port_open(INDEX_PORT):
        return {"ok": False, "msg": f"{INDEX_PORT} 端口已被占用，服务可能已经在跑"}
    if not os.path.exists(INDEX_PY):
        return {"ok": False, "msg": f"找不到 IndexTTS 的 venv：{INDEX_PY}"}
    if not os.path.exists(INDEX_SERVER):
        return {"ok": False, "msg": f"找不到 {INDEX_SERVER}"}
    Ctl.index = _spawn([INDEX_PY, INDEX_SERVER, "--port", str(INDEX_PORT)],
                       INDEX_TTS_DIR, "indextts")
    # 加载约 15 秒，之后服务会自己再跑一次热身（约 20 秒）把首次推理的一次性
    # 开销吃掉。这段时间界面上是「预热中」，点合成会被拦住，别让人白等半分钟。
    return {"ok": True, "msg": "正在加载 IndexTTS-2，约 15 秒后端口就绪、再约 20 秒热身完成"}


def stop_index():
    killed = set()
    if Ctl.index and Ctl.index.poll() is None:
        killed.add(Ctl.index.pid)
        kill_tree(Ctl.index.pid)
        Ctl.index = None
        log("已停止 IndexTTS-2（本面板启动的进程）", "indextts")
    time.sleep(0.8)
    # 兜底：面板记的 pid 不一定就是真正监听端口的那个
    # （比如之前从 bat / 别处拉起过，端口被另一个进程占着）
    for _ in range(3):
        if not port_open(INDEX_PORT):
            break
        pid = port_pid(INDEX_PORT)
        if not pid or pid in killed:
            break
        killed.add(pid)
        kill_tree(pid)
        log(f"已停止占用 {INDEX_PORT} 的进程 PID={pid}", "indextts")
        time.sleep(0.8)
    ok = not port_open(INDEX_PORT)
    return {"ok": True, "msg": "已停止 IndexTTS-2" if ok else "仍在运行，可能被别的进程拉起"}


# ---------- 音色文件（voices/ 目录：上传 / 删除 / 混合）

def voice_meta():
    try:
        with open(INDEX_META, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


# ---------- 语音存档（每个混合音色自带一份情感参数）
#
# 2026-10-21：语音页改成「纯编辑器」，不再写 conf.yaml；线上的唯一出口是概览页
# 「上播」。情感参数本来就跟着音色走（换个音色还挂着上一套情绪很怪），所以
# 按音色 stem 存一份存档，切换音色时一起写进 conf。
# 和 INDEX_META 分开存：那份是 voice_pack_scan.py 的批量导入元数据（rel 用于去重），
# 两者语义不同，混在一起容易互相踩。

VOICE_STORE = os.path.join(INDEX_VOICES, "_voice_store.json")


def voice_store():
    try:
        with open(VOICE_STORE, "r", encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def save_voice_store(d):
    os.makedirs(INDEX_VOICES, exist_ok=True)
    tmp = VOICE_STORE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
    os.replace(tmp, VOICE_STORE)


def _emo_sane(raw):
    """把前端传来的情感数据洗成固定形状，别让脏值进存档。"""
    raw = raw if isinstance(raw, dict) else {}
    vec = raw.get("vector")
    if not isinstance(vec, list):
        vec = parse_emo_vector(raw.get("emo_vector") or "") or []
    vec = [round(max(0.0, min(1.0, float(x or 0))), 2) for x in vec[:8]]
    vec += [0.0] * (8 - len(vec))
    if not any(vec):
        vec = []

    def num(k, lo, hi, dflt):
        try:
            v = float(raw.get(k, dflt))
        except (TypeError, ValueError):
            v = dflt
        return round(max(lo, min(hi, v)), 2)

    out = {
        "emo_vector": vec,
        "emo_alpha": num("emo_alpha", 0.0, 1.0, 1.0),
        "interval_silence": int(num("interval_silence", 0, 1000, 200)),
        "max_tokens": int(num("max_tokens", 40, 400, 120)),
        "timeout": int(num("timeout", 30, 600, 120)),
    }
    return out


def emo_conf(emo):
    """把存档里的情感数据翻成 write 给 conf 的扁平键值。"""
    emo = emo or {}
    vec = emo.get("emo_vector") or []
    return {
        "index.emo_vector": ",".join(f"{float(x):.2f}".rstrip("0").rstrip(".") for x in vec)
                            if vec else "",
        "index.emo_alpha": float(emo.get("emo_alpha", 1.0)),
        "index.interval_silence": int(emo.get("interval_silence", 200)),
        "index.max_tokens": int(emo.get("max_tokens", 120)),
        "index.timeout": int(emo.get("timeout", 120)),
    }


def voice_emo(stem):
    """这个音色有没有情感存档；没有就返回 None（切换音色时保持 conf 原样）。"""
    if not stem:
        return None
    it = voice_store().get(stem) or {}
    emo = it.get("emo")
    return emo if isinstance(emo, dict) and emo else None


def set_voice_emo(body):
    """语音页的「保存」：只写语音存档，不碰 conf.yaml。

    name 可以是 stem 也可以是绝对路径（素材库音色），统一按 stem 落盘。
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
    if os.path.dirname(os.path.abspath(p)) != os.path.abspath(INDEX_BLEND):
        return {"ok": False,
                "msg": "只有混合音色能存情感存档（也只有它能上线）：先到下面「混合音色」"
                       "把它生成一遍，回来再存"}
    stem = os.path.splitext(os.path.basename(p))[0]
    emo = _emo_sane(body.get("emo") or body)
    d = voice_store()
    cur = d.get(stem) or {}
    ts = time.strftime("%Y-%m-%d %H:%M")
    cur.update({"emo": emo, "saved_at": ts})
    d[stem] = cur
    save_voice_store(d)
    _VOICE_CACHE["sig"] = None      # 列表里带的 emo 变了，缓存作废
    label = stem
    log(f"语音存档 {label}: emo={emo['emo_vector'] or '无'} alpha={emo['emo_alpha']}", "indextts")
    return {"ok": True, "msg": f"已保存「{label}」的音色存档（不写 conf，要上线去直播间页点「上播」）",
            "name": label, "emo": emo, "saved_at": ts}


def _pack_files(force=False):
    """voice-packs 下所有音频的绝对路径。1000+ 文件，60 秒缓存，别每次 /api/state 走一遍。"""
    if not os.path.isdir(INDEX_PACKS):
        return []
    if not force and _PACK_CACHE["items"] and time.time() - _PACK_CACHE["t"] < 60:
        return _PACK_CACHE["items"]
    out = []
    for root, dirs, files in os.walk(INDEX_PACKS):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d != "_trash"]
        for fn in files:
            if fn.lower().endswith(AUDIO_EXT) and not fn.startswith("."):
                out.append(os.path.join(root, fn))
    _PACK_CACHE.update({"t": time.time(), "items": out})
    return out


def _pack_meta():
    """素材的基频/时长/分组（voice_pack_scan.py 产出），按 rel 索引。"""
    try:
        mt = os.path.getmtime(INDEX_SCAN)
    except OSError:
        return {}
    if _SCAN_CACHE["mtime"] == mt:
        return _SCAN_CACHE["items"]
    try:
        with open(INDEX_SCAN, "r", encoding="utf-8") as f:
            rows = json.load(f).get("items") or []
    except Exception:
        rows = []
    m = {r.get("rel"): r for r in rows if r.get("rel")}
    _SCAN_CACHE.update({"mtime": mt, "items": m})
    return m


def _dir_audio(d):
    """目录下一层的音频文件名（子目录一律跳过）。"""
    try:
        return sorted(n for n in os.listdir(d)
                      if os.path.isfile(os.path.join(d, n)) and n.lower().endswith(AUDIO_EXT))
    except OSError:
        return []


def list_voices(force=False):
    """音色池 = voices/ 根（上传的原始音频）+ voices/blend/（混合音色）+ voice-packs/（社区素材）。

    2026-10-21 起两处合并，不再要求「先导入才可用」：
      · voices 根里的 key 是文件名（stem）—— 老 conf 值不受影响
      · **voices/blend/ 里的 key 用绝对路径**（和素材库同构）—— 这个目录里的一切
        都算混合音色，`blend_` 前缀只是命名约定；绝对路径 IndexTTS 的 resolve_voice 直接认
      · 素材库里的 key 也用**绝对路径** —— 主服务把 speaker 原样转发给 TTS 服务，两边一致
    去重：voices 里带 rel 的（批量导入时的清理版）会把它在素材库里的源文件收起来。
    """
    vdir = INDEX_VOICES
    vnames = _dir_audio(vdir)
    bnames = _dir_audio(INDEX_BLEND)
    packs = _pack_files(force)
    try:
        vmtime = os.path.getmtime(vdir)
    except OSError:
        vmtime = 0
    try:
        bmtime = os.path.getmtime(INDEX_BLEND)
    except OSError:
        bmtime = 0
    try:
        pmtime = os.path.getmtime(INDEX_PACKS)
    except OSError:
        pmtime = 0
    sig = (len(vnames), vnames[0] if vnames else "", vnames[-1] if vnames else "", vmtime,
           len(bnames), bnames[0] if bnames else "", bnames[-1] if bnames else "", bmtime,
           len(packs), pmtime)
    if not force and _VOICE_CACHE["sig"] == sig:
        return _VOICE_CACHE["items"]

    meta = voice_meta()
    pmeta = _pack_meta()
    store = voice_store()
    out, covered = [], set()
    for name in vnames:
        p = os.path.join(vdir, name)
        stem = os.path.splitext(name)[0]
        m = meta.get(stem) or {}
        try:
            st = os.stat(p)
        except OSError:
            continue
        rel = (m.get("rel") or "").replace("\\", "/")
        if rel:
            covered.add(rel)
        out.append({
            "key": stem,
            "name": stem,
            "path": p,
            "source": "voices",
            "file": name,
            "size": st.st_size,
            "mtime": time.strftime("%m-%d %H:%M", time.localtime(st.st_mtime)),
            "duration": wav_duration(p) if name.lower().endswith(".wav") else m.get("dur"),
            "group": ("本地 · 导入版 / " + str(m["group"]).replace("/", " / "))
                     if m.get("bulk") and m.get("group") else "本地 · 手动上传",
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
        })

    # voices/blend/：这个目录里的都是混合音色（key = 绝对路径）
    for name in bnames:
        p = os.path.join(INDEX_BLEND, name)
        stem = os.path.splitext(name)[0]
        try:
            st = os.stat(p)
        except OSError:
            continue
        out.append({
            "key": os.path.abspath(p),
            "name": stem,
            "path": os.path.abspath(p),
            "source": "blend",
            "file": name,
            "size": st.st_size,
            "mtime": time.strftime("%m-%d %H:%M", time.localtime(st.st_mtime)),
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
        })

    base = os.path.abspath(INDEX_PACKS)
    for p in packs:
        rel_full = os.path.relpath(p, base).replace(os.sep, "/")
        # _scan.json / voices 的 _meta.json 里的 rel 都是相对「素材包根目录」的
        # （voice-packs/IndexTTS-2-voice-pack/xxx），这里去掉第一段对齐
        rel = rel_full.split("/", 1)[1] if "/" in rel_full else rel_full
        if rel in covered:
            continue
        fn = os.path.basename(p)
        stem = os.path.splitext(fn)[0]
        m = pmeta.get(rel) or {}
        try:
            size = os.path.getsize(p)
        except OSError:
            size = 0
        grp = os.path.dirname(rel).replace("/", " / ")
        out.append({
            "key": os.path.abspath(p),
            "name": stem,
            "path": os.path.abspath(p),
            "source": "pack",
            "file": fn,
            "size": size,
            "mtime": "",
            "duration": m.get("dur") or (wav_duration(p) if fn.lower().endswith(".wav") else None),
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
        })
    _VOICE_CACHE.update({"sig": sig, "items": out})
    return out


def save_voice(filename, b64):
    os.makedirs(INDEX_VOICES, exist_ok=True)
    name = os.path.basename(filename or "voice.wav")
    stem, ext = os.path.splitext(name)
    ext = ext.lower()
    if ext not in AUDIO_EXT:
        raise ValueError(f"不支持的格式 {ext or '(无扩展名)'}，用 wav/mp3/flac/m4a/ogg")
    stem = re.sub(r"[^0-9A-Za-z_\-.\u4e00-\u9fff ]+", "_", stem).strip() or "voice"
    dst = os.path.join(INDEX_VOICES, stem + ext)
    n = 1
    while os.path.exists(dst):
        dst = os.path.join(INDEX_VOICES, f"{stem}_{n}{ext}")
        n += 1
    raw = base64.b64decode(b64.split(",")[-1])
    if len(raw) > 60 * 1024 * 1024:
        raise ValueError("文件太大了（>60MB）")
    with open(dst, "wb") as f:
        f.write(raw)
    log(f"新增音色 {os.path.basename(dst)} ({len(raw)/1024:.0f} KB)", "indextts")
    return {"ok": True, "msg": f"已保存 {os.path.basename(dst)}", "name": os.path.splitext(os.path.basename(dst))[0]}


def delete_voice(ref):
    """只删 voices/ 里的（上传的、混合的、老批量导入的）。素材库是社区原件，删了没法恢复。

    语音页不写 conf（2026-10-21），所以正在线上用的那个不许在这里删 —— 否则 conf 里
    会留一个指向空气的 speaker。要删先去概览切到别的音色。
    """
    conf = load_conf()
    online = str(get_path(conf, CONF_FIELDS["index.speaker"], "") or "")
    for v in list_voices():
        if v["key"] == ref or v["name"] == ref:
            if v["source"] not in ("voices", "blend"):
                raise ValueError("素材库里的文件不能从面板删（那是社区原件）；"
                                 "真要删请到 voice-packs 目录里手动处理")
            if online and (online == v["key"] or os.path.basename(online) == v["file"]):
                raise ValueError(f"「{v['name']}」是线上正在用的音色，先到概览切到别的音色再删")
            os.remove(v["path"])
            stem = os.path.splitext(v["file"])[0]
            st = voice_store()
            if st.pop(stem, None) is not None:
                save_voice_store(st)
            _VOICE_CACHE["sig"] = None
            log(f"删除音色 {v['file']}", "indextts")
            return {"ok": True, "msg": f"已删除 {v['file']}"}
    raise ValueError(f"音色不存在：{ref}")


def voice_file(ref):
    """把 speaker 值解析成文件路径。

    认这些形态：voices 根的 stem / 文件名、voices\\blend\\ 里的绝对路径（混合音色）、
    素材库的绝对路径、以及**老 conf 里只写 stem 的混合音色**（文件已经搬进 blend 目录）。
    """
    ref = str(ref or "")
    if not ref:
        return None
    if os.path.isabs(ref):
        return ref if os.path.isfile(ref) else None
    for v in list_voices():
        if v["key"] == ref or v["name"] == ref or v["file"] == ref:
            return v["path"]
    stem = os.path.splitext(os.path.basename(ref))[0]
    for ext in ("",) + AUDIO_EXT:
        p = os.path.join(INDEX_BLEND, stem + ext)
        if os.path.isfile(p):
            return os.path.abspath(p)
    for v in list_voices():
        if v["name"] == stem:
            return v["path"]
    return None


def _ffmpeg_exe():
    p = os.path.join(FFMPEG_DIR, "ffmpeg.exe")
    return p if os.path.exists(p) else "ffmpeg"


def _preview_cleanup(keep=8, hours=6):
    """临时试听文件别堆着：留最近 keep 个，其余或超过 hours 小时的删掉。"""
    try:
        fs = [os.path.join(INDEX_PREVIEW, n) for n in os.listdir(INDEX_PREVIEW)
              if n.lower().endswith(".wav")]
    except OSError:
        return
    now = time.time()
    fs.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    for i, p in enumerate(fs):
        try:
            if i >= keep or now - os.path.getmtime(p) > hours * 3600:
                os.remove(p)
        except OSError:
            pass


def blend_voices(items, preview=False):
    """按时长权重把多段参考音频拼成一个新音色。

    IndexTTS2 只吃一路参考音频，但它对整段做统计池化（CAMPPlus 的 style、
    w2v-bert 的语义嵌入都是整段平均），所以「给谁更多秒数」就等于「给它更高权重」，
    不需要额外的加权算法。模型内部只取前 15 秒，所以总时长卡在 15s 以内。

    2026-10-21 起只有混合音色能上线，所以**只选一个也允许**：单段的产物就是
    「这段音频走完整条清理链（降噪/响度对齐/裁时长/淡入淡出）之后的结果」，
    等于把素材库里带底噪的原件洗一遍再拿去当参考音频。

    preview=True：产物落到 `voices\\_preview\\`（不进音色池、不写存档），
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
        raise ValueError(f"总时长 {total:.1f}s 太短，建议 {min_total}~15 秒" if len(srcs) == 1
                         else "总时长太短，建议 8~15 秒")

    ff = _ffmpeg_exe()
    tmpdir = tempfile.mkdtemp(prefix="blend_", dir=os.path.join(AI_ROOT, "z_Temp"))
    try:
        parts, actual = [], []
        for i, (p, sec) in enumerate(srcs):
            dst = os.path.join(tmpdir, f"p{i}.wav")
            fade = 0.05 if sec > 0.8 else 0.02
            # 顺序有讲究：fade 必须放最后，否则 loudnorm 会把淡入淡出的音量再抬回来
            af = (f"{CLEAN_AF},"
                  f"afade=t=in:st=0:d={fade:.3f},"
                  f"afade=t=out:st={max(0.0, sec - fade):.3f}:d={fade:.3f}")
            r = subprocess.run(
                [ff, "-y", "-v", "error", "-i", p, "-t", f"{sec:.3f}",
                 "-ac", "1", "-ar", "24000", "-af", af, "-c:a", "pcm_s16le", dst],
                capture_output=True, text=True, errors="replace", env=BASE_ENV)
            if r.returncode != 0 or not os.path.exists(dst):
                raise RuntimeError(f"转码失败（{os.path.basename(p)}）：{(r.stderr or '')[-300:]}")
            d = wav_duration(dst) or 0
            if d <= 0.2:
                raise RuntimeError(f"{os.path.basename(p)} 读不出有效音频")
            parts.append(dst)
            actual.append({"name": names[i], "seconds": round(d, 2)})

        listfile = os.path.join(tmpdir, "list.txt")
        with open(listfile, "w", encoding="utf-8") as f:
            for p in parts:
                f.write("file '" + p.replace("\\", "/") + "'\n")

        short = [re.sub(r"[^\w\-]", "", n)[:6] or "v" for n in names]
        tail = "_".join(short) + "_" + time.strftime("%H%M%S")
        if preview:
            os.makedirs(INDEX_PREVIEW, exist_ok=True)
            _preview_cleanup()
            stem = "preview_" + tail
            out = os.path.join(INDEX_PREVIEW, stem + ".wav")
        else:
            # 正式产物一律进 voices\blend\（这个目录里的音频就算混合音色）
            os.makedirs(INDEX_BLEND, exist_ok=True)
            stem = "blend_" + tail
            out = os.path.join(INDEX_BLEND, stem + ".wav")
        r = subprocess.run(
            [ff, "-y", "-v", "error", "-f", "concat", "-safe", "0",
             "-i", listfile, "-c", "copy", out],
            capture_output=True, text=True, errors="replace", env=BASE_ENV)
        if r.returncode != 0 or not os.path.exists(out):
            raise RuntimeError(f"拼接失败：{(r.stderr or '')[-300:]}")

        dur = wav_duration(out) or 0
        kind = "混合音色" if len(actual) > 1 else "单段音色"
        log(f"{'临时试听 ' if preview else ''}{kind} {stem}.wav  {dur:.2f}s  " +
            " + ".join(f"{a['name']}:{a['seconds']}s" for a in actual), "indextts")
        if preview:
            msg = f"临时组合已拼好（{dur:.1f}s），没进音色池；确认好用再点「生成混合音色」"
        else:
            msg = f"已生成{kind} {stem}.wav（{dur:.1f}s）"
        return {"ok": True, "name": stem, "key": os.path.abspath(out), "path": out,
                "preview": bool(preview),
                "duration": round(dur, 2), "parts": actual, "msg": msg}
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _blend_dir_migrate():
    """一次性迁移（2026-10-21）：混合音色从 voices 根搬进 voices\\blend\\。

    一件事：根目录的 blend_*.wav 移进子目录（目标已存在就跳过，不覆盖）。

    不再顺带改写 conf 的 index.speaker —— 音色是「包内容」，写 conf 的唯一入口
    是直播间页「上播」，这里不碰。
    """
    os.makedirs(INDEX_BLEND, exist_ok=True)
    moved = []
    # 只搬一次：以后用户自己上传的 blend_xxx.wav 属于「原料」，留在根目录，
    # 不能被下次启动顺手搬进混合音色目录（那会改变它的身份）。
    mark = os.path.join(INDEX_VOICES, "_blend_migrated")
    if not os.path.exists(mark):
        for n in _dir_audio(INDEX_VOICES):
            if not n.lower().startswith("blend_"):
                continue
            src = os.path.join(INDEX_VOICES, n)
            dst = os.path.join(INDEX_BLEND, n)
            if os.path.exists(dst):
                continue
            try:
                os.replace(src, dst)
                moved.append(n)
            except OSError as e:
                log(f"混合音色迁移失败 {n}: {e}", "indextts")
        try:
            with open(mark, "w", encoding="utf-8") as f:
                f.write(time.strftime("%Y-%m-%d %H:%M") + "\n")
        except OSError:
            pass
    if moved:
        _VOICE_CACHE["sig"] = None
        log(f"混合音色搬进 voices\\blend\\：{len(moved)} 个", "indextts")


def wav_duration_bytes(raw):
    try:
        with wave.open(io.BytesIO(raw), "rb") as w:
            return round(w.getnframes() / max(w.getframerate(), 1), 2)
    except Exception:
        return None


# ---------- 语音合成（面板试听 / 主服务每轮对话各调一次）

def no_proxy_bytes(url, data, timeout=300):
    body = json.dumps(data, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST",
                                 headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    t0 = time.time()
    with opener.open(req, timeout=timeout) as r:
        raw = r.read()
        elapsed = float(r.headers.get("X-Elapsed") or (time.time() - t0))
        return raw, elapsed, r.headers.get("X-Voice") or ""


def index_synth(body):
    if not port_open(INDEX_PORT):
        raise RuntimeError("IndexTTS-2 服务没启动，先点「启动服务」")
    h = index_health(1.2)
    if not h or not h.get("ok"):
        raise RuntimeError("模型还在加载，等状态变成「就绪」再试")
    if ((h.get("warm") or {}).get("state")) == "running":
        raise RuntimeError("服务刚加载完，正在热身（首次要比平时多 20 秒左右），"
                           "等状态从「预热中」变成「就绪」再点")

    text = (body.get("text") or "").strip()
    if not text:
        raise RuntimeError("文本为空")

    vec = [max(0.0, float(x)) for x in (body.get("emo_vector") or [])]
    payload = {
        "text": text,
        "speaker": body.get("speaker") or "",
        "emo_alpha": float(body.get("emo_alpha", 1.0)),
        "interval_silence": int(body.get("interval_silence", 200)),
        "max_tokens": int(body.get("max_tokens", 120)),
    }
    if len(vec) == 8 and any(v > 0 for v in vec):
        payload["emo_vector"] = vec

    raw, elapsed, voice = no_proxy_bytes(f"http://127.0.0.1:{INDEX_PORT}/tts", payload,
                                        timeout=int(body.get("timeout", 300)))
    dur = wav_duration_bytes(raw)
    return {"ok": True, "audio": base64.b64encode(raw).decode("ascii"),
            "elapsed": round(elapsed, 2), "voice": unquote(voice), "duration": dur}


# ---------------------------------------------------------------- Ollama
#
# Ollama 用 headless 的 `ollama serve` 由面板托管（Ctl.ollama）。
# 机器上还有个开机自启的托盘程序（启动项里的 Ollama.lnk → "ollama app.exe"），
# 它拉起的 11434 跟面板没关系：这种 pid 对不上，state 里 source 标 external，
# 面板照样能停（按端口找 pid），但会提示"不是本面板启动的"。

def ollama_ps():
    """已加载进显存的模型。size 是实际占用，vram 是其中在显存里的部分。"""
    try:
        data = no_proxy_open(OLLAMA_BASE + "/api/ps", timeout=1.5)
    except Exception:
        return []
    out = []
    for m in data.get("models", []):
        size = int(m.get("size") or 0)
        vram = int(m.get("size_vram") or 0)
        out.append({
            "name": m.get("name") or m.get("model") or "",
            "size": size,
            "vram": vram,
            "gpu_pct": round(100 * vram / size) if size else 0,
            "until": m.get("expires_at") or "",
            "family": (m.get("details") or {}).get("parameter_size") or "",
            "quant": (m.get("details") or {}).get("quantization_level") or "",
        })
    return out


def ollama_version():
    try:
        return (no_proxy_open(OLLAMA_BASE + "/api/version", timeout=1.5) or {}).get("version")
    except Exception:
        return None


def ollama_proc_name(pid):
    try:
        out = subprocess.run(["tasklist", "/FI", f"PID eq {int(pid)}", "/FO", "CSV", "/NH"],
                             capture_output=True, text=True, timeout=8,
                             errors="replace").stdout.strip()
        if out.startswith('"'):
            return out.split('","')[0].strip('"')
    except Exception:
        pass
    return None


def ollama_status():
    running = port_open(11434)
    pid = port_pid(11434) if running else None
    managed = bool(Ctl.ollama and Ctl.ollama.poll() is None)
    # 面板进程还活着、且监听端口的正是它 → 归属面板
    mine = bool(managed and pid and pid == Ctl.ollama.pid)
    if not running:
        source = "off"
    elif mine:
        source = "panel"
    else:
        source = "external"
    started = proc_start_time(pid) if running else None
    models = ollama_models() if running else []
    return {
        "running": running,
        "pid": pid,
        "port": 11434,
        "source": source,
        "managed": managed,
        "proc": ollama_proc_name(pid) if (running and not mine) else ("ollama.exe" if mine else None),
        "started": round(started, 0) if started else None,
        "started_at": time.strftime("%H:%M", time.localtime(started)) if started else None,
        "version": ollama_version() if running else None,
        "models": models,
        "protos": proto_flags(models),
        "loaded": ollama_ps() if running else [],
        "exe": OLLAMA_EXE,
        "models_dir": OLLAMA_MODELS,
    }


def start_ollama():
    if port_open(11434):
        st = ollama_status()
        who = "本面板托管的" if st["source"] == "panel" else "已存在的（托盘程序 / 上次会话）"
        return {"ok": False, "msg": f"11434 已被{who}进程占用，不用重复启动"}
    if not os.path.exists(OLLAMA_EXE):
        return {"ok": False, "msg": f"找不到 {OLLAMA_EXE}"}
    Ctl.ollama = _spawn([OLLAMA_EXE, "serve"], os.path.dirname(OLLAMA_EXE) or AI_ROOT,
                        "ollama", detached=True)
    for _ in range(60):
        time.sleep(0.5)
        if port_open(11434):
            # 端口开了不代表 API 就绪（首次启动还要初始化后端），等 /api/version 应答
            for _ in range(20):
                if ollama_version():
                    break
                time.sleep(0.5)
            log("Ollama 已就绪（模型在第一次请求时才加载）", "ollama")
            return {"ok": True, "msg": "Ollama 已启动，模型在第一次对话时才加载"}
    return {"ok": True, "msg": "已启动，但端口还没就绪，看日志确认"}


def stop_ollama():
    killed = set()
    if Ctl.ollama and Ctl.ollama.poll() is None:
        killed.add(Ctl.ollama.pid)
        kill_tree(Ctl.ollama.pid)
        Ctl.ollama = None
        log("已停止 Ollama（本面板启动的进程）", "ollama")
    time.sleep(0.8)
    for _ in range(3):
        if not port_open(11434):
            break
        pid = port_pid(11434)
        if not pid or pid in killed:
            break
        killed.add(pid)
        kill_tree(pid)
        log(f"已停止占用 11434 的进程 PID={pid}", "ollama")
        time.sleep(0.8)
    ok = not port_open(11434)
    return {"ok": True, "msg": "Ollama 已停止" if ok else "仍在运行，可能被托盘程序重新拉起"}


def ollama_unload(model=None):
    """把模型从显存里踢出去（keep_alive=0），腾给 IndexTTS 用。"""
    loaded = ollama_ps()
    names = [model] if model else [m["name"] for m in loaded]
    if not names:
        return {"ok": False, "msg": "显存里没有加载中的模型"}
    done = []
    for n in names:
        try:
            no_proxy_open(OLLAMA_BASE + "/api/generate",
                          {"model": n, "keep_alive": 0}, timeout=30)
            done.append(n)
        except Exception as e:
            return {"ok": False, "msg": f"{n} 卸载失败：{e}"}
    log(f"已卸载模型：{', '.join(done)}", "ollama")
    return {"ok": True, "msg": f"已卸载 {', '.join(done)}，显存已释放"}


def ollama_warm(model=None):
    """空提示词预热：把模型提前加载进显存，第一条弹幕不用等。"""
    name = (model or "").strip() or (state_conf().get("llm.model") or "")
    if not name:
        return {"ok": False, "msg": "没指定模型"}
    if not port_open(11434):
        return {"ok": False, "msg": "Ollama 没启动"}
    t0 = time.time()
    try:
        no_proxy_open(OLLAMA_BASE + "/api/generate",
                      {"model": name, "prompt": "", "keep_alive": -1}, timeout=180)
    except Exception as e:
        return {"ok": False, "msg": f"预热失败：{e}"}
    log(f"已预热 {name}（{time.time() - t0:.1f}s）", "ollama")
    return {"ok": True, "msg": f"{name} 已加载进显存，用时 {time.time() - t0:.1f}s"}


# ---------------------------------------------------------------- 长任务

TASK = {"name": None, "proc": None, "running": False, "step": ""}


def task_busy():
    if TASK.get("running"):
        return True
    return bool(TASK["proc"] and TASK["proc"].poll() is None)


def task_status():
    running = task_busy()
    return {"running": running, "name": TASK["name"] if running else None,
            "step": TASK.get("step") or ""}


# ---------------------------------------------------------------- 训练库（训练素材）

def _read_json_loose(path, default=None):
    """读任意结构的 json（meta.json / model_dict.json —— 它们没有 items 字段）。

    注意别叫 `_read_json`：文件上面已经有一个同名函数，后定义会把前一个整个覆盖掉，
    于是两个存档库会绕过「必须是带 items 的 dict」的校验，库文件一损坏就 KeyError。"""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {} if default is None else default


def train_py():
    """训练侧用 LLM-Train 自己的虚拟环境，别和控制台共用。"""
    exe = os.path.join(TRAIN_DIR, r".venv\Scripts\python.exe")
    return [exe] if os.path.isfile(exe) else [UV_EXE, "run", "python"]


def lib_question_path(lib_dir):
    """库里存「问题」的那份文件。问题答案分家之后只有一个合法名字。

    以前这里还会回落到 pairs.jsonl（问题答案混在一个文件里的老格式）——
    那条迁移路径已经删了，留着回落只会让半迁移的库读出一份「看着能用、
    实际训练入口不认」的清单。没有 questions.jsonl 的库就当它还没有问题本。
    """
    p = os.path.join(lib_dir, SOURCE_QFILE)
    return p if os.path.isfile(p) else ""


def seeds_list():
    """seeds 下每个子目录一本库；meta.json 提供出生信息，条数按实际文件算。

    条数**不能只信 meta.json**：那是「打包那天」的快照，而问题本会被增删改、
    答案本会整个清空。以前纯读 meta，答案清空后界面还写着「2074 单轮」，
    或者反过来 83 个问题却显示「0 单轮 / 种子 0」—— 两种都是自相矛盾的账。
    这里改成：有问题本（新格式）就现场数，还没有问题本的半成品库才回落到 meta。
    """
    out = []
    if not os.path.isdir(SEED_DIR):
        return out
    for slug in sorted(os.listdir(SEED_DIR)):
        d = os.path.join(SEED_DIR, slug)
        mp = os.path.join(d, "meta.json")
        if not os.path.isfile(mp):
            continue
        m = _read_json_loose(mp)
        pp = lib_question_path(d)
        size = os.path.getsize(pp) if pp else 0
        new_fmt = os.path.isfile(os.path.join(d, SOURCE_QFILE))
        if new_fmt:
            questions_n = len(source_questions("seeds", slug))
            answers_n = sum(
                len(v) for v in
                (source_answer_map("seeds", slug, source_best_book("seeds", slug)) or {}).values()
            )
        else:
            questions_n = int(m.get("count") or 0)
            answers_n = 0
        out.append({
            "slug": slug,
            "display": m.get("display") or slug,
            "persona": m.get("persona") or "",
            "count": questions_n,
            "single": int(m.get("single") or 0),
            "multi": int(m.get("multi") or 0),
            "seeds": int(m.get("seeds") or 0),
            "len_avg": m.get("len_avg") or 0,
            "len_max": m.get("len_max") or 0,
            "created_at": m.get("created_at") or "",
            "sources": m.get("sources") or {},
            "size_mb": round(size / 1048576, 2),
            "new_fmt": new_fmt,
            "questions": questions_n,
            "answers": answers_n,
        })
    return out


def seeds_create(body):
    """新建一本空的问题本（一个训练库目录）。

    以前这一栏只有「删除这个库」：想从零攒一本问题，只能先有 raw 再跑 pack_library.py。
    建出来的是**空本** —— meta.json（出生信息）+ 空的 questions.jsonl。

    空的 questions.jsonl 必须真落盘：「能不能增删问题」的判据就是这份文件在不在
    （`_source_qfile_path` / `source_page` 的 writable 都看它）。只建目录的话编辑器
    会显示「还没有可编辑的问题清单」，连「新增一条」都点不了，等于建了个死本。
    """
    raw = (body.get("slug") or "").strip()
    display = (body.get("display") or "").strip()
    # 库名要进目录名、也要进模型名（lora_<档案>_<库>_<基座>），只能 ASCII 小写
    slug = re.sub(r"[^a-z0-9._-]+", "-", raw.lower()).strip("-._")
    if not SLUG_RE.match(slug):
        return {"ok": False,
                "msg": "库名只能用 小写字母 / 数字 / . _ -，开头得是字母或数字（例如 question-v2）"}
    if task_busy():
        return {"ok": False, "msg": f"有任务在跑（{TASK['name'] or '未命名'}），等它跑完再建库"}
    d = os.path.join(SEED_DIR, slug)
    if os.path.exists(d):
        return {"ok": False, "msg": f"已经有一本「{slug}」了，下拉里选它就行"}
    os.makedirs(d)
    _write_json(os.path.join(d, "meta.json"), {
        "slug": slug,
        "display": display or slug,
        "persona": "",
        "created_at": time.strftime("%Y-%m-%d %H:%M"),
        "source": "panel",
    })
    with open(os.path.join(d, SOURCE_QFILE), "w", encoding="utf-8", newline="\n"):
        pass
    # 建完直接切过去：不切的话界面还指着旧库，看着像「点了没反应」。
    # 只改 lib，**不动 on** —— 走 sources_cfg_save 会被「头一回落」的默认值
    # （有库就当选中）顺手把开关打开，而空本一打开，训练会在入口报「一条问题都没有」。
    raw_cfg = _read_json_loose(SOURCE_CFG) or {}
    raw_cfg["seeds"] = dict(raw_cfg.get("seeds") or {}, lib=slug)
    os.makedirs(os.path.dirname(SOURCE_CFG), exist_ok=True)
    _write_json(SOURCE_CFG, raw_cfg)
    log(f"新建空问题本 {slug}（{display or slug}）", SOURCE_TAG)
    return {"ok": True,
            "msg": f"已新建问题本「{display or slug}」，现在用的就是它 —— 点「新增一条」开始写",
            "slug": slug, "sources": source_summary(), "seeds": seeds_list()}


def seeds_delete(slug):
    if not SLUG_RE.match(slug or ""):
        return {"ok": False, "msg": "库名不合法"}
    if task_busy():
        return {"ok": False, "msg": "有任务在跑，等它结束再删"}
    d = os.path.join(SEED_DIR, slug)
    if not os.path.isdir(d):
        return {"ok": False, "msg": f"没有这个库：{slug}"}
    shutil.rmtree(d)
    # 删的正好是「当前在用的那本」，必须当场把当前库挪到剩下的一本上（没剩下就清空）。
    # 不挪的话 sources_cfg 会一直指着一个已经没了的目录：素材卡的下拉里会挂着它
    # （前端为了「库缺 meta 也不能显示假答案」专门补了这一项），列表显示 0 条，
    # 直到手动换库才消失 —— 看着就像「删了没生效」。
    moved = ""
    if sources_cfg()["seeds"]["lib"] == slug:
        rest = seeds_list()
        moved = rest[0]["slug"] if rest else ""
        # 只改 lib，不碰 on：走 sources_cfg_save 会被「头一回有库就默认开」的兜底带偏
        raw_cfg = _read_json_loose(SOURCE_CFG) or {}
        raw_cfg["seeds"] = dict(raw_cfg.get("seeds") or {}, lib=moved)
        os.makedirs(os.path.dirname(SOURCE_CFG), exist_ok=True)
        _write_json(SOURCE_CFG, raw_cfg)
    log(f"已删除训练库 {slug}" + (f"，当前库换成 {moved}" if moved else ""), "train")
    return {"ok": True,
            "msg": f"已删除训练库 {slug}" + (f"，当前库已换成 {moved}" if moved else ""),
            "sources": source_summary(), "seeds": seeds_list()}


# ---------------------------------------------------------------- 答案本


def answer_teacher_slug(teacher):
    """老师名 → 合法文件名：qwen2.5:14b 的冒号在 Windows 文件名里非法，换成短横。"""
    return re.sub(r"[^A-Za-z0-9._-]", "-", (teacher or "").strip()) or "unknown"


def answer_book_path(lib, teacher):
    """一本答案 = 一个库 × 一个老师。放在库自己的目录里，删库时连带一起没。"""
    return os.path.join(SEED_DIR, lib, "answers", answer_teacher_slug(teacher) + ".jsonl")


def answer_fingerprint(persona_text, style_text):
    """人设 / 输出约束的指纹，各 12 位。改一个字就算换了另一版。"""
    return (hashlib.md5((persona_text or "").strip().encode("utf-8")).hexdigest()[:12],
            hashlib.md5((style_text or "").strip().encode("utf-8")).hexdigest()[:12])


def answer_qhash(text):
    """问句指纹。算法必须和 answer_assemble.py 的 qhash 一致 —— 那个是 12 位 md5，
    两边不一样就等于「面板觉得这答案还能用、训练觉得它过期了」。"""
    return hashlib.md5((text or "").strip().encode("utf-8")).hexdigest()[:12]


def answer_entry(qid, question, answer, ph, sh):
    """一条答案。字段名必须和 LLM-Train/answer_assemble.py 的 entry_of 一致 ——
    两边写的是同一批 answers/*.jsonl，各起各的字段名等于互相读不懂。
    （面板要自己写答案本时用它，不能 import 训练脚本：那是另一个虚拟环境。）"""
    return {
        "id": qid,
        "q_hash": answer_qhash(question),
        "q": question or "",
        "a": answer or "",
        "ph": ph,
        "sh": sh,
        "edited": 0,
        "at": time.strftime("%Y-%m-%d %H:%M"),
    }


def _answer_read_jsonl(path):
    rows = []
    if not os.path.isfile(path):
        return rows
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError:
        pass
    return rows


def _answer_question_ids(lib_dir):
    """库里每条问题的编号。"""
    p = lib_question_path(lib_dir)
    if not p:
        return []
    ids = []
    for row in _answer_read_jsonl(p):
        pid = row.get("id") or ""
        if pid:
            ids.append(pid)
    return ids


def answer_state(lib, teacher, persona_name):
    """这本答案现在什么状态 —— 界面靠它决定要不要提示「按新人设重答」。"""
    empty = {"book": "", "total": 0, "hit": 0, "todo": 0, "answered": 0,
             "stale": 0, "edited": 0, "orphan": 0, "written_at": "", "unknown": False}
    if not lib or not teacher:
        return empty
    lib_dir = os.path.join(SEED_DIR, lib)
    persona_prompt, style_system = "", ""
    if persona_name:
        _d, hit = _train_find(persona_name)
        if hit:
            persona_prompt = (hit.get("train_prompt") or "").strip()
            style_system = (hit.get("style_system") or "").strip()
    ph, sh = answer_fingerprint(persona_prompt, style_system)

    qids = set(_answer_question_ids(lib_dir))
    rows = _answer_read_jsonl(answer_book_path(lib, teacher))
    entries = [r for r in rows if not r.get("_head")]
    head_row = next((r for r in rows if r.get("_head")), {})
    hit_rows = [r for r in entries
                if r.get("id") in qids and (r.get("a") or "").strip()]
    return {
        "book": os.path.basename(answer_book_path(lib, teacher)),
        "total": len(qids),
        "hit": len(hit_rows),
        "todo": len(qids) - len({r["id"] for r in hit_rows}),
        "answered": len(entries),
        "stale": sum(1 for r in hit_rows if r.get("ph") != ph or r.get("sh") != sh),
        "edited": sum(1 for r in entries if int(r.get("edited") or 0)),
        "orphan": sum(1 for r in entries if r.get("id") not in qids),
        "written_at": head_row.get("written_at") or "",
        "unknown": answer_teacher_slug(teacher) == "unknown",
    }


# ---------------------------------------------------------------- 训练流水线

def base_tag(path):
    """Qwen2.5-7B-Instruct → qwen2.5-7b，用来拼模型名。

    `instruct`/`chat`/`base` 这几个词只说明「这是指令版」，不区分任何能力差异，
    出现在哪一段都剥掉 —— 否则 Qwen2.5-7B-Instruct-abliterated-v2 会吐出
    qwen2.5-7b-instruct-abliterated-v2 这种 30 多字的尾巴，模型名很快撞 64 字上限。
    """
    name = os.path.basename(str(path).rstrip("\\/")) or "base"
    name = re.sub(r"(?i)[-_ ]?(instruct|chat|base)(?=[-_ ]|$)", "", name)
    return re.sub(r"[^a-z0-9._-]+", "-", name.lower()).strip("-") or "base"


# 扫盘结果缓存 60 秒：前端每 6 秒轮询一次 /api/state，15G 目录反复遍历会拖慢整个页面。
_TRAIN_BASE_CACHE = {"sig": None, "at": 0.0, "items": []}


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
        shards = ([n for n in names if n.endswith(".safetensors")]
                  or [n for n in names if n.startswith("pytorch_model") and n.endswith(".bin")])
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


def train_base_list():
    """hf 目录下所有候选基座。官方 7B 排最前，它是在用的默认。

    没下完的也列出来（前端标「没下完」）：正在下载时能看见进度，总比目录里
    多出一个东西却不显示好。真正开始训练时会被 train_lora_go 挡掉。
    """
    try:
        names = sorted(os.listdir(HF_DIR))
    except OSError:
        return []
    dirs = [os.path.join(HF_DIR, n) for n in names if os.path.isdir(os.path.join(HF_DIR, n))]
    if not dirs:
        return []
    sig = tuple((os.path.basename(p), os.path.getmtime(p)) for p in dirs)
    now = time.time()
    if _TRAIN_BASE_CACHE["sig"] == sig and now - _TRAIN_BASE_CACHE["at"] < 60:
        return _TRAIN_BASE_CACHE["items"]
    default_key = os.path.normcase(os.path.abspath(HF_BASE))
    items = []
    for p in dirs:
        ready, reason, size = train_base_check(p)
        if not ready and reason == "没有 config.json":
            continue                     # 不是模型目录，不进列表
        items.append({
            "name": os.path.basename(p),
            "path": p,
            "tag": base_tag(p),
            "ready": ready,
            "reason": reason,
            "size_gb": round(size / 1024 ** 3, 1),
            "default": os.path.normcase(os.path.abspath(p)) == default_key,
        })
    # 默认基座 → 能训的 → 没下完的，同档按名字
    items.sort(key=lambda x: (not x["default"], not x["ready"], x["name"]))
    _TRAIN_BASE_CACHE.update({"sig": sig, "at": now, "items": items})
    return items


def online_persona():
    """线上模型名里的「训练档案」段，没有就返回空串。

    判断「这个模型是哪份档案训出来的」只认这里：输出约束/参数比对在两份档案写得差不多时
    会同时命中好几条，模型名不会。
    """
    ps = slug_parts(get_path(load_conf(), CONF_FIELDS["llm.model"], "") or "")
    return ps[1] if ps else ""


def slug_parts(model):
    """lora_{档案}_{库}_{基座}:latest → (基座, 档案, 库)；解析不出返回 None。

    基座固定压在最末一段，档案固定第二段；库名里可能还有 `_`，所以中间那段整体并回库名。
    返回顺序是 (基座, 档案, 库)，调用方按位取。老命名（mili_… / mili-…）解析不出，
    返回 None，调用方会退回原来的兜底逻辑。"""
    s = re.sub(r":.*$", "", (model or "").strip())
    if not s.lower().startswith(TRAINED_PREFIX):
        return None
    parts = s.split("_")
    if len(parts) < 4:
        return None
    return parts[-1], parts[1], "_".join(parts[2:-1])


def run_pipeline(name, steps, cleanup=None, on_success=None):
    """顺序跑多条命令，任一步失败就停。steps: [(标签, cmd, cwd), ...]"""
    if task_busy():
        return {"ok": False, "msg": f"已有任务在跑：{TASK['name'] or '（未命名任务）'}"}
    TASK.update({"name": name, "proc": None, "running": True, "step": "准备"})
    log(f"===== 开始：{name} =====", "train")

    def work():
        done = False
        try:
            for label, cmd, cwd in steps:
                TASK["step"] = label
                log(f"--- [{label}]", "train")
                p = _spawn(cmd, cwd, "train")
                TASK["proc"] = p
                rc = p.wait()
                if rc != 0:
                    log(f"[{label}] 失败（rc={rc}），后续步骤不执行", "train")
                    return
            done = True
            log("===== 全部完成 =====", "train")
        except Exception as e:
            log(f"[异常] {e}", "train")
        finally:
            if done and cleanup:
                try:
                    cleanup()
                except Exception as e:
                    log(f"[清理失败] {e}", "train")
            elif not done:
                log("流水线中断：中间产物保留在 Datasets/build 下，排查完可手动删掉", "train")
            if done and on_success:
                try:
                    on_success()
                except Exception as e:
                    log(f"[登记模型出处失败] {e}", "train")
            TASK.update({"running": False, "proc": None, "step": ""})

    threading.Thread(target=work, daemon=True).start()
    return {"ok": True, "msg": f"已开始 {name}"}


def unload_ollama_models():
    """训练要吃 12G 显存，先把显存里的模型卸干净。"""
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/ps", timeout=3) as r:
            models = json.loads(r.read()).get("models") or []
    except Exception as e:
        # 别静默：读不到说明 Ollama 不在或刚退出，显存可能没腾，训练会 OOM
        log(f"读不到显存里的模型（Ollama 可能没启动）：{e}", "train")
        return
    for m in models:
        name = m.get("name") or m.get("model")
        if not name:
            continue
        try:
            body = json.dumps({"model": name, "keep_alive": 0}).encode()
            req = urllib.request.Request("http://127.0.0.1:11434/api/generate", data=body,
                                         headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=10).read()
            log(f"已卸载显存中的模型 {name}", "train")
        except Exception as e:
            log(f"卸载 {name} 失败：{e}", "train")


# 训练产物的 Modelfile。参数不再是硬编码：训练档案里那组采样参数会原样写进
# PARAMETER，成为新模型的默认值（线上仍由 conf 的 llm.temperature 覆盖，那是另一层）。
MODELFILE_TPL = """FROM {gguf}

TEMPLATE \"\"\"{{{{- if .System }}}}<|im_start|>system
{{{{ .System }}}}<|im_end|>
{{{{ end }}}}{{{{ range .Messages }}}}<|im_start|>{{{{ .Role }}}}
{{{{ .Content }}}}<|im_end|>
{{{{ end }}}}<|im_start|>assistant
\"\"\"

SYSTEM \"\"\"{system}\"\"\"

{params}
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|im_start|>"
"""


def mf_lines(params):
    """把采样参数字典按固定顺序拍成 PARAMETER 行（空值跳过）。"""
    out = []
    for k in NUM_PARAMS + [x for x in (params or {}) if x not in NUM_PARAMS]:
        v = (params or {}).get(k)
        if v not in (None, ""):
            out.append(f"PARAMETER {k} {v}")
    return "\n".join(out)


# 训练档案没填采样参数时的兜底，和之前硬编码的那组保持一致
DEFAULT_MF_PARAMS = {
    "temperature": 0.8, "top_p": 0.9, "min_p": 0.05,
    "repeat_penalty": 1.2, "repeat_last_n": 128,
    "num_predict": 120, "num_ctx": 16384,
}


def _exe_ok(path):
    """绝对路径看文件在不在；相对名（PATH 里的 ollama）看能不能找到。"""
    return os.path.isfile(path) if os.path.isabs(path) else bool(shutil.which(path))


def train_lora_go(cfg):
    """装配 → 清洗 → 训练 → 合并 → 转 GGUF → 量化 → ollama create，一条流水线跑完。

    训练素材按「三个源」挑：训练库 / 我说的话 / 直播历史，勾了谁就只吃谁。
    只勾训练库、答案又都躺在答案本里时，**teacher 可以不选** ——
    它只在「有条目缺答案」时才上场，以前却无条件必填，等于让人随便选个占位。
    """
    lib = (cfg.get("lib") or "").strip()
    teacher = (cfg.get("teacher") or "").strip()
    quant = (cfg.get("quant") or "Q4_K_M").strip()
    persona_name = (cfg.get("persona") or "").strip()
    base = cfg.get("base") or HF_BASE
    # 勾了「按新人设重答」= 丢掉这本答案重来，而不是只补缺
    reanswer = bool(cfg.get("reanswer"))

    # 勾了哪些源：页面传什么就用什么，没传就读存盘的那份（训练页的开关）
    want = cfg.get("sources")
    if not isinstance(want, dict):
        want = {k: sources_cfg()[k]["on"] for k in SOURCE_KINDS}
    picked = [k for k in SOURCE_KINDS if want.get(k)]
    if not picked:
        return {"ok": False,
                "msg": "一个训练素材都没勾 —— 训练库 / 我说的话 / 直播历史至少勾一个"}

    # 勾了但没东西的源在这里就拦住：拖到装配那步才报错，前面的准备全白做
    plans = []
    for kind in picked:
        slib = lib if kind == "seeds" else ""
        d = source_dir(kind, slib)
        if not d:
            return {"ok": False, "msg": f"勾了「{SOURCE_LABEL[kind]}」但没指明是哪一本库"}
        rows = source_questions(kind, slib)
        train_rows = [r for r in rows if r.get("role") != "regression"]
        if not train_rows:
            return {"ok": False,
                    "msg": f"「{SOURCE_LABEL[kind]}」里没有可训练的问题 —— "
                           "一条问题都没有，或者全是回归题（回归题只存不训）。"
                           "先去训练页那张卡里导入或整理，或者把它取消勾选"}
        plans.append({"kind": kind, "lib": slib, "dir": d, "count": len(train_rows)})

    # 基座只能是 hf 目录下、下载完整的那几份。半份权重训到一半才炸，
    # 而那时候 teacher 补答案可能已经跑了几十分钟，所以在这里就拦住。
    base_key = os.path.normcase(os.path.abspath(base))
    known = {os.path.normcase(os.path.abspath(b["path"])): b for b in train_base_list()}
    hit_base = known.get(base_key)
    if not hit_base:
        return {"ok": False, "msg": f"基座不在 hf 目录里：{base}"}
    if not hit_base.get("ready"):
        return {"ok": False,
                "msg": f"基座「{hit_base.get('name')}」还不能训：{hit_base.get('reason') or '权重不完整'}"}
    if quant not in QUANT_TAGS:
        return {"ok": False, "msg": f"量化档位只能是 {', '.join(QUANT_TAGS)}"}
    if task_busy():
        return {"ok": False, "msg": f"已有任务在跑：{TASK['name'] or '（未命名任务）'}"}

    # 训练数据的 system 取「训练档案」里那份 train_prompt（不是线上 system）。
    # 提前读：后面算「答案是不是照这版人设写的」要用它的指纹。
    persona_prompt = ""
    style_system = ""
    hit = None
    if persona_name:
        _d, hit = _train_find(persona_name)
        if hit:
            persona_prompt = (hit.get("train_prompt") or "").strip()
            style_system = (hit.get("style_system") or "").strip()
    if not persona_prompt:
        return {"ok": False, "msg": "必须先选一份训练档案（每条样本的 system 就是里面的人设）"}

    # 每个源用自己的答案本：选了 teacher 就用它那本（缺的现答写回去），
    # 没选 teacher 就各源挑「覆盖最多的那本」。teacher 从「必填」改成「按需」——
    # 答案都齐的时候它一次都不会被调用，选它纯粹是走个仪式。
    ph, sh = answer_fingerprint(persona_prompt, style_system)
    total = todo_total = stale_total = 0
    lack_total = 0
    for p in plans:
        p["book"] = (answer_teacher_slug(teacher) + ".jsonl") if teacher \
            else source_best_book(p["kind"], p["lib"])
        cov = source_coverage(p["kind"], p["lib"], p["book"])
        p["hit"] = 0 if reanswer else cov["hit"]
        p["todo"] = cov["total"] if reanswer else cov["todo"]
        # 要现答的**条数**（不是「有几个问题缺答案」）：
        # 一个问题想要 3 个答案、现在只有 1 个，那要补的是 2 条。
        p["lack"] = cov["total"] if reanswer else cov.get("lack", p["todo"])
        total += cov["total"]
        todo_total += p["todo"]
        lack_total += p["lack"]
        am = source_answer_map(p["kind"], p["lib"], p["book"])
        for it in source_questions(p["kind"], p["lib"]):
            if it.get("role") == "regression":
                continue
            for row in (am.get(it["id"]) or []):
                if row.get("ph") != ph or row.get("sh") != sh:
                    stale_total += 1
                    break

    if lack_total and not teacher:
        return {"ok": False,
                "msg": f"还差 {lack_total} 条答案（{todo_total} 个问题没答够「答几次」），"
                       f"但没选 teacher。三条路选一条："
                       "选个 teacher 现答 / 去编辑器里自己补 / 把没答够的那个源取消勾选"}

    for p in plans:
        log(f"素材「{SOURCE_LABEL[p['kind']]}」{p['count']} 条"
            + (f"，答案本 {p['book']} 里有 {p['hit']} 个问题已答够" if p["book"] else "，还没有答案本"),
            "train")
    if reanswer:
        log(f"重答模式：{total} 个问题全部交给 teacher（{teacher}）重写，"
            f"按 2 秒/条约 {max(1, lack_total * 2 // 60)} 分钟", "train")
    elif lack_total:
        log(f"本次要补 {lack_total} 条答案（{todo_total} 个问题没答够），"
            f"按 2 秒/条约 {max(1, lack_total * 2 // 60)} 分钟", "train")
    else:
        log(f"勾选的源答案都答够了（共 {total} 个问题），teacher 不用上场", "train")
    if stale_total:
        log(f"[注意] 有 {stale_total} 个问题的答案还是照旧人设写的，本次没重答 —— "
            "想让答案跟上新人设，勾上「按新人设重答」再训一次", "train")

    # 最后一步 `ollama create` 无论前面补不补答案都要 Ollama 在跑，所以这里**无条件**检查。
    # 以前只在「要 teacher 补/重写答案」时查：库答案齐全又不勾重写时能一路跑到第 7 步才失败，
    # 而失败路径不清理中间产物 —— 白耗十几分钟，还留下合并体 + 未量化 GGUF 约 29G。
    if not port_open(11434):
        return {"ok": False,
                "msg": "Ollama 没在跑：训练最后一步要用它注册模型。先去「概览」把它启动起来，再点训练"}
    lacking = [label for label, p in (("ollama", OLLAMA_EXE), ("llama-quantize", QUANTIZE_EXE))
               if not _exe_ok(p)]
    if lacking:
        return {"ok": False,
                "msg": f"找不到命令行工具：{'、'.join(lacking)}（注册模型要 ollama.exe，量化要 llama-quantize.exe）"}

    # 模型名的第三段 = 训练档案名（已经强制 ASCII），第四段 = 素材来源。
    # 名字就是出处，不用再手填一个和谁都不搭的「模块名」。
    pslug = _name_norm(hit.get("name") if hit else persona_name)
    err = _name_check(pslug, "训练档案名")
    if err:
        return {"ok": False, "msg": err}

    # 训练前的提醒通道。当前没有检查项，保留是因为「库里的答案还是旧人设写的」这类
    # 提醒将来还会加回来 —— 它的出口（返回值 warn → 前端 toast）已经铺好了。
    # 曾经有一条「训练用的人设 ≠ 线上系统提示词就告警」，已删：这两个提示词分工不同，
    # 一份是 teacher 代笔时的身份卡（短、硬、会被复制进每条样本），
    # 一份是训好的模型上线时戴的面具（长、细、不占样本）。不一致是常态，不是错误。
    warn = []
    for w in warn:
        log("[注意] " + w, "train")

    tag = base_tag(base)
    pslug = pslug.lower()
    # 四段用 `_` 分隔、段内保留 `-`：lora_init_base-v2_qwen2.5-7b
    # 顺序是「档案 → 素材 → 基座」：档案决定是谁，素材决定喂了什么，基座是最后才关心的细节。
    # 素材段：勾了训练库就用库名（沿用老名字，历史模型能对上）；没勾就把勾的源串起来。
    lib_tag = lib if any(p["kind"] == "seeds" for p in plans) else "-".join(picked)
    slug = f"lora_{pslug}_{lib_tag}_{tag}"
    if len(slug) > 64:
        return {"ok": False, "msg": f"模型名拼出来 {len(slug)} 字太长（{slug}），档案名或库名缩短一点"}

    # 答案本跟着 teacher 建：选了 teacher，本名就是 <teacher>.jsonl，缺了现在补一个空本。
    # 这样素材卡上的「答案本」下拉在开训那一刻就指着它，不用等 teacher 答出第一条才冒出来；
    # 装配那一步也会自己建，但那是十几分钟后的事，中途看着像「本子没了」。
    if teacher:
        for p in plans:
            answer_book_ensure(p["kind"], p["lib"], p["book"], teacher)

    work = os.path.join(BUILD_DIR, slug)
    clean_dir = os.path.join(work, "clean")
    adir = os.path.join(ADAPTER_DIR, slug)
    mdir = os.path.join(MERGED_DIR, slug + "-fp16")
    f16 = os.path.join(GGUF_DIR, slug + "-f16.gguf")
    qpath = os.path.join(GGUF_DIR, f"{slug}-{quant.lower()}.gguf")
    mfile = os.path.join(work, "Modelfile")

    os.makedirs(work, exist_ok=True)
    os.makedirs(GGUF_DIR, exist_ok=True)

    # 人设落成文件交给 clean_data 覆盖每行 system。
    # 库里的 system 是打包那天的快照，不覆盖的话改人设对训练毫无影响。
    persona_file = os.path.join(work, "persona.txt")
    with open(persona_file, "w", encoding="utf-8", newline="\n") as f:
        f.write(persona_prompt)

    # teacher输出约束只给 teacher 补答案时看，不进样本 system：
    # 它是「无条件内化」的（教成「就这么说话」），写进 system 会变成「看到这段才这么说」，性质就变了。
    style_file = os.path.join(work, "style.txt")
    with open(style_file, "w", encoding="utf-8", newline="\n") as f:
        f.write(style_system)

    # 新模型的默认 SYSTEM = 人设 + teacher输出约束：裸跑时既有身份也有语气。
    # 线上每条请求都会自带 system，这个值只对 ollama run 生效。
    # 采样参数同理：线上用什么参数归「角色基本信息」页，这里只写一份出厂默认值。
    modelfile_system = persona_prompt
    if style_system:
        modelfile_system += "\n\n" + style_system
    params_for_model = dict(DEFAULT_MF_PARAMS)

    def write_modelfile():
        with open(mfile, "w", encoding="utf-8", newline="\n") as f:
            f.write(MODELFILE_TPL.format(
                gguf=qpath.replace("\\", "/"),
                system=modelfile_system,
                params=mf_lines(params_for_model)))
        log(f"Modelfile 已写入 {mfile}", "train")
        log("模型默认参数：" + ", ".join(f"{k}={v}" for k, v in params_for_model.items()), "train")

    def cleanup():
        """只留量化后的 gguf；fp16 合并体和中转 gguf 用完就删，一套省 29G。"""
        for p in (mdir, f16):
            try:
                if os.path.isdir(p):
                    shutil.rmtree(p)
                elif os.path.isfile(p):
                    os.remove(p)
                log(f"已清理 {os.path.basename(p)}", "train")
            except OSError as e:
                log(f"清理 {p} 失败：{e}", "train")

    py = train_py()
    r = int(cfg.get("lora_r") or 32)
    filled_dir = os.path.join(work, "filled")
    # 每个勾选的源各跑一次装配：答案写回**各自的**答案本，同一份素材换老师能反复跑。
    # 分源跑而不是先合并问题，是为了让「谁答的、哪本」始终对得上 —— 合并去重放在下一步。
    fill_steps = []
    for p in plans:
        book_slug = p["book"][:-6] if p["book"].endswith(".jsonl") else p["book"]
        args = ["answer_assemble.py",
                "--src", p["dir"],
                "--out", os.path.join(filled_dir, p["kind"]),
                "--model", teacher,
                "--book", book_slug,
                "--system", persona_file,
                "--style", style_file]
        if reanswer:
            args.append("--reanswer")
        fill_steps.append((("清空重答「" if reanswer else "装配「") + SOURCE_LABEL[p["kind"]] + "」",
                           py + args, TRAIN_DIR))
    cmd_steps = fill_steps + [
        # 三个源会重叠（「我说的话」本来就是从直播历史抽的），按问句去重后只留一份
        ("合并去重", py + ["merge_sources.py", "--src", filled_dir,
                          "--out", filled_dir], TRAIN_DIR),
        ("清洗数据", py + ["clean_data.py", "--raw", filled_dir,
                           "--clean", clean_dir, "--system", persona_file], TRAIN_DIR),
        ("训练 LoRA", py + ["train_lora.py",
                            "--model", base,
                            "--data", os.path.join(clean_dir, "train.jsonl"),
                            "--out", adir,
                            "--epochs", str(cfg.get("epochs") or 2),
                            "--lora-r", str(r),
                            "--lora-alpha", str(cfg.get("lora_alpha") or r * 2),
                            "--lr", str(cfg.get("lr") or 1e-4),
                            "--qlora"], TRAIN_DIR),
        ("合并权重", py + ["merge_lora.py", "--base", base,
                           "--adapter", adir, "--out", mdir], TRAIN_DIR),
        ("转 GGUF", py + ["convert_hf_to_gguf.py", mdir,
                          "--outtype", "f16", "--outfile", f16], LLAMACPP_DIR),
        ("量化", [QUANTIZE_EXE, f16, qpath, quant], GGUF_DIR),
        ("注册模型", [OLLAMA_EXE, "create", slug, "-f", mfile], work),
    ]

    # teacher 要 17~20G 显存，而语音服务常驻吃 13G。不先停掉，teacher 会被挤到 CPU 上跑，
    # 慢十倍还以为是模型坏了。停不下来就直接拦住 —— 静默继续等于让人白等几十分钟。
    tts_stopped = ""
    if port_open(INDEX_PORT):
        r = stop_index()
        if port_open(INDEX_PORT):
            return {"ok": False,
                    "msg": f"语音服务占着 {INDEX_PORT} 停不下来（{r.get('msg')}）。"
                           "它常驻吃 13G 显存，teacher 会被挤到 CPU 上跑 —— "
                           "先去「语音」页把它停掉，再点训练"}
        tts_stopped = "已停语音服务，把显存让给 teacher；训完要用请去语音页手动启动"
        log(tts_stopped, "train")

    # 显存先腾干净，Modelfile 先写好，剩下全是顺序执行的命令
    unload_ollama_models()
    write_modelfile()

    def record():
        """跑完才登记：中途失败不该留下一条假的出处。"""
        used = {SOURCE_LABEL[p["kind"]]: p["count"] for p in plans}
        model_meta_write(f"{slug}:latest", {
            "model": slug,
            "persona": (hit.get("name") if hit else persona_name),
            "lib": lib,
            "lib_display": lib_tag,
            "sources": used,                  # 这次到底吃了哪几种素材、各多少条
            "teacher": teacher,
            "teachers": [teacher] if teacher else [],
            "count": total,
            "base": os.path.basename(str(base).rstrip("\\/")),
            "quant": quant,
            "at": time.strftime("%Y-%m-%d %H:%M"),
        })
        log(f"已登记出处：{slug} ← 档案 {pslug} / 素材 "
            + " + ".join(f"{k} {v} 条" for k, v in used.items()), "train")

    out = run_pipeline(f"训练 {slug}", cmd_steps, cleanup, record)
    if out.get("ok"):
        out["model"] = slug
        out["msg"] = f"已开始训练，完成后模型名 {slug}"
        if warn:
            out["warn"] = warn
            out["msg"] += f"（有 {len(warn)} 条提醒，见下方）"
        log(f"目标模型：{slug}（量化 {quant}）", "train")
    # 语音服务是这条路停的，就得在这条路交代一句 —— 不然人会以为它自己崩了
    if tts_stopped:
        out["msg"] = (out.get("msg") or "") + f"；{tts_stopped}"
    return out


# ---------------------------------------------------------------- 模型重建 / 测试


def assemble_modelfile():
    """线上 Modelfile = 角色页的提示词 + 采样参数。

    这个文件是**派生物**：两个页签都不直接写它，只有「重建线上模型」前现组装一次。
    2026-10-20 起三样东西都归「角色基本信息」页（角色存档），训练页不再参与 ——
    训练页只管造权重，造完把模型名填到角色页就算交接完毕。
    v8 起角色存档里「提示词」和「输出约束」合并成一个字段，所以这里不再从存档读
    输出约束；`style` 只可能来自旧 conf 里那两行哨兵分隔出来的尾巴（历史数据）。
    """
    raw = (get_path(load_conf(), CONF_FIELDS["character.persona_prompt"], "") or "")
    persona, style_in_conf = split_persona(raw)
    chara = _active_chara() or {}
    style = (style_in_conf or "").strip()
    # 裸跑看到的是给人读的 system，不要带哨兵标记（那只用于 conf 里分段存储）
    system = persona
    if style:
        system = (persona + "\n\n" + style).strip() if persona else style
    params = dict(DEFAULT_MF_PARAMS)
    # _num_params 把值统一成了 float（为了比较），写进 Modelfile 前要还原成整数，
    # 否则 num_predict / num_ctx 会变成 120.0 这种形式
    params.update({k: coerce_param(k, v) for k, v in _num_params(chara.get("params") or {}).items()})
    write_modelfile(system, params)
    log("线上 Modelfile 已组装：系统提示词 %d 字 + 输出约束 %d 字 + %d 个采样参数"
        % (len(persona), len(style), len(params)), "model")
    return {"system": system, "style": style, "params": params}


def rebuild_model(model_name):
    if task_busy():
        return {"ok": False, "msg": f"已有任务在跑：{TASK['name'] or '（未命名任务）'}"}
    if not port_open(11434):
        return {"ok": False, "msg": "Ollama 没在运行，先启动它"}
    # 先按两个库的当前内容重写 Modelfile，再 create —— 免得拿旧文件重建出旧人格
    assemble_modelfile()
    # keep_alive=-1 时模型常驻，不卸载会用旧权重
    subprocess.run([OLLAMA_EXE, "stop", model_name], env=BASE_ENV,
                   capture_output=True, timeout=60)
    log(f"已卸载 {model_name}，开始重建…", "model")
    TASK["name"] = "重建模型"
    TASK["proc"] = subprocess.Popen(
        [OLLAMA_EXE, "create", model_name, "-f", modelfile_path()],
        cwd=os.path.dirname(modelfile_path()), env=BASE_ENV, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
        bufsize=1, creationflags=CREATE_NEW_PROCESS_GROUP)

    p = TASK["proc"]

    def pump():
        for line in p.stdout:
            log(line, "model")
        p.wait()
        log(f"重建结束 returncode={p.returncode}", "model")
        if p.returncode == 0:
            log("提示：服务里正在跑的对话仍用旧上下文，重启服务后完全生效", "model")

    threading.Thread(target=pump, daemon=True).start()
    return {"ok": True, "msg": "正在重建模型，看日志"}


def llm_warm(model=None, keep_alive=None):
    """把模型先搬进显存，省掉「第一条弹幕先愣 19 秒」。

    为什么值得单独做：加载是 15G 从磁盘进显存，一次性约 20 秒（2026-11-30 实测
    19440ms），而它落在第一条弹幕上 —— 观众看到的是她不出声。预热把这段挪到
    没人看的时候（上播完、开播前）。

    `keep_alive` 不传就跟随主服务（conf 里是 -1，永不卸载）：预热完 5 分钟就凉
    等于没热。已在显存里直接返回 `already`，不重复占一次加载。
    """
    from prompt_stack.prompt_turn import prompt_conf_read

    conf = prompt_conf_read()
    model = (model or conf.get("model") or "").strip()
    if not model:
        return {"ok": False, "msg": "不知道预热哪个模型（conf 里 ollama_llm.model 是空的）"}
    if keep_alive is None:
        keep_alive = -1

    try:
        ps = no_proxy_open(OLLAMA_BASE + "/api/ps", timeout=5)
        for m in (ps.get("models") or []):
            if model in ((m.get("name") or ""), (m.get("model") or "")):
                return {"ok": True, "already": True, "model": model, "ms": 0}
    except Exception:                 # noqa: BLE001  查不到就老实加载一遍
        pass

    body = {"model": model,
            "messages": [{"role": "user", "content": "在吗"}],
            "stream": False, "keep_alive": keep_alive,
            "options": {"num_predict": 1, "temperature": 0}}
    t0 = time.time()
    try:
        no_proxy_open(OLLAMA_BASE + "/api/chat", body, timeout=900)
    except Exception as e:            # noqa: BLE001
        return {"ok": False, "model": model, "msg": f"{type(e).__name__}: {e}"[:160]}
    return {"ok": True, "already": False, "model": model,
            "ms": int((time.time() - t0) * 1000)}


def llm_warm_view(body):
    """接口：预热。上播后自动调一次，也可以手动点。"""
    want = str((body or {}).get("model") or "").strip() or None
    r = llm_warm(model=want)
    if r.get("ok"):
        log(f"预热模型 {r.get('model')}："
            f"{'本来就在显存里' if r.get('already') else str(r.get('ms')) + 'ms'}", "live")
    else:
        log(f"预热失败：{r.get('msg')}", "live")
    return r


def chat_test(prompt, model=None, history=None, record=True, sender=None,
              prefetched_rag=None, bundle_id=None):
    """一次问答。system / 消息 / 参数全部走唯一出口 `prompt_turn_build()`。

    history = [{"role","content"}]，只放最近几轮 —— 上下文越长越吃 KV cache，
    7B / ctx 8192 塞 6 轮中文刚好，再多就会把「最近的对话」挤出窗口。

    `prefetched_rag` = 已经检索好的两段文本（记忆 / 世界观）。控制台先检索是为了
    把「检索耗时」单独记进快照；不给就让出口自己检索。

    `bundle_id` = 指定测哪个已出的包。给了就加载这个包，静态块 / 参数全从包里取
    （不读 conf）；不给则走「当前生效包或读原件」的默认逻辑。
    """
    from prompt_stack.prompt_turn import (prompt_turn_answer_gate, prompt_turn_build,
                                          prompt_turn_snapshot)

    t0 = time.time()
    # 跟当前请求共用一条 trace，快照才和那次路由事件挂得上；不在请求里时才新建。
    trace_id = (panel_events.panel_events_current_trace()
                or panel_events.panel_events_trace_id())
    bundle = None
    if bundle_id:
        from prompt_stack.prompt_bundle import PromptBundleError, prompt_bundle_load
        try:
            bundle = prompt_bundle_load(str(bundle_id))
        except PromptBundleError as e:
            raise RuntimeError(f"测包失败：{e}") from e
    built = prompt_turn_build(
        sender=sender or {"ref": "self:operator", "name": "控制台测试"},
        utterance=prompt, history=history, model=model,
        prefetched_rag=prefetched_rag, bundle=bundle)
    system = built["system"]
    messages = built["messages"]
    options = {"num_predict": built["params"]["num_predict"],
               "temperature": built["params"]["temperature"]}
    model = built["params"]["model"]

    try:
        data = no_proxy_open(OLLAMA_BASE + "/api/chat", {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": options,
        }, timeout=180)
    except Exception as e:
        # 失败也要留一份快照：这一轮「问了但没答」正是要复盘的对象，
        # 只记成功轮等于把最该看的丢掉。
        if record:
            panel_events.panel_events_turn({
                "trace_id": trace_id, "channel": "chat_test",
                "sender": {"ref": "self:operator", "name": "控制台测试",
                           "reply_duty": "optional"},  # chat_test 不走渠道，固定 self
                "input": {"raw": prompt,
                          "hash": hashlib.md5(prompt.encode("utf-8")).hexdigest()[:12]},
                "prompt": {"system": system, "history_turns": len(history or []),
                           "messages": messages,
                           "layers": built["manifest"], "tokens": built["tokens"],
                           "system_hash": built["system_hash"],
                           "program": built["program"],
                           "bundle": built.get("bundle"),
                           "bundle_error": built.get("bundle_error") or ""},
                "params": {"model": model, "temperature": options.get("temperature")},
                "output": None, "audio": None,
                "durations": {"gen_ms": int((time.time() - t0) * 1000)},
                "status": "fail", "error": f"{type(e).__name__}: {e}"[:400],
            })
        # 把这轮的拼装结果挂到异常上：调用方（chat_say）也要写一份失败快照，
        # 不带上层清单的话，「问了但没答」的那一轮就看不出当时注入了什么。
        try:
            e.prompt_built = built
        except Exception:
            pass
        raise
    msg = (data.get("message") or {}).get("content", "")
    elapsed = round(time.time() - t0, 2)
    # 输出闸：泄漏（复述标记/约束原句）拦下换兜底话术，自称 AI 只记录
    gate = prompt_turn_answer_gate(msg, built)
    reply = gate["text"]
    if record:
        panel_events.panel_events_turn({
            "trace_id": trace_id, "channel": "chat_test",
            "sender": {"ref": "self:operator", "name": "控制台测试",
                       "reply_duty": "optional"},
            "input": {"raw": prompt,
                      "hash": hashlib.md5(prompt.encode("utf-8")).hexdigest()[:12]},
            "prompt": {"system": system, "history_turns": len(history or []),
                       "messages": messages,
                       # 层清单 / 包 / 耗时 / 闸 统一由 prompt_turn_snapshot 出，
                       # 界面和脚本别再各写一份（写两份迟早对不上）。
                       **prompt_turn_snapshot(built, gate)},
            "params": {"model": model, "temperature": options.get("temperature"),
                       "num_predict": options.get("num_predict"),
                       "persona_hash": hashlib.md5(system.encode("utf-8")).hexdigest()[:12]},
            "output": {"text": reply, "chars": len(reply),
                       "raw_text": msg if gate["blocked"] else None},
            "audio": None,   # 这一轮不合成，音频走 chat_say 那条快照
            "durations": {"gen_ms": int(elapsed * 1000), "total_ms": int(elapsed * 1000)},
            "status": "ok",
        })
    return {"ok": True, "reply": reply, "elapsed": elapsed, "model": model,
            "trace_id": trace_id, "system": system, "messages": messages,
            "temperature": options.get("temperature"),
            "num_predict": options.get("num_predict"),
            "layers": built["manifest"], "prompt_tokens": built["tokens"],
            "system_hash": built["system_hash"], "program": built["program"],
            "audit": built["audit"], "gate": gate,
            "bundle": built.get("bundle"),
            "bundle_error": built.get("bundle_error") or "",
            "build_ms": built.get("build_ms")}


# ---------------------------------------------------------------- 对话测试
#
# 概览页那张卡：直接跟「当前生效的组合」聊 —— 模型、人设 + 输出约束、音色全部取 conf，
# 不给下拉。试听和线上各配一套的话，迟早分不清测的是不是正在播的那个。
# 记录存 chat_test_history.json，只留最近 CHAT_LOG_MAX 条；**不进 chat_history**——
# 那是直播语料，collect_corpus.py 会抽 role=human 的行，测试内容混进去等于往训练集里下毒。
# 「发送并朗读」= 先问模型，再把回复丢给 IndexTTS 用 conf 的音色读出来。

CHAT_LOG = os.path.join(ROOT, "chat_test_history.json")
CHAT_LOG_MAX = 50
CHAT_CTX_TURNS = 6


def chat_log_read():
    try:
        with open(CHAT_LOG, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return []
    items = data.get("items") if isinstance(data, dict) else data
    out = [x for x in (items or [])
           if isinstance(x, dict) and x.get("role") in ("user", "assistant")]
    return out[-CHAT_LOG_MAX:]


def chat_log_write(items):
    tmp = CHAT_LOG + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"version": 1, "items": items[-CHAT_LOG_MAX:]}, f,
                  ensure_ascii=False, indent=1)
    os.replace(tmp, CHAT_LOG)


def chat_combo():
    """卡头顶那行「现在聊的是哪套」。全部读 conf，和「上播」写的是同一份数据。"""
    conf = load_conf()
    who = _active_chara() or {}
    spk = str(get_path(conf, CONF_FIELDS["index.speaker"], "") or "")
    temp = get_path(conf, CONF_FIELDS["llm.temperature"], None)
    return {
        "model": get_path(conf, CONF_FIELDS["llm.model"], "") or "",
        "persona": who.get("name") or "",
        "voice": os.path.splitext(os.path.basename(spk))[0] if spk else "",
        "temperature": temp,
    }


def chat_log_get():
    return {"ok": True, "items": chat_log_read(), "combo": chat_combo(),
            "max": CHAT_LOG_MAX, "ctx_turns": CHAT_CTX_TURNS}


def chat_clear():
    chat_log_write([])
    return {"ok": True, "msg": "记录已清空", "items": []}


# 回应义务三值。**不能有第四种，也不能默认成 must** ——
# 「这条必须回」只有渠道侧知道（SC 必然 must、普通弹幕必然 optional、黑名单 ignore），
# 主链路上任何默认值都是在替渠道瞎猜。
REPLY_DUTIES = ("must", "optional", "ignore")


def _sender_parse(raw, bench=False):
    """把调用方给的身份规整成快照里的 sender。非法值直接抛，不静默修正。

    ref 必须是 `渠道:编号` 复合键 —— 平台的用户编号各自独立，
    只存编号会让不同渠道的同号用户串成一个人（这是第 14 条记忆模块的主键契约）。
    """
    if not raw:
        return ({"ref": "self:bench", "name": "跑测", "reply_duty": "optional"} if bench
                else {"ref": "self:operator", "name": "控制台测试",
                      "reply_duty": "optional"})
    if not isinstance(raw, dict):
        raise RuntimeError("sender 必须是对象")
    ref = str(raw.get("ref") or "").strip()
    duty = str(raw.get("reply_duty") or "optional").strip()
    channel, _, ident = ref.partition(":")
    if not channel or not ident:
        raise RuntimeError("sender.ref 必须是「渠道:编号」，例如 bilibili:12345")
    if duty not in REPLY_DUTIES:
        raise RuntimeError(f"sender.reply_duty 只能是 {'/'.join(REPLY_DUTIES)}，收到「{duty}」")
    return {"ref": ref, "name": str(raw.get("name") or ident), "reply_duty": duty}


# ---------------------------------------------------------------- RAG 接线
#
# 检索在「每一轮对话」里发生，但它**不是关键路径**：索引没建、模型没下、
# 显存不够，都只该让这一轮少一段设定，不该让观众听不到回复。
# 所以这里一律吞异常 —— 但要留下 `degraded` 标记，让快照能看出「这轮没检索」。

RAG_DB = os.path.join(ROOT, "..", "..", "..", "Workspaces", "World",
                      "shenqinghan", "world.db")
_RAG_DOWN = {"reason": None}   # 一旦挂了就不再每轮重试（重试要等 15 秒加载模型）
_RAG_LOCK = threading.Lock()


def _rag_for_turn(uid, prompt):
    """返回 {block, memory, world, status, inject_tokens, items, dropped, latency, gate, sources, error}。

    两路召回**分开**取（记忆 / 世界观），再拼成 block 给快照看。
    status：ok（注入了）／empty（检索了但没有相关内容）／skipped（没 uid）／
    degraded（检索不可用，已降级为不注入）。

    以前走检索层的「合并块」接口一次拿两路，分层后必须分开 —— 否则
    「这轮为什么少了记忆那一层」在快照里看不出来。
    """
    base = {"block": None, "memory": "", "world": "", "status": "skipped",
            "inject_tokens": 0, "items": [], "dropped": [], "latency": {},
            "error": None, "gate": None, "sources": {"memory": 0, "world": 0}}
    if not uid or ":" not in str(uid):
        return base
    if _RAG_DOWN["reason"]:
        return dict(base, status="degraded", error=_RAG_DOWN["reason"])
    try:
        from prompt_stack.prompt_turn import prompt_rag_layers
        r = prompt_rag_layers(uid, prompt, "on", db_path=RAG_DB)
    except Exception as e:
        with _RAG_LOCK:
            _RAG_DOWN["reason"] = f"{type(e).__name__}: {e}"[:200]
        log_block(traceback.format_exc(), "error")
        return dict(base, status="degraded", error=_RAG_DOWN["reason"])

    mem, w = r["memory"], r["world"]
    # 检索本身挂了（模型没下 / 库没建）才整场降级；「检索了没命中」不算挂，
    # 那种情况每轮都要照常再试一次。
    if mem.get("error") or w.get("error"):
        with _RAG_LOCK:
            _RAG_DOWN["reason"] = (mem.get("reason") or w.get("reason"))[:200]
    block = "\n".join(x for x in (mem["text"], w["text"]) if x)
    return {
        "block": block or None,
        "memory": mem["text"], "world": w["text"],
        "status": "ok" if block else "empty",
        "inject_tokens": (mem.get("tokens") or 0) + (w.get("tokens") or 0),
        # source 必须逐条带：日志里「喂了 3 条」要能分清哪条是观众记忆、
        # 哪条是世界设定，否则「记忆到底有没有生效」只能靠猜。
        "items": [{"id": x.get("chunk_id") or x.get("item_id"),
                   "tokens": x.get("tokens"),
                   "source": x.get("source")}
                  for x in (mem.get("items") or []) + (w.get("items") or [])],
        "sources": {"memory": len(mem.get("items") or []),
                    "world": len(w.get("items") or [])},
        "dropped": [],
        # 可归因：哪条规矩放行/拒绝、四条规矩各是真是假、当时原始数字
        "gate": w.get("gate"),
        "latency": r.get("latency") or {}, "error": None}


def rag_kb_status():
    """知识库体检：多少条、什么时候建的、用的哪个模型、现在正常还是降级。

    日志页那张卡片读这个。**不加载任何模型**，只读 db 和内存里的降级标记，
    所以随便点刷新都不会卡。
    """
    import sqlite3
    md = os.path.join(os.path.dirname(RAG_DB), "world.md")
    out = {"ok": True, "db": RAG_DB, "exists": os.path.exists(RAG_DB),
           "md": md, "md_exists": os.path.exists(md), "chunks": 0,
           "meta_chunks": None, "model": None, "dim": None, "built_at": None,
           "hash": None, "source": None, "degraded": _RAG_DOWN["reason"]}
    if not out["exists"]:
        return out
    try:
        con = sqlite3.connect(RAG_DB)
        try:
            out["chunks"] = con.execute("SELECT COUNT(*) FROM world_chunk").fetchone()[0]
            row = con.execute(
                "SELECT chunk_count, model, dim, built_at, content_hash, source "
                "FROM recall_index_meta WHERE domain='world' LIMIT 1").fetchone()
        finally:
            con.close()
        if row:
            out.update({"meta_chunks": row[0], "model": row[1], "dim": row[2],
                        "built_at": row[3], "hash": row[4], "source": row[5]})
    except Exception as e:
        out["ok"] = False
        out["error"] = f"{type(e).__name__}: {e}"[:200]
    return out


def rag_rebuild():
    """重建世界观索引。

    改完 world.md 必须点这个才生效——索引是快照，不会自己跟文件同步。
    重建要加载 embedding 模型，冷启动约 15 秒，所以放在按钮后面，不进主流程。
    """
    md = os.path.join(os.path.dirname(RAG_DB), "world.md")
    if not os.path.exists(md):
        return {"ok": False, "msg": f"找不到语料：{md}"}
    try:
        from rag.rag_world import rag_index_build
        t0 = time.perf_counter()
        meta = rag_index_build(md, RAG_DB)
    except Exception as e:
        log_block(traceback.format_exc(), "error")
        return {"ok": False, "msg": f"{type(e).__name__}: {e}"[:300]}
    ms = int((time.perf_counter() - t0) * 1000)
    log(f"重建世界观索引：{meta['chunk_count']} 条 / {ms}ms", "model")
    skipped = meta.get("skipped") or []
    if skipped:
        # 有行被跳过 = 语料格式写坏了。必须让人看见，不能只回一个 ok
        log(f"有 {len(skipped)} 行被跳过：{skipped[:3]}", "error")
    return {"ok": True, "chunks": meta["chunk_count"], "ms": ms,
            "hash": meta.get("content_hash"), "skipped": skipped}


def rag_retry():
    """清掉降级标记，重新试一次检索。

    降级是一次性的：启动时模型没加载好，整场都不再检索。这里给一个人工恢复
    入口，免得为了恢复注入去重启整个控制台。
    """
    with _RAG_LOCK:
        _RAG_DOWN["reason"] = None
    t0 = time.perf_counter()
    r = _rag_for_turn("live:ping", "你叫什么名字")
    return {"ok": r["status"] != "degraded", "status": r["status"],
            "error": r["error"], "items": len(r["items"]),
            "ms": int((time.perf_counter() - t0) * 1000)}


def _memory_note_local(uid, text):
    """控制台对话测试也记一笔。

    和线上走同一个写入函数，只是不经过 agent——不然「按人记」这条链路
    在页面上根本没法验：只能等真直播。
    """
    def _run():
        try:
            from rag.rag_memory import rag_memory_write
            r = rag_memory_write(uid, text, db_path=RAG_DB, origin="console")
            if r.get("written"):
                log(f"记住 {uid}：{[w['text'] for w in r['written']]}", "model")
        except Exception as e:
            log(f"记忆写入跳过：{type(e).__name__}: {e}", "warn")

    threading.Thread(target=_run, name="memory-note", daemon=True).start()


def mem_list(q):
    """看某个观众记了什么。"""
    uid = (q.get("uid") or [""])[0].strip()
    if not uid:
        return {"ok": False, "msg": "要给 uid，例如 bilibili:12345"}
    try:
        from rag.rag_memory import rag_memory_list
        return {"ok": True, "uid": uid, "items": rag_memory_list(uid, db_path=RAG_DB)}
    except Exception as e:
        return {"ok": False, "msg": f"{type(e).__name__}: {e}"[:200]}


def mem_forget(body):
    item_id = ((body or {}).get("item_id") or "").strip()
    if not item_id:
        return {"ok": False, "msg": "要给 item_id"}
    try:
        from rag.rag_memory import rag_memory_forget
        return {"ok": True, **rag_memory_forget(item_id, db_path=RAG_DB)}
    except Exception as e:
        return {"ok": False, "msg": f"{type(e).__name__}: {e}"[:200]}


def llm_warmup():
    """预热生成模型：14b 权重 9G，首次调用要 5~10 秒，控制台点「对话测试」会干等。

    rag_warmup 只管 embedding/rerank，模型冷启动归这里。
    发空 prompt + num_predict=0：只让 ollama 把权重读进显存，不产生 token。
    """
    t0 = time.perf_counter()
    try:
        conf = load_conf()
        name = get_path(conf, CONF_FIELDS["llm.model"], "")
        if not name:
            return
        body = json.dumps({"model": name, "prompt": "", "keep_alive": "30m",
                           "options": {"num_predict": 0}}).encode()
        req = urllib.request.Request("http://127.0.0.1:11434/api/generate", data=body,
                                     headers={"Content-Type": "application/json"})
        urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=300).read()
        log(f"LLM 预热完成 {name} {int((time.perf_counter() - t0) * 1000)}ms", "model")
    except Exception as e:
        log(f"LLM 预热失败（首条会等模型加载）：{e}", "model")


def rag_warmup():
    """启动时预热，别让第一条弹幕等 18 秒（embedding 15.5s + rerank 2.2s + jieba 0.3s）。"""
    t0 = time.perf_counter()
    _rag_for_turn("self:warmup", "预热")
    log(f"RAG 预热完成 {int((time.perf_counter() - t0) * 1000)}ms"
        f"{'（降级：' + _RAG_DOWN['reason'] + '）' if _RAG_DOWN['reason'] else ''}", "model")


def chat_say(body):
    """聊一句。TTS 挂了也把文字返回，不要让整个请求失败。

    这一轮同时写一份**完整快照**（含「没合成」时的原因）——「回了但不对」
    这类故障只能靠原件复盘，摘要不足以判断是生成坏了还是合成坏了。
    """
    prompt = (body.get("prompt") or "").strip()
    if not prompt:
        raise RuntimeError("先说点什么")
    sender = _sender_parse(body.get("sender"), bench=bool(body.get("bench")))
    bundle_id = str((body.get("bundle_id") or "").strip()) or None

    t_start = time.perf_counter()
    # bench=True 是跑测调用：每轮独立、不读写 chat_test_history。
    # 带上下文会让第 20 条比第 1 条慢，20 条之间就不可比了。
    bench = bool(body.get("bench"))
    items = chat_log_read()
    history = [] if bench else [
        {"role": x["role"], "content": x.get("content") or ""}
        for x in items[-CHAT_CTX_TURNS * 2:]]

    # 检索在这里发生，而且**失败不能让对话挂掉**：索引没建、模型没下、显存不够
    # 都只会让这一轮少一段设定，不该让观众听不到回复。
    rag = _rag_for_turn(sender["ref"], prompt)
    # 控制台也写记忆，不然「按人记」这条链路在页面上验不了。
    # 跑测不写：20 条探针句会堆进记忆柜，污染真人的记录。
    if not bench:
        _memory_note_local(sender["ref"], prompt)
    t_gen0 = time.perf_counter()
    # record=False：快照由下面统一写（带音频），否则一轮会被记两次
    try:
        j = chat_test(prompt, None, history, record=False, sender=sender,
                      prefetched_rag={"memory": rag["memory"], "world": rag["world"],
                                      "latency": rag["latency"]},
                      bundle_id=bundle_id)
    except Exception as e:
        # 「问了但模型没答」正是最该复盘的一轮，不能因为抛异常就什么都不留。
        # 拼装结果在异常上带着（chat_test 挂的），否则这一轮看不出当时注入了什么。
        built = getattr(e, "prompt_built", None) or {}
        panel_events.panel_events_turn({
            "trace_id": panel_events.panel_events_current_trace()
                        or panel_events.panel_events_trace_id(),
            "channel": "probe" if bench else "chat_test",
            "sender": sender,
            "input": {"raw": prompt,
                      "hash": hashlib.md5(prompt.encode("utf-8")).hexdigest()[:12]},
            "prompt": {"system": built.get("system"),
                       "layers": built.get("manifest"),
                       "tokens": built.get("tokens"),
                       "system_hash": built.get("system_hash"),
                       "program": built.get("program")} if built else None,
            "params": built.get("params"), "output": None, "audio": None,
            "durations": {"gen_ms": int((time.perf_counter() - t_start) * 1000)},
            "status": "fail", "error": f"{type(e).__name__}: {e}"[:400],
        })
        raise
    t_gen = time.perf_counter()

    now = time.time()
    if not bench:
        items.append({"role": "user", "content": prompt, "ts": now})
        items.append({"role": "assistant", "content": j["reply"], "ts": now,
                      "model": j["model"], "elapsed": j["elapsed"]})
        items = items[-CHAT_LOG_MAX:]
        chat_log_write(items)

    out = {"ok": True, "reply": j["reply"], "model": j["model"],
           "elapsed": j["elapsed"], "audio": None, "tts_error": None,
           "items": items, "combo": chat_combo(), "trace_id": j["trace_id"]}

    def write_turn(clean=None, audio=None, synth_s=None, tts_error=None):
        """三个出口都要写：没要朗读 / 没可读文字 / 正常合成完。只记成功轮等于丢掉最该看的。"""
        panel_events.panel_events_turn({
            "trace_id": j["trace_id"],
            "channel": "probe" if bench else "chat_test",
            "sender": sender,
            "input": {"raw": prompt,
                      "hash": hashlib.md5(prompt.encode("utf-8")).hexdigest()[:12]},
            "prompt": {"system": j.get("system", ""),
                       "history_turns": len(history),
                       "messages": j.get("messages", []),
                       # 分层清单：哪几层在场、各多少 token、放在哪、内容指纹。
                       # 没有它，「这次改动到底动没动那一层」只能靠猜。
                       "layers": j.get("layers"),
                       "tokens": j.get("prompt_tokens"),
                       "system_hash": j.get("system_hash"),
                       "program": j.get("program"),
                       "audit": j.get("audit"),
                       # 包与耗时：复盘时「这句话是哪个产物说的、拼装花了多久」一眼能看到
                       "bundle": j.get("bundle"),
                       "bundle_error": j.get("bundle_error") or "",
                       "build_ms": j.get("build_ms"),
                       # 输出闸结论：有没有被拦、因为什么。没有它，
                       # 「观众看到的是原话还是兜底话术」在复盘里分不出来。
                       "gate": {"blocked": (j.get("gate") or {}).get("blocked"),
                                "reasons": (j.get("gate") or {}).get("reasons")}},
            "params": {"model": j["model"],
                       "temperature": j.get("temperature"),
                       "num_predict": j.get("num_predict"),
                       "requested_tts": bool(body.get("tts"))},
            # 检索这一跳：不注入也要留痕，否则「为什么这条回答没用到设定」查不出来
            "recall": {"status": rag["status"], "inject_tokens": rag["inject_tokens"],
                       "items": rag["items"], "dropped": rag["dropped"],
                       "sources": rag.get("sources"),
                       "gate": rag.get("gate"),
                       "latency": rag["latency"], "error": rag["error"]},
            "output": {"text": j["reply"], "chars": len(j["reply"]),
                       "tts_text": clean,
                       # 被闸换掉时把原话留下来，否则「拦得对不对」没法复核
                       "raw_text": ((j.get("gate") or {}).get("original")
                                    if (j.get("gate") or {}).get("blocked") else None)},
            "audio": audio,
            "durations": {
                # gen_ms 只算模型那一段：检索耗时单独记，否则跑测的「模型耗时」被检索污染
                "gen_ms": int((t_gen - t_gen0) * 1000),
                "retrieval_ms": int((t_gen0 - t_start) * 1000),
                "synth_ms": int(synth_s * 1000) if synth_s else None,
                "total_ms": int((time.perf_counter() - t_start) * 1000),
            },
            "status": "degraded" if tts_error else "ok",
            "error": (tts_error or None),
        })

    if not body.get("tts"):
        write_turn()
        return out

    conf = load_conf()
    clean = tts_text(j["reply"], conf)
    if not clean:
        out["tts_error"] = "回复里没有可读文字（可能整句都在括号里）"
        write_turn(clean="", tts_error=out["tts_error"])
        return out
    try:
        # 测包时音色 / 情感参数从包里取（包是产物，读它才叫「测这个包」）；没指定包才读 conf。
        synth = {}
        if bundle_id:
            from prompt_stack.prompt_bundle import pack_conf_payload, prompt_bundle_load
            synth = pack_conf_payload(prompt_bundle_load(bundle_id))
        def _cfg(key, dflt=None):
            return synth[key] if key in synth else get_path(conf, CONF_FIELDS[key], dflt)
        r = index_synth({
            "text": clean,
            "speaker": str(_cfg("index.speaker", "") or ""),
            "emo_vector": parse_emo_vector(_cfg("index.emo_vector", "")),
            "emo_alpha": _cfg("index.emo_alpha", 1.0) or 1.0,
            "interval_silence": _cfg("index.interval_silence", 200) or 200,
            "max_tokens": _cfg("index.max_tokens", 120) or 120,
            "timeout": _cfg("index.timeout", 300) or 300,
        })
        out.update({"audio": r["audio"], "duration": r["duration"],
                    "voice": r["voice"], "tts_elapsed": r["elapsed"],
                    "tts_text": clean})
        write_turn(clean=clean,
                   audio={"ref": r["audio"], "duration_s": r.get("duration"),
                          "missing": False},
                   synth_s=r.get("elapsed"))
    except Exception as e:
        out["tts_error"] = str(e)
        write_turn(clean=clean, tts_error=str(e))
    return out


# 文本清理要对齐直播链路的 preproc 配置，否则「（笑）」这种动作描写会被念出来。

def tts_text(text, conf=None):
    conf = conf if conf is not None else load_conf()

    def flag(k, default=True):
        v = get_path(conf, CONF_FIELDS[k], default)
        return True if v is None else bool(v)

    out = str(text or "")
    if flag("preproc.ignore_parentheses"):
        out = re.sub(r"[（(][^）)]*[）)]", "", out)
    if flag("preproc.ignore_brackets"):
        out = re.sub(r"[【\[][^】\]]*[】\]]", "", out)
    if flag("preproc.ignore_asterisks"):
        out = re.sub(r"\*[^*]*\*", "", out)
    if flag("preproc.ignore_angle_brackets"):
        out = re.sub(r"<[^>]*>", "", out)
    if flag("preproc.remove_special_char"):
        out = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9，。！？、；：…—~,.!?;: ]", "", out)
    out = re.sub(r"[ \t]+", " ", out).strip()
    # 只剩标点也算空
    if not re.search(r"[\u4e00-\u9fffA-Za-z0-9]", out):
        return ""
    return out


def parse_emo_vector(v):
    if isinstance(v, (list, tuple)):
        raw = list(v)
    else:
        raw = [p for p in str(v or "").replace("，", ",").split(",")]
    out = []
    for x in raw:
        try:
            out.append(max(0.0, float(x)))
        except (TypeError, ValueError):
            out.append(0.0)
    return out[:8]


# ---------------------------------------------------------------- 提示词分层（只读）

def prompt_layers_view(_body=None):
    """只读：当前层表长什么样、每层多少预算、来源在不在。

    **这里只读不写**：给界面一个「现在到底分了几层」的窗口，
    改结构只能改 `prompt_stack/layers.yaml`，界面上不提供总编辑框。
    """
    from prompt_stack import (prompt_layer_budget_total, prompt_layer_source_check,
                              prompt_layer_spec)
    spec = prompt_layer_spec(strict_sources=False)
    return {"ok": True, "version": spec.get("version"),
            "layers": spec["layers"],
            "budget_total": prompt_layer_budget_total(spec),
            "cap": spec["total_budget_tokens"],
            "issues": prompt_layer_source_check(spec)}


def prompt_program_view(_body=None):
    """只读：企划库 + 当前这一局。

    `probe_hash` 用固定标记拼一次 system 的指纹，只为了回答
    「切了企划到底有没有生效」——界面不需要跑模型就能看到它变没变。
    """
    from live_program import live_program_current, live_program_lib
    lib = live_program_lib()
    return {"ok": True, "items": lib["items"],
            "current": live_program_current(),
            "probe_hash": prompt_probe_hash()}


def prompt_probe_hash(utterance="预热"):
    """固定标记 + 不检索，拼一次 system 只看指纹。切企划前后比对它即可。"""
    from prompt_stack.prompt_turn import prompt_turn_build
    b = prompt_turn_build(sender={"ref": ""}, utterance=utterance,
                          marker="PROBE", use_rag=False)
    return b["system_hash"]


def prompt_program_switch(body):
    """切企划：只写状态文件，**不重启主服务**。

    跟「上播」是两件事：上播写 conf 并停启服务（十几秒失声），企划是热切换。
    切错了再切回来就行，不需要重新上播。

    切到一个已经不存在的 id（比如刚被删的小类）是**可预期的用户操作**，
    必须返回 `{ok:false}` 让界面提示，不能抛出去变成 HTTP 500。
    """
    from live_program import live_program_set
    pid = str((body or {}).get("id") or "").strip()
    before = prompt_probe_hash()
    try:
        r = live_program_set(pid)
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    after = prompt_probe_hash()
    log(f"切企划 → {pid}（system 指纹 {before} → {after}）", "live")
    return {"ok": True, **r, "probe_hash": after, "changed": before != after}


def activity_list_view(_body=None):
    """活动记录（直播间页「活动记录」卡）。只读。

    **当前对象是小类的分支**，所以这里只返回「当前小类」的东西：
      `options`  该小类的候选对象 = 小类配置的 subjects ∪ 该小类下活动记录的关键词
      `items`    该小类下的活动记录（别的小类的不混进来）
      `activity_current`  只有 program_id 等于当前小类才算，否则是切换前的脏值

    `lib` 仍然全量返回（大类 / 小类两个下拉要填）。
    """
    from rag.rag_activity import (rag_activity_current, rag_activity_list)
    from live_program import live_program_current, live_program_lib
    cur = live_program_current()
    sid = cur.get("id") or ""
    # 只有 on_air 是小类才有对象归属；当前是大类时 items / options 都为空
    # 只看 active：手动删掉的对象会被归档，不能再从活动记录里冒回候选
    items = (rag_activity_list(limit=100, program_id=sid, status="active")
             if cur.get("sub") else [])
    act_cur = rag_activity_current()
    if act_cur and act_cur.get("program_id") != sid:
        act_cur = None                      # 上一个局留下来的，不算当前
    seen, options = set(), []
    for name in (cur.get("subjects") or []):
        if name not in seen:
            seen.add(name)
            options.append(name)
    for x in items:
        k = (x.get("keyword") or "").strip()
        if k and k not in seen:
            seen.add(k)
            options.append(k)
    # 来源：一条活动记录按**作品名**唯一，`source_programs` 记它在哪些小类出现过
    # （既玩过也看过时仍是一条记忆）。另外小类配置的 `subjects` 也要算——
    # 手动配了但还没被弹幕写过活动的，同样要能看出「另一个小类里也有它」。
    lib_items = live_program_lib()["items"]
    label_of = {x.get("id"): (x.get("label") or x.get("id")) for x in lib_items}
    cat_of = {x.get("id"): (x.get("category") or x.get("id")) for x in lib_items}
    cat_label = {x.get("id"): (x.get("label") or x.get("id"))
                 for x in lib_items if not x.get("sub")}

    def _src(pid, count, last_seen, frm):
        """来源条目：带上是**哪个大类**（游戏 / 视频 / 杂谈），不只小类名。"""
        cid = cat_of.get(pid, pid)
        return {"sub": pid, "label": label_of.get(pid, pid),
                "category": cid, "cat_label": cat_label.get(cid, cid),
                "count": count, "last_seen": last_seen, "from": frm}

    others = [x for x in lib_items if x.get("sub") and x.get("id") != sid]
    item_by_kw = {x.get("keyword"): x for x in items}
    sources = {}
    for kw in options:
        found = {}
        it = item_by_kw.get(kw) or {}
        raw = (it.get("source_programs") or "").strip(",")
        src_ids = [x for x in raw.split(",") if x.strip()]
        if not src_ids and it.get("program_id"):
            src_ids = [it["program_id"]]
        for pid in src_ids:
            found[pid] = _src(pid, it.get("mention_count") or 1,
                              it.get("last_seen"), "activity")
        for o in others:
            if kw in (o.get("subjects") or []) and o["id"] not in found:
                found[o["id"]] = _src(o["id"], 0, None, "config")
        if found:
            sources[kw] = list(found.values())
    return {"ok": True, "items": items, "options": options, "sources": sources,
            "activity_current": act_cur, "program": cur,
            "lib": lib_items}


def activity_option_add(body):
    """给**指定小类**加一个候选对象（默认当前小类），写 live_program_lib。

    `sub` 由前端显式传下拉里选中的小类：对象是小类的分支，加错小类等于加到别的局里。
    不依赖「后端 current 恰好等于前端下拉」——两者一旦不同步就会加错（实测踩过）。
    """
    from live_program import live_program_current, live_program_subject_option_add
    b = body or {}
    name = str(b.get("name") or "").strip()
    if not name:
        return {"ok": False, "error": "对象名不能为空"}
    sid = str(b.get("sub") or "").strip()
    if not sid:
        cur = live_program_current()
        sid = cur.get("id") or ""
        if not cur.get("sub"):
            return {"ok": False, "error": "当前还没选小类，先选一个小类再加对象"}
    try:
        r = live_program_subject_option_add(sid, name)
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    log(f"小类 {sid} 加候选对象 → {name}", "live")
    return {"ok": True, **r}


def activity_option_delete(body):
    """从**指定小类**（默认当前小类）里删一个对象。

    两件事一起做，缺一不可：
      1) 从该小类的 `subjects` 配置里删（否则下拉还在）
      2) **把该小类从这条活动记录的来源里摘掉**（否则下次刷新它又从活动记录冒回来）
    注意是「摘来源」不是「删记录」：同一个作品既玩过也看过时是一条记忆带两个来源，
    在恐怖游戏里删掉它，不该连带把恐怖视频那条来源也删掉。来源摘空了才整条归档。
    """
    from live_program import live_program_current, live_program_subject_option_remove
    b = body or {}
    name = str(b.get("name") or "").strip()
    sid = str(b.get("sub") or "").strip()
    if not sid:
        cur = live_program_current()
        sid = cur.get("id") or ""
        if not cur.get("sub"):
            return {"ok": False, "error": "当前没选小类"}
    if not name:
        return {"ok": False, "error": "对象名为空"}
    try:
        r = live_program_subject_option_remove(sid, name)
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    detached, archived = 0, 0
    try:
        from rag.rag_activity import rag_activity_remove_source
        res = rag_activity_remove_source(name, sid)
        detached = 1 if res.get("removed") else 0
        archived = 1 if res.get("archived") else 0
    except Exception as e:                                # noqa: BLE001
        log(f"摘除活动来源失败（不影响删除）：{e}", "live")
    log(f"小类 {sid} 删对象 → {name}"
        f"（摘来源 {detached}，整条归档 {archived}）", "live")
    return {"ok": True, **r, "detached": detached, "archived": archived}


def activity_set_subject(body):
    """设「当前对象」（这一局在玩/看在聊什么）。只写 live_program state，不动企划。

    对象类型（game/video/topic）不从这里传——它由当前小类的大类推断，
    操作者只需要选对象，不需要回答「这是游戏还是视频」。
    """
    from live_program import live_program_set_subject
    b = body or {}
    subject = str(b.get("subject") or "").strip()
    r = live_program_set_subject(subject)
    log(f"设当前对象 → {subject or '(空)'}（{r.get('subject_kind') or '-'}）", "live")
    return {"ok": True, **r}


def program_sub_add(body):
    """新增一个小类（写 live_program_lib）。id 用「大类.s+标签哈希」，避免中文进 id。"""
    import hashlib
    from live_program import live_program_lib, live_program_write
    b = body or {}
    cat = str(b.get("category") or "").strip()
    label = str(b.get("label") or "").strip()
    if not cat or not label:
        return {"ok": False, "error": "缺 category 或 label"}
    lib = live_program_lib()
    items = lib["items"]
    if cat not in {x["id"] for x in items if not x.get("sub")}:
        return {"ok": False, "error": f"没有这个大类：{cat}"}
    sid = cat + ".s" + hashlib.md5(label.encode("utf-8")).hexdigest()[:6]
    if any(x.get("id") == sid for x in items):
        return {"ok": False, "error": f"已存在：{label}"}
    items.append({"id": sid, "category": cat, "sub": "s" + sid.split(".s")[-1],
                  "label": label, "verb": "", "note": "", "task_text": "",
                  "style_override": "", "max_chars_per_segment": 0,
                  "rag_policy": "on", "subjects": []})
    try:
        live_program_write({"version": 2, "items": items})
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    log(f"新增小类 {label} → {sid}", "live")
    return {"ok": True, "id": sid}


def program_sub_delete(body):
    """删一个小类。**正在用的也能删**——删完自动切到同大类剩下的另一个。

    以前的写法是「正在上播就拒绝」，但「切到即使用」，等于某些小类永远删不掉
    （用户实测遇到）。正确行为是删掉后自动落到同类下一个，而不是拦住不让删。

    唯一的硬约束是「每个大类至少留一个小类"：删到 0 个就没得切，对象也无处挂。
    这时提示先加一个再删。
    """
    from live_program import (live_program_current, live_program_lib,
                              live_program_set, live_program_state,
                              live_program_write)
    b = body or {}
    sid = str(b.get("id") or "").strip()
    lib = live_program_lib()
    items = lib["items"]
    target = next((x for x in items if x.get("id") == sid), None)
    if not target or not target.get("sub"):
        return {"ok": False, "error": f"没有这个小类：{sid}"}
    same_cat = [x for x in items if x.get("category") == target.get("category")
                and x.get("sub")]
    if len(same_cat) <= 1:
        return {"ok": False,
                "error": "这是该大类唯一的小类，删了就没得切换。先加一个再删"}
    in_use = live_program_state().get("on_air") == sid
    remain = [x for x in same_cat if x.get("id") != sid]
    lib["items"] = [x for x in items if x.get("id") != sid]
    try:
        live_program_write(lib)
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    switched_to = None
    if in_use and remain:
        # 删的正是当前局 → 自动切到同类剩下的第一个（切企划会清空当前对象）
        nxt = remain[0]
        live_program_set(nxt["id"])
        switched_to = {"id": nxt["id"], "label": nxt.get("label") or nxt["id"]}
    # 这个局的活动记录一并归档：小类都没了，留着只会占召回
    try:
        from rag.rag_activity import rag_activity_archive_program
        rag_activity_archive_program(sid)
    except Exception as e:                                # noqa: BLE001
        log(f"归档该小类活动记录失败（不影响删除）：{e}", "live")
    log(f"删除小类 {sid}"
        + (f"，自动切到 {switched_to['id']}" if switched_to else ""), "live")
    return {"ok": True, "id": sid, "switched_to": switched_to}


def prompt_bundle_view(_body=None):
    """出包状态：本场用哪个包、有哪些包、原件漂移了没有。

    只读。出包与回归都要走脚本 —— 回归要跑 12 次生成，
    放进界面点一下就卡十几秒，还会让人不知道它在干什么。
    """
    from prompt_stack.prompt_bundle import (prompt_bundle_active, prompt_bundle_drift,
                                            prompt_bundle_list, prompt_bundle_state)
    active = prompt_bundle_active()
    return {"ok": True,
            "active": ({"bundle_id": active["bundle_id"],
                        "fingerprint": active["fingerprint"],
                        "created_at": active.get("created_at"),
                        "passed_at": ((active.get("regression") or {}).get("passed_at")),
                        "note": active.get("note")} if active else None),
            "state": prompt_bundle_state(),
            "items": prompt_bundle_list(),
            "drift": prompt_bundle_drift()}


def prompt_bundle_build_view(body):
    """出包（不回归）。出完是「未验包」，不能上线。"""
    from prompt_stack.prompt_bundle import prompt_bundle_build
    note = str((body or {}).get("note") or "").strip()
    b = prompt_bundle_build(note=note)
    log(f"出包 {b['bundle_id']}（指纹 {b['fingerprint']}，未验）", "live")
    return {"ok": True, "bundle_id": b["bundle_id"], "fingerprint": b["fingerprint"],
            "next": f"python scripts/prompt_bundle_regression.py --bundle {b['bundle_id']}"}


def prompt_bundle_activate_view(body):
    """上线某个已验包。没验过的会被拒绝（通行证由 prompt_bundle_activate 校验）。"""
    from prompt_stack.prompt_bundle import prompt_bundle_activate
    bid = str((body or {}).get("id") or "").strip()
    try:
        r = prompt_bundle_activate(bid)
    except Exception as e:                       # noqa: BLE001
        return {"ok": False, "msg": f"{type(e).__name__}: {e}"}
    log(f"上线包 {bid}（下一轮生效，不重启主服务）", "live")
    return {"ok": True, **r}


# ---------------------------------------------------------------- 线上 Pack（三期）

def pack_view(_body=None):
    """线上 Pack 列表：谁能上播、现在播的是谁、原件漂没漂。**只读**。"""
    from prompt_stack.prompt_bundle import (prompt_bundle_active, prompt_bundle_drift,
                                            prompt_bundle_list, prompt_bundle_state)
    from prompt_stack.prompt_turn import prompt_conf_read
    active = prompt_bundle_active()
    _live = prompt_conf_read().get("temperature")
    live_temp = float(_live) if _live is not None else None
    items = prompt_bundle_list()
    # 老包是「照存档 0.75 冻的」，跟线上的 0.3 对不上。列表里必须当场标出来：
    # 点开播就是把 0.75 写回 conf，而这个差值平时看谁都正常。
    for it in items:
        pt = ((it.get("params") or {}).get("temperature"))
        it["temperature_off"] = bool(
            live_temp is not None and pt is not None
            and abs(float(pt) - live_temp) > 1e-9)
    return {"ok": True,
            "items": items,
            "temperature_now": live_temp,
            "on_air": prompt_bundle_state().get("active") or "",
            "active": ({"bundle_id": active["bundle_id"],
                        "fingerprint": active["fingerprint"],
                        "passed_at": ((active.get("regression") or {}).get("passed_at")),
                        "conf_uid": (active.get("deploy") or {}).get("conf_uid")}
                       if active else None),
            "drift": prompt_bundle_drift(),
            # 出包表单的候选：全部来自各自的**权威来源**，只在这一刻读一次。
            # 音色只给 blend 里的成品 —— 出包接口只收这一种，候选里混进原件（上传素材）
            # 会让下拉默认选中一个必定被拒的项，看起来像"出包按钮坏了"。
            "personas": [x.get("name") for x in persona_lib()["items"]],
            # 模型只给训练产物（lora_ 前缀）。原型（deepseek-r1:32b 等从 registry 拉的）
            # 不进下拉 —— 用户只管自己训出来的模型，基座/第三方模型不参与上播。
            # 仍带体积：下拉里要能当场看出「这个跟 TTS 抢不抢显存」。
            "models": [model_vram_info(x) for x in live_profile_models()
                       if not is_proto(x)],
            "vram": {"total_gb": VRAM_TOTAL_GB, "tts_reserve_gb": TTS_RESERVE_GB},
            "voices": [{"name": v.get("name"), "path": v.get("path")}
                       for v in list_voices()
                       if os.path.dirname(os.path.abspath(v.get("path") or "")) == INDEX_BLEND]}


def pack_build_view(body):
    """出 Pack：角色存档（正文/名字/形象/会话标识/温度/长度）+ 模型 + 音色 → 包（未验）。

    温度、回答长度、会话标识都跟角色存档走，出包表单不再手填这三样 ——
    用户只选「角色存档 / 模型 / 音色」三样。
    """
    from prompt_stack.prompt_bundle import prompt_bundle_build
    from prompt_stack.prompt_compose import prompt_short_hash

    body = body if isinstance(body, dict) else {}

    try:
        persona = persona_for_bundle(body.get("persona"))
    except ValueError as e:
        return {"ok": False, "msg": str(e)}

    # 会话标识跟角色存档走：conf_uid 是存档字段，决定聊天历史/记忆域。
    pid = str(persona.get("conf_uid") or "").strip()
    if not re.match(r"^[a-z][a-z0-9_-]{2,23}$", pid):
        return {"ok": False,
                "msg": f"角色存档「{persona['name']}」没配会话标识（conf_uid）——"
                       f"去「角色基本信息」页填一个（3~24 位小写字母/数字/连字符）再出包"}

    voice_ref = str(body.get("voice") or "").strip()
    speaker = voice_file(voice_ref) if voice_ref else ""
    if not speaker:
        return {"ok": False, "msg": f"音色池里没有「{voice_ref or '（空）'}」"}
    # 只有 blend 里的混合音色能上播：原件（上传素材）是给拼音色用的，不是成品。
    # 以前是因为 conf 只能指 blend；现在音色会被复制进包，但这条业务规则不变。
    if os.path.dirname(os.path.abspath(speaker)) != os.path.abspath(INDEX_BLEND):
        return {"ok": False, "msg": "只有 voices\\blend\\ 里的混合音色能进 Pack（原件是素材，不是成品）"}

    model = str(body.get("model") or "").strip()
    # 服务端也拦一道：只能上播自己训的模型（lora_ 前缀）。前端下拉已经过滤，
    # 但绕过前端直接 POST 也得挡住 —— 原型（deepseek-r1:32b 等）不参与上播。
    if is_proto(model):
        return {"ok": False,
                "msg": f"只能上播自己训练出来的模型（lora_ 前缀），「{model}」是原型，不在可选范围"}
    digests = model_layer_digests(model)
    if not digests.get("weight"):
        return {"ok": False, "msg": f"读不到模型「{model}」的清单，记不了权重指纹"}

    t = (persona.get("text") or "")
    # 温度 / 回答长度：跟角色存档走，出包不再手填。存档的采样参数是唯一真源，
    # conf 的 llm.temperature 只是上播时从包同步过去的影子值（见 pack_conf_payload）。
    _params = persona.get("params") or {}
    temp_used = _params.get("temperature")
    if temp_used is None:
        return {"ok": False,
                "msg": "角色存档没配温度（temperature）——去「角色基本信息 → 采样参数」补上再出包"}
    try:
        temp_used = float(temp_used)
    except (TypeError, ValueError):
        return {"ok": False, "msg": f"角色存档的温度不是数字：{temp_used}"}
    if not (0.0 <= temp_used <= 2.0):
        return {"ok": False, "msg": f"温度要在 0~2 之间，存档里是 {temp_used}"}

    from prompt_stack.prompt_turn import NUM_PREDICT
    np_used = _params.get("num_predict")
    if np_used is None:
        np_used = NUM_PREDICT
    try:
        np_used = int(float(np_used))
    except (TypeError, ValueError):
        return {"ok": False, "msg": f"角色存档的回答长度不是数字：{np_used}"}
    if not (16 <= np_used <= 512):
        return {"ok": False, "msg": f"回答长度要在 16~512 token 之间，存档里是 {np_used}"}

    bundle = prompt_bundle_build(
        note=str(body.get("note") or "").strip(),
        persona_text=t, persona_from=persona["name"],
        model=model,
        temperature=temp_used,
        num_predict=np_used,
        deploy={"conf_uid": pid,
                "character_name": (persona.get("character_name") or ""),
                "human_name": (persona.get("human_name") or ""),
                "live2d": (persona.get("live2d") or ""),
                "voice_speaker": speaker,
                "model_digest": digests["weight"]},
    )
    vram = model_vram_info(model)
    log(f"出 Pack {bundle['bundle_id']}：人设 {persona['name']} / 模型 {model} / "
        f"温度 {bundle['params']['temperature']} / 长度 {bundle['params']['num_predict']} / "
        f"音色 {os.path.basename(speaker)} / 会话 {pid}（未验，不能上播）", "live")
    if vram.get("fits") is False:
        log(f"出 Pack 显存提醒：{model} {vram['note']}（允许出包，开播大概率 OOM）", "live")
    return {"ok": True, "pack_id": bundle["bundle_id"],
            "fingerprint": bundle["fingerprint"],
            "persona_hash": prompt_short_hash(t),
            "temperature": bundle["params"]["temperature"],
            "num_predict": bundle["params"]["num_predict"],
            "vram": vram,
            "next": f"python scripts/prompt_bundle_regression.py --bundle {bundle['bundle_id']}"}


def pack_go_on_air(body):
    """上播：**唯一输入是 Pack**。不读角色存档、不读音色池、不读 conf 当来源。"""
    log('live.pack.on_air')
    from prompt_stack.prompt_bundle import (PromptBundleError, pack_conf_payload,
                                            prompt_bundle_activate, prompt_bundle_load,
                                            prompt_bundle_state)

    body = body if isinstance(body, dict) else {}
    pid = str(body.get("id") or "").strip()
    try:
        pack = prompt_bundle_load(pid)
    except PromptBundleError as e:
        return {"ok": False, "msg": f"包用不了：{e}"}

    reg = pack.get("regression") or {}
    if not reg.get("passed"):
        return {"ok": False, "msg": f"包 {pid} 没通过回归门槛，不能上播"}
    if reg.get("fingerprint") and reg["fingerprint"] != pack["fingerprint"]:
        return {"ok": False, "msg": "包内容与通行证不符（指纹不同），不能上播"}

    model = (pack.get("params") or {}).get("model") or ""
    want_digest = (pack.get("deploy") or {}).get("model_digest") or ""
    digests = model_layer_digests(model)
    if not digests.get("weight"):
        return {"ok": False, "msg": f"包 {pid} 要的模型「{model}」不在了（被删或改了名）"}
    if want_digest and digests["weight"] != want_digest:
        return {"ok": False,
                "msg": f"包 {pid} 出包之后「{model}」的权重被换过（同名重训？），"
                       f"得重新出包并跑门槛"}

    payload = pack_conf_payload(pack)
    if not (payload.get("character.conf_uid") or "").strip():
        return {"ok": False, "msg": "包里没有会话标识（conf_uid），不能上播"}

    prev = prompt_bundle_state().get("active") or ""
    try:
        prompt_bundle_activate(pid)
    except Exception as e:                        # noqa: BLE001
        return {"ok": False, "msg": f"切换生效包失败，线上没变：{e}"}
    try:
        n = apply_conf(payload)
    except Exception as e:                        # noqa: BLE001
        if prev:
            try:
                prompt_bundle_activate(prev)
            except Exception:
                pass
        return {"ok": False, "msg": f"写配置失败，线上没变：{e}"}

    was_running = port_open(12393)
    if was_running:
        stop_server()
        start_server()
    log(f"上播 Pack {pid}：写 conf {n} 项，会话 {payload['character.conf_uid']}，"
        f"主服务{'已重启' if was_running else '本来没在跑'}", "live")
    return {"ok": True, "msg": f"已上播 {pid}（写 conf {n} 项）"
                               + ("，主服务已重启" if was_running else ""),
            "pack_id": pid, "conf_keys": n}


def pack_delete(body):
    """删一个 Pack：真删文件和没人再引用的音色副本，不碰 conf、不停服务。

    唯一拒的是**生效包**（由 `prompt_bundle_delete` 判）：删了它线上会静默退回读原件，
    比报错难查得多。直播中删「别的包」放行 —— 桥已经把配置读进内存，不受影响。
    """
    from prompt_stack.prompt_bundle import PromptBundleError, prompt_bundle_delete

    body = body if isinstance(body, dict) else {}
    pid = str(body.get("id") or "").strip()
    if not pid:
        return {"ok": False, "msg": "没选包（id 为空）"}
    try:
        r = prompt_bundle_delete(pid)
    except PromptBundleError as e:
        return {"ok": False, "msg": str(e)}
    dropped = r.get("orphan_voices") or []
    log(f"删包 {pid}（备注：{r.get('note') or '—'}）"
        + (f"，清掉没人引用的音色 {len(dropped)} 个" if dropped else ""), "live")
    return {"ok": True,
            "msg": f"已删除 {pid}" + (f"，清掉音色副本 {len(dropped)} 个" if dropped else ""),
            "bundle_id": pid, "orphan_voices": dropped}


def pack_off_air(_body=None):
    """下线：停主服务，生效包和配置都不动。"""
    from prompt_stack.prompt_bundle import prompt_bundle_state
    pid = prompt_bundle_state().get("active") or ""
    if not pid:
        return {"ok": False, "msg": "现在没有生效的 Pack"}
    was_running = port_open(12393)
    if was_running:
        stop_server()
    log(f"下线 Pack {pid}：主服务{'已停止' if was_running else '本来没在跑'}，配置未改", "live")
    return {"ok": True, "msg": f"{pid} 已下线（配置没动，生效包还指着它）"}


def broadcast_start(body):
    """开播 = 上播 + 起弹幕桥。面板上唯一会「放观众进来」的动作。

    这里的严格度全在 `pack_go_on_air()` 里（通行证/包指纹/音色指纹/模型权重），
    本函数只负责编排与**分阶段报错**：配置写没写、服务起没起、桥起没起是三件事，
    混成一句「开播失败」会让人不知道该修哪。
    """
    log('live.on_air.start')
    from prompt_stack.prompt_bundle import prompt_bundle_state

    body = body if isinstance(body, dict) else {}
    pid = str(body.get("id") or prompt_bundle_state().get("active") or "").strip()
    if not pid:
        return {"ok": False, "stage": "pack",
                "msg": "还没有生效的 Pack：先出包、跑门槛，再开播"}

    on_air = pack_go_on_air({"id": pid})
    if not on_air.get("ok"):
        return {"ok": False, "stage": "pack",
                "msg": "没能开播：" + (on_air.get("msg") or "")}

    if not port_open(12393):
        sv = start_server()
        if not sv.get("ok"):
            return {"ok": False, "stage": "server",
                    "msg": f"配置已上播（{pid}），但主服务没起来：{sv.get('msg')}"}

    br = live_bridge_start()
    if not br.get("ok"):
        return {"ok": False, "stage": "bridge",
                "msg": f"配置已上播（{pid}），主服务在跑，但桥没起来：{br.get('msg')}"}

    log(f"开播 {pid}：配置已写、主服务在跑、桥已启动", "live")

    # 预热放后台：加载 15G 约 20 秒，别让「开播」这个请求卡在那里。
    # 它落在「桥已启动、观众还没进来」这个缝里，正好不占任何人的时间。
    threading.Thread(target=_llm_warm_and_log, daemon=True).start()

    return {"ok": True, "pack_id": pid, "warm": "started",
            "msg": f"已开播：{pid}（配置已写、主服务在跑、桥已启动，模型正在预热）"}


def _llm_warm_and_log():
    """开播后的后台预热。失败只记日志：它只是省时间，不参与能不能播。"""
    try:
        r = llm_warm()
    except Exception as e:                       # noqa: BLE001
        log(f"预热异常（不影响开播）：{type(e).__name__}: {e}", "live")
        return
    if r.get("ok"):
        log(f"预热完成 {r.get('model')}："
            f"{'本来就在显存里' if r.get('already') else str(r.get('ms')) + 'ms'}", "live")
    else:
        log(f"预热失败（不影响开播）：{r.get('msg')}", "live")


def broadcast_stop(_body=None):
    """停播 = 只停弹幕桥。主服务、配置、生效包都不动。"""
    log('live.on_air.stop')
    r = live_bridge_stop()
    if not r.get("ok"):
        return {"ok": False, "stage": "bridge", "msg": r.get("msg") or "桥没在运行"}
    log("停播：只停桥，主服务与配置未动", "live")
    return {"ok": True, "msg": "已停播（只停了弹幕桥；主服务和配置都没动）"}


# ---------------------------------------------------------------- HTTP 服务

MIME = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
        ".js": "application/javascript; charset=utf-8", ".png": "image/png",
        ".svg": "image/svg+xml", ".ico": "image/x-icon"}


# ---------- 业务处理（模块级：Handler 只管收发，这里只管逻辑）

def save_conf(body):
    """通用保存门：必须带 __kind，只放行该页签作用域内的键。

    __kind 混在扁平 payload 里（而不是包一层 {kind, values}）是为了不改所有
    data-k 收集逻辑 —— collect() 出来的就是 {配置键: 值}，塞一个 __kind 而已。
    """
    kind = str(body.pop("__kind", "") or "").strip()
    if not kind:
        raise ValueError("保存请求缺少 __kind —— 服务端不知道这是哪个页签在存")
    check_scope(kind, body)
    n = apply_conf(body)
    return {"ok": True, "msg": f"已保存 {n} 项到 conf.yaml，重启服务后生效"}


def save_chara(body):
    """「保存角色基本信息」= 把这一页的六样覆盖保存进下拉选中的角色存档。

    2026-10-21 起本页**不再写 conf.yaml**：线上组合（模型 / 人设 / 音色）的唯一出口
    是直播间页的「上播」。这里只写 persona_lib.json —— 哪怕覆盖的正是正在直播的
    那份存档，conf 里的旧值也不动，要生效得回直播间页重新上播。
    模型不在这六样里：v7 起存档不记模型，前端就算还带上来也会被忽略。
    """
    target = (body.get("persona") or "").strip()
    if not target:
        return {"ok": False,
                "msg": "先在「角色存档」下拉里选中要覆盖的那份；想新建请填名字点「存为角色存档」"}
    out = persona_save({
        "name": target,
        "overwrite": True,      # 目标就是下拉里选中的那份，覆盖是本意
        "system_prompt": body.get("system_prompt"),
        "style_system": body.get("style_system"),
        "params": body.get("params") if isinstance(body.get("params"), dict) else {},
        "character_name": body.get("character_name"),
        "human_name": body.get("human_name"),
        "live2d": body.get("live2d"),
    })
    if out.get("ok"):
        out["msg"] = (f"已保存到角色存档「{out.get('name') or target}」"
                      f"（只写存档库，conf 未动；要上线回直播间页点「上播」）")
    return out


def train_overwrite(body):
    """把训练页两个框的内容**覆盖保存回当前选中的那份训练档案**。

    和 `train_save()` 的分工（两个都写 train_lib，但语义不同）：
    · `train_overwrite`（本函数）：目标就是下拉里已经选中的那份，直接盖，不问重名 ——
      训练页的「保存训练档案」和点「训练 LoRA」前的自动落盘都走它；
    · `train_save`：用于「存为训练档案」新建，或者用户手打名字时做重名确认。
    以前叫 `save_train`，和 `train_save` 只差一个词序，看代码极易混。

    两样东西的去处（都不碰 conf.yaml）：
    · train_prompt  → 两个身份：teacher 补答案时读的 system，也是每条样本的 system
    · style_system  → 只约束 teacher 怎么写答案；teacher 的输出算 loss，所以会间接进权重
    采样参数和线上提示词归「角色基本信息」页（角色存档），这里不再收。
    """
    style = body.get("style_system")
    if style is None:
        style = body.get("system", "")        # 旧页面（刷新前缓存）还在用这个键
    out = {"ok": True,
           "msg": "训练档案已存 ——人设和 teacher输出约束下次训练时进权重；"
                  "线上要用的提示词和采样参数在「角色基本信息」页"}
    out.update(train_sync((body.get("persona") or "").strip(), {
        "train_prompt": body.get("train_prompt", ""),
        "style_system": style,
    }))
    # 没选中档案 = 这次改动没有任何地方落库。以前这里照样返回 ok，前端于是弹
    # 「已存」并清掉未保存提示，用户以为存住了 —— 实际什么都没写。改成失败。
    if not out.get("sync"):
        out["ok"] = False
        out["msg"] = (out.get("sync_msg")
                      or "这次改动没落库：先在「训练档案库」下拉里选一份，或填名字点「存为训练档案」新建")
    return out


def save_bridge_conf(body):
    try:
        live_bridge_write(body.get("values") or {}, body.get("sensitive"))
    except ValueError as e:
        # 校验失败是「用户填错」，不是服务器故障：回 200 + ok:false，
        # 前端照常弹红字，别让人看到 "ValueError:" 这种内部字样
        return {"ok": False, "msg": str(e)}
    # 存盘不等于生效：桥的常量是进程起来那一刻读的，还跑着的桥手里是旧值。
    # 这里记一笔，界面据此标黄 —— 否则「改完存了」和「线上真变了」分不清。
    if live_bridge_status()["running"]:
        Ctl.bridge_dirty = True
        return {"ok": True,
                "msg": "已保存。线上那条桥还在用旧值，点「重启弹幕桥」才生效"}
    Ctl.bridge_dirty = False
    return {"ok": True, "msg": "已保存，下次启动弹幕桥时生效"}


def task_route(body):
    """只剩「终止当前任务」。

    2026-10-21：原来的 gen_data / clean_data / train / merge / gguf 五个分支是第二套
    训练入口，前端早就只发 stop（真正的流水线在 trian_lora_go 里一步步串起来），
    留着等于两条路各写一遍参数、谁也不知道哪条在跑，故删。
    """
    name = body.get("name")

    if name == "stop":
        if task_busy():
            p = TASK.get("proc")
            if p is not None and p.poll() is None:
                kill_tree(p.pid)
            TASK["running"] = False
            return {"ok": True, "msg": "已终止当前任务（流水线会在这一步停下）"}
        return {"ok": False, "msg": "没有在跑的任务"}
    return {"ok": False, "msg": f"未知任务 {name}"}


def state_all():
    conf = state_conf()
    mf = parse_modelfile()
    br = live_bridge_parse()
    oll = ollama_status()
    models = oll["models"]
    bases = train_base_list()
    # 默认基座：官方 7B 在列表里就用它，否则退回常量（前端至少有个能显示的）
    base_default = next((b for b in bases if b["default"]), None) or {
        "path": HF_BASE, "name": os.path.basename(HF_BASE) or "base",
        "tag": base_tag(HF_BASE), "ready": os.path.isdir(HF_BASE),
        "reason": "", "size_gb": 0.0, "default": True}
    files = {
        "modelfile": os.path.exists(modelfile_path()),
        "gguf": [f for f in os.listdir(GGUF_DIR)] if os.path.isdir(GGUF_DIR) else [],
        "adapter": bool(latest_adapter()),
        "dataset": {},
        "llamacpp": os.path.isdir(os.path.join(TRAIN_DIR, "llamacpp")),
    }
    for f in ("train.jsonl", "val.jsonl"):
        p = os.path.join(DATASET_CLEAN, f)
        n = 0
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8", errors="replace") as fh:
                n = sum(1 for _ in fh)
        files["dataset"][f] = n
    return {
        "conf": conf,
        "conf_scopes": {k: sorted(v) for k, v in CONF_SCOPES.items()},  # 每个页签能写哪些配置项
        "personas": persona_list(),   # 角色存档（只含运行层）
        "train_libs": train_list(),   # 训练档案（只含训练层）
        "train_default": train_default(),
        "live2d_models": (sorted(d for d in os.listdir(LIVE2D_DIR)
                                 if os.path.isdir(os.path.join(LIVE2D_DIR, d)))
                          if os.path.isdir(LIVE2D_DIR) else []),
        "modelfile": mf,
        "bridge": br,
        "bridge_meta": BRIDGE_FIELDS,
        "param_meta": PARAM_META,
        "num_params": NUM_PARAMS,
        "models": models,
        "protos": proto_flags(models),
        "model_meta": model_meta_read(),
        "seeds": seeds_list(),
        "train_base": base_default,      # 默认那份（老字段，前端还有地方直接读它）
        "train_bases": bases,            # 全部候选：训练页的基座下拉用这个
        "quants": QUANT_TAGS,
        "status": {
            "server": server_status(),
            "bridge": live_bridge_status(),
            "ollama": oll,
            "desk": desk_status(),
            "task": task_status(),
        },
        "index": index_status(),
        "corpus": corpus_status(),
        "sources": source_summary(),     # 训练素材三源（训练库 / 我说的话 / 直播历史）
        "source_kinds": [{"kind": k, "label": SOURCE_LABEL[k], "hint": SOURCE_HINT[k]}
                         for k in SOURCE_KINDS],
        "emo_names": EMO_NAMES,
        "files": files,
        "paths": {"conf": CONF, "modelfile": modelfile_path(), "bridge": BRIDGE_PY,
                  "train": TRAIN_DIR, "gguf": GGUF_DIR, "adapter": ADAPTER_DIR},
    }


def selftest_all():
    out = {}
    out["conf_parse"] = True
    try:
        parse_modelfile()
        out["modelfile_parse"] = True
    except Exception as e:
        out["modelfile_parse"] = str(e)
    try:
        live_bridge_parse()
        out["bridge_parse"] = True
    except Exception as e:
        out["bridge_parse"] = str(e)
    out["ollama"] = port_open(11434)
    out["server"] = port_open(12393)
    return out


# ---------- 路由表
# 两个约定，加接口时照着写就行：
#   · POST 处理函数收 body（dict），返回可直接 json 化的 dict —— 签名统一，表里就不用 lambda
#   · GET  处理函数收 query（parse_qs 的结果，值是 list）
# 不需要 body/query 的处理函数用 _noarg() 包一层；只差一次 b.get("x") 的用 lambda。
def _noarg(fn):
    """无参处理函数 → 统一成 fn(payload) 形状。"""
    @functools.wraps(fn)
    def call(_payload=None):
        return fn()
    return call


def _audio_bytes(path):
    """读音频文件，wav 给 audio/wav，其余按 mpeg 发。"""
    with open(path, "rb") as f:
        return f.read(), ("audio/wav" if path.lower().endswith(".wav") else "audio/mpeg")


# ---- 下面这些是「差一点参数」的适配，让路由表里保持同一个形状
def open_server_page(_body=None):
    webbrowser.open("http://localhost:12393")
    return {"ok": True, "msg": "已在浏览器打开"}


def open_corpus_dir(_body=None):
    d = corpus_status().get("dir") or CORPUS_DIR
    os.makedirs(d, exist_ok=True)
    os.startfile(d) if hasattr(os, "startfile") else webbrowser.open(d)
    return {"ok": True, "msg": f"已打开 {d}"}


def source_open(body):
    """在资源管理器里打开某个素材源的目录（三个源都用这一个入口）。"""
    d = source_dir(((body or {}).get("kind") or "").strip(),
                   ((body or {}).get("lib") or "").strip())
    if not d:
        return {"ok": False, "msg": "这个源还没有目录"}
    os.makedirs(d, exist_ok=True)
    os.startfile(d) if hasattr(os, "startfile") else webbrowser.open(d)
    return {"ok": True, "msg": f"已打开 {d}"}


def reveal_voice(body):
    """在资源管理器里定位这个音色文件（混合音色在 voices 根、素材库在原包目录）；
    拿不到具体文件时才退回 voices 根目录。"""
    p = voice_file((body or {}).get("name") or "")
    if p and os.path.isfile(p):
        subprocess.Popen(["explorer", "/select," + os.path.normpath(p)])
        return {"ok": True, "msg": f"已定位 {os.path.basename(p)}"}
    os.makedirs(INDEX_VOICES, exist_ok=True)
    subprocess.Popen(["explorer", os.path.normpath(INDEX_VOICES)])
    return {"ok": True, "msg": "没选中具体音色，已打开 voices 目录"}


def refresh_voice_pool(_body=None):
    """手动刷新音色池（素材库那 1000+ 文件走 60 秒缓存，往目录里丢新文件后点这个）。"""
    _pack_cache_reset()
    items = list_voices(force=True)
    n_pack = sum(1 for v in items if v["source"] == "pack")
    return {"ok": True, "msg": f"音色池已刷新：素材库 {n_pack} 个 + 本地 {len(items) - n_pack} 个"}


def _pack_cache_reset():
    _PACK_CACHE.update({"t": 0.0, "items": []})


def rebuild_active_model(_body=None):
    return rebuild_model(state_conf()["llm.model"])


def restart_ollama(_body=None):
    stop_ollama()
    return start_ollama()


# ---------------------------------------------------------------- 直播档案（2026-11-02）
#
# 三层存档，各管一件事：
#   训练档案 train_lib.json        —— 烧进权重的「怎么说话」
#   角色存档 persona_lib.json      —— 每轮拼进 system 的「以谁的身份说」
#   直播档案 live_profile_lib.json —— 「这一次上播到底用哪一套」
#
# 前两层随时可改；这一层建好之后**内容一个字节都不许改**：线上的主播不能今天一个样
# 明天另一个样。想调整只有一条路 ——「复制一份」，改掉要改的那格，生成新档案。
# 所以这里**不提供任何修改接口**（不是界面上把按钮藏起来了），要动结构只能升版本。
#
# 上播是 2026-11-02 之后**唯一**能改「线上是谁」的入口：模型 / 人设 / 音色 / 会话标识
# 一起写进 conf。概览那两个直写按钮（换模型+人设、切音色）已降级成只读摘要 ——
# 留着第二个写入口，这一层隔离就等于装饰。
#
# 档案 id 会写进 conf 的会话标识，也就是 chat_history/<id> 目录名 —— 记忆以后按它分域。

LIVE_PROFILE_LIB = os.path.join(ROOT, "live_profile_lib.json")
LIVE_PROFILE_STATE = os.path.join(ROOT, "live_profile_state.json")    # {"on_air": id, "ever": [id]}
LIVE_PROFILE_ARCHIVE = os.path.join(ROOT, "live_profiles_archive")
CHAT_HISTORY = os.path.join(ROOT, "chat_history")
# id 会成为目录名，只允许文件名安全字符；小写是为了和模型名、库名的风格一致
LIVE_PROFILE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{2,23}$")

# Ollama 0.40 起清单双写两个目录，都要找。路径形如 <库>/<tag>。
OLLAMA_MANIFEST_DIRS = (
    os.path.join(AI_ROOT, r"Models\LLM\manifests-v2\ollama.com\library"),
    os.path.join(AI_ROOT, r"Models\LLM\manifests\registry.ollama.ai\library"),
)
# 清单里的层类型 → 我们叫它什么。只有 weight 算「换人」。
MODEL_LAYER_KINDS = {
    "model": "weight",       # 权重本体：变了就是另一个模型
    "params": "params",      # top_p 这类参数包：重建 Modelfile 会变，权重没动
    "template": "template",
    "system": "system",
}

# 权重 blob 都在同一个目录，跟清单目录是兄弟关系（原实现按 dirname(清单) 找，差了三层）。
OLLAMA_BLOB_DIRS = (
    os.path.join(AI_ROOT, r"Models\LLM\blobs"),
    os.path.expanduser(r"~\.ollama\models\blobs"),
)

# 显存算术（24.5G 卡实测）：IndexTTS-2 常驻约 13G，剩下才归模型。
# 只用来**提示**，不拦出包 —— 单独跑一局、先不出声这些场景本来就允许。
VRAM_TOTAL_GB = 24.5
TTS_RESERVE_GB = 13.0


def model_weight_bytes(name):
    """模型权重那一层的字节数；读不到返回 0（不是错误，只说明算不出体积）。"""
    digest = (model_layer_digests(name) or {}).get("weight") or ""
    if not digest:
        return 0
    fn = digest.replace(":", "-")
    for d in OLLAMA_BLOB_DIRS:
        p = os.path.join(d, fn)
        if os.path.isfile(p):
            try:
                return os.path.getsize(p)
            except OSError:
                return 0
    return 0


def model_vram_info(name):
    """这个模型跟 IndexTTS 能不能共存。`fits=False` 只表示「一起跑大概率 OOM」。"""
    gb = model_weight_bytes(name) / 1e9
    if not gb:
        return {"name": name, "weight_gb": None, "fits": None,
                "note": "读不到权重体积，无法判断显存"}
    need = gb + TTS_RESERVE_GB
    fits = need <= VRAM_TOTAL_GB
    return {"name": name, "weight_gb": round(gb, 1), "fits": fits,
            "note": (f"权重 {gb:.1f}G + TTS 常驻 {TTS_RESERVE_GB:.0f}G = {need:.1f}G，"
                     f"卡上 {VRAM_TOTAL_GB}G" + ("，装得下" if fits else "，装不下"))
                    }


def model_layer_digests(name):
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
    if repo.startswith("library/"):
        repo = repo[len("library/"):]
    for base in OLLAMA_MANIFEST_DIRS:
        p = os.path.join(base, *repo.split("/"), tag)
        if not os.path.isfile(p):
            continue
        try:
            with open(p, "r", encoding="utf-8") as f:
                man = json.load(f)
        except Exception as e:        # noqa: BLE001
            log(f"模型清单读不了（{name}）：{e}", "error")
            return {}
        out = {}
        for layer in man.get("layers") or []:
            kind = str(layer.get("mediaType") or "").rsplit(".", 1)[-1]
            key = MODEL_LAYER_KINDS.get(kind)
            if key and layer.get("digest"):
                out[key] = layer["digest"]
        return out
    return {}


def live_profile_persona_snapshot(name):
    """角色存档 → 快照。**只取「谁」，不取「怎么说话」**。

    人设正文的唯一权威是提示词包（`prompt_bundle.static.persona`）。
    以前这里存了整段正文，于是同一条链上出现四份副本（角色存档 → 直播档案 → conf → 包），
    改哪份都可能不生效。现在这里只留展示与写 conf 需要的三个字段：
    角色名、称呼、形象 —— 再加上 temperature 这类采样参数。
    """
    _data, it = _persona_find(name)
    if not it:
        raise ValueError(f"角色存档里没有「{name}」")
    return {
        "from": it.get("name") or "",
        "character_name": it.get("character_name") or "",
        "human_name": it.get("human_name") or "",
        "live2d": it.get("live2d") or "",
        "params": _num_params(it.get("params") or {}),
    }


def persona_for_bundle(preferred=""):
    """出包时要冻的那份人设：优先用上播档案引用的角色存档，其次唯一那份。

    返回 {"name", "text"}；取不到就抛 ValueError —— 出包没人设等于冻了个空身份。
    """
    name = (preferred or "").strip()
    if not name:
        pid = live_profile_onair()
        it = next((x for x in live_profile_lib()["items"] if (x.get("id") or "") == pid), None)
        name = ((it or {}).get("persona") or {}).get("from") or ""
    lib = persona_lib()["items"]
    if not name:
        if len(lib) == 1:
            name = lib[0].get("name") or ""
        else:
            raise ValueError("不知道该用哪份角色存档出包：先建一份直播档案，或在参数里指定 persona")
    _data, rec = _persona_find(name)
    if not rec:
        raise ValueError(f"角色存档里没有「{name}」")
    system = (rec.get("system_prompt") or "").strip()
    style = (rec.get("style_system") or "").strip()
    text = join_persona(system, style) if style else system
    if not text:
        raise ValueError(f"角色存档「{name}」的正文是空的")
    return {"name": name, "text": text,
            "character_name": rec.get("character_name") or "",
            "human_name": rec.get("human_name") or "",
            "live2d": rec.get("live2d") or "",
            "conf_uid": rec.get("conf_uid") or "",
            "params": _num_params(rec.get("params") or {})}


def live_profile_voice_snapshot(ref):
    """音色 → 快照。只收 voices\\blend\\ 里的混合音色。

    原件（上传的原声、素材库音频）在线上是播不出来的 —— 存进档案等于给了一个
    永远上不了场的音色。判定用「文件在哪个目录」，不是名字前缀（踩过这个坑）。
    """
    p = voice_file(ref)
    if not p:
        raise ValueError(f"音色池里没有「{ref}」")
    p = os.path.abspath(p)
    if os.path.dirname(p) != os.path.abspath(INDEX_BLEND):
        raise ValueError("只有 voices\\blend\\ 里的混合音色能进档案（原件上不了线）")
    stem = os.path.splitext(os.path.basename(p))[0]
    emo = voice_emo(stem) or {}
    keep = ("emo_vector", "emo_alpha", "interval_silence", "max_tokens", "timeout")
    return {
        "speaker": p,
        "name": stem,
        "emo": {k: emo[k] for k in keep if emo.get(k) is not None},
    }


def live_profile_model_snapshot(name):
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
    layers = model_layer_digests(name)
    if not layers.get("weight"):
        raise ValueError(f"读不到「{name}」的模型清单，记不了权重指纹（先确认这个模型是完整的）")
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


def live_profile_lib():
    return _read_json(LIVE_PROFILE_LIB, {"version": 1, "items": []})


def live_profile_write(lib):
    _write_json(LIVE_PROFILE_LIB, lib)


def live_profile_state():
    """上播状态：{"on_air": 档案 id, "ever": [上播过的 id...]}。

    为什么不把这些写进档案记录：档案内容是冻结的，连一个状态位都不该动 ——
    否则「上播一次，档案多了一个字节」，冻结就成了空话。状态是运行时的事，全放这里。
    """
    try:
        with open(LIVE_PROFILE_STATE, "r", encoding="utf-8") as f:
            d = json.load(f) or {}
    except Exception:                 # noqa: BLE001
        d = {}
    ever = [str(x) for x in (d.get("ever") or []) if x]
    return {"on_air": str(d.get("on_air") or "").strip(), "ever": ever}


def live_profile_set_state(onair, ever=None):
    """记一次上播状态。ever 只增不减：草稿与「播过」的区别全靠它。"""
    cur = live_profile_state()
    ids = set(cur["ever"] if ever is None else ever)
    if onair:
        ids.add(onair)
    _write_json(LIVE_PROFILE_STATE, {"on_air": onair or "", "ever": sorted(ids)})


def live_profile_onair():
    """当前上播的档案 id；没有就是空串。"""
    return live_profile_state()["on_air"]


def live_profile_list():
    st = live_profile_state()
    onair = st["on_air"]
    ever = set(st["ever"])
    out = []
    for it in live_profile_lib()["items"]:
        pid = it.get("id") or ""
        if pid == onair:
            status = "on_air"
        # has_been_on_air 是 2026-11-02 上午那一版的字段，已迁到状态文件；留着兼容读到旧库
        elif pid in ever or it.get("has_been_on_air"):
            status = "retired"
        else:
            status = "draft"
        out.append({
            "id": pid,
            "label": it.get("label") or pid,
            "note": it.get("note") or "",
            "created_at": it.get("created_at") or "",
            "forked_from": it.get("forked_from") or "",
            "persona": it.get("persona") or {},
            "voice": it.get("voice") or {},
            "model": it.get("model") or {},
            # 这份档案上线时用哪个提示词包。旧档案没有这一栏（建包之前建的），
            # 界面上要能看出「它没绑包，不能上播」，而不是等到点按钮才报错。
            "prompt_bundle": it.get("prompt_bundle") or None,
            "status": status,
            "on_air": pid == onair,
        })
    out.sort(key=lambda x: (x["created_at"], x["id"]), reverse=True)
    return out


def live_profile_check_id(pid, lib):
    """id 能不能用。返回空串 = 通过，否则是给用户看的原因。"""
    if not LIVE_PROFILE_ID_RE.match(pid or ""):
        return "id 只能用 3~24 位小写字母 / 数字 / 连字符，并且以字母或数字开头"
    if any((x.get("id") or "") == pid for x in lib["items"]):
        return f"已经有叫「{pid}」的档案了，换一个 id"
    if os.path.isdir(os.path.join(CHAT_HISTORY, pid)):
        return (f"聊天历史里已经有个 {pid} 目录（可能是别的角色留下的），"
                f"换个 id，别把两份历史混到一块")
    return ""


def live_profile_bundle_snapshot():
    """当前**已验**的提示词包 → 存档里那一栏。

    没通过回归的包不绑：绑了也上不了播，只会让人以为绑好了。
    只存 id + 指纹 + 两个层的哈希，不存正文 —— 正文在包里，存一份就是两份权威。
    """
    from prompt_stack.prompt_bundle import prompt_bundle_active
    from prompt_stack.prompt_compose import prompt_short_hash

    b = prompt_bundle_active()
    if not b or not (b.get("regression") or {}).get("passed"):
        return None
    return {"bundle_id": b["bundle_id"],
            "fingerprint": b["fingerprint"],
            "persona_from": (b.get("static") or {}).get("persona_from") or "",
            "persona_hash": prompt_short_hash(b["static"]["persona"]),
            "constraints_hash": prompt_short_hash(b["static"]["constraints"]),
            "passed_at": (b.get("regression") or {}).get("passed_at") or "",
            "model": (b.get("params") or {}).get("model") or ""}


def live_profile_bundle_check(it):
    """上播前核对：档案绑的包能不能用、跟档案的模型对不对得上。

    返回 (bundle, error, warnings)。有 error 就不许上播 —— 这一条挡的是
    「测的那一份」和「播的那一份」不是同一个东西，而这正是出包分发存在的理由。
    """
    from prompt_stack.prompt_bundle import PromptBundleError, prompt_bundle_load
    from prompt_stack.prompt_compose import prompt_short_hash

    bound = it.get("prompt_bundle") or {}
    bid = (bound.get("bundle_id") or "").strip()
    if not bid:
        return None, ("这份档案没绑提示词包（建包之前建的）。"
                      "先在日志页出包并跑门槛，再复制一份档案重新绑定"), []
    try:
        bundle = prompt_bundle_load(bid)
    except PromptBundleError as e:
        return None, f"档案绑的包用不了：{e}", []
    if not (bundle.get("regression") or {}).get("passed"):
        return None, f"包 {bid} 没通过回归门槛，不能上播", []
    if bound.get("fingerprint") and bound["fingerprint"] != bundle["fingerprint"]:
        return None, "档案绑的包内容变了（指纹对不上）——包不可变，请重出包再重新绑定", []

    model = ((it.get("model") or {}).get("name") or "").strip()
    tested_with = ((bundle.get("params") or {}).get("model") or "").strip()
    if tested_with and model and tested_with != model:
        return None, (f"包是用「{tested_with}」验的，这份档案用「{model}」——"
                      f"测的和播的不是一个模型，不能上播。"
                      f"要么把档案模型改成 {tested_with}，要么用 {model} 重新出包并回归"), []

    warnings = []
    return bundle, None, warnings


def live_profile_build(pid, label, note, persona, model, voice):
    """按四个选择生成一份快照记录。这里是唯一会拼记录的地方。"""
    return {
        "id": pid,
        "label": (label or "").strip() or pid,
        "note": (note or "").strip(),
        "created_at": time.strftime("%Y-%m-%d %H:%M"),
        "persona": live_profile_persona_snapshot(persona),
        "voice": live_profile_voice_snapshot(voice),
        "model": live_profile_model_snapshot(model),
        # 绑当前已验的包（没有就不绑，上播时会明确拒绝，而不是偷偷用别的包）
        "prompt_bundle": live_profile_bundle_snapshot(),
        "forked_from": "",
    }


def live_profile_create(body):
    body = body if isinstance(body, dict) else {}
    pid = str(body.get("id") or "").strip().lower()
    lib = live_profile_lib()
    err = live_profile_check_id(pid, lib)
    if err:
        return {"ok": False, "msg": err}
    try:
        rec = live_profile_build(pid, body.get("label"), body.get("note"),
                                 body.get("persona"), body.get("model"), body.get("voice"))
    except ValueError as e:
        return {"ok": False, "msg": str(e)}
    lib["items"].append(rec)
    live_profile_write(lib)
    log(f"新建直播档案 {pid}：{rec['label']}（人设 {rec['persona']['from']} / "
        f"模型 {rec['model']['name']} / 音色 {rec['voice']['name']}）", "live")
    return {"ok": True, "msg": f"已建档案「{rec['label']}」", "id": pid}


def live_profile_fork(body):
    """复制一份 = 用原档案预填，生成一份**全新**档案。

    原档案一个字节都不动；新档案从「草稿」开始（has_been_on_air=False），
    所以复制出来的东西出了事可以随便删，不会牵连正在播的那份。
    """
    body = body if isinstance(body, dict) else {}
    src_id = str(body.get("from") or "").strip()
    lib = live_profile_lib()
    src = next((x for x in lib["items"] if (x.get("id") or "") == src_id), None)
    if not src:
        return {"ok": False, "msg": f"没有「{src_id}」这份档案"}
    pid = str(body.get("id") or "").strip().lower()
    err = live_profile_check_id(pid, lib)
    if err:
        return {"ok": False, "msg": err}
    # 没传的那几格沿用原档案：复制一份的常见用法就是「只改一个字段」
    persona = body.get("persona") or (src.get("persona") or {}).get("from")
    model = body.get("model") or (src.get("model") or {}).get("name")
    voice = body.get("voice") or (src.get("voice") or {}).get("speaker")
    try:
        rec = live_profile_build(pid, body.get("label"), body.get("note"),
                                 persona, model, voice)
    except ValueError as e:
        return {"ok": False, "msg": str(e)}
    rec["forked_from"] = src_id
    lib["items"].append(rec)
    live_profile_write(lib)
    log(f"复制直播档案 {src_id} → {pid}（人设 {rec['persona']['from']} / "
        f"模型 {rec['model']['name']} / 音色 {rec['voice']['name']}）", "live")
    return {"ok": True, "msg": f"已从「{src.get('label') or src_id}」复制出「{rec['label']}」",
            "id": pid}


def live_profile_delete(body):
    """删除 = 归档。档案记录 + 它的聊天历史一起搬进归档目录，界面上消失、硬盘上还在。

    真删不提供入口：要彻底清掉自己去归档目录手删。这条是有意的 —— 档案里装着
    「这个人是怎么说话的」，误删一次就没法复原，而多留几 MB 的代价基本为零。
    """
    body = body if isinstance(body, dict) else {}
    pid = str(body.get("id") or "").strip()
    lib = live_profile_lib()
    it = next((x for x in lib["items"] if (x.get("id") or "") == pid), None)
    if not it:
        return {"ok": False, "msg": "没有这份档案"}
    if pid == live_profile_onair():
        return {"ok": False, "msg": "这份正在上播，先下线再删"}
    # 手敲 id 而不是敲「确认删除」：固定词会被肌肉记忆敲过去，敲 id 会真的看一眼删的是谁
    if str(body.get("confirm") or "").strip() != pid:
        return {"ok": False, "msg": f"确认文字不对：要一字不差地敲 {pid}"}
    stamp = time.strftime("%Y%m%d-%H%M%S")
    dest = os.path.join(LIVE_PROFILE_ARCHIVE, f"{pid}__{stamp}")
    hist = os.path.join(CHAT_HISTORY, pid)
    moved = False
    try:
        os.makedirs(dest, exist_ok=True)
        _write_json(os.path.join(dest, "snapshot.json"),
                    dict(it, deleted_at=time.strftime("%Y-%m-%d %H:%M")))
        if os.path.isdir(hist):
            shutil.move(hist, os.path.join(dest, "chat_history"))
            moved = True
    except OSError as e:
        return {"ok": False, "msg": f"归档失败（{e}），档案没删"}
    lib["items"] = [x for x in lib["items"] if (x.get("id") or "") != pid]
    live_profile_write(lib)
    log(f"删除直播档案 {pid}：已归档到 {os.path.basename(dest)}"
        f"（聊天历史{'一起归档' if moved else '不存在，没搬'}）", "live")
    return {"ok": True,
            "msg": f"已归档「{it.get('label') or pid}」"
                   + ("，聊天历史一起封存" if moved else "")
                   + "。要彻底删除得自己去归档目录"}


def live_profile_payload(it, bundle):
    """把一份快照翻成「要写进 conf 的整组键值」。不落盘，先算完 —— 有拦截就一条都别写。

    人设正文从**包**里取（线上真正在用的那份），档案只提供角色名/称呼/形象。
    返回 (payload, warnings)。warnings 是「放行但要说一句」的事，拦截直接抛 ValueError。
    """
    warnings = []
    model = it.get("model") or {}
    name = (model.get("name") or "").strip()
    layers = model_layer_digests(name)
    if not layers.get("weight"):
        raise ValueError(f"「{name}」的模型清单已经不在了（被删或改了名），上不了播")
    if layers["weight"] != (model.get("weight") or ""):
        raise ValueError("这份档案要的权重已经被替换过（同名模型重训过或重新打包过），"
                         "上不了播。想用新权重，就复制一份档案重新锁定")
    if model.get("params") and layers.get("params") and layers["params"] != model.get("params"):
        warnings.append("建档案之后这个模型的参数包被改过（手感变了，权重没动）")

    voice = it.get("voice") or {}
    sp = (voice.get("speaker") or "").strip()
    if not sp or not os.path.isfile(sp):
        raise ValueError(f"档案用的音色文件不见了：{sp or '（空路径）'}")
    if os.path.dirname(os.path.abspath(sp)) != os.path.abspath(INDEX_BLEND):
        raise ValueError("档案里的音色不在 voices\\blend\\ 里，线上播不出来")

    persona = it.get("persona") or {}
    # 正文从包里来：conf 的 persona_prompt 现在只服务裸跑/训练/测试，
    # 这里写它只为让 conf 自洽，线上每轮 system 由包拼。
    prompt = (bundle.get("static") or {}).get("persona") or ""
    if not prompt.strip():
        raise ValueError("包里的身份层是空的 —— 这个包不能上播")
    if (bundle.get("static") or {}).get("persona_from"):
        warnings.append(f"线上身份来自包（{bundle['static']['persona_from']}），"
                        f"不是档案里的那份")

    payload = {
        # 会话标识一起换：chat_history 按它分目录，换了档案就是换了一个记忆域
        "character.conf_uid": it.get("id") or "",
        "character.persona_prompt": prompt,
        "llm.model": name,
        "index.speaker": os.path.abspath(sp),
    }
    for src, key in (("character_name", "character.character_name"),
                     ("human_name", "character.human_name"),
                     ("live2d", "character.live2d_model_name")):
        if persona.get(src):
            payload[key] = persona[src]
    t = (persona.get("params") or {}).get("temperature")
    if t is not None:
        payload["llm.temperature"] = float(t)
    if voice.get("emo"):
        payload.update(emo_conf(voice["emo"]))
    return payload, warnings


def live_profile_go_on_air(body):
    """【已退役 2026-11-12】直播档案不再是上播入口。

    上播现在只认「线上 Pack」：`pack_go_on_air()`。留着这条路等于又开一个
    写 conf 的入口，Pack 就封不住人。这里只回一句话指路，不做任何写操作。
    """
    return {"ok": False,
            "msg": "直播档案已退役：上播请去「直播间 → 线上 Pack」，选一个通过门槛的 Pack 点「上播」。"
                   "（这份入口不再写 conf，留着为了给旧页面一句能看懂的提示）"}


def live_profile_off_air(_body=None):
    """下线：只停主服务，**不动 conf**。

    不动配置是有意的：下次启动还是这套，不会因为「下线了」而变成半截状态。
    要让线上换人，只能上播另一份档案。
    """
    pid = live_profile_onair()
    if not pid:
        return {"ok": False, "msg": "现在没有在播的档案"}
    was_running = port_open(12393)
    if was_running:
        stop_server()
    live_profile_set_state("", [x for x in live_profile_state()["ever"]])
    log(f"下线 {pid}：主服务{'已停止' if was_running else '本来没在跑'}，conf 未改", "live")
    return {"ok": True,
            "msg": f"「{pid}」已下线" + ("，主服务已停止" if was_running else "（主服务本来没在跑）")
                   + "；配置没动，重新上播同一份或换一份都可以"}


def live_profile_models():
    """建档案能选的模型：直接扫清单目录，**不问 Ollama**。

    /api/tags 在 Ollama 没开时要等到超时（本机实测 0.5 秒，因为端口是静默丢弃不是拒绝），
    而这只是一张「能选哪些模型」的下拉。清单目录才是真实库存，扫一遍几毫秒。
    """
    out = set()
    for base in OLLAMA_MANIFEST_DIRS:
        if not os.path.isdir(base):
            continue
        for repo in os.listdir(base):
            rp = os.path.join(base, repo)
            if not os.path.isdir(rp):
                continue
            for tag in os.listdir(rp):
                if os.path.isfile(os.path.join(rp, tag)):
                    out.add(f"{repo}:{tag}")
    return sorted(out)


def live_profile_bind_bundle(body):
    """把**当前验过的包**绑到某份档案上（旧档案迁移用）。

    为什么要有这一步：出包分发是后加的，之前的档案里没有 `prompt_bundle`；
    没有它上播会被拒（正确，但会让人卡住）。这里给一条明确的迁移路径，
    而不是让上播「找不到包就随便用一个」。
    """
    body = body if isinstance(body, dict) else {}
    pid = str(body.get("id") or "").strip()
    lib = live_profile_lib()
    it = next((x for x in lib["items"] if (x.get("id") or "") == pid), None)
    if not it:
        return {"ok": False, "msg": f"没有「{pid}」这份档案"}
    snap = live_profile_bundle_snapshot()
    if not snap:
        return {"ok": False, "msg": "现在没有验过的提示词包 —— 先出包并跑门槛，再来绑"}
    model = ((it.get("model") or {}).get("name") or "").strip()
    if snap.get("model") and model and snap["model"] != model:
        return {"ok": False,
                "msg": f"包是用「{snap['model']}」验的，这份档案用「{model}」，绑了也上不了播。"
                       f"要么换模型，要么用这个模型重出包"}
    it["prompt_bundle"] = snap
    live_profile_write(lib)
    log(f"档案 {pid} 绑提示词包 {snap['bundle_id']}（指纹 {snap['fingerprint']}）", "live")
    return {"ok": True,
            "msg": f"已绑 {snap['bundle_id']}（身份层指纹 {snap['persona_hash']}）"}


def live_profile_view(_body=None):
    from prompt_stack.prompt_bundle import prompt_bundle_list, prompt_bundle_state
    return {"ok": True,
            "items": live_profile_list(),
            "on_air": live_profile_onair(),
            "models": live_profile_models(),
            "archive_dir": LIVE_PROFILE_ARCHIVE,
            "chat_dir": CHAT_HISTORY,
            # 界面上要说清：这几张包是「可绑的候选」，不是「当前一定在用」
            "bundles": prompt_bundle_list(),
            "active_bundle": prompt_bundle_state().get("active") or ""}


# ---- GET 侧
def logs_since(q):
    after = int((q.get("after") or ["0"])[0])
    with LOG_LOCK:
        items = [e for e in LOG if e["i"] > after]
        last = LOG[-1]["i"] if LOG else 0
    return {"items": items, "last": last}


# ---- 轮次快照：列表 / 详情 / 标记
#
# 列表只回摘要（一屏 50 条带上完整 prompt 会把页面拖死），完整内容点开某一条再取。
# 标记不改原文件（jsonl 只增不改），单独写 marks.jsonl，读时 join。

def turns_recent(q):
    try:
        limit = int((q.get("limit") or ["50"])[0])
    except (TypeError, ValueError):
        limit = 50
    limit = max(1, min(200, limit))
    return {"ok": True,
            "items": panel_events.panel_events_turn_recent(limit),
            "symptoms": panel_events.TURN_SYMPTOMS}


def turn_detail(q):
    trace_id = (q.get("trace_id") or [""])[0]
    turn = panel_events.panel_events_turn_get(trace_id)
    if not turn:
        return {"ok": False, "msg": "没有这一轮，可能已过 7 天保留期"}
    return {"ok": True, "turn": turn}


def turn_mark(body):
    body = body or {}
    return panel_events.panel_events_turn_mark(
        body.get("trace_id") or "", body.get("symptom") or "", body.get("note") or "")


# ---- 返回二进制的两个（不 json 化，返回 None 表示 404）
def voice_ref_bytes(q):
    p = voice_file((q.get("name") or [""])[0])
    return _audio_bytes(p) if p else None


# ---- POST 路由：路径 → 处理函数
POST_ROUTES = {
    # 配置保存（能写哪些键由 CONF_SCOPES 白名单卡住）
    "/api/save": save_conf,
    "/api/save/chara": save_chara,
    # 提示词：切企划是写操作（只写状态文件，不重启主服务）
    "/api/prompt/program/set": prompt_program_switch,
    "/api/activity/subject": activity_set_subject,
    "/api/activity/option/add": activity_option_add,
    "/api/activity/option/delete": activity_option_delete,
    "/api/program/sub": program_sub_add,
    "/api/program/sub/delete": program_sub_delete,
    # 出包分发：出包与上线。回归走脚本（12 次生成，不在界面里卡着）
    "/api/prompt/bundle/build": prompt_bundle_build_view,
    "/api/prompt/bundle/activate": prompt_bundle_activate_view,
    "/api/train/overwrite": train_overwrite,
    # 旧路径保留一条转发：浏览器缓存里的老页面还在打这个地址，
    # 直接 404 会让「保存训练档案」静默失败。
    "/api/save/train": train_overwrite,

    # 主服务（12393）
    "/api/server/start": _noarg(start_server),
    "/api/server/stop": _noarg(stop_server),
    "/api/server/open": _noarg(open_server_page),

    # 桌宠 / 真实语料
    "/api/desk/start": lambda b: desk_start(b.get("mode") or "pet"),
    "/api/corpus/collect": _noarg(corpus_collect),
    "/api/corpus/open": _noarg(open_corpus_dir),

    # 直播档案（第三层存档）：新建 / 复制 / 删除。**没有修改接口**，这是设计，不是漏了
    "/api/live/profile/create": live_profile_create,
    "/api/live/profile/fork": live_profile_fork,
    "/api/live/profile/bind": live_profile_bind_bundle,
    # 线上 Pack：出包 / 上播 / 下线 / 删除。上播只读 Pack，不碰档案。
    "/api/live/pack/build": pack_build_view,
    "/api/live/pack/onair": pack_go_on_air,
    "/api/live/pack/offair": _noarg(pack_off_air),
    "/api/live/pack/delete": pack_delete,
    # 预热模型：把「第一条弹幕等 20 秒」挪到开播前。开播时会自动调一次
    "/api/llm/warm": llm_warm_view,
    "/api/live/profile/delete": live_profile_delete,
    # 上播是全系统唯一能改「线上是谁」的入口（模型 + 人设 + 音色 + 会话标识一起写）
    "/api/live/profile/onair": live_profile_go_on_air,
    "/api/live/profile/offair": _noarg(live_profile_off_air),

    # 弹幕桥
    "/api/bridge": save_bridge_conf,
    # 开播 / 停播：面板上唯一放观众进来的入口（旧桥开关保留为进程自检）
    "/api/broadcast/start": broadcast_start,
    "/api/broadcast/stop": _noarg(broadcast_stop),
    "/api/bridge/start": _noarg(live_bridge_start),
    "/api/bridge/stop": _noarg(live_bridge_stop),

    # 模型重建 / 试跑
    "/api/model/rebuild": _noarg(rebuild_active_model),
    "/api/model/test": lambda b: chat_test(b.get("prompt", ""), b.get("model")),
    "/api/chat/say": chat_say,
    "/api/turn/mark": turn_mark,
    "/api/chat/clear": _noarg(chat_clear),

    # 角色存档（运行层）
    "/api/persona/save": persona_save,
    "/api/persona/load": lambda b: persona_load(b.get("name")),
    "/api/persona/delete": lambda b: persona_delete(b.get("name"), bool(b.get("force"))),

    # 训练档案（训练层，别和角色存档混）
    "/api/trainlib/save": train_save,
    "/api/trainlib/load": lambda b: train_load(b.get("name")),
    "/api/trainlib/delete": lambda b: train_delete(b.get("name")),

    # 语音合成（IndexTTS-2）
    "/api/index/start": _noarg(start_index),
    "/api/index/stop": _noarg(stop_index),
    "/api/index/synth": index_synth,
    "/api/index/pool/refresh": _noarg(refresh_voice_pool),
    "/api/index/reveal": reveal_voice,

    # 音色文件（voices/ 目录）
    "/api/index/upload": lambda b: save_voice(b.get("filename"), b.get("data")),
    "/api/index/blend": lambda b: blend_voices(b.get("items"), bool(b.get("preview"))),
    "/api/index/voice/delete": lambda b: delete_voice(b.get("name")),
    # 语音存档：每个音色自带的情感参数（只写 _voice_store.json，不碰 conf）
    "/api/index/voice/emo": set_voice_emo,

    # 训练训练库（seeds）
    "/api/seed/create": seeds_create,
    "/api/seed/delete": lambda b: seeds_delete((b.get("slug") or "").strip()),

    # 训练素材三源（训练库 / 我说的话 / 直播历史）—— 开关、增删改
    "/api/source/toggle": sources_cfg_save,
    "/api/source/import": lambda b: source_import_live(),
    "/api/source/save": source_item_save,
    "/api/source/delete": source_item_delete,
    "/api/source/answer/save": source_answer_save,
    "/api/source/answer/delete": source_answer_delete,
    # 答案本没有「手动新建」的入口了：本名由 teacher 定，开训时自动建（answer_book_ensure）
    "/api/source/book/delete": source_book_delete,
    "/api/source/open": source_open,

    # Ollama
    "/api/ollama/status": _noarg(ollama_status),
    "/api/ollama/start": _noarg(start_ollama),
    "/api/ollama/stop": _noarg(stop_ollama),
    "/api/ollama/restart": _noarg(restart_ollama),
    "/api/ollama/unload": lambda b: ollama_unload(b.get("model")),
    "/api/ollama/warm": lambda b: ollama_warm(b.get("model")),

    # 训练流水线 / 长任务
    "/api/train/lora": lambda b: train_lora_go(b.get("args") or b),
    "/api/task": task_route,

    # 知识库（世界观索引）
    "/api/rag/rebuild": _noarg(rag_rebuild),
    "/api/rag/retry": _noarg(rag_retry),
    # 记忆柜（按观众）
    "/api/mem/forget": mem_forget,
}

# ---- GET 路由：返回 dict 的那些
GET_ROUTES = {
    "/api/state": _noarg(state_all),
    "/api/live/profile": _noarg(live_profile_view),
    "/api/selftest": _noarg(selftest_all),
    "/api/logs": logs_since,
    "/api/turns/recent": turns_recent,
    "/api/turn/detail": turn_detail,
    "/api/rag/status": _noarg(rag_kb_status),

    # 提示词分层：只读两个是 GET；切换企划是写操作、在 POST_ROUTES 里
    "/api/prompt/layers": _noarg(prompt_layers_view),
    "/api/prompt/program": _noarg(prompt_program_view),
    "/api/activity/list": _noarg(activity_list_view),
    "/api/prompt/bundle": _noarg(prompt_bundle_view),
    # 线上 Pack：列表只读
    "/api/live/pack": _noarg(pack_view),
    "/api/mem/list": mem_list,
    "/api/index/status": _noarg(index_status),
    "/api/chat/log": _noarg(chat_log_get),
    "/api/source/page": source_page,
    "/api/answer/state": lambda q: answer_state(
        (q.get("lib") or [""])[0],
        (q.get("teacher") or [""])[0],
        (q.get("persona") or [""])[0]),
}

# ---- GET 路由：返回音频字节流的那两个
GET_BINARY = {
    "/api/index/ref": voice_ref_bytes,
}



class Handler(BaseHTTPRequestHandler):
    server_version = "MiliPanel/1.0"

    def log_message(self, fmt, *args):
        pass

    # ---------- 基础
    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionAbortedError):
            pass

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False, default=str))

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if not n:
            return {}
        raw = self.rfile.read(n).decode("utf-8", "replace")
        try:
            return json.loads(raw)
        except Exception:
            return {}

    # ---------- 路由
    def do_GET(self):
        u = urlparse(self.path)
        if u.path in _UNRECORDED_ROUTES:
            # 回包和原来一致（原来走 GET_ROUTES 未命中，也是 404 + ok:false），
            # 只是不再进事件流
            return self._json({"ok": False, "msg": "not found"}, 404)
        if u.path in _QUIET_ROUTES:
            try:
                if not os.path.exists(HTML):
                    return self._send(500, "panel.html 缺失", "text/plain; charset=utf-8")
                return self._send(200, read_text(HTML), MIME[".html"])
            except Exception as e:
                log_block(traceback.format_exc(), "error")
                return self._send(500, f"{type(e).__name__}: {e}", "text/plain; charset=utf-8")
        sp = None
        try:
            q = parse_qs(u.query)
            with _route_span(u.path, "GET", {k: v[0] for k, v in q.items()}) as sp:
                if u.path in GET_BINARY:
                    r = GET_BINARY[u.path](q)
                    if not r:
                        sp.fail("音色不存在")
                        return self._json({"ok": False, "msg": "音色不存在"}, 404)
                    sp.set("bytes", len(r[0]))
                    return self._send(200, r[0], r[1])
                fn = GET_ROUTES.get(u.path)
                if not fn:
                    sp.fail("not found")
                    return self._json({"ok": False, "msg": "not found"}, 404)
                result = fn(q)
                _mark_span(sp, result)
                return self._json(result)
        except Exception as e:
            log_block(traceback.format_exc(), "error")
            # 失败必须把 trace_id 交回给调用方：日志里明明有这一条，
            # 但调用方手上没钥匙，事后只能靠时间戳猜是哪一轮。
            return self._json({"ok": False, "msg": f"{type(e).__name__}: {e}",
                               "trace_id": getattr(sp, "trace_id", None)}, 500)

    def do_POST(self):
        u = urlparse(self.path)
        sp = None
        try:
            fn = POST_ROUTES.get(u.path)
            body = self._body()
            if not fn:
                # 这条必须记：前端打了后端不存在的接口 = 新前端配旧后端，
                # 最典型的症状是「点了保存没反应」，而那边只会得到 ok:false。
                with _route_span(u.path, "POST", body) as sp:
                    sp.fail("not found")
                    return self._json({"ok": False, "msg": "not found"})
            with _route_span(u.path, "POST", body) as sp:
                result = fn(body)
                _mark_span(sp, result)
                return self._json(result)
        except Exception as e:
            log_block(traceback.format_exc(), "error")
            return self._json({"ok": False, "msg": f"{type(e).__name__}: {e}",
                               "trace_id": getattr(sp, "trace_id", None)}, 500)


def main():
    global PANEL_PORT
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=12394)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    if a.port:
        PANEL_PORT = a.port

    if port_open(PANEL_PORT):
        print(f"端口 {PANEL_PORT} 已被占用，控制台可能已经在运行：http://localhost:{PANEL_PORT}")
        if not a.no_browser:
            webbrowser.open(f"http://localhost:{PANEL_PORT}")
        return

    log("Mili 控制台启动", "panel")
    log(f"配置文件 {CONF}", "panel")
    log(f"Modelfile {modelfile_path()}", "panel")
    _blend_dir_migrate()

    httpd = ThreadingHTTPServer(("127.0.0.1", PANEL_PORT), Handler)
    url = f"http://localhost:{PANEL_PORT}"
    print(f"Mili 控制台 -> {url}")
    # 后台预热检索链路：不预热的话，第一条弹幕要等 18 秒（embedding + rerank + jieba）
    threading.Thread(target=rag_warmup, name="rag-warmup", daemon=True).start()
    # 模型预热单独一条线程：检索要 18 秒，串在它后面会让模型晚 18 秒才加载
    threading.Thread(target=llm_warmup, name="llm-warmup", daemon=True).start()
    if not a.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("bye")


if __name__ == "__main__":
    main()

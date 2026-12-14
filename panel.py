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
import base64
import functools
import hashlib
import json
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
from urllib.parse import parse_qs, unquote, urlparse

import panel_events

# ---------------------------------------------------------------- 路径

ROOT = os.path.dirname(os.path.abspath(__file__))
CONF = os.path.join(ROOT, "conf.yaml")
BRIDGE_PY = os.path.join(ROOT, "scripts", "live_bridge.py")
# 桥启动时自己写、每 30 秒摸一次时间戳、退出时删。面板靠它认出「不是我起的桥」：
# 只认自己手里的进程句柄时，面板重启过之后就再也停不掉旧桥，两个桥会抢同一个直播间。
BRIDGE_PID = os.path.join(ROOT, "logs", "bridge.pid")
BRIDGE_PID_FRESH = 90  # 秒。大于心跳间隔的 3 倍，容忍一次卡顿
HTML = os.path.join(ROOT, "panel.html")
PERSONA_LIB = os.path.join(ROOT, "persona_lib.json")
TRAIN_LIB = os.path.join(ROOT, "train_lib.json")
LIVE2D_DIR = os.path.join(ROOT, "live2d-models")

AI_ROOT = r"E:\_AI"
MODELFILE_DIR = os.path.join(AI_ROOT, r"Models\LLM\merged")
MODELFILE = os.path.join(
    MODELFILE_DIR, "Modelfile.default"
)  # 兜底名，见 modelfile_path()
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
BASE_ENV.update(
    {
        "NO_PROXY": "localhost,127.0.0.1,::1",
        "no_proxy": "localhost,127.0.0.1,::1",
        "PATH": FFMPEG_DIR + ";" + BASE_ENV.get("PATH", ""),
        "OLLAMA_MODELS": OLLAMA_MODELS,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUNBUFFERED": "1",
    }
)

# ---------------------------------------------------------------- 日志
#
# 追加与按行展开已迁到 console/services/log_service.py。
# 这里只保留同名薄包装与 LOG / LOG_LOCK / _log_seq：
# 存储、锁、序号、时间函数都按调用时从本命名空间取，外部 monkeypatch
# panel.LOG / panel.log / panel.time.strftime 与拆分前完全一致。
# 服务不 import panel / panel_events。

LOG = deque(maxlen=5000)
LOG_LOCK = threading.Lock()
_log_seq = [0]


def log(text, tag="panel"):
    return log_service.log(
        text, tag, store=LOG, lock=LOG_LOCK, seq=_log_seq, clock=time.strftime
    )


def log_block(text, tag="panel"):
    return log_service.log_block(text, tag, log=log)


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

# 版本三元组 / 路由 span / 失败标记的逻辑已迁到
# console/services/event_context_service.py。这里只保留同名薄包装：
# 状态变量、conf 路径与读取、配置指纹、panel_events 回调、路由集合
# 都按调用时从本命名空间取；_CODE_VERSION / _CTX_MTIME 仍由面板持有。


def _code_version():
    """取 git 短哈希。取不到就写 unknown —— 宁可不知道版本，也不要假装知道。"""
    return event_context_service.code_version(root=ROOT, run=subprocess.run)


def _config_hash():
    return event_context_service.config_hash(conf=CONF)


_CODE_VERSION = None
_CTX_MTIME = None


def _refresh_event_context():
    """把版本三元组（代码 / 模型 / 配置指纹）登记给埋点。"""
    global _CODE_VERSION, _CTX_MTIME

    def _set_code(value):
        global _CODE_VERSION
        _CODE_VERSION = value

    def _set_mtime(value):
        global _CTX_MTIME
        _CTX_MTIME = value

    return event_context_service.refresh_event_context(
        code_state=_CODE_VERSION,
        ctx_mtime=_CTX_MTIME,
        code_version=_code_version,
        set_context=panel_events.panel_events_set_context,
        conf=CONF,
        getmtime=os.path.getmtime,
        load_model=lambda: get_path(load_conf(), CONF_FIELDS["llm.model"], "") or "",
        config_hash=_config_hash,
        on_code_state=_set_code,
        on_ctx_mtime=_set_mtime,
    )


def _route_span(path, method, payload=None):
    # 有快照的路由不再抄一份 payload：同一份输入在轮次快照里已经是权威副本，
    # 两处都存只会让「改口径」时漏改一边。跳级事件只留「到没到、多久」。
    return event_context_service.route_span(
        path,
        method,
        payload,
        snapshot_routes=_SNAPSHOT_ROUTES,
        poll_routes=_POLL_ROUTES,
        poll_slow_ms=POLL_SLOW_MS,
        refresh=_refresh_event_context,
        span=panel_events.panel_events_span,
    )


def _mark_span(sp, result):
    """接口返回 {ok: False} 也算失败 —— 它没抛异常，但对用户就是没成功。"""
    return event_context_service.mark_span(sp, result)


# ---------------------------------------------------------------- 工具函数
#
# 端口 / 进程、文件、HTTP 的裸操作已迁到
# console/services/{process_service,fs_service,http_service}.py。
# 这里只保留同名薄包装：socket 类、subprocess.run、备份函数、OLLAMA_BASE
# 与 open_url 都按调用时从本命名空间取，外部 monkeypatch 与拆分前一致。
# 服务不 import panel / panel_events。


def no_proxy_open(url, data=None, timeout=10, method=None):
    """绕过系统代理访问本机服务。"""
    return http_service.no_proxy_open(url, data=data, timeout=timeout, method=method)


def port_open(port, host="127.0.0.1", timeout=0.5):
    return process_service.port_open(
        port, host=host, timeout=timeout, socket_cls=socket.socket
    )


def port_pid(port):
    """找出监听指定端口的进程 PID（Windows netstat）。"""
    return process_service.port_pid(port, run=subprocess.run)


def kill_tree(pid):
    return process_service.kill_tree(pid, run=subprocess.run)


def backup(path, keep=10):
    return fs_service.backup(path, keep=keep, now=time.strftime)


def atomic_write(path, text):
    return fs_service.atomic_write(path, text, backup=backup)


def read_text(path):
    return fs_service.read_text(path)


def ollama_models():
    return http_service.ollama_models(base=OLLAMA_BASE, open_url=no_proxy_open)


# 训练产物判定（TRAINED_PREFIX / is_proto / proto_flags）已迁到
# console/services/model_service.py；常量与同名薄包装在下方的服务导入区再导出。


def latest_adapter():
    """ADAPTER_DIR 下最近改过的那份 adapter 名，给旧手动流水线兜底用。"""
    return fs_service.latest_adapter(
        ADAPTER_DIR, listdir=os.listdir, isdir=os.path.isdir, getmtime=os.path.getmtime
    )


# 模型元数据的读写已迁到 console/services/model_service.py。
# panel 只保留同名薄包装（见下方服务导入区）：路径、宽松读取、原子写、写前读回
# 都按调用时从 panel 命名空间取，external monkeypatch 行为与迁移前一致。


# ---------------------------------------------------------------- conf.yaml
#
# 配置读写已迁到 src/open_llm_vtuber/console/services/config_service.py。
# panel 只保留同名薄包装与常量再导出：路由、测试替换点（panel.apply_conf 等）
# 与拆分前完全一致；按行写回、白名单校验等逻辑都在服务里。
# 服务本身不 import panel / panel_events，路径、read_text、atomic_write、
# 埋点回调均由这里注入。

SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)
from open_llm_vtuber.console.services import (  # noqa: E402 (src path bootstrap above)
    answer_book_service,
    bridge_config_service,
    bridge_runtime_service,
    chat_orchestration_service,
    chat_service,
    config_service,
    corpus_service,
    desk_service,
    event_context_service,
    fs_service,
    http_business_service,
    http_query_service,
    http_service,
    index_runtime_service,
    index_synth_service,
    json_io,
    live_profile_lifecycle_service,
    live_profile_query_service,
    live_profile_store_service,
    log_service,
    model_lifecycle_service,
    model_service,
    modelfile_service,
    ollama_runtime_service,
    pack_broadcast_service,
    persona_operations_service,
    persona_service,
    process_service,
    prompt_mutation_service,
    prompt_view_service,
    rag_console_service,
    runtime_action_service,
    seed_library_service,
    server_runtime_service,
    shell_open_service,
    source_config_service,
    source_mutation_service,
    source_query_service,
    task_state_service,
    train_pipeline_service,
    train_preflight_service,
    voice_blend_service,
    voice_file_service,
    voice_meta_service,
)

# 训练产物的命名规范：lora_{训练档案}_{训练库}_{基座tag}，跟 train_lora_go 的 slug 一致。
# 前缀对不上的，都是从 registry 下载的原始模型，界面上一律标「原型」。
# 服务不依赖 panel / panel_events，这里只做常量再导出与同名薄包装。
TRAINED_PREFIX = model_service.TRAINED_PREFIX


def is_proto(name):
    return model_service.is_proto(name, TRAINED_PREFIX)


def proto_flags(models):
    return model_service.proto_flags(models, is_proto)


# 模型的「出生证明」。Ollama 只允许 A-Za-z0-9 . _ - /，teacher、数据条数、
# 训练时间这些塞不进名字，只能另存一份映射；界面上和名字拼在一起显示。
# 逻辑在服务里，这里只传当前的 MODEL_META 与读写回调，保持 monkeypatch 替换点。
def model_meta_read():
    return model_service.model_meta_read(MODEL_META, _read_json_loose)


def model_meta_write(model, info):
    return model_service.model_meta_write(
        MODEL_META, model, info, read_meta=model_meta_read, write_json=_write_json
    )


RE_KEY = config_service.RE_KEY
RE_BLOCK = config_service.RE_BLOCK
INT_FIELDS = config_service.INT_FIELDS
CONF_FIELDS = config_service.CONF_FIELDS
BLOCK_FIELDS = config_service.BLOCK_FIELDS
CONF_SCOPES = config_service.CONF_SCOPES
get_path = config_service.get_path
_scan = config_service._scan
_split_comment = config_service._split_comment
_block_end = config_service._block_end
_fmt_scalar = config_service._fmt_scalar
check_scope = config_service.check_scope


def load_conf():
    return config_service.load_conf(CONF)


def apply_conf(payload):
    """薄包装：保持 panel.apply_conf 的替换点与错误消息不变。"""
    return config_service.apply_conf(
        payload,
        CONF,
        read_text=read_text,
        atomic_write=atomic_write,
        emit=panel_events.panel_events_span,
    )


def state_conf():
    conf = load_conf()
    out = config_service.state_values(conf)
    # 旧 conf 里还可能拼着「输出约束」哨兵块（v8 起界面上只剩一个「提示词」框）。
    # 这里把哨兵块拆掉、两段并回一整段下发 —— 谁拿这个字段去拼 system 都不会漏掉约束那半。
    persona, style = split_persona(out.get("character.persona_prompt") or "")
    out["character.persona_prompt"] = merge_prompt(persona, style)
    # 没拼过就是空（别拿 Modelfile 整段 SYSTEM 当初始值，那里面还含着人设，粘回去会重复）
    out["style_system"] = (style or "").strip()
    out["system.port"] = get_path(conf, "system_config.port")
    out["system.host"] = get_path(conf, "system_config.host")
    return out


# ---------------------------------------------------------------- 线上输出约束的哨兵块
# 运行时走 /v1/chat/completions，openai_compatible_llm 每次都会把 system 塞进请求，
# Ollama 收到显式 system 就不再读 Modelfile 的 SYSTEM —— 所以 Modelfile 里那段配置在线上等于不存在。
# 想让「线上输出约束」每轮都生效，唯一可靠的办法是把它拼进 conf.yaml 的 persona_prompt。
# UI 上「系统提示词」和「输出约束」始终是两个框：保存时 join 成一段，读回来时 split 开。
# 老配置里可能残留 `MILI-STYLE` 标记（v4 前后用过），正则兼容两种写法，新写入一律 ONLINE-STYLE。
# 拆分/拼接已迁到 console/services/persona_service.py，这里保留常量与同名薄包装。
STYLE_BEGIN = persona_service.STYLE_BEGIN
STYLE_END = persona_service.STYLE_END
STYLE_RE = persona_service.STYLE_RE


def split_persona(text):
    return persona_service.split_persona(text)


def join_persona(persona, style):
    return persona_service.join_persona(persona, style)


def merge_prompt(persona, style):
    return persona_service.merge_prompt(persona, style)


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

    实现已迁到 `persona_operations_service`；这里保留同名薄包装。"""
    return persona_operations_service.lib_name_clean(name)


def lib_name_key(name):
    """判重键：不管大小写、也不管空格落在哪 —— "Mili v2" / "mili  V2" / "miliV2" 算同一个。

    中性工具：两套存档库共用，跟库本身无关；实现已随存档库迁到 persona_service。"""
    return persona_service.lib_name_key(name)


# 存档名同时是模型名的一段，而 Ollama 只收 A-Za-z0-9 . _ - /，
# 所以名字从源头就卡成 ASCII：英文写不进去的，训出来的模型名也拼不出来。
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$")


def _name_norm(name):
    """把名字收拾成能进模型名的形状（实现已迁到人设业务服务）。

    clean 按调用时注入，保持外部 monkeypatch panel.lib_name_clean 仍生效。"""
    return persona_operations_service.name_norm(name, clean=lib_name_clean)


def _name_check(name, what="档案名"):
    """存档名校验（实现已迁到人设业务服务）；NAME_RE 按调用时注入。"""
    return persona_operations_service.name_check(name, what, name_re=NAME_RE)


# 三个 JSON 辅助函数的实现已迁到 console/services/json_io.py。
# 这里只保留同名同签名薄包装：log 在调用时从 panel 命名空间取，
# external monkeypatch panel.log 对严格读取的错误日志仍然生效。


def _read_json(path, fallback):
    return json_io.read_json(path, fallback, log)


def _write_json(path, data):
    json_io.write_json(path, data)


# ---------------------------------------------------- 两个存档系统（v5）
# 角色存档 persona_lib.json —— 只放运行层：每轮拼进 system 的东西（conf.yaml）
# 训练档案 train_lib.json  —— 只放训练层：烧进权重 / 写 Modelfile 的东西
# 两边用「同名」关联，但**互不覆盖**：改角色不动训练档案，改训练档案也不动角色。
# 想同时存两套？两个页面各点一次，名字起一样的就行。
#
# 读库、写库与版本迁移已迁到 console/services/persona_service.py。
# 这里只保留同名薄包装：路径、日志、conf 快照、训练库读写按调用时注入 ——
# 外部 monkeypatch panel.train_lib / panel.train_write 对迁移里的跨库读写同样生效。


def persona_lib():
    return persona_service.persona_lib(
        PERSONA_LIB,
        train_path=TRAIN_LIB,
        snapshot=lambda: _chara_snapshot(load_conf()),
        log=log,
        read_train=train_lib,
        write_train=train_write,
    )


def persona_write(data):
    return persona_service.persona_write(PERSONA_LIB, data)


def train_lib():
    return persona_service.train_lib(TRAIN_LIB, log=log)


def train_write(data):
    return persona_service.train_write(TRAIN_LIB, data)


def _chara_snapshot(conf):
    """角色存档的快照（实现已迁到人设业务服务）。

    get_path / CONF_FIELDS / 拆分拼接都按调用时注入，保持 monkeypatch 替换点。"""
    return persona_operations_service.chara_snapshot(
        conf,
        get_path=get_path,
        conf_fields=CONF_FIELDS,
        split_persona=split_persona,
        merge_prompt=merge_prompt,
    )


def _num_params(params):
    """参数统一成 float（实现已迁到人设业务服务）。"""
    return persona_operations_service.num_params(params)


# 2026-10-20：`_strip_persona()` / `_train_snapshot()` 已删。
# 它们的存在前提是「训练档案的 style/params 就是线上 Modelfile 的值」，
# 现在这两样归角色存档，训练档案只剩人设 + teacher输出约束，读 Modelfile 反推毫无意义。


def persona_ensure():
    """第一次打开时把当前配置备份成「初始人设」（实现已迁到人设业务服务）。

    库读写、conf 快照、Modelfile 参数、写库与日志都按调用时注入，保持替换点。"""
    return persona_operations_service.persona_ensure(
        lib=persona_lib,
        persona_path=PERSONA_LIB,
        load_conf=load_conf,
        snapshot=_chara_snapshot,
        parse_modelfile=parse_modelfile,
        num_params=_num_params,
        write=persona_write,
        log=log,
    )


def persona_list(conf=None):
    """角色存档列表（实现已迁到人设业务服务）。"""
    return persona_operations_service.persona_list(
        conf,
        ensure=persona_ensure,
        load_conf=load_conf,
        snapshot=_chara_snapshot,
        online_persona=online_persona,
        num_params=_num_params,
        lib_name_key=lib_name_key,
    )


def train_list():
    """训练档案列表（实现已迁到人设业务服务）。"""
    return persona_operations_service.train_list(
        lib=train_lib, online_persona=online_persona, lib_name_key=lib_name_key
    )


def persona_save(body):
    """存「角色存档」（实现已迁到人设业务服务）。

    名字整形/校验、库读写、提示词拼接、日志与列表回调都按调用时注入。"""
    return persona_operations_service.persona_save(
        body,
        ensure=persona_ensure,
        name_norm=_name_norm,
        name_check=_name_check,
        persona_max=PERSONA_MAX,
        lib_name_key=lib_name_key,
        merge_prompt=merge_prompt,
        write=persona_write,
        log=log,
        list_fn=persona_list,
    )


def train_save(body):
    """存「训练档案」（实现已迁到人设业务服务）。

    只收训练层，写库与列表回调按调用时注入。"""
    return persona_operations_service.train_save(
        body,
        name_norm=_name_norm,
        name_check=_name_check,
        persona_max=PERSONA_MAX,
        lib_name_key=lib_name_key,
        lib=train_lib,
        write=train_write,
        log=log,
        list_fn=train_list,
    )


def _persona_find(name):
    return persona_operations_service.persona_find(
        name, ensure=persona_ensure, lib_name_key=lib_name_key
    )


def _train_find(name):
    return persona_operations_service.train_find(
        name, lib=train_lib, lib_name_key=lib_name_key
    )


def _train_touch(data, it, changed, label):
    return persona_operations_service.train_touch(
        data, it, changed, label, write=train_write, log=log
    )


# 2026-10-21：`persona_sync_chara()` / `_persona_touch()` 已删。
# 它们的活是「把刚写进 conf 的运行层反写回角色存档」。现在两件事都不成立了：
# · 保存角色页只写存档（save_chara → persona_save），不写 conf，没什么可回写的；
# · 直播间页「上播」只是换线上模型，存档里根本没有「模型」字段可同步（v7）。
# 留着只会让「存档只由编辑器写」这条不变量再破一次。


def train_sync(name, body):
    """保存训练档案后，只把训练层写回**训练档案库**。conf.yaml 一个字不碰。"""
    return persona_operations_service.train_sync(
        name, body, find=_train_find, touch=_train_touch
    )


def _active_chara():
    """与当前 conf 一致的那条角色存档（实现已迁到人设业务服务）。"""
    return persona_operations_service.active_chara(
        list_fn=persona_list, find=_persona_find
    )


def train_default():
    """训练页两个框的初始值，只从训练档案里取（实现已迁到人设业务服务）。"""
    return persona_operations_service.train_default(
        lib=train_lib, online_persona=online_persona, lib_name_key=lib_name_key
    )


def persona_load(name):
    return persona_operations_service.persona_load(
        name, ensure=persona_ensure, lib_name_key=lib_name_key
    )


def train_load(name):
    return persona_operations_service.train_load(
        name, lib=train_lib, lib_name_key=lib_name_key
    )


def persona_delete(name, force=False):
    """删一份角色存档（实现已迁到人设业务服务）。

    只在 active 且未 force 时拒绝；库读写与列表回调按调用时注入。"""
    return persona_operations_service.persona_delete(
        name,
        force,
        ensure=persona_ensure,
        list_fn=persona_list,
        lib_name_key=lib_name_key,
        write=persona_write,
        log=log,
    )


def train_delete(name):
    return persona_operations_service.train_delete(
        name,
        lib=train_lib,
        lib_name_key=lib_name_key,
        write=train_write,
        log=log,
        list_fn=train_list,
    )


# ---------------------------------------------------------------- Modelfile

# num_gpu 不在里面：PARAM_META 没有它的条目，前端渲染时会直接跳过，
# 也就永远改不到 —— 界面上看不见的字段不该留在契约里（2026-10-21 清掉）。
NUM_PARAMS = [
    "temperature",
    "top_p",
    "min_p",
    "repeat_penalty",
    "repeat_last_n",
    "num_predict",
    "num_ctx",
]
PARAM_META = {
    "temperature": {
        "label": "温度 temperature",
        "min": 0,
        "max": 1.5,
        "step": 0.05,
        "hint": "越高越发散，0.7~0.9 适合闲聊，1.1+ 容易跑偏",
    },
    "top_p": {
        "label": "top_p",
        "min": 0.1,
        "max": 1,
        "step": 0.01,
        "hint": "采样候选范围，0.9 常用",
    },
    "min_p": {
        "label": "min_p",
        "min": 0,
        "max": 0.3,
        "step": 0.01,
        "hint": "过滤低概率词，防止说出离谱内容",
    },
    "repeat_penalty": {
        "label": "重复惩罚 repeat_penalty",
        "min": 1,
        "max": 1.6,
        "step": 0.01,
        "hint": "越高越不爱复读；太高会让句子变得别扭",
    },
    "repeat_last_n": {
        "label": "重复检测窗口 repeat_last_n",
        "min": 0,
        "max": 512,
        "step": 16,
        "hint": "往回看多少个 token 判断重复",
    },
    "num_predict": {
        "label": "回复长度上限 num_predict",
        "min": 20,
        "max": 512,
        "step": 10,
        "hint": "直播建议 80~150，太长会念很久",
    },
    "num_ctx": {
        "label": "上下文窗口 num_ctx",
        "min": 2048,
        "max": 32768,
        "step": 1024,
        "hint": "记忆长度。低于 16384 时，长直播里历史会顶满、把 system 整段挤掉（实测会忘记自己是谁）",
    },
}

MF_RE_SYSTEM = re.compile(r'SYSTEM\s+"""(.*?)"""', re.DOTALL)
MF_RE_TEMPLATE = re.compile(r'TEMPLATE\s+"""(.*?)"""', re.DOTALL)
MF_RE_FROM = re.compile(r"^\s*FROM\s+(.+)$", re.MULTILINE)
MF_RE_PARAM = re.compile(r"^\s*PARAMETER\s+(\S+)\s+(.+?)\s*$")


def modelfile_path():
    """线上模型对应的 Modelfile。

    每个训练产物都有一份同名 Modelfile（Modelfile.lora_init_base-v2_qwen2.5-7b），
    所以路径跟模型名走、不能写死。顺序：当前线上模型同名文件 → 最近修改的那份 → 兜底名。
    模型改名/换模型后这里自动跟上，不用再手工同步一处常量。
    选择逻辑在服务里，这里只传当前的 MODELFILE_DIR / MODELFILE 与模型名。
    """
    return modelfile_service.modelfile_path(
        MODELFILE_DIR,
        MODELFILE,
        get_path(load_conf(), CONF_FIELDS["llm.model"], "") or "",
    )


def parse_modelfile():
    p = modelfile_path()
    txt = read_text(p) if os.path.exists(p) else ""
    # 纯文本解析已迁到 console/services/modelfile_service.py。
    # panel 保留路径选择与文件读取；正则按调用时从 panel 命名空间传入，
    # 外部 monkeypatch panel.MF_RE_* 仍然生效。
    return modelfile_service.parse_modelfile_text(
        txt,
        re_from=MF_RE_FROM,
        re_template=MF_RE_TEMPLATE,
        re_system=MF_RE_SYSTEM,
        re_param=MF_RE_PARAM,
    )


def modelfile_target():
    """写入目标：优先线上模型同名文件；没有就按这个名字新建。

    和 modelfile_path() 的区别是「不往别的模型身上写」—— 当前模型还没自己的 Modelfile 时，
    新建 Modelfile.<模型名>，而不是把最近改过的那份覆盖掉。
    选择逻辑在服务里；模型名为空时退回 panel.modelfile_path，替换点不变。
    """
    return modelfile_service.modelfile_target(
        MODELFILE_DIR,
        get_path(load_conf(), CONF_FIELDS["llm.model"], "") or "",
        modelfile_path,
    )


def write_modelfile(system, params, keep_stops=True):
    """构建并写入 Modelfile；文本顺序与旧实现逐字一致。

    构建/写入在服务里，解析结果、目标路径、字段顺序、原子写回调都在调用时
    从 panel 命名空间取，外部 monkeypatch panel.parse_modelfile /
    modelfile_target / NUM_PARAMS / atomic_write 仍然生效。
    """
    return modelfile_service.write_modelfile(
        system,
        params,
        current=parse_modelfile(),
        target=modelfile_target(),
        write=atomic_write,
        keep_stops=keep_stops,
        num_params=NUM_PARAMS,
    )


def coerce_param(k, v):
    # 转换逻辑已迁到 console/services/modelfile_service.py。
    # NUM_PARAMS 按调用时从 panel 命名空间传入，外部 monkeypatch 仍然生效。
    return modelfile_service.coerce_param(k, v, NUM_PARAMS)


# ---------------------------------------------------------------- live_bridge 常量
#
# 解析与写回已迁到 console/services/bridge_config_service.py。
# 常量表与两条正则仍在本命名空间（从服务再导出），调用时把 BRIDGE_PY、
# 常量表、正则、read_text、atomic_write 注入服务 —— 外部对 panel 上这些
# 名字的 monkeypatch 与拆分前完全一致。服务不 import panel / panel_events，
# 也不碰 pid、进程、启停。

BRIDGE_FIELDS = bridge_config_service.BRIDGE_FIELDS
BRIDGE_RE = bridge_config_service.BRIDGE_RE
BRIDGE_SENS_RE = bridge_config_service.BRIDGE_SENS_RE


def live_bridge_sens_words(block):
    """把 DEFAULT_SENSITIVE 的中括号里面那段解析成词列表。

    写入走 json.dumps、读取以前用正则 `"([^"]*)"` 截引号之间的内容 ——
    两边不是同一套规则，遇到转义就断：`a"b` 读回来只剩 `a\\`，
    带反斜杠的词每存一次多一个反斜杠。块本身就是合法的 Python 列表，
    所以整段按字面量解析，解析不了才退回旧正则（保底读得到东西）。
    """
    return bridge_config_service.sens_words(block)


def live_bridge_parse():
    return bridge_config_service.parse_config(
        BRIDGE_PY,
        read_text=read_text,
        fields=BRIDGE_FIELDS,
        line_re=BRIDGE_RE,
        sens_re=BRIDGE_SENS_RE,
        sens_words_fn=live_bridge_sens_words,
    )


def live_bridge_write(values=None, sensitive=None):
    return bridge_config_service.write_config(
        values,
        sensitive,
        bridge_py=BRIDGE_PY,
        read_text=read_text,
        write=atomic_write,
        fields=BRIDGE_FIELDS,
        sens_re=BRIDGE_SENS_RE,
        sens_words_fn=live_bridge_sens_words,
    )


# ---------------------------------------------------------------- live_bridge 运行时
#
# pid 心跳、状态汇总与启停已迁到 console/services/bridge_runtime_service.py。
# 这里只保留同名薄包装：Ctl、BRIDGE_PID、BRIDGE_PID_FRESH、port_open、get_path、
# load_conf、CONF_FIELDS、_spawn、kill_tree、log、ROOT、UV_EXE、os.remove 以及
# live_bridge_status/running/pid_file 都按调用时从本命名空间取，外部 monkeypatch
# 与拆分前完全一致。服务不 import panel / panel_events。


def live_bridge_pid_file():
    return bridge_runtime_service.pid_file(BRIDGE_PID, BRIDGE_PID_FRESH)


def live_bridge_running():
    return bridge_runtime_service.running(Ctl)


def live_bridge_status():
    return bridge_runtime_service.status(
        running=live_bridge_running, pid_file=live_bridge_pid_file, ctl=Ctl
    )


def live_bridge_start():
    return bridge_runtime_service.start(
        status=live_bridge_status,
        port_open=port_open,
        load_conf=load_conf,
        get_path=get_path,
        conf_fields=CONF_FIELDS,
        spawn=_spawn,
        ctl=Ctl,
        root=ROOT,
        uv_exe=UV_EXE,
        log=log,
    )


def live_bridge_stop():
    return bridge_runtime_service.stop(
        running=live_bridge_running,
        pid_file=live_bridge_pid_file,
        kill_tree=kill_tree,
        ctl=Ctl,
        log=log,
        remove=os.remove,
        pid_path=BRIDGE_PID,
    )


# ---------------------------------------------------------------- 进程管理


class Ctl:
    server = None
    bridge = None
    bridge_proc = None
    bridge_dirty = False  # 参数存过但桥还没重启（界面要标黄提醒）
    index = None
    ollama = None


def _spawn(cmd, cwd, tag, detached=False):
    """detached=True 用于 Ollama：脱离控制台，关面板窗口 / Ctrl+C 不会把它一起带走。"""
    return process_service.spawn(
        cmd,
        cwd,
        tag,
        detached=detached,
        log=log,
        base_env=BASE_ENV,
        popen=subprocess.Popen,
        thread_factory=threading.Thread,
        new_process_group=CREATE_NEW_PROCESS_GROUP,
        detached_process=DETACHED_PROCESS,
    )


# ---------------------------------------------------------------- 主服务运行时
#
# 状态、启动与停止已迁到 console/services/server_runtime_service.py。
# 这里只保留同名薄包装：CONF、port_open、port_pid、proc_start_time、_spawn、
# kill_tree、time.sleep、log、Ctl、ROOT、UV_EXE 都按调用时从本命名空间取，
# 外部 monkeypatch 与拆分前完全一致。服务不 import panel / panel_events。


def server_status():
    return server_runtime_service.status(
        port_open=port_open,
        port_pid=port_pid,
        proc_start_time=proc_start_time,
        conf=CONF,
        getmtime=os.path.getmtime,
        strftime=time.strftime,
        localtime=time.localtime,
    )


def start_server():
    return server_runtime_service.start(
        port_open=port_open,
        spawn=_spawn,
        sleep=time.sleep,
        ctl=Ctl,
        root=ROOT,
        uv_exe=UV_EXE,
    )


def stop_server():
    return server_runtime_service.stop(
        port_pid=port_pid,
        kill_tree=kill_tree,
        sleep=time.sleep,
        port_open=port_open,
        ctl=Ctl,
        log=log,
    )


# ---------------- 桌宠客户端（官方 Electron 版） ----------------
# 网页控制台点按钮 → 带调试端口拉起客户端 → 通过 CDP 往渲染进程注入 setMode('pet')。
# 为什么要绕这一道：客户端里 mode 是 useState("window") 起步、不落盘，主进程也不解析
# 命令行参数，所以「启动即桌宠」只能靠注入 window.api.setMode —— 不改它源码的唯一办法。
DESK_CDP = 9222
DESK = {"proc": None, "mode": "", "_at": 0, "_st": None}

# 探测、CDP 注入与启动编排已迁到 console/services/desk_service.py。
# 这里只保留同名薄包装：DESK_CDP、DESK、desk_exe、desk_proc_running、desk_cdp、
# port_open、start_server、BASE_ENV、subprocess、time.sleep、log、json 都按调用时
# 从本命名空间取，外部 monkeypatch 与拆分前完全一致。服务不 import panel / panel_events。


def desk_exe():
    return desk_service.desk_exe(
        isfile=os.path.isfile,
        isdir=os.path.isdir,
        listdir=os.listdir,
        expandvars=os.path.expandvars,
        join=os.path.join,
    )


def desk_proc_running():
    return desk_service.desk_proc_running(
        run=subprocess.run, creationflags=CREATE_NO_WINDOW
    )


def desk_cdp(expr, timeout=8):
    return desk_service.desk_cdp(
        expr,
        port=DESK_CDP,
        timeout=timeout,
        list_url=lambda url, t: urllib.request.build_opener(
            urllib.request.ProxyHandler({})
        )
        .open(url, timeout=t)
        .read(),
        dumps=json.dumps,
        loads=json.loads,
    )


def desk_status(force=False):
    return desk_service.desk_status(
        force,
        state=DESK,
        now=time.time(),
        exe=desk_exe,
        proc_running=desk_proc_running,
        port_open=port_open,
        port=DESK_CDP,
        basename=os.path.basename,
    )


def desk_start(mode="pet"):
    return desk_service.desk_start(
        mode,
        state=DESK,
        exe=desk_exe,
        port_open=port_open,
        start_server=start_server,
        proc_running=desk_proc_running,
        cdp=desk_cdp,
        popen=subprocess.Popen,
        sleep=time.sleep,
        log=log,
        env=BASE_ENV,
        dirname=os.path.dirname,
        devnull=subprocess.DEVNULL,
        new_process_group=CREATE_NEW_PROCESS_GROUP,
        detached_process=DETACHED_PROCESS,
        port=DESK_CDP,
        main_port=desk_service.MAIN_PORT,
        loads=json.loads,
    )


# ---------------- 我说的话（真实语料） ----------------
# 对话本身每条都实时落盘（chat_history），这里只是把「人说的」抽出来汇总。
# 只留提问不留回答：回答是当前模型生成的，拿去训练属于自我蒸馏。
CORPUS_DIR = r"E:\_AI\Workspaces\Datasets\corpus"
TRAIN_PROJ = os.path.normpath(os.path.join(ROOT, "..", "..", "LLM-Train"))
COLLECT_PY = os.path.join(TRAIN_PROJ, "collect_corpus.py")
CORPUS = {"_at": 0, "_st": None}


# 统计与「重新汇总」编排已迁到 console/services/corpus_service.py。
# 这里只保留同名薄包装：CORPUS_DIR、COLLECT_PY、CORPUS、TRAIN_PROJ、
# corpus_status、corpus_merge_questions、source_summary、log、subprocess.run、
# sys.executable、time、os.path 都按调用时从本命名空间取，外部 monkeypatch
# 与拆分前完全一致。服务不 import panel / panel_events。


def corpus_status(force=False):
    return corpus_service.corpus_status(
        force,
        state=CORPUS,
        now=time.time(),
        corpus_dir=CORPUS_DIR,
        collect_py=COLLECT_PY,
        isfile=os.path.isfile,
        open_file=open,
        loads=json.loads,
        strftime=time.strftime,
        localtime=time.localtime,
        getmtime=os.path.getmtime,
        join=os.path.join,
    )


def corpus_collect():
    return corpus_service.corpus_collect(
        collect_py=COLLECT_PY,
        train_proj=TRAIN_PROJ,
        status=corpus_status,
        merge_questions=corpus_merge_questions,
        summary=source_summary,
        log=log,
        run=subprocess.run,
        python=sys.executable,
        creationflags=CREATE_NO_WINDOW,
        isfile=os.path.isfile,
    )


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
SOURCE_LABEL = {
    "seeds": "训练库",
    "corpus": "我说的话",
    "live": "直播历史",
    "regression": "回归测试库",
}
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
    """哪些源参与训练。开关存盘，刷新页面不丢。

    实现在 source_config_service，这里只注入路径、读取、库列表。
    """
    return source_config_service.sources_cfg(
        cfg_path=SOURCE_CFG,
        read_json_loose=_read_json_loose,
        isfile=os.path.isfile,
        kinds=SOURCE_KINDS,
        seeds_list=seeds_list,
    )


def sources_cfg_save(body):
    return source_config_service.sources_cfg_save(
        body,
        cfg_path=SOURCE_CFG,
        current=sources_cfg,
        kinds=SOURCE_KINDS,
        makedirs=os.makedirs,
        write_json=_write_json,
        summary=source_summary,
    )


def source_dir(kind, lib=""):
    """某个源的目录。seeds 要指明是哪一本库，另外两个各只有一份。

    回归测试库（regression）复用训练库目录：回归题物理上就躺在训练库的
    questions.jsonl 里，只是 role=regression，所以目录完全一样，靠
    source_questions 按 role 过滤。
    """
    return source_config_service.source_dir(
        kind,
        lib,
        slug_re=SLUG_RE,
        seed_dir=SEED_DIR,
        corpus_dir=CORPUS_DIR,
        live_dir=LIVE_DIR,
    )


def _source_row_id(idx, question):
    return source_query_service.source_row_id(idx, question)


def source_want(row):
    """一条问题想要几个答案。没写过这个字段的老数据按默认值算。"""
    return source_query_service.source_want(
        row, want_default=SOURCE_WANT_DEFAULT, want_max=SOURCE_WANT_MAX
    )


def source_questions(kind, lib=""):
    """某源的问题清单（还没合答案）。实现在 source_query_service。"""
    return source_query_service.source_questions(
        kind,
        lib,
        source_dir=source_dir,
        read_jsonl=_answer_read_jsonl,
        qfile=SOURCE_QFILE,
        want_default=SOURCE_WANT_DEFAULT,
        row_id=_source_row_id,
        want_of=source_want,
    )


def source_books(kind, lib=""):
    """这个源下所有答案本（一个老师一本）。实现在 source_query_service。"""
    return source_query_service.source_books(
        kind,
        lib,
        source_dir=source_dir,
        read_jsonl=_answer_read_jsonl,
        isdir=os.path.isdir,
        listdir=os.listdir,
        strftime=time.strftime,
        localtime=time.localtime,
        getmtime=os.path.getmtime,
    )


def source_answer_aid(row, idx=0):
    """一条答案自己的编号。实现在 source_query_service（不含行号）。"""
    return source_query_service.source_answer_aid(row, idx)


def source_answer_map(kind, lib, book):
    """一本答案本 → {条目编号: [行, 行...]}。实现在 source_query_service。"""
    return source_query_service.source_answer_map(
        kind,
        lib,
        book,
        source_dir=source_dir,
        read_jsonl=_answer_read_jsonl,
        basename=os.path.basename,
        aid_of=source_answer_aid,
    )


def source_best_book(kind, lib=""):
    """不指定老师时用哪本答案本：覆盖最多，平手取最近改的。"""
    return source_query_service.source_best_book(kind, lib, books=source_books)


def answer_matches(row, question):
    """这条答案算不算「照着这版问题写的」。实现在 source_query_service。"""
    return source_query_service.answer_matches(row, question, qhash=answer_qhash)


def source_coverage(kind, lib="", book=""):
    """这个源有几条问题、其中几条已经有答案。实现在 source_query_service。"""
    return source_query_service.source_coverage(
        kind,
        lib,
        book,
        questions=source_questions,
        best_book=source_best_book,
        answer_map=source_answer_map,
        matches=answer_matches,
    )


def source_summary():
    """几个源各什么状态，塞进 /api/state 给训练页铺卡片。"""
    return source_query_service.source_summary(
        sources_cfg=sources_cfg,
        seeds_list=seeds_list,
        kinds=SOURCE_KINDS,
        source_dir=source_dir,
        books=source_books,
        coverage=source_coverage,
        label=SOURCE_LABEL,
        hint=SOURCE_HINT,
        isdir=os.path.isdir,
    )


def source_page(q):
    """编辑器的一页。按源取条目、带上答案、按关键词过滤、分页。"""
    return source_query_service.source_page(
        q,
        source_dir=source_dir,
        best_book=source_best_book,
        answer_map=source_answer_map,
        questions=source_questions,
        matches=answer_matches,
        books=source_books,
        qfile=SOURCE_QFILE,
        editable=SOURCE_EDITABLE,
        isfile=os.path.isfile,
        basename=os.path.basename,
    )


def _source_qfile_path(kind, lib):
    """可编辑源的问题清单路径；还没有问题清单的源返回空串。"""
    return source_query_service.source_qfile_path(
        kind, lib, source_dir=source_dir, qfile=SOURCE_QFILE, isfile=os.path.isfile
    )


def _source_write_jsonl(path, rows):
    """整份重写 jsonl。实现在 source_mutation_service（先写 .tmp 再替换）。"""
    return source_mutation_service.source_write_jsonl(
        path, rows, makedirs=os.makedirs, replace=os.replace, open_file=open
    )


def source_item_save(body):
    """新增或改一条**问题**（含「答几次」）。实现在 source_mutation_service。

    答案不在这里写 —— 见 source_answer_save：问题进 questions.jsonl，
    答案进答案本，同一个问题挂几个答案都能单独改删。
    """
    return source_mutation_service.source_item_save(
        body,
        editable=SOURCE_EDITABLE,
        qfile_path=_source_qfile_path,
        read_jsonl=_answer_read_jsonl,
        write_jsonl=_source_write_jsonl,
        summary=source_summary,
        row_id=_source_row_id,
        want_default=SOURCE_WANT_DEFAULT,
        want_max=SOURCE_WANT_MAX,
        now=lambda: time.strftime("%Y-%m-%d %H:%M"),
        label=SOURCE_LABEL,
        tag=SOURCE_TAG,
        log=log,
    )


def source_answer_save(body):
    """给某个问题写一条答案：不带 aid = 新增，带 aid = 改那一条。

    实现在 source_mutation_service；答案本一行一条，同一问题可以有很多行。
    """
    return source_mutation_service.source_answer_save(
        body,
        editable=SOURCE_EDITABLE,
        qfile_path=_source_qfile_path,
        read_jsonl=_answer_read_jsonl,
        write_jsonl=_source_write_jsonl,
        summary=source_summary,
        best_book=source_best_book,
        answer_aid=source_answer_aid,
        answer_fingerprint=answer_fingerprint,
        answer_entry=answer_entry,
        now=lambda: time.strftime("%Y-%m-%d %H:%M"),
        basename=os.path.basename,
        label=SOURCE_LABEL,
        tag=SOURCE_TAG,
        log=log,
    )


def answer_book_ensure(kind, lib, book, teacher):
    """答案本不存在就先建一个只有头行的空本 —— 由训练按 teacher 建，不再手点。

    实现在 source_mutation_service；本名只由 teacher 推出来（answer_teacher_slug），
    头行记真名，界面显示与训练读取不会再各说一套。
    """
    return source_mutation_service.answer_book_ensure(
        kind,
        lib,
        book,
        teacher,
        source_dir=source_dir,
        isfile=os.path.isfile,
        makedirs=os.makedirs,
        write_jsonl=_source_write_jsonl,
        now=lambda: time.strftime("%Y-%m-%d %H:%M"),
        basename=os.path.basename,
        label=SOURCE_LABEL,
        tag=SOURCE_TAG,
        log=log,
    )


def source_book_delete(body):
    """删掉一整本答案本（某个老师写的全部答案）。

    实现在 source_mutation_service；不直接删文件，改名成 `.bak` 留着。
    """
    return source_mutation_service.source_book_delete(
        body,
        editable=SOURCE_EDITABLE,
        source_dir=source_dir,
        isfile=os.path.isfile,
        replace=os.replace,
        read_jsonl=_answer_read_jsonl,
        summary=source_summary,
        basename=os.path.basename,
        label=SOURCE_LABEL,
        tag=SOURCE_TAG,
        log=log,
    )


def source_answer_delete(body):
    """删一条答案。问题留着 —— 这是「这条答得不好」，不是「这个问题不要了」。

    实现在 source_mutation_service；只删第一条命中，重复答案不连带删。
    """
    return source_mutation_service.source_answer_delete(
        body,
        editable=SOURCE_EDITABLE,
        qfile_path=_source_qfile_path,
        read_jsonl=_answer_read_jsonl,
        write_jsonl=_source_write_jsonl,
        summary=source_summary,
        best_book=source_best_book,
        books=source_books,
        answer_aid=source_answer_aid,
        basename=os.path.basename,
        label=SOURCE_LABEL,
        tag=SOURCE_TAG,
        log=log,
    )


def source_item_delete(body):
    """删条目：问题和答案一起删，不留孤儿行。实现在 source_mutation_service。"""
    return source_mutation_service.source_item_delete(
        body,
        editable=SOURCE_EDITABLE,
        source_dir=source_dir,
        qfile=SOURCE_QFILE,
        isfile=os.path.isfile,
        isdir=os.path.isdir,
        listdir=os.listdir,
        read_jsonl=_answer_read_jsonl,
        write_jsonl=_source_write_jsonl,
        summary=source_summary,
        label=SOURCE_LABEL,
        tag=SOURCE_TAG,
        log=log,
    )


def corpus_merge_questions():
    """把 daily.jsonl（汇总产物）里还没进来的真人提问并进 questions.jsonl。

    实现在 source_mutation_service；已并入过的不重复干，只并新出现的条目。
    """
    return source_mutation_service.corpus_merge_questions(
        source_dir=source_dir,
        qfile=SOURCE_QFILE,
        isfile=os.path.isfile,
        read_jsonl=_answer_read_jsonl,
        write_jsonl=_source_write_jsonl,
        summary=source_summary,
        row_id=_source_row_id,
        want_default=SOURCE_WANT_DEFAULT,
        tag=SOURCE_TAG,
        log=log,
    )


def source_import_live():
    """把 chat_history 里所有真人发言扫成一份台账。实现在 source_mutation_service。

    只收 human 行 —— ai 的回答是当前模型自己生成的，拿去训练等于自我蒸馏。
    """
    return source_mutation_service.source_import_live(
        chat_hist_dir=CHAT_HIST_DIR,
        live_dir=LIVE_DIR,
        qfile=SOURCE_QFILE,
        isdir=os.path.isdir,
        listdir=os.listdir,
        makedirs=os.makedirs,
        isfile=os.path.isfile,
        read_jsonl=_answer_read_jsonl,
        write_jsonl=_source_write_jsonl,
        summary=source_summary,
        want_default=SOURCE_WANT_DEFAULT,
        tag=SOURCE_TAG,
        log=log,
        open_file=open,
        loads=json.loads,
    )


# ---------------------------------------------------------------- IndexTTS-2
#
# IndexTTS-2 跑在独立 venv 里的常驻服务（9880），VTuber 主服务和控制台都只是客户端。
# 控制台负责：启停服务、管音色、调情感、试听、把参数写回 conf.yaml。

EMO_NAMES = ["喜", "怒", "哀", "惧", "厌恶", "低落", "惊", "平静"]


# IndexTTS 的运行态（健康探针 / 启动时间 / 音频时长 / 状态 / 启停）已迁到
# console/services/index_runtime_service.py。这里只保留同名薄包装：INDEX_PORT、
# INDEX_PY、INDEX_SERVER、INDEX_TTS_DIR、no_proxy_open、port_open、port_pid、
# kill_tree、_spawn、time.sleep、log、Ctl、os.path.exists、list_voices、get_path、
# load_conf、CONF_FIELDS 都按调用时从本命名空间取，外部 monkeypatch 与拆分前一致。
# 服务不 import panel / panel_events。


def index_health(timeout=1.5):
    return index_runtime_service.health(
        port=INDEX_PORT, timeout=timeout, open_url=no_proxy_open
    )


def proc_start_time(pid):
    return index_runtime_service.proc_start_time(pid)


def wav_duration(path):
    return index_runtime_service.wav_duration(path)


_VOICE_CACHE = {"sig": None, "items": []}
_PACK_CACHE = {"t": 0.0, "items": []}
_SCAN_CACHE = {"mtime": None, "items": {}}


def index_status():
    """语音页 / 概览卡要的 TTS 状态。实现在 index_runtime_service。"""
    return index_runtime_service.status(
        port=INDEX_PORT,
        port_open=port_open,
        health=index_health,
        list_voices=list_voices,
        get_path=get_path,
        load_conf=load_conf,
        conf_fields=CONF_FIELDS,
    )


def start_index():
    return index_runtime_service.start(
        port=INDEX_PORT,
        port_open=port_open,
        exists=os.path.exists,
        index_py=INDEX_PY,
        index_server=INDEX_SERVER,
        index_tts_dir=INDEX_TTS_DIR,
        spawn=_spawn,
        ctl=Ctl,
    )


def stop_index():
    return index_runtime_service.stop(
        port=INDEX_PORT,
        port_open=port_open,
        port_pid=port_pid,
        kill_tree=kill_tree,
        sleep=time.sleep,
        ctl=Ctl,
        log=log,
    )


# ---------- 音色文件（voices/ 目录：上传 / 删除 / 混合）
#
# 元数据、语音存档与情感参数的纯数据实现已迁到
# console/services/voice_meta_service.py。这里只保留同名薄包装：路径、宽松 JSON
# 读取、原子写、向量解析、时间、日志与 _VOICE_CACHE 失效都按调用时从本命名空间取，
# external monkeypatch 与拆分前一致。
#
# 扫描 / 上传 / 删除 / speaker 解析已迁到 console/services/voice_file_service.py。
# 这里只保留同名薄包装：三处目录、AUDIO_EXT、三份缓存、time / os、wav_duration、
# voice_meta / voice_store / save_voice_store / log 都按调用时从本命名空间取。
# 服务不 import panel / panel_events。


def voice_meta():
    """批量导入元数据。实现在 voice_meta_service；读取走调用时的 _read_json_loose。"""
    return voice_meta_service.voice_meta(INDEX_META, read_json=_read_json_loose)


# ---------- 语音存档（每个混合音色自带一份情感参数）
#
# 2026-10-21：语音页改成「纯编辑器」，不再写 conf.yaml；线上的唯一出口是概览页
# 「上播」。情感参数本来就跟着音色走（换个音色还挂着上一套情绪很怪），所以
# 按音色 stem 存一份存档，切换音色时一起写进 conf。
# 和 INDEX_META 分开存：那份是 voice_pack_scan.py 的批量导入元数据（rel 用于去重），
# 两者语义不同，混在一起容易互相踩。

VOICE_STORE = os.path.join(INDEX_VOICES, "_voice_store.json")


def voice_store():
    """语音存档。实现在 voice_meta_service；只认顶层 dict。"""
    return voice_meta_service.voice_store(VOICE_STORE, read_json=_read_json_loose)


def save_voice_store(d):
    """写语音存档。实现在 voice_meta_service；目录与原子写回调在调用时注入。"""
    return voice_meta_service.save_voice_store(
        d,
        path=VOICE_STORE,
        directory=INDEX_VOICES,
        write_json=_write_json,
        makedirs=os.makedirs,
    )


def _emo_sane(raw):
    """把前端情感数据洗成固定形状。实现在 voice_meta_service；向量解析器调用时注入。"""
    return voice_meta_service._emo_sane(raw, parse_vector=parse_emo_vector)


def emo_conf(emo):
    """把存档情感数据翻成 conf 扁平键值。实现在 voice_meta_service。"""
    return voice_meta_service.emo_conf(emo)


def voice_emo(stem):
    """这个音色有没有情感存档；实现在 voice_meta_service，存档读取调用时注入。"""
    return voice_meta_service.voice_emo(stem, store=voice_store)


def set_voice_emo(body):
    """语音页的「保存」：只写语音存档，不碰 conf.yaml。实现在 voice_meta_service。

    name 可以是 stem 也可以是绝对路径（素材库音色），统一按 stem 落盘。
    """
    return voice_meta_service.set_voice_emo(
        body,
        voice_file=voice_file,
        blend_dir=INDEX_BLEND,
        read_store=voice_store,
        write_store=save_voice_store,
        sane_emo=_emo_sane,
        now=time.strftime,
        invalidate_cache=lambda: _VOICE_CACHE.__setitem__("sig", None),
        log=log,
    )


def _pack_files(force=False):
    """voice-packs 下所有音频的绝对路径。实现在 voice_file_service。"""
    return voice_file_service.pack_files(
        force,
        packs_dir=INDEX_PACKS,
        audio_ext=AUDIO_EXT,
        cache=_PACK_CACHE,
        os_module=os,
        time_module=time,
    )


def _pack_meta():
    """素材的基频/时长/分组（voice_pack_scan.py 产出），按 rel 索引。实现在 voice_file_service。"""
    return voice_file_service.pack_meta(
        scan_path=INDEX_SCAN, cache=_SCAN_CACHE, getmtime=os.path.getmtime, os_module=os
    )


def _dir_audio(d):
    """目录下一层的音频文件名（子目录一律跳过）。实现在 voice_file_service。"""
    return voice_file_service.dir_audio(d, audio_ext=AUDIO_EXT, os_module=os)


def list_voices(force=False):
    """音色池 = voices/ 根（上传的原始音频）+ voices/blend/（混合音色）+ voice-packs/（社区素材）。

    2026-10-21 起两处合并，不再要求「先导入才可用」：
      · voices 根里的 key 是文件名（stem）—— 老 conf 值不受影响
      · **voices/blend/ 里的 key 用绝对路径**（和素材库同构）—— 这个目录里的一切
        都算混合音色，`blend_` 前缀只是命名约定；绝对路径 IndexTTS 的 resolve_voice 直接认
      · 素材库里的 key 也用**绝对路径** —— 主服务把 speaker 原样转发给 TTS 服务，两边一致
    去重：voices 里带 rel 的（批量导入时的清理版）会把它在素材库里的源文件收起来。
    """
    return voice_file_service.list_voices(
        force,
        voices_dir=INDEX_VOICES,
        blend_dir=INDEX_BLEND,
        packs_dir=INDEX_PACKS,
        audio_ext=AUDIO_EXT,
        voice_cache=_VOICE_CACHE,
        pack_files=_pack_files,
        pack_meta=_pack_meta,
        voice_meta=voice_meta,
        voice_store=voice_store,
        wav_duration=wav_duration,
        os_module=os,
        time_module=time,
    )


def save_voice(filename, b64):
    """把上传的 base64 音频落进 voices 根。实现在 voice_file_service。"""
    return voice_file_service.save_voice(
        filename,
        b64,
        voices_dir=INDEX_VOICES,
        audio_ext=AUDIO_EXT,
        log=log,
        b64decode=base64.b64decode,
        os_module=os,
    )


def delete_voice(ref):
    """只删 voices/ 里的（上传的、混合的、老批量导入的）。素材库是社区原件，删了没法恢复。

    语音页不写 conf（2026-10-21），所以正在线上用的那个不许在这里删 —— 否则 conf 里
    会留一个指向空气的 speaker。要删先去概览切到别的音色。
    """
    return voice_file_service.delete_voice(
        ref,
        load_conf=load_conf,
        get_path=get_path,
        speaker_field=CONF_FIELDS["index.speaker"],
        list_voices=list_voices,
        read_store=voice_store,
        write_store=save_voice_store,
        voice_cache=_VOICE_CACHE,
        log=log,
        os_module=os,
    )


def voice_file(ref):
    """把 speaker 值解析成文件路径。实现在 voice_file_service。

    认这些形态：voices 根的 stem / 文件名、voices\\blend\\ 里的绝对路径（混合音色）、
    素材库的绝对路径、以及**老 conf 里只写 stem 的混合音色**（文件已经搬进 blend 目录）。
    """
    return voice_file_service.voice_file(
        ref,
        list_voices=list_voices,
        blend_dir=INDEX_BLEND,
        audio_ext=AUDIO_EXT,
        os_module=os,
    )


def _ffmpeg_exe():
    """优先项目自带的 ffmpeg.exe，缺失回落 PATH。实现在 voice_blend_service。"""
    return voice_blend_service.ffmpeg_exe(ffmpeg_dir=FFMPEG_DIR, os_module=os)


def _preview_cleanup(keep=8, hours=6):
    """临时试听文件别堆着：留最近 keep 个，其余或超过 hours 小时的删掉。

    实现在 voice_blend_service。
    """
    return voice_blend_service.preview_cleanup(
        preview_dir=INDEX_PREVIEW,
        keep=keep,
        hours=hours,
        os_module=os,
        time_module=time,
    )


def blend_voices(items, preview=False):
    """按时长权重把多段参考音频拼成一个新音色。实现在 voice_blend_service。

    IndexTTS2 只吃一路参考音频，但它对整段做统计池化（CAMPPlus 的 style、
    w2v-bert 的语义嵌入都是整段平均），所以「给谁更多秒数」就等于「给它更高权重」，
    不需要额外的加权算法。模型内部只取前 15 秒，所以总时长卡在 15s 以内。

    2026-10-21 起只有混合音色能上线，所以**只选一个也允许**：单段的产物就是
    「这段音频走完整条清理链（降噪/响度对齐/裁时长/淡入淡出）之后的结果」，
    等于把素材库里带底噪的原件洗一遍再拿去当参考音频。

    preview=True：产物落到 `voices\\_preview\\`（不进音色池、不写存档），
    用来「勾好组合先听效果，确认了再正式生成 blend_」。
    """
    return voice_blend_service.blend_voices(
        items,
        preview,
        voice_file=voice_file,
        ffmpeg_exe=_ffmpeg_exe,
        wav_duration=wav_duration,
        log=log,
        clean_af=CLEAN_AF,
        env=BASE_ENV,
        temp_root=AI_ROOT,
        preview_dir=INDEX_PREVIEW,
        blend_dir=INDEX_BLEND,
        run=subprocess.run,
        mkdtemp=tempfile.mkdtemp,
        time_module=time,
        os_module=os,
        re_module=re,
        shutil_module=shutil,
    )


def _blend_dir_migrate():
    """一次性迁移（2026-10-21）：混合音色从 voices 根搬进 voices\\blend\\。

    实现在 voice_blend_service。根目录的 blend_*.wav 移进子目录（目标已存在就
    跳过，不覆盖）；只搬一次，写 `_blend_migrated` 标记。不再顺带改写 conf 的
    index.speaker —— 音色是「包内容」，写 conf 的唯一入口是直播间页「上播」。
    """
    return voice_blend_service.blend_dir_migrate(
        voices_dir=INDEX_VOICES,
        blend_dir=INDEX_BLEND,
        dir_audio=_dir_audio,
        voice_cache=_VOICE_CACHE,
        log=log,
        os_module=os,
        time_module=time,
    )


def wav_duration_bytes(raw):
    """从 wav 字节读时长（秒，两位小数）；读不了回 None。实现在 voice_blend_service。"""
    return voice_blend_service.wav_duration_bytes(raw, wave_module=wave)


# ---------- 语音合成（面板试听 / 主服务每轮对话各调一次）


def no_proxy_bytes(url, data, timeout=300):
    """POST JSON 并读回字节；实现在 index_synth_service。"""
    return index_synth_service.no_proxy_bytes(
        url, data, timeout=timeout, urllib_module=urllib, time_module=time
    )


def index_synth(body):
    """整理 /tts 参数并合成；实现在 index_synth_service。"""
    return index_synth_service.synth(
        body,
        port_open=port_open,
        health=index_health,
        no_proxy_bytes=no_proxy_bytes,
        wav_duration_bytes=wav_duration_bytes,
        port=INDEX_PORT,
        base64_module=base64,
        unquote=unquote,
    )


# ---------------------------------------------------------------- Ollama
#
# Ollama 用 headless 的 `ollama serve` 由面板托管（Ctl.ollama）。
# 机器上还有个开机自启的托盘程序（启动项里的 Ollama.lnk → "ollama app.exe"），
# 它拉起的 11434 跟面板没关系：这种 pid 对不上，state 里 source 标 external，
# 面板照样能停（按端口找 pid），但会提示"不是本面板启动的"。
#
# 模型列表 / 版本 / 进程名 / 状态 / 启停 / 卸载 / 预热已迁到
# console/services/ollama_runtime_service.py。这里只保留同名薄包装：OLLAMA_BASE、
# OLLAMA_EXE、OLLAMA_MODELS、AI_ROOT、no_proxy_open、port_open、port_pid、
# proc_start_time、ollama_models/ps/version/status/proc_name、proto_flags、_spawn、
# kill_tree、log、state_conf、time 都按调用时从本命名空间取，外部 monkeypatch 与
# 拆分前完全一致。服务不 import panel / panel_events。


def ollama_ps():
    """已加载进显存的模型。size 是实际占用，vram 是其中在显存里的部分。"""
    return ollama_runtime_service.ps(base=OLLAMA_BASE, open_url=no_proxy_open)


def ollama_version():
    return ollama_runtime_service.version(base=OLLAMA_BASE, open_url=no_proxy_open)


def ollama_proc_name(pid):
    return ollama_runtime_service.proc_name(pid, run=subprocess.run)


def ollama_status():
    return ollama_runtime_service.status(
        port_open=port_open,
        port_pid=port_pid,
        ctl=Ctl,
        proc_start_time=proc_start_time,
        proc_name=ollama_proc_name,
        models=ollama_models,
        version=ollama_version,
        ps=ollama_ps,
        proto_flags=proto_flags,
        exe=OLLAMA_EXE,
        models_dir=OLLAMA_MODELS,
        strftime=time.strftime,
        localtime=time.localtime,
    )


def start_ollama():
    return ollama_runtime_service.start(
        port_open=port_open,
        status=ollama_status,
        exists=os.path.exists,
        exe=OLLAMA_EXE,
        ai_root=AI_ROOT,
        ctl=Ctl,
        spawn=_spawn,
        sleep=time.sleep,
        version=ollama_version,
        log=log,
        dirname=os.path.dirname,
    )


def stop_ollama():
    return ollama_runtime_service.stop(
        port_open=port_open,
        port_pid=port_pid,
        kill_tree=kill_tree,
        sleep=time.sleep,
        ctl=Ctl,
        log=log,
    )


def ollama_unload(model=None):
    """把模型从显存里踢出去（keep_alive=0），腾给 IndexTTS 用。"""
    return ollama_runtime_service.unload(
        model, ps=ollama_ps, base=OLLAMA_BASE, open_url=no_proxy_open, log=log
    )


def ollama_warm(model=None):
    """空提示词预热：把模型提前加载进显存，第一条弹幕不用等。"""
    return ollama_runtime_service.warm(
        model,
        state_conf=state_conf,
        port_open=port_open,
        base=OLLAMA_BASE,
        open_url=no_proxy_open,
        log=log,
        time_module=time,
    )


# ---------------------------------------------------------------- 长任务
#
# 忙闲判定与状态摘要已迁到 console/services/task_state_service.py。
# TASK 容器仍留在这里（写侧 run_pipeline / rebuild_model / task_route 直接改它），
# 只把「读」交给服务：容器按调用时注入，proc.poll 也只在调用时才解析。
# 服务不 import panel / panel_events。

TASK = {"name": None, "proc": None, "running": False, "step": ""}


def task_busy():
    return task_state_service.busy(TASK)


def task_status():
    return task_state_service.status(TASK, busy_fn=task_busy)


# ---------------------------------------------------------------- 训练库（训练素材）


def _read_json_loose(path, default=None):
    """宽松读取任意结构的 json；实现已迁到 console/services/json_io.py。

    注意别叫 `_read_json`：文件上面已经有一个同名函数，后定义会把前一个整个覆盖掉，
    于是两个存档库会绕过「必须是带 items 的 dict」的校验，库文件一损坏就 KeyError。"""
    return json_io.read_json_loose(path, default)


def train_py():
    """训练侧用 LLM-Train 自己的虚拟环境，别和控制台共用。"""
    return seed_library_service.train_py(
        train_dir=TRAIN_DIR, uv_exe=UV_EXE, join=os.path.join, isfile=os.path.isfile
    )


def lib_question_path(lib_dir):
    """库里存「问题」的那份文件。问题答案分家之后只有一个合法名字。

    以前这里还会回落到 pairs.jsonl（问题答案混在一个文件里的老格式）——
    那条迁移路径已经删了，留着回落只会让半迁移的库读出一份「看着能用、
    实际训练入口不认」的清单。没有 questions.jsonl 的库就当它还没有问题本。
    """
    return seed_library_service.lib_question_path(
        lib_dir, qfile=SOURCE_QFILE, join=os.path.join, isfile=os.path.isfile
    )


def seeds_list():
    """seeds 下每个子目录一本库；meta.json 提供出生信息，条数按实际文件算。

    条数**不能只信 meta.json**：那是「打包那天」的快照，而问题本会被增删改、
    答案本会整个清空。以前纯读 meta，答案清空后界面还写着「2074 单轮」，
    或者反过来 83 个问题却显示「0 单轮 / 种子 0」—— 两种都是自相矛盾的账。
    这里改成：有问题本（新格式）就现场数，还没有问题本的半成品库才回落到 meta。
    """
    return seed_library_service.seeds_list(
        seed_dir=SEED_DIR,
        qfile=SOURCE_QFILE,
        join=os.path.join,
        isdir=os.path.isdir,
        listdir=os.listdir,
        isfile=os.path.isfile,
        getsize=os.path.getsize,
        read_json_loose=_read_json_loose,
        question_path=lib_question_path,
        source_questions=source_questions,
        source_answer_map=source_answer_map,
        source_best_book=source_best_book,
    )


def seeds_create(body):
    """新建一本空的问题本（一个训练库目录）。

    以前这一栏只有「删除这个库」：想从零攒一本问题，只能先有 raw 再跑 pack_library.py。
    建出来的是**空本** —— meta.json（出生信息）+ 空的 questions.jsonl。

    空的 questions.jsonl 必须真落盘：「能不能增删问题」的判据就是这份文件在不在
    （`_source_qfile_path` / `source_page` 的 writable 都看它）。只建目录的话编辑器
    会显示「还没有可编辑的问题清单」，连「新增一条」都点不了，等于建了个死本。
    """
    return seed_library_service.seeds_create(
        body,
        seed_dir=SEED_DIR,
        source_cfg=SOURCE_CFG,
        qfile=SOURCE_QFILE,
        slug_re=SLUG_RE,
        task_busy=task_busy,
        task_name=lambda: TASK["name"] or "未命名",
        join=os.path.join,
        exists=os.path.exists,
        makedirs=os.makedirs,
        dirname=os.path.dirname,
        write_json=_write_json,
        read_json_loose=_read_json_loose,
        open_file=open,
        strftime=time.strftime,
        tag=SOURCE_TAG,
        log=log,
        source_summary=source_summary,
        seeds_list=seeds_list,
    )


def seeds_delete(slug):
    return seed_library_service.seeds_delete(
        slug,
        seed_dir=SEED_DIR,
        source_cfg=SOURCE_CFG,
        slug_re=SLUG_RE,
        task_busy=task_busy,
        join=os.path.join,
        isdir=os.path.isdir,
        rmtree=shutil.rmtree,
        sources_cfg=sources_cfg,
        seeds_list=seeds_list,
        read_json_loose=_read_json_loose,
        makedirs=os.makedirs,
        dirname=os.path.dirname,
        write_json=_write_json,
        log=log,
        source_summary=source_summary,
    )


# ---------------------------------------------------------------- 答案本


def answer_teacher_slug(teacher):
    """老师名 → 合法文件名：qwen2.5:14b 的冒号在 Windows 文件名里非法，换成短横。"""
    return answer_book_service.answer_teacher_slug(teacher)


def answer_book_path(lib, teacher):
    """一本答案 = 一个库 × 一个老师。放在库自己的目录里，删库时连带一起没。"""
    return answer_book_service.answer_book_path(
        lib,
        teacher,
        seed_dir=SEED_DIR,
        teacher_slug=answer_teacher_slug,
        join=os.path.join,
    )


def answer_fingerprint(persona_text, style_text):
    """人设 / 输出约束的指纹，各 12 位。改一个字就算换了另一版。"""
    return answer_book_service.answer_fingerprint(persona_text, style_text)


def answer_qhash(text):
    """问句指纹。算法必须和 answer_assemble.py 的 qhash 一致 —— 那个是 12 位 md5，
    两边不一样就等于「面板觉得这答案还能用、训练觉得它过期了」。"""
    return answer_book_service.answer_qhash(text)


def answer_entry(qid, question, answer, ph, sh):
    """一条答案。字段名必须和 LLM-Train/answer_assemble.py 的 entry_of 一致 ——
    两边写的是同一批 answers/*.jsonl，各起各的字段名等于互相读不懂。
    （面板要自己写答案本时用它，不能 import 训练脚本：那是另一个虚拟环境。）"""
    return answer_book_service.answer_entry(
        qid, question, answer, ph, sh, qhash=answer_qhash, strftime=time.strftime
    )


def _answer_read_jsonl(path):
    return answer_book_service.answer_read_jsonl(
        path, isfile=os.path.isfile, open_file=open, loads=json.loads
    )


def _answer_question_ids(lib_dir):
    """库里每条问题的编号。"""
    return answer_book_service.answer_question_ids(
        lib_dir, question_path=lib_question_path, read_jsonl=_answer_read_jsonl
    )


def answer_state(lib, teacher, persona_name):
    """这本答案现在什么状态 —— 界面靠它决定要不要提示「按新人设重答」。"""
    return answer_book_service.answer_state(
        lib,
        teacher,
        persona_name,
        seed_dir=SEED_DIR,
        join=os.path.join,
        question_path=lib_question_path,
        read_jsonl=_answer_read_jsonl,
        find_train=_train_find,
        fingerprint=answer_fingerprint,
        book_path=answer_book_path,
        teacher_slug=answer_teacher_slug,
        basename=os.path.basename,
    )


# ---------------------------------------------------------------- 训练流水线
#
# 基座标签 / 权重体检 / 候选列表 / 档案段 / 参数行 / 可执行文件探测已迁到
# console/services/train_preflight_service.py；顺序跑命令 / 卸载显存模型 /
# 整条 LoRA 训练已迁到 console/services/train_pipeline_service.py。
# 这里只保留同名薄包装：TASK、忙闲判定、spawn、log、线程工厂、HTTP、素材与答案本、
# 基座、语音服务、工具探测、产物目录、模型出处登记、时钟都按调用时从本命名空间取，
# 外部 monkeypatch 与拆分前完全一致。服务不 import panel / panel_events。


def base_tag(path):
    """Qwen2.5-7B-Instruct → qwen2.5-7b，用来拼模型名。实现已迁到训练前置服务。"""
    return train_preflight_service.base_tag(path)


# 扫盘结果缓存 60 秒：前端每 6 秒轮询一次 /api/state，15G 目录反复遍历会拖慢整个页面。
_TRAIN_BASE_CACHE = {"sig": None, "at": 0.0, "items": []}


def train_base_check(path):
    """这份权重能不能直接拿来训。返回 (ready, 原因, 字节数)。实现已迁到训练前置服务。"""
    return train_preflight_service.train_base_check(path)


def train_base_list():
    """hf 目录下所有候选基座，默认基座排最前。实现已迁到训练前置服务。

    依赖按调用时注入，保持 panel.* 的 monkeypatch 替换点不变：
    缓存仍是面板这份 _TRAIN_BASE_CACHE（扫盘结果 60 秒内复用）。
    """
    return train_preflight_service.train_base_list(
        HF_DIR,
        HF_BASE,
        check=train_base_check,
        cache=_TRAIN_BASE_CACHE,
        now=time.time,
        tag=base_tag,
    )


def online_persona():
    """线上模型名里的「训练档案」段，没有就返回空串。实现已迁到训练前置服务。

    判断「这个模型是哪份档案训出来的」只认这里：输出约束/参数比对在两份档案写得差不多时
    会同时命中好几条，模型名不会。
    """
    model = get_path(load_conf(), CONF_FIELDS["llm.model"], "") or ""
    return train_preflight_service.online_persona(model, parse=slug_parts)


def slug_parts(model):
    """lora_{档案}_{库}_{基座}:latest → (基座, 档案, 库)；解析不出返回 None。

    实现已迁到训练前置服务；前缀按调用时读取，保持 TRAINED_PREFIX 替换点。
    """
    return train_preflight_service.slug_parts(model, trained_prefix=TRAINED_PREFIX)


def run_pipeline(name, steps, cleanup=None, on_success=None):
    """顺序跑多条命令，任一步失败就停。steps: [(标签, cmd, cwd), ...]

    实现已迁到训练流水线服务；TASK 容器、忙闲判定、spawn、log、线程工厂
    都按调用时从本命名空间取，外部 monkeypatch 与拆分前完全一致。
    """
    return train_pipeline_service.run_pipeline(
        name,
        steps,
        cleanup=cleanup,
        on_success=on_success,
        task=TASK,
        task_busy=task_busy,
        spawn=_spawn,
        log=log,
        thread_factory=threading.Thread,
    )


def unload_ollama_models():
    """训练要吃 12G 显存，先把显存里的模型卸干净。实现已迁到训练流水线服务。

    urlopen / Request / json 编解码 / log 都按调用时从本命名空间取，
    外部 monkeypatch 与拆分前完全一致。
    """
    return train_pipeline_service.unload_ollama_models(
        urlopen=urllib.request.urlopen,
        request_cls=urllib.request.Request,
        dumps=json.dumps,
        loads=json.loads,
        log=log,
    )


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
    """把采样参数字典按固定顺序拍成 PARAMETER 行（空值跳过）。实现已迁到训练前置服务。"""
    return train_preflight_service.mf_lines(params, num_params=NUM_PARAMS)


# 训练档案没填采样参数时的兜底，和之前硬编码的那组保持一致
DEFAULT_MF_PARAMS = {
    "temperature": 0.8,
    "top_p": 0.9,
    "min_p": 0.05,
    "repeat_penalty": 1.2,
    "repeat_last_n": 128,
    "num_predict": 120,
    "num_ctx": 16384,
}


def _exe_ok(path):
    """绝对路径看文件在不在；相对名（PATH 里的 ollama）看能不能找到。"""
    return train_preflight_service.exe_ok(
        path, isabs=os.path.isabs, isfile=os.path.isfile, which=shutil.which
    )


def train_lora_go(cfg):
    """装配 → 清洗 → 训练 → 合并 → 转 GGUF → 量化 → ollama create，一条流水线跑完。

    实现已迁到训练流水线服务；TASK、忙闲判定、素材/基座/答案/语音/工具/目录/
    时钟等依赖都按调用时从本命名空间取，外部 monkeypatch 与拆分前完全一致。
    """
    return train_pipeline_service.train_lora_go(
        cfg,
        task=TASK,
        task_busy=task_busy,
        log=log,
        sources_cfg=sources_cfg,
        source_kinds=SOURCE_KINDS,
        source_dir=source_dir,
        source_label=SOURCE_LABEL,
        source_questions=source_questions,
        hf_base=HF_BASE,
        train_base_list=train_base_list,
        base_tag=base_tag,
        quant_tags=QUANT_TAGS,
        train_find=_train_find,
        answer_fingerprint=answer_fingerprint,
        answer_teacher_slug=answer_teacher_slug,
        source_best_book=source_best_book,
        source_coverage=source_coverage,
        source_answer_map=source_answer_map,
        answer_book_ensure=answer_book_ensure,
        port_open=port_open,
        index_port=INDEX_PORT,
        stop_index=stop_index,
        ollama_exe=OLLAMA_EXE,
        quantize_exe=QUANTIZE_EXE,
        exe_ok=_exe_ok,
        name_norm=_name_norm,
        name_check=_name_check,
        build_dir=BUILD_DIR,
        adapter_dir=ADAPTER_DIR,
        merged_dir=MERGED_DIR,
        gguf_dir=GGUF_DIR,
        train_dir=TRAIN_DIR,
        llamacpp_dir=LLAMACPP_DIR,
        train_py=train_py,
        unload_models=unload_ollama_models,
        model_meta_write=model_meta_write,
        modelfile_tpl=MODELFILE_TPL,
        default_mf_params=DEFAULT_MF_PARAMS,
        mf_lines=mf_lines,
        run_pipeline=run_pipeline,
        strftime=time.strftime,
    )


# ---------------------------------------------------------------- 模型重建 / 测试
#
# 组装 / 重建 / 预热已迁到 console/services/model_lifecycle_service.py。
# 这里只保留同名薄包装：load_conf、get_path、CONF_FIELDS、split_persona、
# _active_chara、DEFAULT_MF_PARAMS、_num_params、coerce_param、write_modelfile、
# task_busy、TASK、port_open(11434)、OLLAMA_EXE、BASE_ENV、modelfile_path、
# CREATE_NEW_PROCESS_GROUP、subprocess、threading、OLLAMA_BASE、no_proxy_open、
# prompt_conf_read、time、log 都按调用时从本命名空间取，外部 monkeypatch 与
# 拆分前完全一致。服务不 import panel / panel_events。


def assemble_modelfile():
    """线上 Modelfile = 角色页的提示词 + 采样参数。

    这个文件是**派生物**：两个页签都不直接写它，只有「重建线上模型」前现组装一次。
    2026-10-20 起三样东西都归「角色基本信息」页（角色存档），训练页不再参与 ——
    训练页只管造权重，造完把模型名填到角色页就算交接完毕。
    v8 起角色存档里「提示词」和「输出约束」合并成一个字段，所以这里不再从存档读
    输出约束；`style` 只可能来自旧 conf 里那两行哨兵分隔出来的尾巴（历史数据）。
    """
    return model_lifecycle_service.assemble_modelfile(
        load_conf=load_conf,
        get_path=get_path,
        conf_fields=CONF_FIELDS,
        split_persona=split_persona,
        active_chara=_active_chara,
        default_params=DEFAULT_MF_PARAMS,
        num_params=_num_params,
        coerce_param=coerce_param,
        write_modelfile=write_modelfile,
        log=log,
    )


def rebuild_model(model_name):
    return model_lifecycle_service.rebuild_model(
        model_name,
        busy=task_busy,
        task=TASK,
        port_open=port_open,
        assemble=assemble_modelfile,
        exe=OLLAMA_EXE,
        env=BASE_ENV,
        modelfile_path=modelfile_path,
        log=log,
        subprocess=subprocess,
        create_new_process_group=CREATE_NEW_PROCESS_GROUP,
        thread_factory=threading.Thread,
        dirname=os.path.dirname,
    )


def llm_warm(model=None, keep_alive=None):
    """把模型先搬进显存，省掉「第一条弹幕先愣 19 秒」。

    为什么值得单独做：加载是 15G 从磁盘进显存，一次性约 20 秒（2026-11-30 实测
    19440ms），而它落在第一条弹幕上 —— 观众看到的是她不出声。预热把这段挪到
    没人看的时候（上播完、开播前）。

    `keep_alive` 不传就跟随主服务（conf 里是 -1，永不卸载）：预热完 5 分钟就凉
    等于没热。已在显存里直接返回 `already`，不重复占一次加载。
    """
    from prompt_stack.prompt_turn import prompt_conf_read

    return model_lifecycle_service.llm_warm(
        model,
        keep_alive,
        read_conf=prompt_conf_read,
        base=OLLAMA_BASE,
        open_url=no_proxy_open,
        time_module=time,
    )


def llm_warm_view(body):
    """接口：预热。上播后自动调一次，也可以手动点。"""
    return model_lifecycle_service.llm_warm_view(body, warm=llm_warm, log=log)


def chat_test(
    prompt,
    model=None,
    history=None,
    record=True,
    sender=None,
    prefetched_rag=None,
    bundle_id=None,
):
    """一次问答。system / 消息 / 参数全部走唯一出口 `prompt_turn_build()`。

    history = [{"role","content"}]，只放最近几轮 —— 上下文越长越吃 KV cache，
    7B / ctx 8192 塞 6 轮中文刚好，再多就会把「最近的对话」挤出窗口。

    `prefetched_rag` = 已经检索好的两段文本（记忆 / 世界观）。控制台先检索是为了
    把「检索耗时」单独记进快照；不给就让出口自己检索。

    `bundle_id` = 指定测哪个已出的包。给了就加载这个包，静态块 / 参数全从包里取
    （不读 conf）；不给则走「当前生效包或读原件」的默认逻辑。

    实现已迁到 console/services/chat_service.py。这里只保留同名同签名薄包装：
    拼装 / 闸 / 快照 / 测包 / HTTP / 事件 / trace / hash / 时钟按调用时注入，
    外部 monkeypatch 与拆分前完全一致。服务不 import panel / panel_events。
    """
    from prompt_stack import prompt_turn

    load_bundle = None
    bundle_error_cls = ()
    if bundle_id:
        from prompt_stack import prompt_bundle

        load_bundle = prompt_bundle.prompt_bundle_load
        bundle_error_cls = prompt_bundle.PromptBundleError
    return chat_service.chat_test(
        prompt,
        model,
        history,
        record,
        sender,
        prefetched_rag,
        bundle_id,
        build=prompt_turn.prompt_turn_build,
        answer_gate=prompt_turn.prompt_turn_answer_gate,
        snapshot=prompt_turn.prompt_turn_snapshot,
        load_bundle=load_bundle,
        bundle_error_cls=bundle_error_cls,
        open_chat=no_proxy_open,
        ollama_base=OLLAMA_BASE,
        events_turn=panel_events.panel_events_turn,
        events_current_trace=panel_events.panel_events_current_trace,
        events_trace_id=panel_events.panel_events_trace_id,
        md5_hex=lambda text: hashlib.md5(text.encode("utf-8")).hexdigest()[:12],
        time_module=time,
    )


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
    return chat_service.chat_log_read(
        log_path=CHAT_LOG, max_items=CHAT_LOG_MAX, json_module=json, open_func=open
    )


def chat_log_write(items):
    return chat_service.chat_log_write(
        items,
        log_path=CHAT_LOG,
        max_items=CHAT_LOG_MAX,
        json_module=json,
        os_module=os,
        open_func=open,
    )


def chat_combo():
    """卡头顶那行「现在聊的是哪套」。全部读 conf，和「上播」写的是同一份数据。"""
    return chat_service.chat_combo(
        load_conf=load_conf,
        active_chara=_active_chara,
        get_path=get_path,
        conf_fields=CONF_FIELDS,
        basename=os.path.basename,
        splitext=os.path.splitext,
    )


def chat_log_get():
    return chat_service.chat_log_get(
        max_items=CHAT_LOG_MAX,
        ctx_turns=CHAT_CTX_TURNS,
        read_items=chat_log_read,
        combo=chat_combo,
    )


def chat_clear():
    return chat_service.chat_clear(write_items=chat_log_write)


# 回应义务三值。**不能有第四种，也不能默认成 must** ——
# 「这条必须回」只有渠道侧知道（SC 必然 must、普通弹幕必然 optional、黑名单 ignore），
# 主链路上任何默认值都是在替渠道瞎猜。
REPLY_DUTIES = ("must", "optional", "ignore")


def _sender_parse(raw, bench=False):
    """把调用方给的身份规整成快照里的 sender。非法值直接抛，不静默修正。

    ref 必须是 `渠道:编号` 复合键 —— 平台的用户编号各自独立，
    只存编号会让不同渠道的同号用户串成一个人（这是第 14 条记忆模块的主键契约）。
    实现已迁到 console/services/chat_service.py，这里保留同名同签名薄包装。
    """
    return chat_service.sender_parse(raw, bench, reply_duties=REPLY_DUTIES)


# ---------------------------------------------------------------- RAG 接线
#
# 检索在「每一轮对话」里发生，但它**不是关键路径**：索引没建、模型没下、
# 显存不够，都只该让这一轮少一段设定，不该让观众听不到回复。
# 所以这里一律吞异常 —— 但要留下 `degraded` 标记，让快照能看出「这轮没检索」。

RAG_DB = os.path.join(
    ROOT, "..", "..", "..", "Workspaces", "World", "shenqinghan", "world.db"
)
_RAG_DOWN = {"reason": None}  # 一旦挂了就不再每轮重试（重试要等 15 秒加载模型）
_RAG_LOCK = threading.Lock()


def _rag_load_prompt_layers():
    """延迟导入 prompt_stack，导入异常由服务侧的 try 捕获。"""
    from prompt_stack.prompt_turn import prompt_rag_layers

    return prompt_rag_layers


def _rag_load_index_build():
    from rag.rag_world import rag_index_build

    return rag_index_build


def _rag_load_memory_write():
    from rag.rag_memory import rag_memory_write

    return rag_memory_write


def _rag_load_memory_list():
    from rag.rag_memory import rag_memory_list

    return rag_memory_list


def _rag_load_memory_forget():
    from rag.rag_memory import rag_memory_forget

    return rag_memory_forget


def _start_daemon_thread(target, name):
    threading.Thread(target=target, name=name, daemon=True).start()


def _rag_for_turn(uid, prompt):
    """返回 {block, memory, world, status, inject_tokens, items, dropped, latency, gate, sources, error}。

    两路召回**分开**取（记忆 / 世界观），再拼成 block 给快照看。
    status：ok（注入了）／empty（检索了但没有相关内容）／skipped（没 uid）／
    degraded（检索不可用，已降级为不注入）。

    实现已迁到 console/services/rag_console_service.py。这里只保留同名同签名
    薄包装：RAG_DB / _RAG_DOWN / _RAG_LOCK、loader、日志与 traceback 都按
    调用时从本命名空间取，外部 monkeypatch 与拆分前一致。
    """
    return rag_console_service.rag_for_turn(
        uid,
        prompt,
        db_path=RAG_DB,
        state=_RAG_DOWN,
        lock=_RAG_LOCK,
        load_layers=_rag_load_prompt_layers,
        log_block=log_block,
        format_exc=traceback.format_exc,
    )


def rag_kb_status():
    """知识库体检：多少条、什么时候建的、用的哪个模型、现在正常还是降级。

    逻辑在 rag_console_service，这里只注入路径、sqlite 连接与降级状态。
    """
    import sqlite3

    return rag_console_service.rag_kb_status(
        db_path=RAG_DB,
        state=_RAG_DOWN,
        connect=sqlite3.connect,
        exists=os.path.exists,
        dirname=os.path.dirname,
        join=os.path.join,
    )


def rag_rebuild():
    """重建世界观索引。

    改完 world.md 必须点这个才生效——索引是快照，不会自己跟文件同步。
    重建要加载 embedding 模型，冷启动约 15 秒，所以放在按钮后面，不进主流程。
    实现已迁到 rag_console_service，loader 的导入异常仍在原 try 内捕获。
    """
    return rag_console_service.rag_rebuild(
        db_path=RAG_DB,
        exists=os.path.exists,
        dirname=os.path.dirname,
        join=os.path.join,
        load_index_build=_rag_load_index_build,
        clock=time.perf_counter,
        log=log,
        log_block=log_block,
        format_exc=traceback.format_exc,
    )


def rag_retry():
    """清掉降级标记，重新试一次检索。

    降级是一次性的：启动时模型没加载好，整场都不再检索。这里给一个人工恢复
    入口，免得为了恢复注入去重启整个控制台。
    实现已迁到 rag_console_service，_RAG_DOWN / _RAG_LOCK / _rag_for_turn
    仍按调用时从本命名空间取。
    """
    return rag_console_service.rag_retry(
        state=_RAG_DOWN,
        lock=_RAG_LOCK,
        rag_for_turn=_rag_for_turn,
        clock=time.perf_counter,
    )


def _memory_note_local(uid, text):
    """控制台对话测试也记一笔。

    和线上走同一个写入函数，只是不经过 agent——不然「按人记」这条链路
    在页面上根本没法验：只能等真直播。
    实现已迁到 rag_console_service，线程启动器仍从本命名空间取 threading。
    """
    return rag_console_service.memory_note_local(
        uid,
        text,
        db_path=RAG_DB,
        load_write=_rag_load_memory_write,
        log=log,
        start_thread=_start_daemon_thread,
    )


def mem_list(q):
    """看某个观众记了什么。实现已迁到 rag_console_service。"""
    return rag_console_service.mem_list(
        q, db_path=RAG_DB, load_list=_rag_load_memory_list
    )


def mem_forget(body):
    return rag_console_service.mem_forget(
        body, db_path=RAG_DB, load_forget=_rag_load_memory_forget
    )


def llm_warmup():
    """预热生成模型：14b 权重 9G，首次调用要 5~10 秒，控制台点「对话测试」会干等。

    rag_warmup 只管 embedding/rerank，模型冷启动归这里。
    发空 prompt + num_predict=0：只让 ollama 把权重读进显存，不产生 token。

    实现已迁到 console/services/chat_orchestration_service.py。这里只保留同名
    薄包装：load_conf / get_path / CONF_FIELDS / log / time / json / urllib
    都按调用时从本命名空间取，外部 monkeypatch 与拆分前完全一致。
    """
    return chat_orchestration_service.llm_warmup(
        load_conf=load_conf,
        get_path=get_path,
        conf_fields=CONF_FIELDS,
        log=log,
        clock=time.perf_counter,
        json_module=json,
        urllib_request=urllib.request,
    )


def rag_warmup():
    """启动时预热，别让第一条弹幕等 18 秒（embedding 15.5s + rerank 2.2s + jieba 0.3s）。

    实现已迁到 rag_console_service，_rag_for_turn / _RAG_DOWN 仍按调用时取。
    """
    return rag_console_service.rag_warmup(
        rag_for_turn=_rag_for_turn, state=_RAG_DOWN, clock=time.perf_counter, log=log
    )


def chat_say(body):
    """聊一句。TTS 挂了也把文字返回，不要让整个请求失败。

    这一轮同时写一份**完整快照**（含「没合成」时的原因）——「回了但不对」
    这类故障只能靠原件复盘，摘要不足以判断是生成坏了还是合成坏了。

    实现已迁到 console/services/chat_orchestration_service.py。这里只保留同名
    同签名薄包装：配置 / 记录 / 身份 / 检索 / 记忆 / 单轮问答 / 组合 / TTS /
    清理 / 事件 / trace / hash / 时钟 / 测包都按调用时注入，外部 monkeypatch
    与拆分前完全一致。服务不 import panel / panel_events。
    """

    def load_bundle_conf(bundle_id):
        from prompt_stack.prompt_bundle import pack_conf_payload, prompt_bundle_load

        return pack_conf_payload(prompt_bundle_load(bundle_id))

    return chat_orchestration_service.chat_say(
        body,
        load_conf=load_conf,
        get_path=get_path,
        conf_fields=CONF_FIELDS,
        chat_log_read=chat_log_read,
        chat_log_write=chat_log_write,
        chat_log_max=CHAT_LOG_MAX,
        ctx_turns=CHAT_CTX_TURNS,
        sender_parse=_sender_parse,
        rag_for_turn=_rag_for_turn,
        memory_note=_memory_note_local,
        chat_test=chat_test,
        chat_combo=chat_combo,
        index_synth=index_synth,
        tts_text=tts_text,
        parse_emo_vector=parse_emo_vector,
        events_turn=panel_events.panel_events_turn,
        events_current_trace=panel_events.panel_events_current_trace,
        events_trace_id=panel_events.panel_events_trace_id,
        md5_hex=lambda text: hashlib.md5(text.encode("utf-8")).hexdigest()[:12],
        clock=time.perf_counter,
        time_module=time,
        load_bundle_conf=load_bundle_conf,
    )


# 文本清理要对齐直播链路的 preproc 配置，否则「（笑）」这种动作描写会被念出来。


def tts_text(text, conf=None):
    """按 preproc 开关清理待合成文本；实现已迁到 chat_orchestration_service。

    这里只保留同名薄包装：conf 不给时读 load_conf，字段映射与 get_path
    按调用时从本命名空间取。
    """
    return chat_orchestration_service.tts_text(
        text, conf, load_conf=load_conf, get_path=get_path, conf_fields=CONF_FIELDS
    )


def parse_emo_vector(v):
    """把 "0.1,0.2" / 列表规整成最多 8 个非负 float；实现已迁到 chat_orchestration_service。"""
    return chat_orchestration_service.parse_emo_vector(v)


# ---------------------------------------------------------------- 提示词分层（只读）


def prompt_layers_view(_body=None):
    """只读：当前层表长什么样、每层多少预算、来源在不在。

    **这里只读不写**：给界面一个「现在到底分了几层」的窗口，
    改结构只能改 `prompt_stack/layers.yaml`，界面上不提供总编辑框。
    拼装已迁到 prompt_view_service；prompt_stack 仍按调用时延迟导入并注入。
    """
    from prompt_stack import (
        prompt_layer_budget_total,
        prompt_layer_source_check,
        prompt_layer_spec,
    )

    return prompt_view_service.prompt_layers_view(
        spec_fn=prompt_layer_spec,
        budget_fn=prompt_layer_budget_total,
        source_check_fn=prompt_layer_source_check,
    )


def prompt_program_view(_body=None):
    """只读：企划库 + 当前这一局。

    `probe_hash` 用固定标记拼一次 system 的指纹，只为了回答
    「切了企划到底有没有生效」——界面不需要跑模型就能看到它变没变。
    拼装已迁到 prompt_view_service；probe 仍按调用时解析本命名空间的
    prompt_probe_hash，外部 monkeypatch 与拆分前一致。
    """
    from live_program import live_program_current, live_program_lib

    return prompt_view_service.prompt_program_view(
        lib_fn=live_program_lib,
        current_fn=live_program_current,
        probe_fn=prompt_probe_hash,
    )


def prompt_probe_hash(utterance="预热"):
    """固定标记 + 不检索，拼一次 system 只看指纹。切企划前后比对它即可。

    拼装已迁到 prompt_view_service；prompt_turn 仍按调用时延迟导入并注入。
    """
    from prompt_stack.prompt_turn import prompt_turn_build

    return prompt_view_service.prompt_probe_hash(utterance, build=prompt_turn_build)


def prompt_program_switch(body):
    """切企划：只写状态文件，**不重启主服务**。

    跟「上播」是两件事：上播写 conf 并停启服务（十几秒失声），企划是热切换。
    切错了再切回来就行，不需要重新上播。

    切到一个已经不存在的 id（比如刚被删的小类）是**可预期的用户操作**，
    必须返回 `{ok:false}` 让界面提示，不能抛出去变成 HTTP 500。

    实现在 console/services/prompt_mutation_service；live_program 与 probe
    仍按调用时解析，外部 monkeypatch 与拆分前一致。
    """
    from live_program import live_program_set

    return prompt_mutation_service.prompt_program_switch(
        body, set_fn=live_program_set, probe_fn=prompt_probe_hash, log=log
    )


def activity_list_view(_body=None):
    """活动记录（直播间页「活动记录」卡）。只读。

    **当前对象是小类的分支**，所以这里只返回「当前小类」的东西：
      `options`  该小类的候选对象 = 小类配置的 subjects ∪ 该小类下活动记录的关键词
      `items`    该小类下的活动记录（别的小类的不混进来）
      `activity_current`  只有 program_id 等于当前小类才算，否则是切换前的脏值

    `lib` 仍然全量返回（大类 / 小类两个下拉要填）。
    归属、去重与来源拼装已迁到 prompt_view_service；live_program / rag 仍按
    调用时延迟导入并注入。
    """
    from live_program import live_program_current, live_program_lib
    from rag.rag_activity import rag_activity_current, rag_activity_list

    return prompt_view_service.activity_list_view(
        current_fn=live_program_current,
        list_fn=rag_activity_list,
        activity_current_fn=rag_activity_current,
        lib_fn=live_program_lib,
    )


def activity_option_add(body):
    """给**指定小类**加一个候选对象（默认当前小类），写 live_program_lib。

    `sub` 由前端显式传下拉里选中的小类：对象是小类的分支，加错小类等于加到别的局里。
    不依赖「后端 current 恰好等于前端下拉」——两者一旦不同步就会加错（实测踩过）。

    实现在 console/services/prompt_mutation_service；live_program 仍按调用时延迟导入。
    """
    from live_program import live_program_current, live_program_subject_option_add

    return prompt_mutation_service.activity_option_add(
        body,
        current_fn=live_program_current,
        add_fn=live_program_subject_option_add,
        log=log,
    )


def activity_option_delete(body):
    """从**指定小类**（默认当前小类）里删一个对象。

    两件事一起做，缺一不可：
      1) 从该小类的 `subjects` 配置里删（否则下拉还在）
      2) **把该小类从这条活动记录的来源里摘掉**（否则下次刷新它又从活动记录冒回来）
    注意是「摘来源」不是「删记录」：同一个作品既玩过也看过时是一条记忆带两个来源，
    在恐怖游戏里删掉它，不该连带把恐怖视频那条来源也删掉。来源摘空了才整条归档。

    实现在 console/services/prompt_mutation_service；rag 仍在摘来源时延迟导入，
    导入失败与旧实现一样落在 try 内、只记日志、不影响删除。
    """
    from live_program import live_program_current, live_program_subject_option_remove

    def _remove_source(name, sid):
        from rag.rag_activity import rag_activity_remove_source

        return rag_activity_remove_source(name, sid)

    return prompt_mutation_service.activity_option_delete(
        body,
        current_fn=live_program_current,
        remove_fn=live_program_subject_option_remove,
        remove_source_fn=_remove_source,
        log=log,
    )


def activity_set_subject(body):
    """设「当前对象」（这一局在玩/看在聊什么）。只写 live_program state，不动企划。

    对象类型（game/video/topic）不从这里传——它由当前小类的大类推断，
    操作者只需要选对象，不需要回答「这是游戏还是视频」。

    实现在 console/services/prompt_mutation_service；live_program 仍按调用时延迟导入。
    """
    from live_program import live_program_set_subject

    return prompt_mutation_service.activity_set_subject(
        body, set_subject_fn=live_program_set_subject, log=log
    )


def program_sub_add(body):
    """新增一个小类（写 live_program_lib）。id 用「大类.s+标签哈希」，避免中文进 id。

    实现在 console/services/prompt_mutation_service；live_program 仍按调用时延迟导入。
    """
    from live_program import live_program_lib, live_program_write

    return prompt_mutation_service.program_sub_add(
        body, lib_fn=live_program_lib, write_fn=live_program_write, log=log
    )


def program_sub_delete(body):
    """删一个小类。**正在用的也能删**——删完自动切到同大类剩下的另一个。

    以前的写法是「正在上播就拒绝」，但「切到即使用」，等于某些小类永远删不掉
    （用户实测遇到）。正确行为是删掉后自动落到同类下一个，而不是拦住不让删。

    唯一的硬约束是「每个大类至少留一个小类"：删到 0 个就没得切，对象也无处挂。
    这时提示先加一个再删。

    实现在 console/services/prompt_mutation_service；rag 归档仍延迟导入，
    导入 / 归档失败与旧实现一样落在 try 内、只记日志、不影响删除。
    """
    from live_program import (
        live_program_lib,
        live_program_set,
        live_program_state,
        live_program_write,
    )

    def _archive(sid):
        from rag.rag_activity import rag_activity_archive_program

        return rag_activity_archive_program(sid)

    return prompt_mutation_service.program_sub_delete(
        body,
        lib_fn=live_program_lib,
        write_fn=live_program_write,
        state_fn=live_program_state,
        set_fn=live_program_set,
        archive_fn=_archive,
        log=log,
    )


def prompt_bundle_view(_body=None):
    """出包状态：本场用哪个包、有哪些包、原件漂移了没有。

    只读。出包与回归都要走脚本 —— 回归要跑 12 次生成，
    放进界面点一下就卡十几秒，还会让人不知道它在干什么。
    裁剪与拼装已迁到 prompt_view_service；prompt_stack 仍按调用时延迟导入并注入。
    """
    from prompt_stack.prompt_bundle import (
        prompt_bundle_active,
        prompt_bundle_drift,
        prompt_bundle_list,
        prompt_bundle_state,
    )

    return prompt_view_service.prompt_bundle_view(
        active_fn=prompt_bundle_active,
        state_fn=prompt_bundle_state,
        list_fn=prompt_bundle_list,
        drift_fn=prompt_bundle_drift,
    )


def prompt_bundle_build_view(body):
    """出包（不回归）。出完是「未验包」，不能上线。

    实现在 console/services/prompt_mutation_service；prompt_stack 仍按调用时延迟导入。
    """
    from prompt_stack.prompt_bundle import prompt_bundle_build

    return prompt_mutation_service.prompt_bundle_build_view(
        body, build_fn=prompt_bundle_build, log=log
    )


def prompt_bundle_activate_view(body):
    """上线某个已验包。没验过的会被拒绝（通行证由 prompt_bundle_activate 校验）。

    实现在 console/services/prompt_mutation_service；panel 只转发与记日志，
    测试用假函数替换 activate_fn，**不会**触发真实包上线。
    """
    from prompt_stack.prompt_bundle import prompt_bundle_activate

    return prompt_mutation_service.prompt_bundle_activate_view(
        body, activate_fn=prompt_bundle_activate, log=log
    )


# ---------------------------------------------------------------- 线上 Pack（三期）
#
# 出包 / 上播 / 下线 / 删除与开播 / 停播的编排已迁到
# console/services/pack_broadcast_service.py。这里只保留同名同签名薄包装：
# prompt_stack、apply_conf、port_open、start_server、stop_server、
# live_bridge_start/stop、llm_warm、model_layer_digests、persona_for_bundle、
# voice_file、model_vram_info、live_profile_models、is_proto、list_voices、
# persona_lib、INDEX_BLEND、VRAM_TOTAL_GB、TTS_RESERVE_GB、threading.Thread、log
# 都按调用时从本命名空间取，外部 monkeypatch 与拆分前完全一致。
# 服务不 import panel / panel_events，也不顶层 import prompt_stack。


def pack_view(_body=None):
    """线上 Pack 列表：谁能上播、现在播的是谁、原件漂没漂。**只读**。"""
    from prompt_stack.prompt_bundle import (
        prompt_bundle_active,
        prompt_bundle_drift,
        prompt_bundle_list,
        prompt_bundle_state,
    )
    from prompt_stack.prompt_turn import prompt_conf_read

    return pack_broadcast_service.pack_view(
        active_fn=prompt_bundle_active,
        drift_fn=prompt_bundle_drift,
        list_fn=prompt_bundle_list,
        state_fn=prompt_bundle_state,
        conf_read_fn=prompt_conf_read,
        persona_lib_fn=persona_lib,
        model_vram_info_fn=model_vram_info,
        live_profile_models_fn=live_profile_models,
        is_proto_fn=is_proto,
        list_voices_fn=list_voices,
        index_blend=INDEX_BLEND,
        vram_total_gb=VRAM_TOTAL_GB,
        tts_reserve_gb=TTS_RESERVE_GB,
    )


def pack_build_view(body):
    """出 Pack：角色存档（正文/名字/形象/会话标识/温度/长度）+ 模型 + 音色 → 包（未验）。

    温度、回答长度、会话标识都跟角色存档走，出包表单不再手填这三样 ——
    用户只选「角色存档 / 模型 / 音色」三样。
    """
    from prompt_stack.prompt_bundle import prompt_bundle_build
    from prompt_stack.prompt_compose import prompt_short_hash
    from prompt_stack.prompt_turn import NUM_PREDICT

    return pack_broadcast_service.pack_build_view(
        body,
        persona_for_bundle_fn=persona_for_bundle,
        voice_file_fn=voice_file,
        index_blend=INDEX_BLEND,
        is_proto_fn=is_proto,
        model_layer_digests_fn=model_layer_digests,
        bundle_build_fn=prompt_bundle_build,
        prompt_short_hash_fn=prompt_short_hash,
        num_predict_default=NUM_PREDICT,
        model_vram_info_fn=model_vram_info,
        log=log,
    )


def pack_go_on_air(body):
    """上播：**唯一输入是 Pack**。不读角色存档、不读音色池、不读 conf 当来源。"""
    log("live.pack.on_air")
    from prompt_stack.prompt_bundle import (
        PromptBundleError,
        pack_conf_payload,
        prompt_bundle_activate,
        prompt_bundle_load,
        prompt_bundle_state,
    )

    return pack_broadcast_service.pack_go_on_air(
        body,
        bundle_error=PromptBundleError,
        bundle_load=prompt_bundle_load,
        pack_conf_payload=pack_conf_payload,
        bundle_activate=prompt_bundle_activate,
        bundle_state=prompt_bundle_state,
        model_layer_digests=model_layer_digests,
        apply_conf=apply_conf,
        port_open=port_open,
        stop_server=stop_server,
        start_server=start_server,
        log=log,
    )


def pack_delete(body):
    """删一个 Pack：真删文件和没人再引用的音色副本，不碰 conf、不停服务。

    唯一拒的是**生效包**（由 `prompt_bundle_delete` 判）：删了它线上会静默退回读原件，
    比报错难查得多。直播中删「别的包」放行 —— 桥已经把配置读进内存，不受影响。
    """
    from prompt_stack.prompt_bundle import PromptBundleError, prompt_bundle_delete

    return pack_broadcast_service.pack_delete(
        body,
        bundle_error=PromptBundleError,
        bundle_delete=prompt_bundle_delete,
        log=log,
    )


def pack_off_air(_body=None):
    """下线：停主服务，生效包和配置都不动。"""
    from prompt_stack.prompt_bundle import prompt_bundle_state

    return pack_broadcast_service.pack_off_air(
        bundle_state=prompt_bundle_state,
        port_open=port_open,
        stop_server=stop_server,
        log=log,
    )


def broadcast_start(body):
    """开播 = 上播 + 起弹幕桥。面板上唯一会「放观众进来」的动作。

    这里的严格度全在 `pack_go_on_air()` 里（通行证/包指纹/音色指纹/模型权重），
    本函数只负责编排与**分阶段报错**：配置写没写、服务起没起、桥起没起是三件事，
    混成一句「开播失败」会让人不知道该修哪。
    """
    log("live.on_air.start")
    from prompt_stack.prompt_bundle import prompt_bundle_state

    return pack_broadcast_service.broadcast_start(
        body,
        bundle_state=prompt_bundle_state,
        go_on_air=pack_go_on_air,
        port_open=port_open,
        start_server=start_server,
        bridge_start=live_bridge_start,
        warm_fn=_llm_warm_and_log,
        thread_factory=threading.Thread,
        log=log,
    )


def _llm_warm_and_log():
    """开播后的后台预热。失败只记日志：它只是省时间，不参与能不能播。"""
    return pack_broadcast_service.llm_warm_and_log(warm=llm_warm, log=log)


def broadcast_stop(_body=None):
    """停播 = 只停弹幕桥。主服务、配置、生效包都不动。"""
    return pack_broadcast_service.broadcast_stop(
        _body, bridge_stop=live_bridge_stop, log=log
    )


# ---------------------------------------------------------------- HTTP 服务

MIME = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".png": "image/png",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
}


# ---------- 业务处理（模块级：Handler 只管收发，这里只管逻辑）


def save_conf(body):
    """通用保存门：必须带 __kind，只放行该页签作用域内的键。

    __kind 混在扁平 payload 里（而不是包一层 {kind, values}）是为了不改所有
    data-k 收集逻辑 —— collect() 出来的就是 {配置键: 值}，塞一个 __kind 而已。
    逻辑已迁到 http_business_service；check_scope / apply_conf 按调用时注入，
    保留 panel.check_scope / panel.apply_conf 的替换点。
    """
    return http_business_service.save_conf(
        body, check_scope=check_scope, apply_conf=apply_conf
    )


def save_chara(body):
    """「保存角色基本信息」= 把这一页的六样覆盖保存进下拉选中的角色存档。

    2026-10-21 起本页**不再写 conf.yaml**：线上组合（模型 / 人设 / 音色）的唯一出口
    是直播间页的「上播」。这里只写 persona_lib.json —— 哪怕覆盖的正是正在直播的
    那份存档，conf 里的旧值也不动，要生效得回直播间页重新上播。
    模型不在这六样里：v7 起存档不记模型，前端就算还带上来也会被忽略。
    逻辑已迁到 http_business_service，persona_save 按调用时注入。
    """
    return http_business_service.save_chara(body, persona_save=persona_save)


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
    逻辑已迁到 http_business_service，train_sync 按调用时注入。
    """
    return http_business_service.train_overwrite(body, train_sync=train_sync)


def save_bridge_conf(body):
    """保存弹幕桥配置；存盘不等于生效，还跑着的桥要重启才读新值。

    逻辑已迁到 http_business_service；写入、状态与 Ctl 都按调用时注入。
    """
    return http_business_service.save_bridge_conf(
        body,
        live_bridge_write=live_bridge_write,
        live_bridge_status=live_bridge_status,
        ctl=Ctl,
    )


def task_route(body):
    """只剩「终止当前任务」。

    2026-10-21：原来的 gen_data / clean_data / train / merge / gguf 五个分支是第二套
    训练入口，前端早就只发 stop（真正的流水线在 trian_lora_go 里一步步串起来），
    留着等于两条路各写一遍参数、谁也不知道哪条在跑，故删。
    逻辑已迁到 http_business_service；TASK 容器与忙闲判定按调用时注入。
    """
    return http_business_service.task_route(
        body, task_busy=task_busy, task_state=TASK, kill_tree=kill_tree
    )


def state_all():
    """全量状态快照。逻辑已迁到 http_business_service。

    依赖项逐个按调用时注入，保持 panel.* 的 monkeypatch 替换点不变。
    """
    return http_business_service.state_all(
        state_conf=state_conf,
        parse_modelfile=parse_modelfile,
        live_bridge_parse=live_bridge_parse,
        ollama_status=ollama_status,
        train_base_list=train_base_list,
        hf_base=HF_BASE,
        base_tag=base_tag,
        modelfile_path=modelfile_path,
        gguf_dir=GGUF_DIR,
        latest_adapter=latest_adapter,
        train_dir=TRAIN_DIR,
        dataset_clean=DATASET_CLEAN,
        conf_scopes=CONF_SCOPES,
        persona_list=persona_list,
        train_list=train_list,
        train_default=train_default,
        live2d_dir=LIVE2D_DIR,
        bridge_fields=BRIDGE_FIELDS,
        param_meta=PARAM_META,
        num_params=NUM_PARAMS,
        proto_flags=proto_flags,
        model_meta_read=model_meta_read,
        seeds_list=seeds_list,
        quant_tags=QUANT_TAGS,
        server_status=server_status,
        live_bridge_status=live_bridge_status,
        desk_status=desk_status,
        task_status=task_status,
        index_status=index_status,
        corpus_status=corpus_status,
        source_summary=source_summary,
        source_label=SOURCE_LABEL,
        source_hint=SOURCE_HINT,
        source_kinds=SOURCE_KINDS,
        emo_names=EMO_NAMES,
        conf_path=CONF,
        bridge_py=BRIDGE_PY,
        adapter_dir=ADAPTER_DIR,
    )


def selftest_all():
    """自检：只做解析与端口探测，不启动任何服务。逻辑已迁到 http_business_service。"""
    return http_business_service.selftest_all(
        parse_modelfile=parse_modelfile,
        live_bridge_parse=live_bridge_parse,
        port_open=port_open,
    )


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
        return f.read(), (
            "audio/wav" if path.lower().endswith(".wav") else "audio/mpeg"
        )


# ---- 下面这些是「差一点参数」的适配，让路由表里保持同一个形状
# 打开页面 / 目录 / 定位文件与音色池、模型、Ollama 动作的实现在
# console/services/{shell_open_service,runtime_action_service}.py。
# 这里只保留同名薄包装：webbrowser / os / subprocess、状态查询、目录解析、
# 音色解析、_PACK_CACHE、state_conf、rebuild_model、stop/start_ollama
# 都按调用时从本命名空间取，外部 monkeypatch 与迁移前一致。服务不 import
# panel / panel_events。
def open_server_page(_body=None):
    return shell_open_service.open_server_page(browser=webbrowser)


def open_corpus_dir(_body=None):
    return shell_open_service.open_corpus_dir(
        status=corpus_status, fallback_dir=CORPUS_DIR, os_module=os, browser=webbrowser
    )


def source_open(body):
    """在资源管理器里打开某个素材源的目录（三个源都用这一个入口）。"""
    return shell_open_service.open_source_dir(
        body, dir_for=source_dir, os_module=os, browser=webbrowser
    )


def reveal_voice(body):
    """在资源管理器里定位这个音色文件（混合音色在 voices 根、素材库在原包目录）；
    拿不到具体文件时才退回 voices 根目录。"""
    return shell_open_service.reveal_voice(
        body,
        voice_file=voice_file,
        fallback_dir=INDEX_VOICES,
        os_module=os,
        popen=subprocess.Popen,
    )


def refresh_voice_pool(_body=None):
    """手动刷新音色池（素材库那 1000+ 文件走 60 秒缓存，往目录里丢新文件后点这个）。"""
    return runtime_action_service.refresh_voice_pool(
        reset_cache=_pack_cache_reset, list_voices=list_voices
    )


def _pack_cache_reset():
    return runtime_action_service.pack_cache_reset(_PACK_CACHE)


def rebuild_active_model(_body=None):
    return runtime_action_service.rebuild_active_model(
        state_conf=state_conf, rebuild_model=rebuild_model
    )


def restart_ollama(_body=None):
    return runtime_action_service.restart_ollama(stop=stop_ollama, start=start_ollama)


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
LIVE_PROFILE_STATE = os.path.join(
    ROOT, "live_profile_state.json"
)  # {"on_air": id, "ever": [id]}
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
    "model": "weight",  # 权重本体：变了就是另一个模型
    "params": "params",  # top_p 这类参数包：重建 Modelfile 会变，权重没动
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


# 模型指纹 / 显存估算与人设、音色、模型、提示词包快照已迁到
# console/services/live_profile_query_service.py。下面这些同名薄包装在调用时
# 从本命名空间取依赖，外部 monkeypatch 与拆分前一致；服务不 import panel /
# panel_events，也不顶层 import prompt_stack。


def model_weight_bytes(name):
    """模型权重那一层的字节数；读不到返回 0（不是错误，只说明算不出体积）。"""
    return live_profile_query_service.model_weight_bytes(
        name, digests_fn=model_layer_digests, blob_dirs=OLLAMA_BLOB_DIRS
    )


def model_vram_info(name):
    """这个模型跟 IndexTTS 能不能共存。`fits=False` 只表示「一起跑大概率 OOM」。"""
    return live_profile_query_service.model_vram_info(
        name,
        weight_bytes_fn=model_weight_bytes,
        vram_total_gb=VRAM_TOTAL_GB,
        tts_reserve_gb=TTS_RESERVE_GB,
    )


def model_layer_digests(name):
    """读 Ollama 清单，返回各层的 sha256；读不到返回 {}。

    为什么按层而不是整个模型的 digest：调一次参数包、重建一次 Modelfile，整个模型的
    digest 就变了，但权重一个字节没动。拿整体去比会把「重新打了个包」误判成「换了个人」，
    那种误判一多，人就会开始无视这个提示。所以只认 weight 那一层。
    """
    return live_profile_query_service.model_layer_digests(
        name, manifest_dirs=OLLAMA_MANIFEST_DIRS, layer_kinds=MODEL_LAYER_KINDS, log=log
    )


def live_profile_persona_snapshot(name):
    """角色存档 → 快照。**只取「谁」，不取「怎么说话」**。

    人设正文的唯一权威是提示词包（`prompt_bundle.static.persona`）。
    以前这里存了整段正文，于是同一条链上出现四份副本（角色存档 → 直播档案 → conf → 包），
    改哪份都可能不生效。现在这里只留展示与写 conf 需要的三个字段：
    角色名、称呼、形象 —— 再加上 temperature 这类采样参数。
    """
    return live_profile_query_service.live_profile_persona_snapshot(
        name, persona_find=_persona_find, num_params=_num_params
    )


def persona_for_bundle(preferred=""):
    """出包时要冻的那份人设：优先用上播档案引用的角色存档，其次唯一那份。

    返回 {"name", "text"}；取不到就抛 ValueError —— 出包没人设等于冻了个空身份。
    """
    return live_profile_query_service.persona_for_bundle(
        preferred,
        onair_fn=live_profile_onair,
        lib_fn=live_profile_lib,
        persona_lib_fn=persona_lib,
        persona_find=_persona_find,
        num_params=_num_params,
        join_persona=join_persona,
    )


def live_profile_voice_snapshot(ref):
    """音色 → 快照。只收 voices\\blend\\ 里的混合音色。

    原件（上传的原声、素材库音频）在线上是播不出来的 —— 存进档案等于给了一个
    永远上不了场的音色。判定用「文件在哪个目录」，不是名字前缀（踩过这个坑）。
    """
    return live_profile_query_service.live_profile_voice_snapshot(
        ref, voice_file=voice_file, voice_emo=voice_emo, index_blend=INDEX_BLEND
    )


def live_profile_model_snapshot(name):
    """模型 → 快照：名字 + 分层指纹 + 出处。

    名字是标签，指纹才是内容：重训一次、同名覆盖，名字不变而权重全换。
    没有指纹这一层，「人设不随便变」就只是口号。
    """
    return live_profile_query_service.live_profile_model_snapshot(
        name,
        ollama_models=ollama_models,
        layer_digests=model_layer_digests,
        model_meta_read=model_meta_read,
    )


# 档案库 / 上播状态的读写与列表投影已迁到
# console/services/live_profile_store_service.py；路径、JSON 读写、id 正则与
# 聊天历史目录都按调用时注入，外部 monkeypatch 与拆分前一致。


def live_profile_lib():
    return live_profile_store_service.live_profile_lib(
        LIVE_PROFILE_LIB, read_json=_read_json
    )


def live_profile_write(lib):
    return live_profile_store_service.live_profile_write(
        LIVE_PROFILE_LIB, lib, write_json=_write_json
    )


def live_profile_state():
    """上播状态：{"on_air": 档案 id, "ever": [上播过的 id...]}。

    为什么不把这些写进档案记录：档案内容是冻结的，连一个状态位都不该动 ——
    否则「上播一次，档案多了一个字节」，冻结就成了空话。状态是运行时的事，全放这里。
    """
    return live_profile_store_service.live_profile_state(LIVE_PROFILE_STATE)


def live_profile_set_state(onair, ever=None):
    """记一次上播状态。ever 只增不减：草稿与「播过」的区别全靠它。"""
    return live_profile_store_service.live_profile_set_state(
        LIVE_PROFILE_STATE,
        onair,
        ever,
        read_state=live_profile_state,
        write_json=_write_json,
    )


def live_profile_onair():
    """当前上播的档案 id；没有就是空串。"""
    return live_profile_store_service.live_profile_onair(live_profile_state)


def live_profile_list():
    return live_profile_store_service.live_profile_list(
        read_state=live_profile_state, read_lib=live_profile_lib
    )


def live_profile_check_id(pid, lib):
    """id 能不能用。返回空串 = 通过，否则是给用户看的原因。"""
    return live_profile_store_service.live_profile_check_id(
        pid, lib, id_re=LIVE_PROFILE_ID_RE, chat_history=CHAT_HISTORY
    )


def live_profile_bundle_snapshot():
    """当前**已验**的提示词包 → 存档里那一栏。

    没通过回归的包不绑：绑了也上不了播，只会让人以为绑好了。
    只存 id + 指纹 + 两个层的哈希，不存正文 —— 正文在包里，存一份就是两份权威。
    """
    from prompt_stack.prompt_bundle import prompt_bundle_active
    from prompt_stack.prompt_compose import prompt_short_hash

    return live_profile_query_service.live_profile_bundle_snapshot(
        active_fn=prompt_bundle_active, short_hash_fn=prompt_short_hash
    )


def live_profile_bundle_check(it):
    """上播前核对：档案绑的包能不能用、跟档案的模型对不对得上。

    返回 (bundle, error, warnings)。有 error 就不许上播 —— 这一条挡的是
    「测的那一份」和「播的那一份」不是同一个东西，而这正是出包分发存在的理由。
    """
    from prompt_stack.prompt_bundle import PromptBundleError, prompt_bundle_load

    return live_profile_query_service.live_profile_bundle_check(
        it, bundle_error=PromptBundleError, bundle_load=prompt_bundle_load
    )


def live_profile_build(pid, label, note, persona, model, voice):
    """按四个选择生成一份快照记录。这里是唯一会拼记录的地方。"""
    return live_profile_lifecycle_service.live_profile_build(
        pid,
        label,
        note,
        persona,
        model,
        voice,
        persona_snapshot=live_profile_persona_snapshot,
        voice_snapshot=live_profile_voice_snapshot,
        model_snapshot=live_profile_model_snapshot,
        bundle_snapshot=live_profile_bundle_snapshot,
    )


def live_profile_create(body):
    body = body if isinstance(body, dict) else {}
    return live_profile_lifecycle_service.live_profile_create(
        body,
        lib_fn=live_profile_lib,
        check_id=live_profile_check_id,
        build=live_profile_build,
        write_lib=live_profile_write,
        log=log,
    )


def live_profile_fork(body):
    """复制一份 = 用原档案预填，生成一份**全新**档案。

    原档案一个字节都不动；新档案从「草稿」开始（has_been_on_air=False），
    所以复制出来的东西出了事可以随便删，不会牵连正在播的那份。
    """
    return live_profile_lifecycle_service.live_profile_fork(
        body,
        lib_fn=live_profile_lib,
        check_id=live_profile_check_id,
        build=live_profile_build,
        write_lib=live_profile_write,
        log=log,
    )


def live_profile_delete(body):
    """删除 = 归档。档案记录 + 它的聊天历史一起搬进归档目录，界面上消失、硬盘上还在。

    真删不提供入口：要彻底清掉自己去归档目录手删。这条是有意的 —— 档案里装着
    「这个人是怎么说话的」，误删一次就没法复原，而多留几 MB 的代价基本为零。
    """
    return live_profile_lifecycle_service.live_profile_delete(
        body,
        lib_fn=live_profile_lib,
        onair=live_profile_onair,
        write_lib=live_profile_write,
        write_json=_write_json,
        archive_dir=LIVE_PROFILE_ARCHIVE,
        chat_history=CHAT_HISTORY,
        log=log,
    )


def live_profile_payload(it, bundle):
    """把一份快照翻成「要写进 conf 的整组键值」。不落盘，先算完 —— 有拦截就一条都别写。

    人设正文从**包**里取（线上真正在用的那份），档案只提供角色名/称呼/形象。
    返回 (payload, warnings)。warnings 是「放行但要说一句」的事，拦截直接抛 ValueError。
    """
    return live_profile_lifecycle_service.live_profile_payload(
        it,
        bundle,
        layer_digests=model_layer_digests,
        index_blend=INDEX_BLEND,
        emo_conf=emo_conf,
    )


def live_profile_go_on_air(body):
    """【已退役 2026-11-12】直播档案不再是上播入口。

    上播现在只认「线上 Pack」：`pack_go_on_air()`。留着这条路等于又开一个
    写 conf 的入口，Pack 就封不住人。这里只回一句话指路，不做任何写操作。
    """
    return live_profile_lifecycle_service.live_profile_go_on_air(body)


def live_profile_off_air(_body=None):
    """下线：只停主服务，**不动 conf**。

    不动配置是有意的：下次启动还是这套，不会因为「下线了」而变成半截状态。
    要让线上换人，只能上播另一份档案。
    """
    return live_profile_lifecycle_service.live_profile_off_air(
        _body,
        onair=live_profile_onair,
        port_open=port_open,
        stop_server=stop_server,
        read_state=live_profile_state,
        set_state=live_profile_set_state,
        log=log,
    )


def live_profile_models():
    """建档案能选的模型：直接扫清单目录，**不问 Ollama**。

    /api/tags 在 Ollama 没开时要等到超时（本机实测 0.5 秒，因为端口是静默丢弃不是拒绝），
    而这只是一张「能选哪些模型」的下拉。清单目录才是真实库存，扫一遍几毫秒。
    """
    return live_profile_lifecycle_service.live_profile_models(
        manifest_dirs=OLLAMA_MANIFEST_DIRS
    )


def live_profile_bind_bundle(body):
    """把**当前验过的包**绑到某份档案上（旧档案迁移用）。

    为什么要有这一步：出包分发是后加的，之前的档案里没有 `prompt_bundle`；
    没有它上播会被拒（正确，但会让人卡住）。这里给一条明确的迁移路径，
    而不是让上播「找不到包就随便用一个」。
    """
    return live_profile_lifecycle_service.live_profile_bind_bundle(
        body,
        lib_fn=live_profile_lib,
        bundle_snapshot=live_profile_bundle_snapshot,
        write_lib=live_profile_write,
        log=log,
    )


def live_profile_view(_body=None):
    from prompt_stack.prompt_bundle import prompt_bundle_list, prompt_bundle_state

    return live_profile_lifecycle_service.live_profile_view(
        _body,
        list_fn=live_profile_list,
        onair_fn=live_profile_onair,
        models_fn=live_profile_models,
        archive_dir=LIVE_PROFILE_ARCHIVE,
        chat_dir=CHAT_HISTORY,
        bundle_list=prompt_bundle_list,
        bundle_state=prompt_bundle_state,
    )


# ---- GET 侧
def logs_since(q):
    """日志增量。逻辑已迁到 http_query_service，LOG / LOG_LOCK 按调用时注入。"""
    return http_query_service.logs_since(q, log=LOG, lock=LOG_LOCK)


# ---- 轮次快照：列表 / 详情 / 标记
#
# 列表只回摘要（一屏 50 条带上完整 prompt 会把页面拖死），完整内容点开某一条再取。
# 标记不改原文件（jsonl 只增不改），单独写 marks.jsonl，读时 join。
# 过滤、限流与返回结构已迁到 http_query_service；panel_events 按调用时注入。


def turns_recent(q):
    return http_query_service.turns_recent(
        q,
        turn_recent=panel_events.panel_events_turn_recent,
        symptoms=panel_events.TURN_SYMPTOMS,
    )


def turn_detail(q):
    return http_query_service.turn_detail(
        q, turn_get=panel_events.panel_events_turn_get
    )


def turn_mark(body):
    return http_query_service.turn_mark(
        body, turn_mark_fn=panel_events.panel_events_turn_mark
    )


# ---- 返回二进制的两个（不 json 化，返回 None 表示 404）
def voice_ref_bytes(q):
    return http_query_service.voice_ref_bytes(
        q, voice_file=voice_file, audio_bytes=_audio_bytes
    )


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
    "/api/persona/delete": lambda b: persona_delete(
        b.get("name"), bool(b.get("force"))
    ),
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
        (q.get("persona") or [""])[0],
    ),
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
                    return self._send(
                        500, "panel.html 缺失", "text/plain; charset=utf-8"
                    )
                return self._send(200, read_text(HTML), MIME[".html"])
            except Exception as e:
                log_block(traceback.format_exc(), "error")
                return self._send(
                    500, f"{type(e).__name__}: {e}", "text/plain; charset=utf-8"
                )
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
            return self._json(
                {
                    "ok": False,
                    "msg": f"{type(e).__name__}: {e}",
                    "trace_id": getattr(sp, "trace_id", None),
                },
                500,
            )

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
            if u.path == "/api/save":
                # Request validation or I/O errors may include submitted input.
                message = f"保存配置失败（{type(e).__name__}）"
                log_block(message, "error")
            else:
                log_block(traceback.format_exc(), "error")
                message = f"{type(e).__name__}: {e}"
            return self._json(
                {
                    "ok": False,
                    "msg": message,
                    "trace_id": getattr(sp, "trace_id", None),
                },
                500,
            )


def main():
    global PANEL_PORT
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=12394)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    if a.port:
        PANEL_PORT = a.port

    if port_open(PANEL_PORT):
        print(
            f"端口 {PANEL_PORT} 已被占用，控制台可能已经在运行：http://localhost:{PANEL_PORT}"
        )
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

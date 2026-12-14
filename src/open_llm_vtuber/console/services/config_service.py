"""conf.yaml 的读取、按行写回与保存白名单。

从 panel.py 的配置域抽出，刻意不依赖 panel / panel_events：
- 路径、read_text、atomic_write、埋点回调都由调用方注入；
- 本模块只负责 YAML 文本的定位、格式化与写入，不启动服务、不读真实日志。

关键行为（与旧 panel 逐字一致，勿改）：
- **不做 YAML round-trip**。ruamel / PyYAML 整份 dump 会把 True 变 true、
  null 变空、注释重排；这里按行定位，只替换目标值，其它字节约一个都不动。
- 空 payload 直接返回 0；未知键、空值、NaN/无穷一律抛 ValueError。
- INT_FIELDS 里的项转 int；BLOCK_FIELDS 里的字符串按块文本写回。
"""

import json
import math
import re

import yaml  # PyYAML：只用来读取


def load_conf(conf_path):
    with open(conf_path, "r", encoding="utf-8") as f:
        try:
            return yaml.safe_load(f) or {}
        except yaml.YAMLError as e:
            # Parser snippets include the original line, which may be a credential.
            mark = getattr(e, "problem_mark", None)
            location = f"，第 {mark.line + 1} 行第 {mark.column + 1} 列" if mark else ""
            raise ValueError(
                f"conf.yaml 解析失败（{type(e).__name__}{location}）"
            ) from None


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
    escaped = False
    for idx, ch in enumerate(rest):
        if q:
            if escaped:
                escaped = False
            elif q == '"' and ch == "\\":
                escaped = True
            elif ch == q:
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
        line = lines[j]
        if line.strip():
            if (len(line) - len(line.lstrip())) <= indent:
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


INT_FIELDS = {
    "tts.sid",
    "tts.num_threads",
    "tts.max_num_sentences",
    "llm.keep_alive",
    "index.interval_silence",
    "index.max_tokens",
    "index.timeout",
}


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
WRITE_ONLY_FIELDS = {"live.sessdata"}


def apply_conf(payload, conf_path, *, read_text, atomic_write, emit=None):
    """只改目标行的值，其余字节原样保留。

    read_text / atomic_write / emit 由调用方注入，避免服务层反向依赖
    panel 的实现；emit 为 None 时不发埋点。
    """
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
        raise ValueError(
            "这些项不能为空（清空等于不改，请填回原值）: " + ", ".join(blank)
        )

    lines = read_text(conf_path).split("\n")
    index = {p: (i, ind, raw) for i, p, ind, raw in _scan(lines)}

    edits = []
    for key, val in payload.items():
        if key in WRITE_ONLY_FIELDS and not isinstance(val, str):
            raise ValueError(f"「{key}」必须是字符串")
        path = tuple(CONF_FIELDS[key].split("."))
        if path not in index:
            raise ValueError(f"conf.yaml 里找不到 {CONF_FIELDS[key]}")
        i, ind, raw = index[path]
        # 原来那一行是数字，就别让文字或空串顶上去（会写成 'None' / '' 这种坏值）。
        # 判「原来是数字」而不是维护一张类型表：清单以后增删字段也不用跟着改。
        old_raw = _split_comment(raw)[0].strip()
        if (
            key not in WRITE_ONLY_FIELDS
            and isinstance(val, str)
            and re.fullmatch(r"-?\d+(\.\d+)?", old_raw or "")
        ):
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
    for is_block, i, ind, raw, val, key in sorted(
        edits, key=lambda e: e[1], reverse=True
    ):
        if is_block:
            j = _block_end(lines, i, ind)
            pad = " " * (ind + 2)
            body = [
                (pad + ln) if ln.strip() else ""
                for ln in str(val).rstrip("\n").split("\n")
            ]
            lines[i + 1 : j] = body
        else:
            m = RE_KEY.match(lines[i])
            _, comment = _split_comment(m.group(3))
            # Quoted YAML scalars must not let a credential inject extra lines.
            scalar = (
                json.dumps(val, ensure_ascii=False)
                if key in WRITE_ONLY_FIELDS
                else _fmt_scalar(val, m.group(3))
            )
            lines[i] = f"{m.group(1)}{m.group(2)}: {scalar}{comment}"
        changes[key] = True

    atomic_write(conf_path, "\n".join(lines))
    # 只记录已通过白名单的字段及写入结果，不记录任何值。
    if emit is not None:
        emit("conf", kind="config", changes=changes, count=len(changes)).finish()
    return len(payload)


def state_values(conf):
    """按 CONF_FIELDS 取出扁平值；只写字段只返回是否已配置。"""
    out = {}
    for key, path in CONF_FIELDS.items():
        v = get_path(conf, path)
        if key in WRITE_ONLY_FIELDS:
            out[f"{key}_configured"] = bool(v)
            continue
        if hasattr(v, "tolist"):  # ruamel CommentedSeq
            v = list(v)
        out[key] = v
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
    "preproc": {
        "preproc.remove_special_char",
        "preproc.ignore_brackets",
        "preproc.ignore_parentheses",
        "preproc.ignore_asterisks",
        "preproc.ignore_angle_brackets",
    },
    # 直播间页（2026-11-02 合并了原「弹幕桥」页）：模型提供方卡
    # 两个作用域故意不合并 —— 它们写的地方不同：live 写 conf.yaml，bridge 写 live_bridge.py
    # 顶部常量。作用域名对应的是「存哪」，不是「在哪个页签」，别按页签去合并。
    # llm.model 2026-11-02 从白名单里摘掉了：模型属于直播档案，唯一写入口是「上播」。
    "llm": {
        "llm.provider",
        "llm.keep_alive",
        "llm.faster_first_response",
        "llm.unload_at_exit",
    },
    # 直播间页：B 站直播间（conf.yaml 的 live 段）
    "live": {"live.room_ids", "live.sessdata"},
}


def check_scope(kind, payload):
    """校验这次要写的键是否都属于 kind 这个页签。返回不在范围内的键（空 = 通过）。"""
    allowed = CONF_SCOPES.get(kind)
    if allowed is None:
        raise ValueError(
            f"未知的保存作用域 {kind!r}（可选：{', '.join(sorted(CONF_SCOPES))}）"
        )
    extra = sorted(k for k in payload if k not in allowed)
    if extra:
        raise ValueError(f"「{kind}」页无权修改：{', '.join(extra)}")
    return extra

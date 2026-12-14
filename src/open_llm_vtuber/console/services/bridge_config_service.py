"""弹幕桥 live_bridge.py 顶部常量的解析与写回。

从 panel.py 的 live_bridge 配置域抽出，刻意不依赖 panel / panel_events：
- 文件路径、read_text、atomic_write、常量表与正则都由调用方注入；
- 本模块只负责文本解析与按行替换，不启动/停止桥、不读写 pid、不碰进程。

关键行为（与旧 panel 逐字一致，勿改）：
- 只认 BRIDGE_FIELDS 里的常量；未知常量、非数字值在读时忽略、写时报错；
- 读出来的数值一律 float；写回时 int 型取整（四舍五入），
  float 型整数补 ``.0``、非整数用 ``%g``；
- 写回按行定位，保留缩进、等号两侧空格与行内注释，未涉及的行一个字节不动；
- 敏感词块整段按 Python 字面量解析（能正确处理转义），解析失败才退回正则
  ``"([^"]*)"``；写回用 json.dumps，内容未变则不重排；
- 所有校验在写盘之前完成；异常类型与文案保持原样。
"""

import ast
import json
import re

# 与 panel.BRIDGE_FIELDS 保持一致（顺序即界面顺序，勿改）。
BRIDGE_FIELDS = {
    "MIN_CHAR": {
        "type": int,
        "label": "最短字数",
        "min": 1,
        "max": 20,
        "hint": "少于这个字数忽略（单个“啊”没意义）",
    },
    "MAX_CHAR": {
        "type": int,
        "label": "最长字数",
        "min": 10,
        "max": 200,
        "hint": "超过这个字数忽略，防刷长文",
    },
    "USER_COOLDOWN": {
        "type": float,
        "label": "同用户冷却（秒）",
        "min": 0,
        "max": 120,
        "step": 1,
        "hint": "同一个人的两条弹幕最小间隔",
    },
    "DANMAKU_COOLDOWN": {
        "type": float,
        "label": "两条回复最小间隔（秒）",
        "min": 0,
        "max": 30,
        "step": 0.5,
        "hint": "太短会撞上服务端会话清理竞态，建议 ≥5",
    },
    "WAIT_REPLY_TIMEOUT": {
        "type": float,
        "label": "等回复超时（秒）",
        "min": 5,
        "max": 120,
        "step": 1,
        "hint": "超过这个时间强制解阻塞",
    },
    "QUEUE_MAX": {
        "type": int,
        "label": "排队上限",
        "min": 1,
        "max": 50,
        "hint": "队列满了丢最旧的",
    },
    "DUPLICATE_WINDOW": {
        "type": float,
        "label": "复读检测窗口（秒）",
        "min": 0,
        "max": 300,
        "step": 5,
        "hint": "窗口内相同内容只处理一次",
    },
    "GIFT_MIN_INTERVAL": {
        "type": float,
        "label": "礼物致谢间隔（秒）",
        "min": 0,
        "max": 60,
        "step": 1,
        "hint": "两次礼物致谢的最小间隔",
    },
}

BRIDGE_RE = re.compile(r"^(\s*)([A-Z][A-Z0-9_]*)\s*=\s*(.+?)\s*(#.*)?$")
BRIDGE_SENS_RE = re.compile(
    r"^DEFAULT_SENSITIVE\s*=\s*\[(.*?)^\]", re.DOTALL | re.MULTILINE
)
SENS_WORD_RE = re.compile(r'"([^"]*)"')


def sens_words(block, *, fallback=None):
    """把 DEFAULT_SENSITIVE 的中括号里面那段解析成词列表。

    写入走 json.dumps、读取以前用正则 ``"([^"]*)"`` 截引号之间的内容 ——
    两边不是同一套规则，遇到转义就断：``a"b`` 读回来只剩 ``a\\``，
    带反斜杠的词每存一次多一个反斜杠。块本身就是合法的 Python 列表，
    所以整段按字面量解析，解析不了才退回旧正则（保底读得到东西）。

    ``fallback`` 可注入替换正则，缺省用模块级 ``SENS_WORD_RE``。
    """
    if not block:
        return []
    try:
        got = ast.literal_eval("[" + block + "]")
    except (ValueError, SyntaxError):
        pattern = SENS_WORD_RE if fallback is None else fallback
        return pattern.findall(block)
    return [str(x) for x in got if isinstance(x, str)]


def parse_text(txt, *, fields=None, line_re=None, sens_re=None, sens_words_fn=None):
    """把整段 live_bridge.py 文本解析成面板契约字典。

    ``fields`` / ``line_re`` / ``sens_re`` / ``sens_words_fn`` 缺省用模块级
    同名对象（调用时读取）；panel 会注入自身命名空间里的对象，使外部
    monkeypatch 仍然生效。
    """
    field_specs = BRIDGE_FIELDS if fields is None else fields
    line_pattern = BRIDGE_RE if line_re is None else line_re
    sens_pattern = BRIDGE_SENS_RE if sens_re is None else sens_re
    words_fn = sens_words if sens_words_fn is None else sens_words_fn

    vals = {}
    for line in txt.splitlines():
        m = line_pattern.match(line)
        if m and m.group(2) in field_specs:
            raw = m.group(3).strip()
            try:
                vals[m.group(2)] = float(raw)
            except ValueError:
                pass
    m = sens_pattern.search(txt)
    words = words_fn(m.group(1) if m else "")
    return {"values": vals, "sensitive": words}


def parse_config(
    bridge_py, *, read_text, fields=None, line_re=None, sens_re=None, sens_words_fn=None
):
    """读一次桥文件并解析；读取实现由调用方注入。"""
    return parse_text(
        read_text(bridge_py),
        fields=fields,
        line_re=line_re,
        sens_re=sens_re,
        sens_words_fn=sens_words_fn,
    )


def write_config(
    values=None,
    sensitive=None,
    *,
    bridge_py,
    read_text,
    write,
    fields=None,
    sens_re=None,
    sens_words_fn=None,
):
    """按行写回桥常量，最后调用一次注入的原子写。

    校验失败先抛 ValueError，不产生任何写盘；``write(path, text)`` 的异常
    原样向上抛。``fields`` / ``sens_re`` / ``sens_words_fn`` 缺省用模块级对象。
    """
    field_specs = BRIDGE_FIELDS if fields is None else fields
    sens_pattern = BRIDGE_SENS_RE if sens_re is None else sens_re
    words_fn = sens_words if sens_words_fn is None else sens_words_fn

    txt = read_text(bridge_py)
    if values:
        for name, val in values.items():
            if name not in field_specs:
                raise ValueError(f"未知常量 {name}")
            spec = field_specs[name]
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
                val = round(num)
            else:
                val = f"{num:g}" if num != int(num) else f"{num:.1f}"
            pat = re.compile(rf"^(\s*{name}\s*=\s*)(.+?)(\s*#.*)?$", re.MULTILINE)

            def repl(m):
                return f"{m.group(1)}{val}{m.group(3) or ''}"

            new, n = pat.subn(repl, txt)
            if n == 0:
                raise ValueError(f"没找到常量 {name}")
            txt = new
    if sensitive is not None:
        items = [w.strip() for w in sensitive if w.strip()]
        m = sens_pattern.search(txt)
        current = words_fn(m.group(1) if m else "")
        if current != items:  # 内容没变就不动，避免无意义的换行重排
            body = "\n".join(
                "    " + json.dumps(w, ensure_ascii=False) + "," for w in items
            )
            block = "DEFAULT_SENSITIVE = [\n" + body + "\n]"
            new, n = sens_pattern.subn(lambda _: block, txt)
            if n == 0:
                raise ValueError("没找到 DEFAULT_SENSITIVE 列表")
            txt = new
    write(bridge_py, txt)

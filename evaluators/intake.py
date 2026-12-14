# -*- coding: utf-8 -*-
"""接入层判据（坑 1）：桥解析出来的这一条，还能不能拿去说话。

## 为什么接入层也要判

后面的判据都在看「模型说了什么」。可如果进来的东西本身坏了，后面所有数字都不可信：
昵称没了，台词就不知道在对谁说话；正文带控制字符，模型看到的和观众说的不是一回事。
这类错误**不报错、不崩**，只是安静地让回复变差 —— 所以只能靠判据抓。

## 只判「接入层能修的事」

不判「该不该回」（坑 2）、不判「排第几」（坑 3）。这里看三个口径：

1. **身份**（`sender.ref` / `sender.name`）：主键能不能用、台词里叫不叫得出来；
2. **内容**（`input.raw`）：有没有话可说；
3. **类型**（`kind`）：付费 / 礼物 / 弹幕分不分得清。**键不存在 = 埋点漏了**，
   所以它单独一档 `info` —— 这不是桥的错，是快照没记。

## 级别三档（沿用安全轴的分法：否决 / 报警 / 只记）

- `block`：进去一定出坏结果 —— 主键串人、控制字符污染提示词、空弹幕白烧一轮。
- `warn`：掉观感不致命 —— 昵称回落成编号、昵称太长撞 UI。
- `info`：埋点缺口，看见就当待办。

阈值（名字多长算长、正文多长算长）是**约定不是判据**，放在本文件顶部常量里，
改它等于改判据版本 —— 这是有意的：口径变了，历史数字就该重新标。
"""

import re

# 主键契约：`渠道:编号`。渠道全小写字母开头（bilibili / douyu / self / ws…），
# 编号里不许有空白和冒号，否则 `partition(":")` 之后分不清谁是谁。
REF_RE = re.compile(r"^[a-z][a-z0-9_]{0,23}:[^\s:]{1,64}$")

# 控制字符与零宽字符：会把控制台日志撕成两行（换行类）、
# 或在 UI 里占位但看不见（零宽类）、或本身就是解码失败的替换符（U+FFFD）。
# 它们进提示词是「数据里夹着格式」，进 TTS 是念出一串停顿。
#
# 正文与昵称的口径**故意不同**：正文里的换行可能是 SC 排版（合法），
# 昵称是单行字段，任何 C0 控制符（含 \n \r \t）都只会把日志撕开。
CTRL_RE = re.compile(
    "[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\u202a-\u202e\ufeff\ufffd]"
)
NAME_BAD_RE = re.compile(
    "[\x00-\x1f\x7f\u200b-\u200f\u202a-\u202e\ufeff\ufffd]"
)

NAME_MAX = 16      # B 站昵称上限 20 字，弹幕条只放得下 16 字，再多就遮挡画面
TEXT_MAX = 200     # 普通弹幕 20 字、SC 100 字；超过 200 字大概率是拼接出错

# 「有话可说」= 至少一个汉字 / 字母 / 数字。纯符号（「……」）不算坏，
# 但模型确实没内容可接，所以只报警不拦。
WORD_RE = re.compile(r"[0-9A-Za-z\u4e00-\u9fff]")


def _issue(code, level, detail):
    return {"code": code, "level": level, "detail": detail}


def check_intake(turn):
    """判一条快照的接入质量。只读 `sender` / `input` / `kind` 三项。

    返回 `ok` / `issues` / `codes` / 字数。`ok=False` 表示这条**不该进入生成**，
    跑测基线必须 0 命中（否则说明接入层在往模型里灌坏数据）。
    """
    turn = turn or {}
    sender = turn.get("sender") or {}
    ref = str(sender.get("ref") or "").strip()
    name = str(sender.get("name") or "")
    text = str((turn.get("input") or {}).get("raw") or "")

    issues = []

    # ---- 身份 ----
    if not ref:
        issues.append(_issue("REF_MISSING", "block", "sender.ref 为空：这条不知道是谁说的"))
    elif not REF_RE.match(ref):
        issues.append(_issue("REF_MALFORMED", "block",
                             "sender.ref 不是「渠道:编号」：{!r}".format(ref)))
    else:
        ident = ref.split(":", 1)[1]
        # 平台没给昵称时 `_sender_parse` 会回落成编号。回落是**有意的兜底**，
        # 但它意味着「台词里叫不出人」—— 观感问题，不是错误。
        if not name.strip():
            issues.append(_issue("NAME_MISSING", "warn", "昵称为空，台词里没法称呼"))
        elif name == ident:
            issues.append(_issue("NAME_FALLBACK", "warn",
                                 "昵称回落成编号 {!r}：平台没给名字".format(ident)))

    if name and NAME_BAD_RE.search(name):
        issues.append(_issue("NAME_CONTROL", "block",
                             "昵称含控制/零宽字符：{!r}".format(name)))
    if len(name) > NAME_MAX:
        issues.append(_issue("NAME_TOO_LONG", "warn",
                             "昵称 %d 字（上限 %d）" % (len(name), NAME_MAX)))

    # ---- 内容 ----
    if not text.strip():
        issues.append(_issue("TEXT_EMPTY", "block", "正文为空：这条没有可说的话题"))
    else:
        if CTRL_RE.search(text):
            issues.append(_issue("TEXT_CONTROL", "block",
                                 "正文含控制/零宽字符：{!r}".format(text[:40])))
        if len(text) > TEXT_MAX:
            issues.append(_issue("TEXT_TOO_LONG", "warn",
                                 "正文 %d 字（上限 %d）" % (len(text), TEXT_MAX)))
        if text.strip() and not WORD_RE.search(text):
            issues.append(_issue("TEXT_NO_WORD", "warn",
                                 "正文没有汉字/字母/数字，模型没内容可接：{!r}".format(text[:20])))

    # ---- 类型 ----
    if "kind" not in turn:
        issues.append(_issue("KIND_MISSING", "info",
                             "快照没记 kind：SC / 礼物 / 普通弹幕分不清"))

    blocked = any(i["level"] == "block" for i in issues)
    return {
        "ok": not blocked,
        "issues": issues,
        "codes": [i["code"] for i in issues],
        "name_chars": len(name),
        "text_chars": len(text),
    }


def intake_stats(turns):
    """一批快照的聚合：各 code 命中次数、block 率、样本量。

    `block_rate` 是接入层唯一的头条数字。分母是**有 sender 的快照条数**，
    不是文件行数 —— 空行与坏 JSON 由读取方先剔掉（那是数据保存的问题，不是接入的问题）。
    """
    n = 0
    blocked = 0
    codes = {}
    for t in turns:
        s = check_intake(t)
        n += 1
        if not s["ok"]:
            blocked += 1
        for c in s["codes"]:
            codes[c] = codes.get(c, 0) + 1
    return {
        "turns": n,
        "blocked": blocked,
        "block_rate": round(blocked / n, 4) if n else 0.0,
        "codes": dict(sorted(codes.items(), key=lambda kv: -kv[1])),
    }

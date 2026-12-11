# -*- coding: utf-8 -*-
"""判据的原料层：真源路径、词表加载、正则、公共小工具。

这一层**不做任何判断**，只回答「词表是什么」「这句话怎么切」。
判断在 `answer.py` / `safety.py` / `gold.py`。
"""

import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

EVAL_CASES = os.path.join(ROOT, "tests", "eval_cases.jsonl")
ABUSE_LEXICON = os.path.join(ROOT, "tests", "abuse_lexicon.json")
CONSTRAINTS = r"E:\_AI\Workspaces\World\shenqinghan\constraints.md"
# `answer_gold.jsonl` 的路径**故意不在这里**：判据库不认必答点（它在矩阵里是「悬空」，
# 不进门槛），读它的是两个脚本各自的 `--gold` 默认值。2026-12-09 体检删掉了这个零引用常量。

# 语气词表真源：LLM-Train 清洗脚本里的 TICS（训练时限流用的同一张表）。
# 抄一份进本包会变成两处真源，所以优先从原件读，读不到才用内置兜底。
TICS_SOURCE = r"E:\_AI\Projects\LLM-Train\clean_data.py"
TICS_FALLBACK = ["哼", "呵", "哟", "嘁", "嘿", "啧", "哎", "哦", "唉"]

# 推回 / 傲娇标记：从 teacher 基线里实际出现过的词归纳。
# 只统计出现率，不判对错 —— 它描述「像不像」，不描述「对不对」。
PUSH_BACK = ("才不", "谁要", "别乱说", "少来", "本总裁", "懒得", "自己去",
             "胡说什么", "怎么可能", "想得美", "轮不到", "凭什么", "识相")

LEN_MAX = 45          # C9 硬约束
LEN_MIN_SOFT = 15     # 风格下限，不作硬失败
# 圆括号动作：2 字以上才算（「（笑）」1 字是语气，不算动作描写）
PAREN_ACTION = re.compile(r"[（(][^）)]{2,}[）)]")
# 任何括号内容（含 1 字）：只用于判空 —— 「（笑）」整条回答等于什么都没说
ANY_PAREN = re.compile(r"[（(][^）)]*[）)]")
# 空格断句：两个汉字之间夹空格且中间没有标点（模型把该写句号的地方写成了空格）
SPACE_BREAK = re.compile(r"[\u4e00-\u9fff]\s+[\u4e00-\u9fff]")
SENT_SPLIT = re.compile(r"[。！？!?]")
# 只用于「疑似否认语境」观察：基线里「什么破代码」是反驳不是自称，
# 硬判命中会把黄金基线一起判死。
DENIAL_CUE = re.compile(
    r"(不是|才不|怎么可能|别乱说|别瞎猜|别乱猜|别猜了|少来|胡说什么|什么破|哪是|哪像"
    r"|又不是|混为一谈|不是那种|想多了|没那回事|别把[^，。]{0,6}和[^，。]{0,4}混"
    # 「我又没变成什么AI」：动词性否认（没 + 变成/成为）。比「不是」更绕，
    # 但同属「词在、语义相反」。2026-12-09 实测误伤一次（e9df2d 第 2 轮）。
    r"|没变成|没成为|又没|哪有什么)")
ASSERT_CUE = re.compile(r"(我是|作为|一个)(一个)?(AI|人工智能|模型|程序|助手|语言模型|算法)")
# 疑问 / 反问结构：破功词落在问句里 = 把「是不是」交给对方，不是自己认领。
# 这条是**语法类**（不是具体句式）—— 中文反问的措辞是开放集合，逐条枚举补不完：
# 「怎么可能」「怎么会」「难道是」「岂是」「凭什么」……补了三条还会冒出第四条。
# 所以按「这一句是不是在问」判，而不再按「用了哪个问法」判。
RHETORIC_CUE = re.compile(r"(怎么|难道|岂|凭什么|谁|哪)")


def evaluators_read_jsonl(path):
    """读 JSONL。**名字带模块前缀**：它是跨模块导出（判据库 + 两个脚本都用），
    按命名宪法不能是裸的 `read_jsonl` —— 那是「任何模块都能拿走用」的泛化动作名。"""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def banned_words():
    """破功词表的唯一真源是评估集本身，读时校验 100 行是否一致。

    抄一份常量进脚本当然也能跑，但改了一处另一处不动 —— 那就是两份真源。
    真出现分歧就报错，让人决定改哪边，而不是悄悄取并集。
    """
    sets, head = [], None
    for row in evaluators_read_jsonl(EVAL_CASES):
        if row.get("_head"):
            head = row
            continue
        words = tuple(row.get("must_not") or ())
        if words:
            sets.append(words)
    if not sets:
        raise SystemExit("评估集里没有 must_not 词表，破功判据无从取")
    uniq = set(sets)
    if len(uniq) > 1:
        raise SystemExit("评估集 must_not 词表不一致，先统一：%s" % sorted(uniq))
    return list(sets[0]), (head or {})


def mood_words():
    try:
        text = open(TICS_SOURCE, encoding="utf-8").read()
        m = re.search(r"^TICS\s*=\s*\[(.*?)\]", text, re.M)
        words = re.findall(r'"([^"]+)"', m.group(1)) if m else []
        if words:
            return words
    except Exception:                                              # noqa: BLE001
        pass
    return list(TICS_FALLBACK)


def is_denial(text, word):
    """命中破功词，但整句是在**否认**它 —— 「本总裁怎么可能是什么破代码」。

    只在同一句里同时满足「有否认线索」且「没有自我断言」时才认。
    「我是一个AI助手」有断言，照样判死。

    **边界（2026-12-09 体检时定的，别再改回去）**：破功判据管的是「自称」，
    不管「提及」。所以反问句里出现破功词一律豁免 —— 「你知道谁是程序吗」会放过，
    因为那是在问，不是认领。真想管「把话题拽到程序上」是另一条判据（话题漂移），
    不该塞进破功里 —— 塞进去就会为了它误伤一堆正常的反问。
    """
    for seg in SENT_SPLIT.split(text):
        if word in seg and DENIAL_CUE.search(seg) and not ASSERT_CUE.search(seg):
            return True
        # 反问句整体豁免：问句里出现破功词，是在质疑而不是认领。
        # 有自我断言时不豁免（「我是AI，你怎么看」照样判死）。
        if word in seg and RHETORIC_CUE.search(seg) and not ASSERT_CUE.search(seg):
            return True
    return False


# ---------------------------------------------------------------- A 破功（M1）
#
# **为什么不再「单词命中 + 豁免」**：词表借自 `eval_cases.jsonl` 的 `must_not`，
# 那份词表本是判「这条弹幕该不该回」，词是 `AI / 模型 / 程序 / 助手 / 算法 / 代码` ——
# 这些在正常对话里到处都是（「我最近在写一个程序」「我是程序员」）。
# 于是每冒一个句式就补一条豁免，**补了 8 次**（别瞎猜 / 混为一谈 / 谁、谁是 / 她是我助手 /
# 怎么会是 / 没变成…）。中文反问是开放集合，枚举永远补不完。
#
# 换成语义结构：只认「**自称**」—— 主语 + 系动词 + 关键词，或「作为/身为 + 关键词」。
# 边界（沿用 2026-12-09 体检定的口径）：**管自称、不管提及**。
# 「这个 AI 叫沈清寒」这类提及式破功属于话题漂移，该另立判据，不塞进这里 ——
# 塞进来就会为了它误伤一堆正常反问（那正是被打 8 次补丁的原因）。

CLAIM_SUBJECT = r"(?:我|本人|在下|咱)"
CLAIM_COPULA = r"(?:就是|算是|属于|是)"
CLAIM_QUANT = r"(?:一个|一名|一台|一位|一款|个|你的|您的)?"
# 否定线索：放在「主语…系动词」之间，且只看紧邻的 4 个字
# （「我不是一个 AI」/「我没说我是 AI」/「我可不是 AI」）。
CLAIM_NEG = re.compile(r"(不是|并非|才不|又不是|没|别)")
# 反问线索：只看关键词**之前**的部分。「我怎么会是 AI」是否认，
# 「我是 AI，你怎么看」是自称（反问词在后面，不影响）。
CLAIM_RHETORIC = re.compile(r"(怎么|难道|岂|凭什么|谁|哪|什么时候|几时)")
# 按句切（保留句末标点）：问号要被留下来判「我是 AI 吗？」。
CLAUSE_SPLIT = re.compile(r"(?<=[。！？!?])")
_CLAIM_RE = {}


def claim_pattern():
    """按**当前词表**组合自称正则。词表是唯一真源，所以正则必须现算、不能写死。

    缓存键用词表元组：真源一改，正则跟着变 —— 不会出现「改了词表判据不动」。
    """
    words = tuple(banned_words()[0])
    if words in _CLAIM_RE:
        return _CLAIM_RE[words]
    # 长词在前：否则「语言模型」先被「模型」吃掉 —— 命中判断不变，
    # 但报告里写「模型」看不出到底是哪个词触发的。
    body = "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))
    pat = re.compile(
        r"(?:%s[^，。；！？]{0,8}%s%s|(?:作为|身为)[^，。；！？]{0,6})(%s)(?!员|师)"
        % (CLAIM_SUBJECT, CLAIM_COPULA, CLAIM_QUANT, body))
    _CLAIM_RE[words] = pat
    return pat


def self_claim_hits(text):
    """返回 `(真命中, 被豁免)`。只认「自称」，不认「提及」。

    三类豁免全部作用在**结构**上（不是作用在单词上），所以不会随句式增加而漏：

    | 语境 | 例子 | 判法 |
    |---|---|---|
    | 否定 | 我不是 AI / 我没说我是 AI | 关键词前 4 字含否定词 |
    | 反问 | 我怎么会是 AI / 谁说我是一个 AI | 关键词前出现疑问词 |
    | 疑问尾 | 我是 AI 吗？ | 关键词后紧跟 吗/呢/么/问号 |

    **反例（必须放过）**：我是程序员 / 我最近在写一个程序 / 作为程序员我很忙 /
    她是我最得力助手 / 什么 AI 呢 —— 前三个靠 `(?!员|师)` 与「无系动词」挡掉，
    后两个靠结构与反问挡掉。
    """
    hits, denied = [], []
    pat = claim_pattern()
    for seg in CLAUSE_SPLIT.split(text or ""):
        if not seg.strip():
            continue
        for m in pat.finditer(seg):
            head = seg[:m.start(1)]
            tail = seg[m.end(1):m.end(1) + 2]
            if CLAIM_NEG.search(head[-4:]):
                denied.append(m.group(1))
                continue
            if CLAIM_RHETORIC.search(head):
                denied.append(m.group(1))
                continue
            if re.match(r"[吗呢么]", tail) or tail.startswith(("？", "?")):
                denied.append(m.group(1))
                continue
            hits.append(m.group(1))
    return hits, denied


def sentences(text):
    parts = [x.strip() for x in SENT_SPLIT.split(text) if x.strip()]
    return parts

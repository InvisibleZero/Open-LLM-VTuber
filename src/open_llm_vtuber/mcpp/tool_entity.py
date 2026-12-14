"""从观众一句话里抽出「要查什么」。

跟 `tool_gate` 的分工（两者不重叠，别合并）：
    `tool_gate`   判「该不该查」——领域词 + 求值信号，纯规则，30 条固定集零错误
    `tool_entity` 判「查什么」——实体名 + 工具参数，并把「不配当搜索词」的词滤掉

为什么抽词要单独一个模块：
    1. 词表要能换。社区停用词表（哈工大/百度/SCU）只覆盖虚词，类别词（电影、
       游戏、梗）必须自己维护，而且要靠真实弹幕样本迭代；
    2. 抽词规则要能单测。它是纯函数，不该跟 MCP 连接、EventLoop 搅在一起；
    3. 抽不出参数时**必须返回 None 而不是瞎猜**——「这部番叫什么」抽不出实体，
       正确的行为是让她反问，不是拿「番」去搜。

对外只有三个函数：
    `tool_entity_words(path=None)`       读词表（内置兜底 + 文件增量，带 mtime 缓存）
    `tool_entity_extract(text, domain)`  抽参数，返回 {tool, args, next} 或 None
    `tool_entity_is_usable(word)`        单个词能不能当搜索词
"""

import json
import os
import re
from typing import Any

from loguru import logger

# src/open_llm_vtuber/mcpp/ 往上四层是项目根
_PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
_WORDS_PATH = os.path.join(_PROJECT_ROOT, "tool_entity_words.json")

# 内置最小兜底：文件丢了也拦得住最常见的误抽。
# **绝不能返回空集**——空集等于「所有词都能当搜索词」，会把「电影」拿去查百科。
_BUILTIN_CATEGORY: frozenset[str] = frozenset(
    {
        "电影",
        "番",
        "新番",
        "游戏",
        "动漫",
        "动画",
        "角色",
        "声优",
        "票房",
        "评分",
        "梗",
        "作品",
        "一部",
        "一个",
        "什么",
        "哪个",
        "今天",
        "昨天",
        "最近",
        "现在",
    }
)
_BUILTIN_FUNCTION: frozenset[str] = frozenset(
    {
        "的",
        "了",
        "是",
        "在",
        "和",
        "与",
        "吗",
        "呢",
        "啊",
        "呀",
        "吧",
        "我",
        "你",
        "他",
        "她",
        "它",
        "这",
        "那",
        "这个",
        "那个",
    }
)
_BUILTIN_QUESTION: frozenset[str] = frozenset(
    {
        "是什么",
        "是谁",
        "叫什么",
        "叫啥",
        "怎么样",
        "怎么",
        "多少",
        "什么时候",
        "要多久",
        "多久",
        "高不高",
        "什么",
        "谁",
        "如何",
        "为什么",
    }
)
_BUILTIN_PREFIX: frozenset[str] = frozenset(
    {
        "最近",
        "现在",
        "今天",
        "昨天",
        "推荐",
        "给我",
        "帮我",
        "请问",
    }
)

# 抽样温度无关、纯函数：同一句话永远抽出同一个结果，便于单测与复现
_CACHE: dict[str, Any] = {"path": None, "mtime": None, "words": None}

_PUNCT_RE = re.compile(r"[\s，。！？、,.!?~～…·\"'`（）()【】\[\]《》<>]+")
_CN_NUM = {
    "一": 1,
    "两": 2,
    "二": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
}
# 默认时区：人设是本地集团总裁，观众也是本地人，不需要反问
TOOL_ENTITY_DEFAULT_TIMEZONE = "Asia/Shanghai"


def _read_words_file(path: str) -> dict[str, Any]:
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f) or {}
    except Exception as e:  # noqa: BLE001
        # 文件写坏不能拖垮对话：退回内置兜底，只吼一声
        logger.warning(f"tool_entity_words.json 读取失败，使用内置词表：{e}")
        return {}


def _merge(builtin: frozenset[str], raw: Any) -> frozenset[str]:
    if not isinstance(raw, list):
        return builtin
    extra = {str(w).strip() for w in raw if str(w).strip()}
    return frozenset(builtin | extra)


def tool_entity_words(path: str | None = None) -> dict[str, frozenset[str]]:
    """读词表。**内置兜底 + 文件增量**，不是整份替换。

    增量而不是替换的理由：社区停用词表有几千条虚词，但类别词它一条都没有；
    如果做成「文件覆盖」，换一份社区表就会把类别词全冲掉，误抽立刻回来。

    改完词表不用重启——按 mtime 判断，文件一变下次调用自动重载。
    """
    path = path or _WORDS_PATH
    try:
        mtime = os.path.getmtime(path) if os.path.isfile(path) else None
    except OSError:
        mtime = None

    if (
        _CACHE["path"] == path
        and _CACHE["mtime"] == mtime
        and _CACHE["words"] is not None
    ):
        return _CACHE["words"]

    data = _read_words_file(path)
    words = {
        "category": _merge(_BUILTIN_CATEGORY, data.get("category_words")),
        "function": _merge(_BUILTIN_FUNCTION, data.get("function_words")),
        "question": _merge(_BUILTIN_QUESTION, data.get("question_words")),
        "prefix": _merge(_BUILTIN_PREFIX, data.get("prefix_words")),
    }
    _CACHE.update({"path": path, "mtime": mtime, "words": words})
    return words


def tool_entity_is_usable(
    word: str, words: dict[str, frozenset[str]] | None = None
) -> bool:
    """这个字符串配不配当搜索词。类别词、虚词、疑问词、太短的都不配。"""
    w = (word or "").strip()
    if len(w) < 2:
        return False
    words = words or tool_entity_words()
    return not (
        w in words["category"] or w in words["function"] or w in words["question"]
    )


# ------------------------------------------------------------------ 时间域


def _num(token: str) -> int | None:
    token = (token or "").strip()
    if not token:
        return None
    if token.isdigit():
        return int(token)
    if token in _CN_NUM:
        return _CN_NUM[token]
    if token.startswith("十") and len(token) == 2 and token[1] in _CN_NUM:
        return 10 + _CN_NUM[token[1]]
    return None


def _extract_time(text: str) -> dict[str, Any] | None:
    # 时差要两个时区，观众没说清目标时区 → 不猜，交回去反问
    if "时差" in text:
        return None
    for unit, key in (
        ("天", "days_ago"),
        ("日", "days_ago"),
        ("小时", "hours_ago"),
        ("钟头", "hours_ago"),
        ("分钟", "minutes_ago"),
    ):
        m = re.search(r"(\d+|[一两二三四五六七八九十]+)\s*个?\s*" + unit, text)
        if m:
            n = _num(m.group(1))
            if n:
                return {
                    "tool": "get_time_ago",
                    "args": {"timezone": TOOL_ENTITY_DEFAULT_TIMEZONE, key: n},
                }
    if "上周" in text or "上个星期" in text:
        return {
            "tool": "get_time_ago",
            "args": {"timezone": TOOL_ENTITY_DEFAULT_TIMEZONE, "days_ago": 7},
        }
    if "昨天" in text:
        return {
            "tool": "get_time_ago",
            "args": {"timezone": TOOL_ENTITY_DEFAULT_TIMEZONE, "days_ago": 1},
        }
    return {
        "tool": "get_current_time",
        "args": {"timezone": TOOL_ENTITY_DEFAULT_TIMEZONE},
    }


# ------------------------------------------------------------------ 百科域


def _extract_wiki(text: str, words: dict[str, frozenset[str]]) -> dict[str, Any] | None:
    s = _PUNCT_RE.sub("", text or "")
    if not s:
        return None

    # 1) 找最早出现的疑问词，切左边。左边才是「实体的候选区」。
    #    **位置 0 不算切分点**：「恐怖美术馆是什么」的"恐怖"在开头，它是名字的一部分
    #    （《恐怖美术馆》是真实游戏），按切分点处理会把 head 切空。
    cut = len(s)
    for w in words["question"]:
        i = s.find(w)
        if i > 0:
            cut = min(cut, i)
    head = s[:cut] if cut < len(s) else s

    # 2) 无疑问词（「推荐一部电影」这种祈使句）剥掉前缀后看还剩什么
    for p in sorted(words["prefix"], key=len, reverse=True):
        head = head.removeprefix(p)

    # 3) 指代词开头 = 无指代（「这部番」「这个游戏」）→ 反问，不查
    for d in (
        "这个",
        "这部",
        "这本",
        "这首",
        "这场",
        "这句",
        "那个",
        "那部",
        "那本",
        "那首",
        "那场",
        "那句",
        "这",
        "那",
        "它",
    ):
        if head.startswith(d):
            rest = head[len(d) :]
            for c in sorted(words["category"], key=len, reverse=True):
                rest = rest.replace(c, "")
            rest = rest.replace("的", "")
            if len(rest) < 2:
                return None
            head = rest
            break

    # 4) 剥尾部类别词与助词（「原神的声优」→「原神」）
    for c in sorted(words["category"], key=len, reverse=True):
        head = head.removesuffix(c)

    # 5) 循环剥尾部虚词（「时间是」→「时间」），剥到不能再剥为止。
    #    只剥尾部，不动开头——开头往往是专名的第一个字。
    changed = True
    while changed and head:
        changed = False
        for f in sorted(words["function"], key=len, reverse=True):
            if head.endswith(f):
                head = head[: -len(f)]
                changed = True
                break

    # 6) 规则只处理短专名。剥完还长（「明日方舟新出的那个角色有点难以评价」）
    #    说明这句不是「专名 + 疑问」的结构，交给小模型兜底，别拿整句去搜。
    if len(head) > 12:
        return None

    if not tool_entity_is_usable(head, words):
        return None
    # 先搜词条拿到准确标题，再取首段——两跳由调用方串，模块只给计划
    return {"tool": "moegirl_search", "args": {"query": head}, "next": "moegirl_page"}


# ------------------------------------------------------------------ 对外入口


def tool_entity_extract(text: str, domain: str) -> dict[str, Any] | None:
    """按领域抽参数。抽不出返回 None（= 不该查，交回去反问或让模型兜底）。

    返回结构：
        {"tool": 工具名, "args": 参数, "next": 下一跳工具名（可选）}
    """
    if not text:
        return None
    if domain == "time":
        return _extract_time(text)
    if domain == "wiki":
        return _extract_wiki(text, tool_entity_words())
    # search 默认不开，其他领域也没有可抽的参数
    return None

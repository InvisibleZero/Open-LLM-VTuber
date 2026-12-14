"""意图闸：这一句**该不该调工具**。纯规则，不读模型、不碰网络、不看工具返回。

位置在 `ToolExecutor.execute_tools` 派发之前。它判的不是「查到了怎么用」
（那归摘要层），而是「这句值不值得查」。

三条规矩，全部可归因 —— 每次返回命中了哪几条、为什么放行/拒绝：

    R1 领域词   问到的事在角色设定之外、且属于公共事实（时间 / 百科 / 搜索）
    R2 求值信号 问句或祈使（多少、几、吗、查一下、推荐…）。
                **纯感叹不算** —— 「这部番真好看」是在感叹，不是在问；
                这时候去查，等于在她说话中间插一段百科。
    R3 白名单   该领域必须有工具在启用清单里，否则 deny:no_tool。
                直播默认只开「时间 + 百科」，开放域搜索不给（要答疑模式手动开）。

为什么不用「置信度」：没有模型参与，就没有分数可看；一个说不清依据的分数，
线上被拦时只能猜。决策表每次把三条规矩的真假原样返回，出问题指着日志改一条就行。
（这套写法沿用 `rag/rag_gate.py`，那边已经跑了大半年。）

**2026-12-03 重建**：原来认 weather/movie/game/anime 四个领域，但一个工具都没实现
（空壳）。现在按**实际存在的工具**重建：time（查时间）、wiki（萌娘百科）、
search（开放域，默认关）。领域和工具一一对应，不再有「放行却无工具」的空转。

边界：只判「要不要调」。参数合法性在 `parse_tool_call`，超时在 `run_single_tool`，
把结果压成人话在 `format_tool_result`。
"""

import re

# 领域 → 触发词。**宁可窄，别宽**：触发词太宽会把感叹当提问。
# 「好看吗」「怎么样」这类不带的词故意不进来，它们必须跟领域词一起出现才算。
TOOL_DOMAINS = {
    # 时间：零成本、离线可用，直播默认开
    "time": (
        "几点",
        "现在时间",
        "今天几号",
        "几号了",
        "星期几",
        "礼拜几",
        "时差",
        "多久前",
        "今天日期",
        "现在是几",
        "过了多久",
    ),
    # 百科：公共事实（作品/角色/梗），答疑企划才注入工具（见 tool_scopes.json）
    # 注意：**不收「角色设定 / 世界观」这类词** —— 那是私有设定，走本地 RAG，
    # 萌娘百科查不到，收进来只会让她去查一堆不相关的东西。
    "wiki": (
        "动漫",
        "番剧",
        "新番",
        "连载",
        "集数",
        "声优",
        "剧场版",
        "这部番",
        "游戏",
        "steam",
        "通关",
        "评测",
        "好评率",
        "差评",
        "配装",
        "版本更新",
        "switch",
        "ps5",
        "手柄",
        "开黑",
        "电影",
        "片子",
        "上映",
        "影院",
        "票房",
        "主演",
        "导演",
        "豆瓣",
        "预告片",
        "剧版",
        "首映",
        "原型",
        "出处",
        "这个梗",
    ),
    # 开放域搜索：默认不开。它能答「XX 是真的吗」，也可能把她带进任何话题。
    "search": (
        "热搜",
        "新闻",
        "真的假的",
        "最新消息",
        "发生什么",
        "怎么回事",
    ),
}

# 直播默认开「时间 + 百科」；search 要手动开（答疑之外不碰开放域）
DEFAULT_ENABLED = ("time", "wiki")

# 领域 → 代表工具名。埋点里记工具名，不记领域名，跟执行器那边对得上。
# 一个领域可能有多个工具（如 wiki 有 search/page），这里记「入口工具」即可。
TOOL_NAMES = {
    "time": "get_current_time",
    "wiki": "moegirl_search",
    "search": "search",
}

_QUESTION_MARKS = ("?", "？")
# 求值信号：疑问词 + 祈使句式。分两桶是为了日志里能看出「靠问号放行」还是「靠祈使放行」
_INTERROGATIVE = (
    "多少",
    "几",
    "什么",
    "啥",
    "吗",
    "呢",
    "嘛",
    "怎么",
    "怎样",
    "如何",
    "有没有",
    "有哪些",
    "是不是",
    "能不能",
    "哪个",
    "哪部",
    "谁",
    "多少钱",
    "多久",
    "什么时候",
)
_IMPERATIVE = ("帮我", "查一下", "搜一下", "给我", "推荐", "看看", "找一下")

# 「多难 / 多贵 / 多大 / 多长」这类程度问：弹幕里常见，且往往没有问号
# （「艾尔登法环有多难」就靠它放行）。单独用正则，不塞进 _INTERROGATIVE，
# 因为它是「多 + 一个字」的开放结构，枚举不完。
_DUO_X = re.compile(r"多[难贵大小长高慢快远]")

# 正反问 A 不 A："热不热""冷不冷""值不值"。弹幕里极常见，而且**没有问号**——
# 只靠问号/疑问词判断会把「今天热不热」判成感叹，整条闸就漏了。
_ABU_A = re.compile(r"(.)不\1")


def _hits(text, words):
    low = text.lower()
    return [w for w in words if w.lower() in low]


def tool_gate_domains(text):
    """命中的领域 → 命中词。多个领域同时命中时按 TOOL_DOMAINS 的顺序取第一个。"""
    out = {}
    for domain, words in TOOL_DOMAINS.items():
        got = _hits(text or "", words)
        if got:
            out[domain] = got
    return out


def tool_gate_request_signals(text):
    """求值信号：问号 / 疑问词 / 正反问 / 祈使。空列表 = 这句不是在求值。"""
    t = text or ""
    sig = []
    if any(q in t for q in _QUESTION_MARKS):
        sig.append("question_mark")
    q = _hits(t, _INTERROGATIVE)
    if q:
        sig.append("interrogative:" + "/".join(q))
    m = _ABU_A.search(t)
    if m:
        sig.append("ab_not_a:" + m.group(0))
    dx = _DUO_X.search(t)
    if dx:
        sig.append("duo_x:" + dx.group(0))
    imp = _hits(t, _IMPERATIVE)
    if imp:
        sig.append("imperative:" + "/".join(imp))
    return sig


def tool_gate_decide(text, enabled=None, lookup_entity=None):
    """输入一句观众的话，输出该不该调工具。

    `lookup_entity`：桥的旁路抽词已经抽到的专名（可选）。它**本身就是领域证据**——
    「星露谷物语好玩吗」里没有「游戏/番」这类类别词，纯靠词表永远判 deny，但桥已经
    知道"星露谷物语"是个具体作品。所以把它当 wiki 领域的证据，比扩词表精准：
    扩词表会把「这菜好吃吗」也放进来，而专名不会认错。

    为什么不在闸门里校验这个词的可用性（类别词/虚词）：那要读词表文件，闸门就不能
    保持「纯函数、不碰 IO」。调用方（桥）抽完已经过了 `tool_entity_is_usable`。

    返回 {allow, domain, tool, reason, signals}。`reason` 只有四种：
    `allow:<领域>` / `deny:no_domain` / `deny:not_a_request` / `deny:no_tool`。
    """
    enabled = tuple(DEFAULT_ENABLED if enabled is None else enabled)
    domains = tool_gate_domains(text)
    signals = tool_gate_request_signals(text)
    base = {"domain": None, "tool": None, "signals": signals, "domains": domains}

    # 桥抽到了专名 = 有 wiki 领域证据（哪怕句子里一个类别词都没有）
    if lookup_entity and not domains:
        domains = {"wiki": [f"entity:{lookup_entity}"]}
        base["domains"] = domains
        base["via"] = "bridge_entity"

    if not domains:
        return dict(base, allow=False, reason="deny:no_domain")
    if not signals:
        # 有领域词但不是在问 —— 「今天真热」「我在打这个游戏」
        return dict(
            base, allow=False, reason="deny:not_a_request", domain=next(iter(domains))
        )

    domain = next(iter(domains))
    if domain not in enabled:
        return dict(base, allow=False, reason="deny:no_tool", domain=domain)

    return dict(
        base,
        allow=True,
        reason=f"allow:{domain}",
        domain=domain,
        tool=TOOL_NAMES.get(domain),
    )

"""杀戮尖塔2 的知识库查询。**这些逻辑换个游戏全废，所以只能待在这里。**

这里可以放心写死「cards / keywords / monsters」这几个表名、写死
「normal/elite/boss」这三级、写死「不能被打出 / 丢弃会卡住」这些规则 ——
因为它们本来就是**这个游戏的特殊处理**。
通用加载器 `scripts/game_kb.py` 只负责「把 json 读成表」，不认识这些词。

对外：
    hand_prompt(hand, kb)          手牌 → 带效果/词缀/警告的 prompt 片段
    card(name, kb)                 查一张牌（含词缀展开）
    monster(name, kb)              查一只怪（tier / phase / act）
    enemies_prompt(enemies, kb)    敌人列表 → 带级别标注的 prompt 片段
    monsters_by(kb, **过滤)        按 tier / phase / act 过滤
    type_of(name, kb)              这张牌是什么类型（攻击/技能/能力/诅咒…）
    missing(kb)                    诊断：引用了未定义词缀的牌
"""

from game_kb import kb_match_name, kb_strip_number, kb_table

# 怪物级别 → 中文 + 决策含义。
# **这不是装饰，是决策依据**：同样是「敌人打 8」，普通怪可以换血，BOSS 就该先苟。
_TIER_CN = {"normal": "普通", "elite": "精英", "boss": "BOSS"}
_TIER_MEANING = {
    "normal": "常规应对即可",
    "elite": "血厚伤害高，优先保命，别硬换",
    "boss": "长线战，前几回合优先活下来，别急着输出",
}

# 「这张牌打不出去」在游戏文本里有两种说法，都算
_NO_PLAY = ("无法打出", "不能被打出")


def _keyword_def(word, kb):
    """查一个词缀定义。支持 alias（「虚弱状态」→「虚弱」）。查不到返回 None。"""
    kws = kb_table(kb, "keywords")
    kw = kws.get(word)
    if not kw:
        return None
    if kw.get("kind") == "alias" and kw.get("of"):
        return kws.get(kw["of"]) or None
    return kw


def card(name, kb):
    """查一张牌，返回 {name, cost, type, rarity, text, keyword_defs}。查不到返回 None。"""
    name = (name or "").strip()
    if not name:
        return None
    c = kb_table(kb, "cards").get(name)
    if not c:
        return None
    kds, seen = [], set()
    for w in c.get("keywords") or []:
        if w in seen:
            continue
        seen.add(w)
        kd = _keyword_def(w, kb)
        if kd:
            kds.append(
                {"name": w, "text": kd.get("text") or "", "kind": kd.get("kind") or ""}
            )
    kds.sort(key=lambda x: x["name"])
    return {
        "name": name,
        "cost": c.get("cost"),
        "type": c.get("type") or "",
        "rarity": c.get("rarity") or "",
        "text": c.get("text") or "",
        "keyword_defs": kds,
    }


def type_of(name, kb):
    """这张牌的类型（攻击/技能/能力/诅咒/状态）。查不到返回空串。

    账本摘要按这个分组，所以它得跟着知识库走 —— 知识库改了类型，摘要自动跟着变。
    """
    return ((kb_table(kb, "cards").get((name or "").strip()) or {}).get("type")) or ""


def hand_prompt(hand, kb, title="你的手牌"):
    """手牌 → prompt 片段。**查不到的牌明确写出来**，别让模型自己编。

    两条**杀戮尖塔专属**的警告（换游戏就没意义）：
        · 诅咒/状态牌「不能被打出」—— 选它会卡在「已选中待确认」，整轮白费
        · 带「丢弃」的牌会弹「选择1张牌来丢弃」子界面 —— 那个界面的键盘确认键
          2026-12-08 还没试出来，会卡死整局
    """
    lines = [title + "："]
    missing_names = []
    all_kd = {}
    for i, name in enumerate(hand or [], 1):
        c = card(name, kb)
        if c:
            cost = c["cost"]
            if cost in (None, "", "-"):
                cost_s = "无费"  # 诅咒/状态牌没有费用，写「费」会读成 0 费
            elif cost == 0:
                cost_s = "0费"
            else:
                cost_s = f"{cost}费"
            line = f"{i}. {c['name']}（{cost_s}，{c['type']}）{c['text']}"
            if any(kd["name"] in _NO_PLAY for kd in c["keyword_defs"]):
                line += "  ← **这张打不出去，别选它**"
            elif "丢弃" in (c["text"] or ""):
                line += "  ← **这牌会让你再选牌丢弃，当前版本会卡住，别打**"
            lines.append(line)
            for kd in c["keyword_defs"]:
                all_kd.setdefault(kd["name"], kd)
        else:
            missing_names.append(name)
            lines.append(f"{i}. {name}（资料库没有这张牌，按名字和费用保守判断）")

    if all_kd:
        lines.append("")
        lines.append("上面提到的词缀：")
        for k in sorted(all_kd):
            lines.append(f"- {k}：{all_kd[k]['text']}")

    if missing_names:
        lines.append("")
        lines.append(
            f"注意：{('、'.join(missing_names))} 在资料库里查不到，"
            f"不要假设它们的具体数值。"
        )
    return "\n".join(lines)


def monster(name, kb):
    """查一只怪，返回 {name, tier, tier_cn, phase, act, meaning}。查不到返回 None。"""
    hit, m = kb_match_name(name, kb_table(kb, "monsters"))
    if not m:
        return None
    tier = (m.get("tier") or "").lower()
    return {
        "name": hit,
        "tier": tier,
        "tier_cn": _TIER_CN.get(tier, tier),
        "phase": m.get("phase"),
        "act": m.get("act") or "",
        "meaning": _TIER_MEANING.get(tier, ""),
    }


def enemies_prompt(enemies, kb, title="敌人"):
    """敌人列表 → 带级别标注的 prompt 片段。查不到的怪明确说出来。"""
    if not enemies:
        return ""
    lines = [title + "："]
    for i, raw in enumerate(enemies, 1):
        m = monster(raw, kb)
        hp = " ".join(__import__("re").findall(r"\d+\s*/\s*\d+", str(raw)))
        if m:
            extra = m["tier_cn"]
            if m["phase"]:
                extra += f"，第{m['phase']}阶段"
            if m["act"]:
                extra += f"·{m['act']}"
            line = f"{i}. {m['name']}（{extra}）{(' ' + hp) if hp else ''}"
            if m["meaning"]:
                line += f" —— {m['meaning']}"
        else:
            line = (
                f"{i}. {kb_strip_number(raw)}{(' ' + hp) if hp else ''}"
                f" —— 资料库没有这只怪，按它的实际血量和意图保守应对"
            )
        lines.append(line)
    return "\n".join(lines)


def monsters_by(kb, tier=None, phase=None, act=None):
    """按类型过滤怪物（对应 wiki 上那几个下拉框）。返回 [(名字, 条目)]。"""
    out = []
    for name, m in kb_table(kb, "monsters").items():
        if tier and (m.get("tier") or "").lower() != str(tier).lower():
            continue
        if phase is not None and int(m.get("phase") or 0) != int(phase):
            continue
        if act and (m.get("act") or "") != act:
            continue
        out.append((name, m))
    out.sort(
        key=lambda kv: (
            (kv[1].get("phase") or 0),
            kv[1].get("act") or "",
            kv[1].get("tier") or "",
            kv[0],
        )
    )
    return out


def missing(kb):
    """诊断：有哪几张牌引用了未定义的词缀。写数据时用。"""
    out = {}
    for name, c in kb_table(kb, "cards").items():
        for w in c.get("keywords") or []:
            if not _keyword_def(w, kb):
                out.setdefault(w, []).append(name)
    return out

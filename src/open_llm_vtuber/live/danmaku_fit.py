"""弹幕与当前企划搭不搭：给「清掉莫名其妙弹幕」提供判据。

场景（用户原话）：杂谈企划里有人发「这个游戏恐怖吗」——这句话在当前企划下没有指代对象，
她要么反问、要么瞎猜，回一句还不如不回。

**为什么是纯规则，不是小模型**
实测过让 1.7B 在抽词时顺带输出 `has_ref`：延迟从 177 涨到 301 ms（+70%），而且模型
为了填这个字段，把「这游戏」「那个角色」这类代词也当成实体抽出来了（真实弹幕误抽 0 → 3）。
**两件事塞进一次调用会互相污染。** 而这个判断只需要「有没有指代词 + 类型词跟企划冲突没有」，
纯规则 0 ms 就够。

**只判强信号，不猜**
- 判 mismatch 必须同时满足：含指代词（这个/这部/这游戏…）＋ 类型词与当前企划冲突
- 只说「这个」不说类型的（「这个好难」），判 unknown 而不是 mismatch —— 那种话可能就是
  在评论当前对象，清掉是错的
- 没有当前企划（subject_kind 为空）一律 unknown

对外只有两个函数：
    `danmaku_fit_classify(text, subject_kind)`  返回 match / mismatch / unknown
    `danmaku_fit_should_drop(text, subject_kind)`  布尔简化版（给桥用）
"""

# 指代词：必须出现，否则这句话可能根本不是在指什么
_REF_WORDS = (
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
    "这游戏",
    "这手游",
    "这部番",
    "这动画",
    "这电影",
    "这视频",
)

# 类型词 → 属于哪一类企划。命中的类型必须是「唯一且冲突」的才判 mismatch。
_KIND_WORDS = {
    "game": (
        "游戏",
        "手游",
        "端游",
        "主机",
        "开黑",
        "通关",
        "打怪",
        "boss",
        "存档",
        "血瓶",
        "副本",
        "服务器",
        "排位",
        "上分",
    ),
    "video": ("番", "动画", "电影", "视频", "剧集", "剪辑", "实况", "录播", "集锦"),
    "topic": (),  # 杂谈没有专属类型词，任何具体载体都算冲突
}

# 同义词：弹幕说「游戏」其实也可能是「主机」这类，反过来也一样
_ALIAS = {
    "game": ("游戏", "手游", "端游", "主机", "开黑", "通关"),
    "video": ("番", "动画", "电影", "视频", "剧集"),
}


def _hit_kinds(text: str) -> set:
    """这句话里提到了哪几类载体。"""
    t = text or ""
    out = set()
    for kind, words in _KIND_WORDS.items():
        for w in words:
            if w and w in t:
                out.add(kind)
                break
    return out


def danmaku_fit_classify(text: str, subject_kind: str | None) -> str:
    """这句话跟当前企划搭不搭。返回 match / mismatch / unknown。

    - `unknown`：判不了（没指代词、没说类型、或当前没有企划）——**不要清**
    - `mismatch`：含指代词 + 明确说了别的载体类型 —— 可以清
    - `match`：含指代词 + 类型与当前企划一致 —— 留着，她会接上话
    """
    if not subject_kind:
        return "unknown"
    t = text or ""
    if not any(w in t for w in _REF_WORDS):
        return "unknown"  # 没指代词，谈不上"指错了"

    kinds = _hit_kinds(t)
    if not kinds:
        return "unknown"  # 只说「这个好难」，没说是什么 —— 可能就在说当前对象

    cur = str(subject_kind).strip()
    if cur == "topic":
        # 杂谈局里指代具体游戏/番 —— 没有指代对象，清了最干净
        return "mismatch" if kinds else "unknown"
    if cur in _ALIAS:
        # 当前是游戏局，弹幕说「这部番」→ 冲突；说「这游戏」→ 一致
        return "match" if cur in kinds else "mismatch"
    return "unknown"


def danmaku_fit_should_drop(text: str, subject_kind: str | None) -> bool:
    """给桥用的布尔版。只有明确 mismatch 才建议丢弃。"""
    return danmaku_fit_classify(text, subject_kind) == "mismatch"

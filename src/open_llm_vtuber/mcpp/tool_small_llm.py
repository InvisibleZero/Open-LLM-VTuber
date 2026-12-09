# -*- coding: utf-8 -*-
"""小模型（qwen2.5:0.5b）干两件窄活：抽搜索词、把百科压成能念的话。

为什么用 0.5B 而不是 NER 模型：
    - GLiNER 系按空格切词，连续汉字并成一个「词」，中文实体切不出来（实测「李明」
      「清华大学」全 miss）；
    - PP-UIE 中文强，但要装 PaddlePaddle，跟现有 torch 环境并存；
    - 0.5B 走 Ollama，不新增框架、显存约 0.4G、实测中位 33~38 ms。

**三条纪律**
    1. `keep_alive` 必须设：不设的话每次调用要重新加载模型，33 ms 变 1500 ms；
    2. 失败一律返回 None：小模型是增强，不是必需，挂了就走规则版；
    3. 改写必须过「原文依据校验」：实测它会编（原文没「战争」，它说「巨人与人类的
       战争」），校验不过就退回规则截断。
"""

import json
import os
import re
import urllib.request
from typing import Optional

from loguru import logger

_OLLAMA = "http://127.0.0.1:11434"
# 模型名可覆盖：换档位做对照评测时只改环境变量，不动代码。
#
# 默认选 qwen3:1.7b，是 8 组对照实测出来的（2026-12-04）：
#   模型     prompt      1000 条真实弹幕抽中  400 条带货误抽  该抽 4 条  中位
#   0.5B     判断式       72.0%               75.4%          3/4      113 ms
#   1.7B     判断式        0.6%                0.0%          0/4      277 ms
#   1.7B     全提(本版)    0.4%                0.0%          2/4      163 ms
# 0.5B 的 72% 几乎全是「奖励/同期/上头」这类普通名词（精度约 1/3）；1.7B 抽出的
# 全对（苇名一心/星露谷物语/王朗/赫默），且「这游戏恐怖吗」这类指代句判空是对的。
# 注意：**规则抽参（tool_entity_extract）在规范问句上是 4/4、0 ms**，比所有模型都强。
# 这里只是「规则抽不出的陈述式」的兜底，别指望它挑大梁。
_MODEL = os.environ.get("VTUBER_SMALL_LLM_MODEL", "qwen3:1.7b")
# 上下文必须显式给：qwen3 默认 32768 → 内存 5.3 GB；4096 → 1.9 GB。
# 弹幕短句 + 百科改写（300~500 字）用不到 32k。
_NUM_CTX = int(os.environ.get("VTUBER_SMALL_LLM_CTX", "4096"))
# 常驻 30 分钟：不设的话每次调用都要冷加载（实测首条 1467 ms vs 之后 33 ms）
_KEEP_ALIVE = "30m"

# 0.5B 走 CPU，把显存整个让给 14B + IndexTTS。
# 实测（RTX 5090D，三件共存只剩 1.68G）：CPU 8 线程抽词 801 ms、改写 878 ms，
# 生成 150 tok/s，显存占用 0；GPU 版抽词 33 ms。慢 20 倍，但它在桥的后台跑，
# 不在首音路径上（主服务拿到的是桥查好的成品）。
# **不要改成部分层 offload**：社区一致结论是「全 GPU 或全 CPU，中间最差」——
# 哪怕一层在 CPU，每个 token 都要过 PCIe，速度掉到 30~50% 甚至 1~2 tok/s。
# 线程数也要显式给：默认会开满超线程，实测 8 线程比默认快一倍（801 vs 1528 ms）。
_NUM_GPU = int(os.environ.get("VTUBER_SMALL_LLM_NUM_GPU", "0"))
_NUM_THREAD = int(os.environ.get("VTUBER_SMALL_LLM_THREADS", "8"))

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

# 措辞不要「顺手精简」成判断式：实测 1.7B 在「明日方舟是什么游戏」上判 lookup=false
# （它把这句读成"在问类别"），有效召回 0/4；换成「抄出专有名词」才 2/4、延迟还低 40%。
#
# **绝对不要往这里加反例清单**：写进「这个/那个/这部番」当反例后，1.7B 开始把这些词
# 也当候选，真实弹幕误抽从 1 条涨到 11 条。同一个现象在 14B 抽词、14B 工具调用上都复现过，
# 三次验证：**列反例污染注意力，规则过滤比 prompt 反例可靠。**
#
# **正例有效**（反例有害、正例有益，两者不对称）。
#
# **召回缺陷的教训**：之前 5 个例子全是「中文完整作品名」（明日方舟/星露谷物语/原神/…），
# 模型学成了「只认这种形态」。人工核对 80 条真实弹幕：明确含专名的 8 条（MIO / r6 /
# 卡缇娅 / 2B / 阿夸 / dq / Nova DELA / 黑暗骑士），模型只抽中 2 条 —— **召回 25%**。
# 漏的全是英文缩写、数字代号、中文昵称。
# 改成「明说昵称/缩写/歌名都算 + 各给一个例子」后，同样 8 条抽中 7 条（87.5%），
# 真实弹幕抽中率从 1.2% 升到 15.5% —— 而人工标注的专名提及率本来就是 10%~20%，
# **所以 15.5% 才是对的，1.2% 是漏了 8 倍**。
#
# 别再用「抽中率低」当精度指标：真实弹幕里 10%~20% 的句子确实在提名字。
# 精度要看「抽出来的词是不是真名字」（抽样核过，垃圾约 20/62，主要是 2333/awsl/总督 这类）。
#
# 例子最后一条「这部番真好看 → []」是唯一的反例，用来钉住「代词不算名字」；
# 它没有造成伤害（8 条明确专名仍抽中 7 条），和之前「列一堆指代词当反例」导致误抽暴涨不同。
_SYS_EXTRACT = (
    "从这句话里抄出其中出现的具体名字：作品名、游戏名、角色名、人名、昵称、"
    "英文缩写、歌名。原样抄，不许改字。\n"
    '- 有 → {"entities": ["名字"]}；没有 → {"entities": []}\n\n'
    "例子：\n"
    "「明日方舟是什么游戏」→ {\"entities\": [\"明日方舟\"]}\n"
    "「r6啊」→ {\"entities\": [\"r6\"]}\n"
    "「小卡缇娅节日快乐」→ {\"entities\": [\"卡缇娅\"]}\n"
    "「2B：心疼？」→ {\"entities\": [\"2B\"]}\n"
    "「点歌 Nova DELA」→ {\"entities\": [\"Nova DELA\"]}\n"
    "「崩坏星穹铁道新出的那个角色有点难以评价」→ {\"entities\": [\"崩坏星穹铁道\"]}\n"
    "「我在玩艾尔登法环，卡在女武神了」→ {\"entities\": [\"艾尔登法环\"]}\n"
    "「原神好玩吗」→ {\"entities\": [\"原神\"]}\n"
    "「进击的巨人什么时候完结」→ {\"entities\": [\"进击的巨人\"]}\n"
    "「这部番真好看」→ {\"entities\": []}\n\n"
    "只输出 JSON。"
)

_SYS_REWRITE = (
    "你是直播间的主播。把下面的百科介绍改写成你直播时能直接说出口的一两句话。\n"
    "要求：\n"
    "- 40 字以内，口语化，像跟观众聊天\n"
    "- 只能用原文里的事实，一个字都不要编\n"
    "- 直接给答案，不要「根据资料显示」这种开场白\n"
    "- 只输出要说的那句话，不要解释、不要引号"
)

_WS = re.compile(r"\s+")

# qwen3 系列默认开 thinking，会先吐一段 `思考内容` 再给答案，抽词直接跑偏
# （实测这类任务必须关：开着时 content 里混着推理过程，JSON 解析必然失败）。
# 只对 qwen3 传这个字段——qwen2.5 不认识 `think`，老版本 Ollama 也会拒绝未知字段。
_THINK_OFF = "qwen3" in _MODEL.lower()


def _chat(system_prompt: str, user_text: str, num_predict: int = 64,
          timeout: float = 8.0, force_json: bool = False) -> Optional[str]:
    """调一次 Ollama。任何失败都返回 None，由调用方降级。"""
    body = {
        "model": _MODEL,
        "stream": False,
        "keep_alive": _KEEP_ALIVE,
        "options": {"temperature": 0, "num_predict": num_predict,
                    "num_gpu": _NUM_GPU, "num_thread": _NUM_THREAD,
                    "num_ctx": _NUM_CTX},
        "messages": [{"role": "system", "content": system_prompt},
                     {"role": "user", "content": user_text}],
    }
    if _THINK_OFF:
        body["think"] = False
    if force_json:
        body["format"] = "json"
    try:
        req = urllib.request.Request(
            _OLLAMA + "/api/chat",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with _OPENER.open(req, timeout=timeout) as r:
            payload = json.loads(r.read().decode("utf-8"))
    except Exception as e:                                # noqa: BLE001
        logger.warning(f"小模型调用失败（按无结果处理）：{type(e).__name__}: {e}")
        return None
    return ((payload.get("message") or {}).get("content") or "").strip()


# ------------------------------------------------------------------ 任务 A 抽词

def tool_small_llm_extract(text: str, timeout: float = 6.0) -> Optional[str]:
    """从陈述式句子里抽专名（「明日方舟新出的那个角色…」→ 明日方舟）。

    只负责「抽」，不负责「该不该查」——闸门已经判过了。
    抽出来的词还要过一遍类别词表，因为 0.5B 分不清「专名」和「电影」这种类别词。
    """
    from .tool_entity import tool_entity_is_usable

    raw = _chat(_SYS_EXTRACT, text, num_predict=96, timeout=timeout,
                force_json=True)
    if not raw:
        return None
    try:
        obj = json.loads(raw)
    except Exception:                                     # noqa: BLE001
        return None
    if not isinstance(obj, dict):
        return None
    # 新格式 {"entities": [...]}；兼容老的 {"lookup": true, "entity": "x"}
    ent = ""
    ents = obj.get("entities")
    if isinstance(ents, list) and ents:
        ent = str(ents[0]).strip()
    elif obj.get("lookup"):
        ent = str(obj.get("entity") or "").strip()
    if not ent:
        return None
    # 必须是原句里出现过的字。实测 0.5B 只有 1% 违反（且多是空格/大小写差异），
    # 所以这条不追求抓编造，只挡「模型自己补全了一个不存在的名字」。
    if ent not in text:
        logger.debug(f"小模型抽出的词不在原句里，丢弃：{ent!r}")
        return None
    if not tool_entity_is_usable(ent):
        logger.debug(f"小模型抽出的词不配当搜索词，丢弃：{ent!r}")
        return None
    return ent


# ------------------------------------------------------------------ 试过但删掉的任务
#
# 「这条弹幕该不该回」——2026-12-07 试过用模型判，**删了**，原因不是没调好，
# 是这个任务天生不适合模型。完整数据见台账第 6 条，这里只留结论：
#
#   判据            评估集 100 条   留出集 51 条
#   纯规则·三路      97.5%          94.9%
#   规则 + 1.7B     98.8%          94.9%（与纯规则完全相同 = 零贡献）
#   qwen2.5:14b     52%（全判 0）   —
#   qwen3.6:35b-a3b 67%（全判 0）   —
#   1.7B + 分步骤    74%（最好）      —
#
# **大模型反而更差**，都退化成单一答案。根因：这个判据是结构性的
# （有没有第二人称 / 有没有点名 / 是不是请求），规则天生适合；模型会「过度理解」，
# 把「商店老板：买反甲吗」当成向主播提要求，把「kksk」当成在说话。
#
# 教训（比代码值钱）：
#   ① 不是所有判断都该交给模型 —— 结构性问题用规则，语义问题才用模型；
#   ② prompt 再好也救不了任务错配（4 个变体 × 3 个模型，最好 74%）；
#   ③ 判据的边界要靠评估集量，不能靠「看起来对」。
#
# 如果以后要判语义更复杂的东西（「这句是不是在阴阳怪气」），模型可能用得上；
# 但「该不该回」这条，规则已经到顶了。

# ------------------------------------------------------------------ 任务 D 压要点

# 「我刚才说了什么」的索引。分支主题的 `said` 只存要点（不存全文）——
# 一轮回复 20~45 字，五轮 200 字，全塞进 200 token 的 topic 层立刻超预算。
#
# **为什么这件事必须用模型、不能用规则**（2026-12-07 实测）：
#   规则截前 12 字 → 「这游戏第三关我卡了两天，那」—— 截在半个词上，当不了索引
#   规则抽关键词   → 「游戏/第三关/两天」—— 丢了「卡」这个关键动作
#   小模型         → 「第三关boss二阶段卡了两天」—— 能看出说了什么
# 实测 10 条真实口吻回复：原文依据 10/10（0.82~1.00，零编造）、长度合格 7/10
# （3 条到 14 字，超长由调用方截断）、平均 226 ms。
_SYS_SAID = (
    "把这句话压成一个要点，不超过 10 个字。\n"
    "只写这句话在说什么，不要评价、不要补充。\n"
    "例子：\n"
    "「芙莉莲这个节奏慢得我有点上头，但慢下来反而能看清很多细节」→ 芙莉莲节奏慢但细节多\n"
    "「这游戏第三关我卡了两天，那个boss二阶段太难了」→ 第三关boss卡了两天\n"
    "只输出要点，不要标点符号，不要引号。"
)


def tool_small_llm_said(text: str, max_chars: int = 12,
                        timeout: float = 6.0) -> Optional[str]:
    """把一句回复压成 ≤max_chars 的要点，当「我刚才说了什么」的索引。

    返回 None 表示「压不出来」（调用失败 / 编造 / 空）。**调用方拿 None 时
    应该什么都不记**——记一条编造的要点比不记更坏，下一轮会照着假要点说。

    超长处理：模型偶尔给到 14 字。这里**按最后一个完整词截断**，不硬切——
    硬切会得到「我妈问我天天对着电脑说话是不」这种半截话。
    """
    src = (text or "").strip()
    if len(src) < 6:                      # 太短没有压的必要（「嗯」「对啊」）
        return None
    out = _chat(_SYS_SAID, src, num_predict=32, timeout=timeout)
    if not out:
        return None
    out = out.strip().strip("「」\"'“”。，、；：")
    if not out:
        return None
    # 防编造：**用字符级、不用 bigram 级**。
    # `tool_small_llm_grounded` 是 bigram 覆盖率，它适合「改写百科」（要求保留原文用词）；
    # 但要点是「从原文里挑字重组」，换语序就掉分 —— 实测「芙莉莲节奏慢但细节多」
    # 对原文只有 0.56，会被 0.6 的阈值误杀。字符级能反映「有没有编造新词」，才是要的。
    if not _char_cover(out, src, 0.6):
        logger.info(f"要点没过原文依据校验，丢弃：{out[:20]}")
        return None
    if len(out) > max_chars:
        out = _trim_to_word(out, max_chars)
    return out or None


def _char_cover(output: str, source: str, min_cover: float = 0.6) -> bool:
    """输出的字有多大比例来自原文。用于「压缩/改写」类任务。

    和 `tool_small_llm_grounded` 的区别：那个用 bigram（反映用词 + 语序），
    这个用单字集合（只反映用词）。压缩类任务语序必然变，所以只能查用词。
    """
    o = set(output or "")
    if not o:
        return False
    return len(o & set(source or "")) / len(o) >= min_cover


# ------------------------------------------------------------------ 任务 E 话题推进

# 「下一步聊什么」和「换哪个分支」——两个都**必须用模型**，因为它们是生成任务
# 不是判断任务：从「说过节奏慢」推出「慢节奏适不适合现在的观众」需要语义理解，
# 规则只能拼出「再聊聊节奏」这种原地打转的废话。
#
# 为什么不在压要点那次调用里顺手产出（⑩ 的教训）：压要点是「压缩原文」，
# 推下一步是「生成新内容」，两件事塞一次调用，模型会把要压的内容和要生成的
# 内容混在一起 —— 实测这类混任务会让两边都掉质量。

_SYS_HINT = (
    "根据给定的话题和已经说过的内容，说一个下一步可以聊的角度，不超过 12 个字。\n"
    "要求：\n"
    "- 不要重复已经说过的，要往前推一步\n"
    "- 可以从「观众会怎么想」「和别的作品比」「为什么这样设计」这些角度想\n"
    "- 只输出这个角度，不要解释、不要标点\n"
    "例子：\n"
    "话题：芙莉莲的节奏；已说：节奏慢但细节多\n"
    "→ 慢节奏适不适合现在的观众"
)

_SYS_BRANCH = (
    "根据给定的根话题和已经聊过的分支，换一个新的分支，不超过 10 字。\n"
    "要求：\n"
    "- 必须是根话题下的另一个角度，不要重复已经聊过的\n"
    "- 只输出新分支的名字，不要解释、不要标点\n"
    "例子：\n"
    "根话题：这周看的番；已聊：芙莉莲节奏 / 精灵配音\n"
    "→ 这季还有哪些番值得追"
)


def tool_small_llm_hint(branch: str, said: list, max_chars: int = 18,
                        timeout: float = 6.0) -> Optional[str]:
    """给出「下一步可以聊什么」的一个角度。生成任务，规则做不了。

    返回 None 表示推不出来（调用失败 / 空）。调用方拿 None 时**应该保留原来的
    next_hint**，不要清空 —— 清空会让下一次主动说话退化成「没有方向」。
    """
    branch = (branch or "").strip()
    said = [str(x).strip() for x in (said or []) if str(x).strip()]
    if not branch:
        return None
    user = f"话题：{branch}\n已说：{' / '.join(said[-5:]) or '（还没说什么）'}"
    # num_predict 24：实测 40 时平均 865ms，24 能压到 300ms 左右，
    # 而 12 字的输出用 24 个 token 绰绰有余（中文约 1 字 1 token）。
    out = _chat(_SYS_HINT, user, num_predict=24, timeout=timeout)
    if not out:
        return None
    out = out.strip().strip("「」\"'“”。，、；：→ ")
    # 去掉模型可能带的前缀（「下一步可以聊：」这种）
    for p in ("下一步可以聊", "下一步", "可以聊", "角度"):
        if out.startswith(p):
            out = out[len(p):].lstrip("：: ")
    if not out:
        return None
    # 超长按完整词截断（实测模型会给到 17 字，硬切会得到「…情感共」这种半截话）
    return _trim_to_word(out, max_chars) if len(out) > max_chars else out


def tool_small_llm_branch(root: str, said: list, max_chars: int = 10,
                          timeout: float = 6.0) -> Optional[str]:
    """这一支聊完了，生成一个新分支名。生成任务，规则做不了。

    返回 None 表示想不出来。调用方拿 None 时**应该回到根话题**（把 branch 设成
    root），不要卡在原地 —— 卡住会让主播一直重复同一支。
    """
    root = (root or "").strip()
    said = [str(x).strip() for x in (said or []) if str(x).strip()]
    if not root:
        return None
    user = f"根话题：{root}\n已聊：{' / '.join(said[-6:]) or '（还没聊什么）'}"
    out = _chat(_SYS_BRANCH, user, num_predict=32, timeout=timeout)
    if not out:
        return None
    out = out.strip().strip("「」\"'“”。，、；:→ ")
    if not out or out == root:
        return None
    return out[:max_chars]


def _trim_to_word(text: str, limit: int) -> str:
    """超长时截到最后一个「完整」的位置。

    中文没有空格，所以按虚词/标点断：在 limit 之内找最后一个虚词后面断开。
    找不到就硬截——总比不截好（topic 层预算卡在那里）。
    """
    if len(text) <= limit:
        return text
    head = text[:limit]
    # 常见虚词：在这些字**之后**断，语义更完整（「因为」→ 在「为」后断）
    for i in range(len(head) - 1, 1, -1):
        if head[i] in "的了是在和与但就也都还很太更最":
            return head[:i + 1]
    return head


# ------------------------------------------------------------------ 任务 B 改写
def _bigrams(s: str) -> set:
    s = _WS.sub("", s or "")
    return {s[i:i + 2] for i in range(len(s) - 1)}


def tool_small_llm_grounded(output: str, source: str,
                            min_cover: float = 0.5) -> bool:
    """改写的字词有多少来自原文。低于阈值判为「编的」。

    用字符 bigram 覆盖率：中文没有空格，bigram 能同时反映用词和语序。
    实测「巨人与人类的战争」对「…漫画…连载…衍生作品」覆盖率很低。
    """
    ob, sb = _bigrams(output), _bigrams(source)
    if not ob:
        return False
    return len(ob & sb) / len(ob) >= min_cover


def tool_small_llm_rewrite(question: str, source: str, max_chars: int = 40,
                           timeout: float = 8.0) -> Optional[str]:
    """把百科首段压成能直接念的一两句话。编造或超长都返回 None。"""
    if not source:
        return None
    user = f"观众问的是：{question}\n百科内容：{source[:600]}"
    out = _chat(_SYS_REWRITE, user, num_predict=96, timeout=timeout)
    if not out:
        return None
    out = out.strip().strip("「」\"'“”")
    if not out or len(out) > max_chars:
        return None
    if not tool_small_llm_grounded(out, source):
        logger.info(f"改写没过原文依据校验，丢弃：{out[:40]}")
        return None
    return out

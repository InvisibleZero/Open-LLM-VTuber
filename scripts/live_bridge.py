"""B 站直播弹幕桥（增强版）

相比项目自带的 scripts/run_bilibili_live.py，这个版本补上了真实直播场景必需的处理：

1. 节流与排队：同一时刻只处理一条对话，其余排队；队列满了丢最旧的，避免弹幕刷屏时插话/打断。
2. 过滤：长度、纯符号、复读机、单用户冷却、URL、敏感词黑名单。
3. 带用户名：转成「观众「昵称」说：内容」，让 AI 知道是谁在说话。
4. 礼物 / 舰长 / SC 优先致谢。

用法：
    uv run python scripts/live_bridge.py                # 正式接 B 站直播间（读 conf.yaml 的 room_ids）
    uv run python scripts/live_bridge.py --room 12345   # 临时指定直播间
    uv run python scripts/live_bridge.py --test         # 本地测试：从标准输入读弹幕，不连 B 站

前置：先启动主服务（run_server.py），本桥连 ws://localhost:12393/proxy-ws
"""

import argparse
import asyncio
import json
import os
import re
import sys
import time
from collections import defaultdict, deque

import websockets
from loguru import logger

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)
# 项目包在 src/ 下，桥要复用项目里的抽词模块
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from open_llm_vtuber.live.danmaku_extract import (  # noqa: E402 (src path bootstrap above)
    DANMAKU_EXTRACT_DONE,
    DanmakuExtractWorker,
)

# 说明：项目自带的 /proxy-ws 端点在本版本会返回 500（ProxyHandler 握手异常），
# 所以这里直接连前端用的 /client-ws，功能等价（每条连接是独立会话）。
# 想改用 proxy-ws 时把下面的地址换掉即可。
PROXY_URL = os.environ.get("VTUBER_WS", "ws://localhost:12393/client-ws")

# 进程号文件：本桥启动时写、每 30 秒摸一次时间戳、退出时删。
# 控制台靠它认出「不是自己起的桥」—— 否则面板重启过一次之后，
# 旧桥还在连直播间，控制台却以为没启动，再起一个就变成两个桥抢同一批弹幕。
PID_FILE = os.path.join(PROJECT_ROOT, "logs", "bridge.pid")
PID_HEARTBEAT = 30.0

# ====== 可调参数 ======
MIN_CHAR = 2  # 少于这个字数忽略（单个"啊"没意义）
MAX_CHAR = 60  # 超过这个字数忽略（防刷长文）
USER_COOLDOWN = 20.0  # 同一用户两条弹幕的最小间隔（秒）
DANMAKU_COOLDOWN = 6.0  # 两条对话之间的最小间隔（秒），太短会撞上服务端的会话清理竞态
WAIT_REPLY_TIMEOUT = 30.0  # 等 AI 说完的超时（秒），超时后强制解阻塞
QUEUE_MAX = 6  # 中优先级待处理弹幕上限（高/较高不受此限）
DUPLICATE_WINDOW = 60.0  # 复读检测窗口（秒）
GIFT_MIN_INTERVAL = 8.0  # 两次礼物致谢的最小间隔（秒）

# ====== 优先级与过期（2026-12-07）======
# 原先是一条 asyncio.Queue：满了丢最旧的、不分贵贱 —— SC 被普通弹幕挤掉是常态。
# 现在分四档，数字越小越先出队。
PRIO_HIGH = 0  # SC / 舰长·提督·总督 / 群聊 @主播 —— 付费或明确点名，绝不能漏
PRIO_HIGHISH = 1  # 点名主播且带疑问词 / 付费普通礼物 —— 值得优先，但本质仍是普通弹幕
PRIO_MID = 2  # 普通弹幕（小模型判「可以回」后也落这里）

# 过期：弹幕有时效性，排太久的「在吗」已经没有回的必要。
# 高优先级（付费）永不过期 —— 花了钱，等多久都得回。
EXPIRE_HIGHISH_S = 15.0  # 点名+疑问 的过期时间
EXPIRE_MID_S = 15.0  # 普通弹幕的过期时间
# 15 秒是推算不是实测：按 DANMAKU_COOLDOWN 6 秒 × 2 条反推（最多容忍前面排 2 条）。
# 做成可配就是为了在真直播里看统计再调，别写死。

# 付费普通礼物的门槛：coin_type=='gold' 且实付 ≥ 这个数才算「较高」。
# 1 元 = 1000 金瓜子。B 站最便宜的付费礼物是小花（1 元），先按 1 元跑一周看分布。
GIFT_PAID_MIN_YUAN = 1.0

# 同一时刻高优先级最多排几条：防止 SC 刷屏把队列变成「只处理付费」。
HIGH_MAX = 3

# ====== 主动说话（2026-12-07）======
# 「主播如何自说自话」——上游能力其实早就有了：主服务的 `ai-speak-signal`
# 消息类型会读 `proactive_speak_prompt` 当 user_input，并标记 skip_memory/skip_history。
# **缺的只是桥从不发这个信号**，所以主播永远只在回弹幕。
#
# 什么时候该说、说多久一次，**不写死在桥里**——按企划小类给不同节奏
# （`live_program_current()["idle_policy"]`）：
#   杂谈 topic_branch  15 秒后开口，靠分支主题推进
#   游戏/视频 silent   没视觉能力，硬说只会瞎编，先不主动开口
#
# 本模块只做三件事：算静默时长、按 policy 决定说不说、发信号。
IDLE_SPEAK_DEFAULT = {
    "mode": "silent",
    "idle_after_s": 45,
    "min_gap_s": 60,
    "max_streak": 2,
}

# ====== 动态删除策略（2026-12-07，用户定的「宁删勿滥 + 动态保底」）======
# 基调：宁可少回，不要滥回 —— 主播要有自己的节奏，不能被弹幕牵着走。
# 但「删」不能一刀切：队列空的时候闲着也是闲着，多回几句没成本；
# 队列快满的时候必须狠，否则主播永远在追弹幕。
#
# 三档压力，判据逐档收紧：
#   idle   队列 ≤1 条  → 只删「明确是刷屏」的（kksk/233/颜文字/纯重复）
#   normal 2 ~ 4 条   → 删「既没疑问词、也没指向主播」的陈述
#   tight  ≥5 条（满）  → 只留「该升较高/高」的，其余全删
#
# **满了之后不再「丢最旧」**：改成先跑时间戳清理（清过期），
# 清不掉也照样入队 —— 所以队列**可能短暂超过 QUEUE_MAX**。
# 不会无限涨：tight 档已经把大部分弹幕挡在门外，只有高价值的能进来。
PRESSURE_IDLE_MAX = 1  # ≤1 条算空闲
PRESSURE_TIGHT_MIN = 5  # ≥5 条算紧张（QUEUE_MAX=6，留一格缓冲）

# 纯刷屏判据：命中即「明确不值得回」，idle 档也只删这类
MEME_WORDS = (
    "kksk",
    "awsl",
    "233",
    "hhh",
    "2333",
    "8888",
    "666",
    "来了来了",
    "好耶",
    "泪目",
    "笑死",
    "哈哈",
)
MEME_MAX_LEN = 6  # 刷屏都很短
# 单字刷屏词要**整句就是它**才算，不能「包含即命中」——
# 模拟时抓到的误删：「是草食 不是食草」因为含「草」被判刷屏删掉。
# 同理「草坪」「草木」「草稿」都会被误伤。
MEME_STANDALONE = ("草", "草草", "草草草", "笑", "啊啊", "啊啊啊", "emmm")

# 点名判据（2026-12-07 重写，评估集 100 条上 69.1% → 97.5%）
#
# **旧版为什么不行**：`AT_ME_WORDS = (主播, 老板, up主, 阿夸, 清寒, 沈总)` 只认这几个
# 固定词，在真实弹幕上 must 召回只有 12%（25 条该回只认出 3 条）。真实弹幕里观众
# 很少说「主播」，更多是「你」「咩啊」「鸭鸭」这类昵称，或者干脆不说主语。
#
# **新版靠三条证据**（任一成立）：
#   ① 单数第二人称「你/您」—— 弹幕里「你」天然指主播（或正在对话的对象），
#      这是覆盖面最大的一条，光它就能把 must 召回从 12% 拉到 88%；
#   ② 点名：主播/UP 这类通称 + **本角色名（从 conf 的 character_name 读，不硬编码）**；
#   ③ 纯请求句：请求词 + 动作动词（「表演倒立可以吗」→ 只可能是请求主播）。
#
# **旧版的两个坑**（评估集里抓出来的）：
#   · 「老板」会撞上游戏语境（`商店老板：买反甲吗？`），所以「老板」从点名词里删了，
#     并把「商店老板/超管/房管」列为排除项；
#   · 「谁能给阿夸安利下」是喊话让别人做，不是问主播 —— 加 SHOUT_PATTERNS 排除。
AT_ME_WORDS = ("主播", "up主", "UP主")  # 通称；角色名在 LiveBridge.__init__ 里并进来
# 职业/角色词：句子里出现这些时，「老板」指的是别人不是主播
NOT_HOST_WORDS = ("商店老板", "超管", "房管", "老板娘", "老板键")
# 喊话让别人做，不是问主播
SHOUT_PATTERNS = ("谁能", "有没有人", "谁来", "谁去", "求个", "求求")
# 抱怨/吐槽/建议：自言自语或对别人说
COMPLAIN_PATTERNS = ("为什么没", "建议你", "有什么好看", "有什么好", "凭什么")
QUESTION_WORDS = (
    "吗",
    "呢",
    "?",
    "？",
    "怎么",
    "什么",
    "为什么",
    "多少",
    "哪",
    "谁",
    "几",
    "是不是",
    "能不能",
    "好不好",
    "行不行",
    # 2026-12-07 队列测试抓出来的漏：口语疑问词
    # 「主播你在干嘛」含点名但「干嘛」不在表里 → 判成不是提问，
    # tight 档直接把这条该回的删了。这类口语变体要收全。
    "干嘛",
    "干啥",
    "咋",
    "如何",
    "啥",
    "多久",
    "什么时候",
)
REQUEST_WORDS = ("能不能", "可不可以", "可以吗", "帮我", "给我", "试试", "试一试")
# 动作动词：请求词 + 这些 = 纯请求句（即使没说「你」也只可能是求主播）
REQUEST_VERBS = ("表演", "唱", "说", "跳", "来一个", "来个", "试试", "读", "念")
# 祈使动词：**本身就是请求**，不需要再配「能不能」。
# 「点歌」是 2026-12-07 验证集上抓出来的漏判（v08「奌歌 Believer ?」）——
# 观众打字有错字/繁体，这里收常见变体，否则一漏就漏一整类。
IMPERATIVE_VERBS = ("点歌", "奌歌", "點歌", "点一首", "唱一首", "来一个", "来个")

# 敏感词：命中直接丢弃、不喂给 AI（B 站直播审核严格，宁可错杀）
# 这里是唯一一份名单 —— 控制台「弹幕桥 → 敏感词黑名单」编辑的就是它。
# （以前还会追加项目根的 sensitive_words.txt，2026-11-02 取消：界面删不掉的第二来源，
#   等于「界面上删了、直播里还在拦」）
DEFAULT_SENSITIVE = [
    "加微信",
    "加qq",
    "私聊",
    "代练",
    "刷单",
    "返利",
    "博彩",
    "赌球",
    "网址",
    "http",
    "www.",
    ".com",
    ".cn",
]

URL_PATTERN = re.compile(
    r"(https?://|www\.|\b\w+\.(com|cn|net|top|xyz)\b)", re.IGNORECASE
)
PURE_SYMBOL = re.compile(r"^[\W_]+$")


def load_sensitive_words() -> list:
    """只认本文件里的 DEFAULT_SENSITIVE 这一份名单。

    2026-11-02：取消了「再追加项目根 sensitive_words.txt」的老做法。
    控制台只编辑得到这里的列表，txt 里的词界面看不见、也删不掉 ——
    两个真源的结果就是「界面上删了、直播里还在拦」。现在那个文件如果还在，
    只提醒一句，不再读。
    """
    stray = os.path.join(PROJECT_ROOT, "sensitive_words.txt")
    if os.path.isfile(stray):
        logger.warning(
            "sensitive_words.txt 已不再生效（敏感词只在控制台编辑），"
            "需要保留的词请加进「弹幕桥 → 敏感词黑名单」后删掉该文件"
        )
    return list(DEFAULT_SENSITIVE)


def write_pid_file():
    try:
        os.makedirs(os.path.dirname(PID_FILE), exist_ok=True)
        with open(PID_FILE, "w", encoding="utf-8") as f:
            f.write(str(os.getpid()))
    except OSError as e:
        logger.debug(f"写进程号文件失败：{e}")


def remove_pid_file():
    """只删自己写的那个，别把别人刚写的删了。"""
    try:
        if os.path.isfile(PID_FILE):
            with open(PID_FILE, encoding="utf-8") as f:
                if f.read().strip() == str(os.getpid()):
                    os.remove(PID_FILE)
    except OSError:
        pass


def build_lookup():
    """返回 (专名, 原句) -> 能直接念的一句话；不可用时返回 None。

    为什么放在桥里做：主 AI 现查要等网络（萌娘 658~2500 ms），那才是拖首音的
    东西。桥在排到这条之前有空档，先把「搜词条 → 取首段 → 压成口语」全做完，
    主服务拿到就是成品，**零等待**。
    """
    try:
        sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts"))
        import moegirl_server as mg

        from open_llm_vtuber.mcpp.tool_guard import tool_guard_summarize
        from open_llm_vtuber.mcpp.tool_prefetch import tool_prefetch_first_title
        from open_llm_vtuber.mcpp.tool_small_llm import tool_small_llm_rewrite
    except Exception as e:  # noqa: BLE001
        logger.warning(f"预查百科不可用（桥照常跑，主服务会自己兜底）：{e}")
        return None

    # page 未命中时返回的是「提示」不是内容，必须挡掉——
    # 否则「萌娘百科没有「X」的词条，先用 moegirl_search 找准确标题。」
    # 会被当百科内容念出来（实测压测里就出现了「…好玩吗？ moegirl_search」）。
    _BAD_PAGE = (
        "萌娘百科没有",
        "萌娘百科取词条失败",
        "萌娘百科搜索失败",
        "没有给词条名",
        "没有给搜索词",
    )

    def _lookup(entity: str, question: str):
        try:
            found = mg.moegirl_search(entity, 3)
            title = tool_prefetch_first_title(found)
            if not title:
                # 「进击的巨人的漫画」这种多带了修饰，整句搜不到；剥掉尾部再试一次。
                # 不重试就白查一趟（实测 1535 ms 拿到空）。
                import re as _re

                trimmed = _re.sub(
                    r"的?(漫画|动画|游戏|作品|剧情|角色|系列)$", "", entity
                ).strip()
                if trimmed and trimmed != entity:
                    found = mg.moegirl_search(trimmed, 3)
                    title = tool_prefetch_first_title(found)
            if not title:
                return None
            page = mg.moegirl_page(title)
            if not page or page.startswith(_BAD_PAGE):
                return None
            # 先让 0.5B 压成能念的口语；压不了或判为编造就退回规则摘要
            out = tool_small_llm_rewrite(question, page, 40)
            return out or tool_guard_summarize(page, 80)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"预查异常（{entity}）：{e}")
            return None

    return _lookup


class LiveBridge:
    def __init__(
        self, room_ids, sessdata="", test_mode=False, character_name: str = ""
    ):
        self.room_ids = room_ids
        self.sessdata = sessdata
        self.test_mode = test_mode

        # 点名判据里的「本角色名」从 conf 的 character_name 读，**不硬编码** ——
        # 换角色时判据自动跟着变，不用改代码。空则只用「主播/UP」这类通称。
        self._at_me_words = AT_ME_WORDS
        cn = (character_name or "").strip()
        if cn:
            self._at_me_words = AT_ME_WORDS + (cn,)
            # 姓 + 称呼（「沈清寒」→「沈总」）这类简称靠通用规则猜不出来，
            # 只额外收「名的前两个字」当昵称候选，比如「清寒」。
            if len(cn) >= 3:
                self._at_me_words += (cn[1:],)
        logger.info(f"点名判据词表：{self._at_me_words}")

        self.ws: websockets.WebSocketClientProtocol | None = None
        # 主队列：list 而不是 asyncio.Queue —— Queue 不支持插队，而高优先级必须能排到
        # 中优先级前面。取元素靠 _queue_wake 这个 Event 唤醒，不靠 Queue 的内部阻塞。
        self.queue: list = []
        self._queue_wake = asyncio.Event()
        # **B2 待定区本版不建**：小模型判「该不该回」还没接上，现在所有过了
        # should_skip 的弹幕直接进主队列。等 reply 判据落地时再加 —— 现在建一个
        # 没人写的空 list，只会让人以为分流已经实现了。
        self.busy = False
        self.reply_done = asyncio.Event()
        self.last_reply_time = 0.0
        self.last_gift_time = 0.0
        self.last_user_time = defaultdict(float)
        self.recent_msgs = deque(maxlen=200)
        self.sensitive = load_sensitive_words()
        self.running = True
        # 队列统计：过期移出 / 三档删除 / 优先级分布，每 60 秒随抽词统计打一行。
        # 有这组数才能回答「漏了多少弹幕、按哪一档删的」，否则只能凭感觉。
        self.stat_queue = {
            "high": 0,
            "highish": 0,
            "mid": 0,
            "expired": 0,
            "dropped_idle": 0,
            "dropped_normal": 0,
            "dropped_tight": 0,
        }
        # 旁路抽词器：入队时挂 pending，后台串行抽，等排到这条要开口时结果早就在。
        # 串行是有意的——0.5B 要和主 AI 抢（主 AI 要用它切百科），一次只跑一条，
        # 主 AI 来抢时最多等一条（约 33 ms）。
        self.extract_worker = DanmakuExtractWorker(lookup=build_lookup())
        self._extract_task = None
        # 「这句跟当前企划搭不搭」的累计计数（每 60 秒随抽词统计一起打一行）。
        # 只统计，不丢——先看真实分布里 mismatch 到底有多少，再决定要不要真的清。
        self.stat_fit = {"match": 0, "mismatch": 0}
        # 规则过滤的累计计数（2026-12-07 补）：跳过日志是 debug 级、量又大，
        # 生产环境通常不开 —— 那样就答不上「有多少弹幕根本没进队列」。
        # 这里按原因计数，60 秒打一行，成本是 6 个整数。
        self.stat_skip = defaultdict(int)
        # 主动说话（2026-12-07）：上次主动开口的时间、连续开口次数、最近一次 AI 输出
        self.last_idle_speak_at = 0.0
        self.idle_streak = 0
        self.last_ai_text = ""
        # 待压要点的回复（2026-12-07）。**不在回复时立刻压** ——
        # 那时 TTS 正在合成（5.4 秒），1.7B 抢 CPU 会让 TTS 慢 46%（⑳ 实测）。
        # 攒到「下一次主动说话之前」再压，那时 TTS 早停了，226 ms 完全够。
        self._pending_said = []
        self.stat_said = {"recorded": 0, "skipped": 0, "failed": 0}

    # ---------- 连接后端 ----------
    async def connect_proxy(self):
        while self.running:
            try:
                self.ws = await websockets.connect(
                    PROXY_URL, ping_interval=20, ping_timeout=10
                )
                logger.info(f"已连接主服务 {PROXY_URL}")
                asyncio.create_task(self._recv_loop())
                return True
            except Exception as e:
                logger.error(f"连接主服务失败：{e}，5 秒后重试")
                await asyncio.sleep(5)
        return False

    async def _recv_loop(self):
        """监听后端消息，用于判断 AI 这一轮说完了没有。"""
        try:
            async for raw in self.ws:
                try:
                    # 2026-12-07 改名：原名 `data` 是泛化词（04 册封杀），
                    # 这里实际是「主服务推来的一条 ws 消息」。
                    ws_message = json.loads(raw)
                except Exception:
                    continue
                mtype = ws_message.get("type")
                if mtype == "backend-synth-complete":
                    logger.debug("本轮语音合成完成")
                    self.reply_done.set()
                elif mtype == "full-text":
                    text = ws_message.get("text", "")
                    if text and text not in ("Connection established", "Thinking..."):
                        logger.info(f"[AI] {text[:80]}")
                        # 2026-12-07：存下来给打断用 —— 弹幕插话时要把「说到哪了」
                        # 告诉主服务（interrupt-signal 的 heard_response）。
                        self.last_ai_text = text
                        # 顺手判一下这句有没有推进分支主题。要记的**先攒着**，
                        # 等主动说话前再压成要点（避开 TTS 抢核）。
                        if self._should_record_said(text):
                            self._pending_said.append(text)
                            # **必须截断**：队列一直有弹幕时主播永不主动说话，
                            # `_flush_pending_said` 就不会被调用 —— 不截断的话
                            # 攒的回复会无限涨（压测实测 500 条 = 20KB，8 小时直播更多）。
                            # 而且 flush 只压最后 3 条，前面的本来就白占。
                            if len(self._pending_said) > 10:
                                self._pending_said = self._pending_said[-10:]
                        else:
                            self.stat_said["skipped"] += 1
                elif mtype == "error":
                    logger.warning(f"[后端错误] {str(ws_message)[:120]}")
                    self.reply_done.set()
        except Exception as e:
            logger.warning(f"与主服务的连接断开：{e}")
            self.ws = None

    # ---------- 过滤 ----------
    def should_skip(self, uname: str, text: str) -> str | None:
        t = text.strip()
        if len(t) < MIN_CHAR:
            return "太短"
        if len(t) > MAX_CHAR:
            return "太长"
        if PURE_SYMBOL.match(t):
            return "纯符号"
        if URL_PATTERN.search(t):
            return "含链接"
        low = t.lower()
        for w in self.sensitive:
            if w.lower() in low:
                return "命中黑名单"
        now = time.time()
        if now - self.last_user_time[uname] < USER_COOLDOWN:
            return "该用户冷却中"
        # 复读只看内容、不分是谁：满屏刷同一句话时只答一次，这是故意的。
        for _u, msg, ts in self.recent_msgs:
            if msg == t and now - ts < DUPLICATE_WINDOW:
                return "复读"
        return None

    def remember(self, uname: str, text: str):
        self.last_user_time[uname] = time.time()
        self.recent_msgs.append((uname, text.strip(), time.time()))

    # ---------- 优先级判定 ----------
    def _is_at_me_question(self, text: str) -> bool:
        """这条是不是「在问主播本人」。纯规则、0 ms、不调模型。

        评估集 100 条上：must 召回 24/25、must_not 误判 1/56（97.5%）。
        旧版是 12% 召回 / 5% 误判（69.1%）—— 详见文件头 AT_ME_WORDS 的注释。

        **判据顺序有讲究**：排除项必须在「第二人称」之前判，否则
        「建议你看看公告呢」会因为含「你」被判成该回。
        """
        t = text or ""
        if not t:
            return False
        # 排除：职业词指向别人（「商店老板」不是主播）
        if any(w in t for w in NOT_HOST_WORDS):
            return False
        # 排除：喊话让别人做（「谁能给X安利下」）
        if any(p in t for p in SHOUT_PATTERNS):
            return False
        # 排除：抱怨/吐槽/建议（「为什么没X」「建议你」「有什么好看的」）
        if any(p in t for p in COMPLAIN_PATTERNS):
            return False
        # 排除：「你们/您们」指观众群体
        if "你们" in t or "您们" in t:
            return False

        has_q = any(q in t for q in QUESTION_WORDS)
        has_req = any(r in t for r in REQUEST_WORDS)
        # 祈使动词（点歌/来一个）本身就是请求，不用再配「能不能」
        if any(v in t for v in IMPERATIVE_VERBS):
            return True
        if not (has_q or has_req):
            return False

        # ③ 纯请求句：请求词 + 动作动词，即使没说「你」也只可能是请求主播
        if has_req and any(v in t for v in REQUEST_VERBS):
            return True
        # ① 单数第二人称
        if "你" in t or "您" in t:
            return True
        # ② 点名（通称 + 本角色名）
        if any(w in t for w in self._at_me_words):
            return True
        return False

    def _classify_priority(self, payload: dict) -> int:
        """算这条的优先级。纯规则、0 ms、不调模型。

        **只产出三档**：高（付费/舰队）、较高（点名提问/付费礼物）、中（其余）。
        「删不删」不在这里决定 —— 那是 `_should_drop` 按队列压力动态判的。
        早先设计过第四档 `PRIO_LOW`（判成低就不入队），已删：那是静态判据，
        同一条弹幕不管队列忙不忙都删，跟「宁删勿滥 + 动态保底」冲突。

        2026-12-07：删掉了 `payload.get("at_me")` 那条分支。它读的字段全项目
        没人写 —— 桥只有 B 站入口，没有群聊入口。留个永远为假的分支，
        会让人以为「群聊 @主播 走高优先级」已经生效。真做群聊入口时再加。
        """
        kind = payload.get("kind")
        if kind == "sc" or payload.get("guard_level") in (1, 2, 3):
            return PRIO_HIGH
        if kind == "gift" and payload.get("paid_yuan", 0) >= GIFT_PAID_MIN_YUAN:
            return PRIO_HIGHISH
        if kind == "danmaku" and self._is_at_me_question(payload.get("text", "")):
            return PRIO_HIGHISH
        return PRIO_MID

    # ---------- 动态删除策略 ----------
    def _queue_pressure(self) -> str:
        """当前队列压力。三档决定删除规则松紧。"""
        n = len(self.queue)
        if n <= PRESSURE_IDLE_MAX:
            return "idle"
        if n >= PRESSURE_TIGHT_MIN:
            return "tight"
        return "normal"

    @staticmethod
    def _is_pure_noise(text: str) -> bool:
        """明确是刷屏 —— 短 + 命中刷屏词，或短且无任何疑问/指向。

        idle 档只删这一类：队列空着的时候，连「今天好累啊」这种都值得接一句，
        但「kksk」「2333」这种接不了、也没意义。

        **单字刷屏词（草/笑/啊啊）必须整句等于它才算** —— 包含即命中会误删
        「是草食 不是食草」「草坪」这类正常句子（2026-12-07 模拟时抓到的）。
        """
        t = (text or "").strip()
        if not t:
            return True
        # 整句就是单字刷屏词（或去掉标点后是）
        stripped = re.sub(r"[\W_]+", "", t)
        if stripped in MEME_STANDALONE:
            return True
        low = t.lower()
        if any(w in low for w in MEME_WORDS) and len(t) <= MEME_MAX_LEN + 2:
            return True
        # 纯符号/颜文字：去掉标点后没剩几个字
        if len(stripped) <= 1:
            return True
        return False

    def _should_drop(self, payload: dict, pressure: str) -> bool:
        """这条该不该在入队前就删掉。

        返回 True = 删（不回），False = 入队。

        **付费内容永不删**：SC/舰长/付费礼物，哪怕队列爆了也得回。
        """
        prio = payload.get("prio", PRIO_MID)
        if prio == PRIO_HIGH:
            return False

        t = payload.get("text", "")

        if pressure == "idle":
            # 宽松：只删明确刷屏
            return self._is_pure_noise(t)

        if pressure == "normal":
            # 中等：删「既没疑问词、也没指向主播」的陈述
            # 注意 —— 含疑问词的即使没指向也留着（「过几天能恢复吗」这类该回）
            if any(q in t for q in QUESTION_WORDS):
                return False
            return not self._is_at_me_question(t)

        # tight：只留「该升较高/高」的，其余全删
        # 这一档意味着队列快满了，主播已经追不上，必须只挑最该回的
        #
        # **硬保底**：如果队列已经远超阈值（> QUEUE_MAX 的 2 倍），说明连
        # 「较高」都堆满了 —— 这时候只留付费（PRIO_HIGH），其余全删。
        # 没有这一条，理论上「全是点名提问」能让队列无限涨。
        if len(self.queue) >= QUEUE_MAX * 2:
            return True
        return not self._is_at_me_question(t)

    # ---------- 入队 ----------
    async def on_danmaku(self, uname: str, text: str, uid: str = ""):
        reason = self.should_skip(uname, text)
        if reason:
            self.stat_skip[reason] += 1  # 计数，60 秒统计行里能看到总量
            logger.debug(f"跳过 [{uname}] {text[:20]} —— {reason}")
            # 内存计数会随进程消失，落一条事件才算「为什么这条没回」有据可查。
            self._note_intake_drop(reason, uname, text, uid)
            return
        self.remember(uname, text)
        # uid 必须带上：主服务靠它拼 `bilibili:<uid>` 当记忆主键，
        # 缺了记忆层整轮为空（第 14 条按人隔离全靠这个字段）。
        payload = {"kind": "danmaku", "uname": uname, "text": text.strip()}
        if str(uid or "").strip():
            payload["uid"] = str(uid).strip()
        await self._enqueue(payload)

    async def on_gift(
        self,
        uname: str,
        gift_name: str,
        num: int,
        coin_type: str = "",
        total_coin: int = 0,
        guard_level: int = 0,
    ):
        """礼物 / 舰长 / SC 统一入口。

        2026-12-07：加了 coin_type / total_coin / guard_level 三个形参。原先只有
        礼物名和数量，分不出「1 元小花」和「198 元舰长」，一律按 8 秒限流排队 ——
        付费多的和免费礼物同等待遇，这不合理。

        **免费礼物（银瓜子）仍受 GIFT_MIN_INTERVAL 限流，付费的不受限**：
        限流是为了控密度，不是为了压付费。
        """
        paid_yuan = 0.0
        if coin_type == "gold" and total_coin > 0:
            # 1000 金瓜子 = 1 元。**必须用 total_coin 不能用 price**：
            # 盲盒礼物的 price 是「爆出物的单价」，total_coin 才是实付。
            paid_yuan = total_coin / 1000.0

        now = time.time()
        is_paid = paid_yuan >= GIFT_PAID_MIN_YUAN or guard_level in (1, 2, 3)
        if not is_paid and now - self.last_gift_time < GIFT_MIN_INTERVAL:
            return
        self.last_gift_time = now

        if guard_level in (1, 2, 3):
            kind = "guard"
            label = {1: "总督", 2: "提督", 3: "舰长"}.get(guard_level, "舰队")
            text = f"开通了{label}"
        else:
            kind = "gift"
            text = f"送出了 {gift_name} x{num}"
        payload = {
            "kind": kind,
            "uname": uname,
            "text": text,
            "paid_yuan": paid_yuan,
            "guard_level": guard_level,
        }
        await self._enqueue(payload)

    async def on_super_chat(self, uname: str, message: str, price: int = 0):
        """醒目留言。price 直接是人民币（blivedm 的 SuperChatMessage.price）。"""
        payload = {
            "kind": "sc",
            "uname": uname,
            "text": message,
            "paid_yuan": float(price or 0),
        }
        await self._enqueue(payload)

    def _note_intake(self, payload):
        """接入埋点（坑 1 的数据源）：**只记不判**，判据在 `evaluators/intake.py`。

        为什么记在桥、不记在主服务：桥才是「渠道解析结果」的唯一持有者 ——
        kind / 付费 / uid / 原文都在 payload 里，再往下一层就只剩转述。
        事件结构与 turn 快照的 `sender` / `input` / `kind` 对齐，判据同一份代码能吃两种源。

        埋点失败绝不拖挂直播：观众听不到回复比少一条统计严重得多。
        """
        if getattr(self, "test_mode", False):
            # 测试模式不写：跑测与单测会灌进几十条假弹幕，把「真直播接入水位」冲成好看的数。
            # 要验埋点本身，用一次性的手工调用（或临时把这条去掉）。
            return
        try:
            import panel_events as _pe

            uid = str(payload.get("uid") or "").strip()
            _pe.panel_events_write(
                {
                    "type": "intake",
                    "sender": {
                        "ref": "bilibili:" + uid if uid else "bilibili:",
                        "name": str(payload.get("uname") or ""),
                    },
                    "input": {"raw": str(payload.get("text") or "")},
                    "kind": payload.get("kind"),
                    "prio": payload.get("prio"),
                    "paid_yuan": payload.get("paid_yuan"),
                    "guard_level": payload.get("guard_level"),
                }
            )
        except Exception as e:  # noqa: BLE001
            logger.debug(f"接入埋点失败（不影响直播）：{e}")

    def _note_intake_drop(self, reason, uname, text, uid=""):
        """丢弃埋点：**没进队列的那条也要留痕**。

        为什么必须记：`stat_skip` 只在内存里，60 秒统计行刷完就没了 ——
        「这条为什么没回」事后只剩日志碎片，算不出丢弃原因分布。
        它是坑 1 的另一个出口（进来的都算接入，丢的也算），事件与 intake 同构，只多 `drop_reason`。

        测试模式不写，理由同 `_note_intake`。
        """
        if getattr(self, "test_mode", False):
            return
        try:
            import panel_events as _pe

            uid = str(uid or "").strip()
            _pe.panel_events_write(
                {
                    "type": "intake_drop",
                    "sender": {
                        "ref": "bilibili:" + uid if uid else "bilibili:",
                        "name": str(uname or ""),
                    },
                    "input": {"raw": str(text or "")},
                    "drop_reason": reason,
                }
            )
        except Exception as e:  # noqa: BLE001
            logger.debug(f"丢弃埋点失败（不影响直播）：{e}")

    async def _enqueue(self, payload):
        """排队。2026-12-07 改成四档优先级 + 动态删除 + 过期移出。

        2026-11-02：原来这里有个 priority 形参，礼物传 True，但函数体压根没用它 ——
        礼物并不插队，只是限了个最小间隔。与其留个看着像「优先」的死参数，
        不如老实删掉。**现在这个形参真的生效了**，判据在 _classify_priority。

        **删除策略（2026-12-07 用户定：宁删勿滥 + 动态保底）**：
        按队列压力三档收紧（见 `_should_drop`）——队列空时只删明确刷屏，
        队列快满时只留最该回的。**不再「丢最旧」**：满了先跑时间戳清理，
        清不掉也照样入队，所以队列可能短暂超过 QUEUE_MAX。
        不会无限涨：tight 档已经把大部分弹幕挡在门外。
        """
        prio = self._classify_priority(payload)
        payload["prio"] = prio
        payload["enqueued_at"] = time.time()
        # 每条进来的都记一条接入：判据看 `kind` / 主键 / 控制字符，不看排第几。
        self._note_intake(payload)

        # 统计按档位记，方便事后回答「漏了多少、漏的是哪一档」。
        self.stat_queue[
            {PRIO_HIGH: "high", PRIO_HIGHISH: "highish", PRIO_MID: "mid"}[prio]
        ] += 1

        if prio == PRIO_HIGH:
            n_high = sum(1 for p in self.queue if p.get("prio") == PRIO_HIGH)
            if n_high >= HIGH_MAX:
                logger.warning(
                    f"高优先级已排 {n_high} 条（上限 {HIGH_MAX}），"
                    f"仍入队但请注意队列被付费内容占满：{payload['text'][:20]}"
                )

        # 队列满了：先跑时间戳清理（清过期的）。**清不掉也照样往下走** ——
        # 用户要的是「允许短暂超阈值」，而不是「满了就丢」。
        pressure = self._queue_pressure()
        if len(self.queue) >= QUEUE_MAX:
            before = len(self.queue)
            self._drop_expired()
            if len(self.queue) < before:
                logger.info(f"入队前清理过期 {before}→{len(self.queue)}，腾出空间")
            pressure = self._queue_pressure()  # 清理后压力可能变轻

        # 按当前压力决定删不删
        if self._should_drop(payload, pressure):
            self.stat_queue["dropped_" + pressure] += 1
            logger.info(
                f"按 {pressure} 档删除 [{payload['uname']}] "
                f"{payload['text'][:30]}（队列 {len(self.queue)}）"
            )
            return

        # 插到「同级之后、下一级之前」的位置：高优先级自然排在中优先级前面。
        pos = len(self.queue)
        for i, p in enumerate(self.queue):
            if p.get("prio", PRIO_MID) > prio:
                pos = i
                break
        self.queue.insert(pos, payload)
        self._queue_wake.set()

        # 挂上旁路抽词（不阻塞入队）。payload 是同一个 dict，抽完就地写回
        # payload["entity"] / payload["extract"]，_speak 时直接取。
        # 被 `_should_drop` 删掉的那些在上面就 return 了，走不到这里 ——
        # 所以不抽词的那批自然省掉 1.7B 调用（⑳ 实测满负荷让 TTS 慢 +46%）。
        self.extract_worker.submit(payload)
        # 「这句跟当前企划搭不搭」：纯规则、0 ms，只做标记与统计。
        # 默认不丢（DROP_MISMATCH=False）——观众觉得主播「不理我」的代价，比回错一句大。
        # 真要靠它清弹幕，把开关打开即可，判据本身已在单测里钉住。
        try:
            from live_program import live_program_current
            from open_llm_vtuber.live.danmaku_fit import danmaku_fit_classify

            _kind = (live_program_current() or {}).get("subject_kind")
            payload["fit"] = danmaku_fit_classify(payload.get("text"), _kind)
            if payload["fit"] == "mismatch":
                self.stat_fit["mismatch"] += 1
            elif payload["fit"] == "match":
                self.stat_fit["match"] += 1
        except Exception as e:  # noqa: BLE001
            logger.debug(f"企划匹配判定跳过：{e}")
        names = {PRIO_HIGH: "高", PRIO_HIGHISH: "较高", PRIO_MID: "中"}
        logger.info(
            f"入队[{names.get(prio, '?')}] [{payload['uname']}] "
            f"{payload['text'][:30]}（队列 {len(self.queue)}）"
        )

    def _drop_expired(self):
        """扫全队列移出过期的。

        **扫全队列而不是只看队首**：高优先级插队会让过期的那条排在中间，
        只看队首会漏掉它。移出时留痕（记排了多久），事后能查「漏了多少」。
        """
        now = time.time()
        keep = []
        for p in self.queue:
            prio = p.get("prio", PRIO_MID)
            if prio == PRIO_HIGH:
                keep.append(p)  # 付费内容永不过期
                continue
            limit = EXPIRE_HIGHISH_S if prio == PRIO_HIGHISH else EXPIRE_MID_S
            waited = now - p.get("enqueued_at", now)
            if waited > limit:
                self.stat_queue["expired"] += 1
                logger.info(
                    f"过期移出（等了 {waited:.1f}s > {limit}s）："
                    f"[{p.get('uname', '')}] {p.get('text', '')[:30]}"
                )
            else:
                keep.append(p)
        self.queue = keep

    # ---------- 消费 ----------
    async def worker(self):
        while self.running:
            self._drop_expired()
            if not self.queue:
                # 队列空不是故障：主播继续自说自话（企划层负责），这里只等唤醒。
                # 2026-12-07：等唤醒的同时判一次「该不该主动说话」。
                if self._should_idle_speak():
                    await self._speak_proactive()
                    continue
                self._queue_wake.clear()
                try:
                    await asyncio.wait_for(self._queue_wake.wait(), timeout=1.0)
                except asyncio.TimeoutError:
                    pass
                continue

            payload = self.queue.pop(0)
            # 2026-12-07 补埋点：这一段原先一行日志都没有，「主播为什么没回这条」
            # 只能靠猜。现在能答三问：取出了吗 / 排了多久 / 为什么又丢回去。
            waited = time.time() - payload.get("enqueued_at", time.time())
            logger.info(
                f"取出 [{payload.get('uname', '')}] {payload.get('text', '')[:30]}"
                f"（排了 {waited:.1f}s，队列剩 {len(self.queue)}）"
            )
            # 如果刚才在主动说话，先把被打断的位置告诉主服务，并把分支主题挂起。
            if (
                self.last_idle_speak_at
                and self.last_idle_speak_at >= self.last_reply_time
            ):
                self.idle_streak = 0  # 被打断 = 这一轮自说自话结束
                try:
                    from live_topic import live_topic_save_branch

                    live_topic_save_branch()
                except Exception as e:  # noqa: BLE001
                    logger.debug(f"分支主题挂起失败：{e}")
                await self._send_interrupt(self.last_ai_text)
            # 等上一条说完
            while self.busy:
                await asyncio.sleep(0.3)
            # 排队期间可能已经过期了 —— 再扫一次，避免等完冷却才说出一句凉透的话。
            self._drop_expired()
            if payload not in self.queue and self._is_expired(payload):
                logger.info(
                    f"取出后已过期，丢弃 [{payload.get('uname', '')}] "
                    f"{payload.get('text', '')[:30]}（排了 {waited:.1f}s）"
                )
                continue
            gap = time.time() - self.last_reply_time
            if gap < DANMAKU_COOLDOWN:
                wait_s = DANMAKU_COOLDOWN - gap
                logger.info(f"冷却等待 {wait_s:.1f}s 后再说这条")
                await asyncio.sleep(wait_s)

            await self._speak(payload)

    @staticmethod
    def _is_expired(payload: dict) -> bool:
        prio = payload.get("prio", PRIO_MID)
        if prio == PRIO_HIGH:
            return False
        limit = EXPIRE_HIGHISH_S if prio == PRIO_HIGHISH else EXPIRE_MID_S
        return (time.time() - payload.get("enqueued_at", time.time())) > limit

    # ---------- 分支主题：建 / 记 ----------
    def _ensure_topic(self):
        """分支主题空着就按当前企划建一个。返回当前分支（可能为空）。

        **谁建**：桥。因为切企划、开局都在桥这边看得到，而主服务只负责渲染。
        根话题优先用 `subject`（这一局在玩什么），没有就用 `task_text`。
        """
        try:
            from live_topic import live_topic_current, live_topic_reset
        except Exception:  # noqa: BLE001
            return None
        st, src = live_topic_current()
        if src == "state" and (st.get("branch") or st.get("root_topic")):
            return st
        try:
            from live_program import live_program_current

            cur = live_program_current() or {}
        except Exception:  # noqa: BLE001
            return None
        root = (cur.get("subject") or "").strip() or (
            cur.get("task_text") or ""
        ).strip()
        if not root:
            return None
        # 根话题是整句 task_text 时截一下，它是 prompt 里的一行
        root = root[:20]
        logger.info(
            f"分支主题空着，按企划「{cur.get('label') or cur.get('id')}」建一个：{root}"
        )
        return live_topic_reset(root_topic=root, branch=root)

    def _should_record_said(self, text: str) -> bool:
        """这次回复有没有推进分支主题。纯规则，0 ms。

        **为什么用规则不用模型**：这是结构性问题（「回复里有没有提到当前话题」），
        跟「该不该回」同类 —— 上一轮实测模型 52~74%、规则 97.5%。

        判据：回复里出现分支话题的**任意两字连续片段**（bigram）。
        单字太松（「的」「是」到处有），三字太严（换个说法就中不了）。
        """
        if not text:
            return False
        try:
            from live_topic import live_topic_current

            st, src = live_topic_current()
        except Exception:  # noqa: BLE001
            return False
        if src != "state":
            return False
        topic = (st.get("branch") or "").strip() or (st.get("root_topic") or "").strip()
        if len(topic) < 2:
            return False
        grams = {topic[i : i + 2] for i in range(len(topic) - 1)}
        return any(g in text for g in grams)

    def _flush_pending_said(self):
        """把攒着的回复压成要点写进分支主题。**在主动说话前调**。

        为什么攒着：压要点要调 1.7B（226 ms），回复那一刻 TTS 正在合成，
        抢 CPU 会让合成慢 46%。攒到这时，TTS 早停了。
        """
        if not self._pending_said:
            return
        pending, self._pending_said = self._pending_said, []
        try:
            from live_topic import live_topic_add_said
            from open_llm_vtuber.mcpp.tool_small_llm import tool_small_llm_said
        except Exception as e:  # noqa: BLE001
            logger.debug(f"压要点模块不可用，跳过：{e}")
            self.stat_said["failed"] += len(pending)
            return
        for text in pending[-3:]:  # 最多压 3 条，多了没意义（said 只留 8 条）
            point = tool_small_llm_said(text)
            if not point:
                self.stat_said["failed"] += 1
                continue
            live_topic_add_said(point)
            self.stat_said["recorded"] += 1
            logger.info(f"分支主题记一条：{point}")

    def _refresh_topic_hint(self):
        """该换分支就换，不然就推一个「下一步聊什么」。**主动说话前调**。

        顺序有讲究：先判该不该换（`turns >= max_turns`），换了就不需要 hint
        ——新分支的 hint 要等它自己聊过才知道。
        """
        try:
            from live_topic import (
                live_topic_current,
                live_topic_should_switch,
                live_topic_write,
            )
            from open_llm_vtuber.mcpp.tool_small_llm import (
                tool_small_llm_branch,
                tool_small_llm_hint,
            )
        except Exception as e:  # noqa: BLE001
            logger.debug(f"话题推进模块不可用，跳过：{e}")
            return

        st, src = live_topic_current()
        if src != "state":
            return
        root = (st.get("root_topic") or "").strip()
        branch = (st.get("branch") or "").strip()
        said = st.get("said") or []

        if live_topic_should_switch():
            new_branch = tool_small_llm_branch(root or branch, said)
            if new_branch:
                st["branch"] = new_branch
                st["said"] = []  # 新分支从零开始
                st["turns"] = 0
                st["next_hint"] = ""
                live_topic_write(st)
                logger.info(f"分支聊够 {st.get('max_turns')} 轮，换到：{new_branch}")
            else:
                # 想不出新分支就回根话题，别卡在原地
                st["branch"] = root or branch
                st["said"] = []
                st["turns"] = 0
                st["next_hint"] = ""
                live_topic_write(st)
                logger.info(f"换分支失败，回根话题：{st['branch']}")
            return

        hint = tool_small_llm_hint(branch, said)
        if hint:
            st["next_hint"] = hint
            live_topic_write(st)
            logger.info(f"下一步方向：{hint}")
        # 推不出来就保留原来的 next_hint（不清空，见 tool_small_llm_hint 的说明）

    # ---------- 主动说话 ----------
    def _idle_policy(self) -> dict:
        """当前企划的主动说话节奏。读不到就 silent（宁可不说话，也别瞎说）。"""
        try:
            from live_program import live_program_current

            cur = live_program_current() or {}
            pol = cur.get("idle_policy")
            if isinstance(pol, dict) and pol.get("mode"):
                return {**IDLE_SPEAK_DEFAULT, **pol}
        except Exception as e:  # noqa: BLE001
            logger.debug(f"读企划 idle_policy 失败，按 silent 处理：{e}")
        return dict(IDLE_SPEAK_DEFAULT)

    def _should_idle_speak(self) -> bool:
        """现在该不该主动开口。三个条件全满足才说：

        ① 企划允许（mode != silent）
        ② 队列是空的（有弹幕就让路，观众优先）
        ③ 距上次「说话」够久（含主动发言的最小间隔 + 连续发言降频）
        """
        pol = self._idle_policy()
        if pol.get("mode") == "silent":
            return False
        if self.queue:
            return False
        if self.busy:
            return False

        now = time.time()
        # 「上次说话」取「上次回复弹幕」和「上次主动发言」里更晚的那个 ——
        # 刚回完弹幕就立刻自说自话会显得很怪。
        last_speak = max(self.last_reply_time, self.last_idle_speak_at)
        silence = now - last_speak
        if silence < float(pol.get("idle_after_s") or 45):
            return False

        # 连续主动发言降频：说满 max_streak 次后，间隔翻倍
        gap = float(pol.get("min_gap_s") or 60)
        max_streak = int(pol.get("max_streak") or 2)
        if self.idle_streak >= max_streak:
            gap *= 2
        return (now - self.last_idle_speak_at) >= gap

    async def _speak_proactive(self):
        """发 ai-speak-signal，让主服务按企划主动说一句。

        分支主题的推进**不在这里做** —— 桥不知道模型说了什么。它记在
        `live_topic` 里，由主服务侧按「这次发言有没有推进分支」更新。
        这里只负责「说」和「记账」。
        """
        if not self.ws:
            return
        # 开口之前先把三件事做完：
        # ① 分支主题空着就按企划建一个（不然 topic 层渲染不出来）
        # ② 把攒着的回复压成要点（避开 TTS 抢核，见 _flush_pending_said）
        # ③ 该换分支就换，不然推一个「下一步聊什么」（见 _refresh_topic_hint）
        self._ensure_topic()
        self._flush_pending_said()
        self._refresh_topic_hint()
        self.last_idle_speak_at = time.time()
        self.idle_streak += 1
        self.busy = True
        self.reply_done.clear()
        try:
            await self.ws.send(
                json.dumps({"type": "ai-speak-signal"}, ensure_ascii=False)
            )
            logger.info(
                f"主动说话（连续第 {self.idle_streak} 次，"
                f"队列空，企划 {self._idle_policy().get('mode')}）"
            )
            try:
                await asyncio.wait_for(
                    self.reply_done.wait(), timeout=WAIT_REPLY_TIMEOUT
                )
            except asyncio.TimeoutError:
                logger.warning("主动说话等回复超时")
        except Exception as e:  # noqa: BLE001
            logger.error(f"主动说话发送失败：{e}")
            self.ws = None
        finally:
            self.busy = False
            self.last_reply_time = time.time()
            # 主动发言涨一轮：`turns` 是「这一支自说自话多久了该换」，
            # 只由主动发言推进（回弹幕走 live_topic_add_said，不涨 turns）。
            try:
                from live_topic import live_topic_advance

                live_topic_advance()
            except Exception as e:  # noqa: BLE001
                logger.debug(f"分支主题推进失败：{e}")

    # ---------- 打断 ----------
    async def _send_interrupt(self, heard_text: str):
        """弹幕来了要插话：先告诉主服务「我听到你说到哪了」。

        `heard_response` 是**已经播出去的内容**，主服务拿它把被打断的这半句
        记进上下文，否则模型不知道自己刚才说到一半被打断了。

        注意：这里不打断正在播的音频（那是前端/主服务的事），
        只做「记录 + 让下一轮接着聊」。
        """
        if not self.ws:
            return
        try:
            await self.ws.send(
                json.dumps(
                    {"type": "interrupt-signal", "text": heard_text or ""},
                    ensure_ascii=False,
                )
            )
            logger.info(f"已发打断信号（听到 {len(heard_text or '')} 字）")
        except Exception as e:  # noqa: BLE001
            logger.warning(f"打断信号发送失败：{e}")

    async def _speak(self, payload):
        if not self.ws:
            logger.warning("主服务未连接，跳过这条")
            return
        # 只发「谁说了什么」，不拼句子：
        # 以前这里拼成「观众「X」在弹幕里说：…」，等于在桥这个进程里又造了一处
        # 提示词拼装点；现在抬头由 prompt_stack 统一加，且观众原话永远只是数据。
        # 礼物致谢这类「这一轮的任务」走 task_hint，由企划层交给模型，
        # 不塞进观众原话里（塞进去就变成「数据里夹着指令」）。
        body = {
            "type": "text-input",
            "text": payload["text"],
            "sender": {
                "uid": str(payload.get("uid") or ""),
                "name": str(payload.get("uname") or ""),
            },
        }
        # 旁路抽词的结果随消息带下去：主服务拿到就直接查，不用再等一次小模型。
        # 只在「抽完了且有词」时带 —— pending/failed 不带，主服务会自己兜底。
        if payload.get("extract") == DANMAKU_EXTRACT_DONE and payload.get("entity"):
            body["lookup_entity"] = payload["entity"]
        elif payload.get("extract") != DANMAKU_EXTRACT_DONE:
            logger.info(f"这条还没抽完（{payload.get('extract')}），主服务会自己兜底")
        # 已经查好的百科内容直接随消息带下去：主服务拼进上下文就行，不用等网络
        if payload.get("lookup_text"):
            body["lookup_text"] = payload["lookup_text"]
        if payload["kind"] in ("gift", "guard", "sc"):
            # 2026-12-07：原先只判 "gift"，而舰长/SC 现在是独立 kind，
            # 不改这里会漏掉 task_hint，模型就不知道这条是致谢任务。
            body["task_hint"] = "这条是礼物 / 舰长 / SC，用一句话表示感谢。"
        self.busy = True
        self.reply_done.clear()
        try:
            await self.ws.send(json.dumps(body, ensure_ascii=False))
            logger.info(f"发送给 AI：{payload['uname']} {payload['text'][:40]}")
            try:
                await asyncio.wait_for(
                    self.reply_done.wait(), timeout=WAIT_REPLY_TIMEOUT
                )
            except asyncio.TimeoutError:
                logger.warning("等待回复超时，继续下一条")
        except Exception as e:
            logger.error(f"发送失败：{e}")
            self.ws = None
        finally:
            self.busy = False
            self.last_reply_time = time.time()

    # ---------- B 站接入 ----------
    async def run_bilibili(self):
        import blivedm
        from blivedm.handlers import BaseHandler
        from blivedm.models import web as web_models

        bridge = self

        class Handler(BaseHandler):
            def _on_danmaku(self, client, message: web_models.DanmakuMessage):
                # uid 一起传：主服务用它当记忆主键（`bilibili:<uid>`）。
                # 2026-12-09 之前这里只传 uname/msg，弹幕路径的 sender_ref 一直是空的。
                asyncio.create_task(
                    bridge.on_danmaku(
                        message.uname,
                        message.msg,
                        uid=str(getattr(message, "uid", "") or ""),
                    )
                )

            def _on_gift(self, client, message):
                try:
                    # 2026-12-07：把 coin_type / total_coin 传下去。
                    # **免费礼物（银瓜子）也照传** —— 分档在 on_gift 里做，
                    # 这里只负责如实转交，别在这层先筛掉。
                    asyncio.create_task(
                        bridge.on_gift(
                            message.uname,
                            message.gift_name,
                            message.num,
                            coin_type=getattr(message, "coin_type", "") or "",
                            total_coin=int(getattr(message, "total_coin", 0) or 0),
                            guard_level=int(getattr(message, "guard_level", 0) or 0),
                        )
                    )
                except Exception as e:
                    logger.debug(f"礼物处理异常：{e}")

            def _on_buy_guard(self, client, message):
                try:
                    # 舰长/提督/总督：guard_level 1=总督 2=提督 3=舰长，走高优先级。
                    asyncio.create_task(
                        bridge.on_gift(
                            message.username or message.uname,
                            "舰队",
                            1,
                            coin_type="gold",
                            total_coin=int(getattr(message, "price", 0) or 0),
                            guard_level=int(getattr(message, "guard_level", 0) or 0),
                        )
                    )
                except Exception as e:
                    logger.debug(f"舰长处理异常：{e}")

            def _on_super_chat(self, client, message):
                try:
                    # SC 的 price 直接是人民币，不用换算。
                    asyncio.create_task(
                        bridge.on_super_chat(
                            message.uname,
                            message.message,
                            price=int(getattr(message, "price", 0) or 0),
                        )
                    )
                except Exception as e:
                    logger.debug(f"SC 处理异常：{e}")

        import aiohttp

        cookies = {}
        if self.sessdata:
            cookies["SESSDATA"] = self.sessdata

        async with aiohttp.ClientSession(cookies=cookies) as session:
            clients = []
            for room_id in self.room_ids:
                client = blivedm.BLiveClient(room_id, session=session)
                client.set_handler(Handler())
                client.start()
                clients.append(client)
                logger.info(f"已连接直播间 {room_id}，开始接收弹幕")

            try:
                while self.running:
                    await asyncio.sleep(1)
            finally:
                for c in clients:
                    await c.stop_and_close()

    # ---------- 本地测试 ----------
    async def run_test(self):
        logger.info(
            "测试模式：从标准输入读弹幕，格式「昵称 内容」（留空则用默认观众名）"
        )
        loop = asyncio.get_running_loop()

        def read_stdin():
            for line in sys.stdin:
                line = line.strip()
                if not line:
                    continue
                if " " in line:
                    uname, text = line.split(" ", 1)
                else:
                    uname, text = "测试观众", line
                asyncio.run_coroutine_threadsafe(self.on_danmaku(uname, text), loop)

        import threading

        threading.Thread(target=read_stdin, daemon=True).start()
        while self.running:
            await asyncio.sleep(1)

    async def _pid_heartbeat(self):
        """每 30 秒摸一次进程号文件的时间戳。

        控制台不看「PID 还存不存在」，只看这个时间戳新不新鲜 ——
        被强杀时文件删不掉，时间戳自然会过期，不会把死桥认成活桥。
        """
        while self.running:
            try:
                os.utime(PID_FILE, None)
            except OSError:
                pass
            await asyncio.sleep(PID_HEARTBEAT)

    async def main(self):
        if not await self.connect_proxy():
            return
        asyncio.create_task(self._pid_heartbeat())
        asyncio.create_task(self.worker())
        # 抽词独立一条协程：和 worker 并行，但不消费主队列（旁路）
        self._extract_task = asyncio.create_task(self.extract_worker.run())
        asyncio.create_task(self._extract_stat_loop())
        if self.test_mode:
            await self.run_test()
        else:
            await self.run_bilibili()

    async def _extract_stat_loop(self):
        """每 60 秒把抽词统计打一行，方便事后查「抽词跟不跟得上」。

        2026-12-07：加了队列统计。有这组数才能回答「漏了多少弹幕、漏的是哪一档」，
        否则只能凭感觉。过期移出和溢出丢弃都计数。
        """
        while self.running:
            await asyncio.sleep(60)
            fit = self.stat_fit
            q = self.stat_queue
            logger.info(
                "[抽词统计] "
                + self.extract_worker.stat_line()
                + f" | 企划匹配 一致{fit['match']} 不搭{fit['mismatch']}"
                + f" | 队列 高{q['high']} 较高{q['highish']} 中{q['mid']} "
                f"过期{q['expired']} "
                f"删(空{q['dropped_idle']}/中{q['dropped_normal']}/"
                f"满{q['dropped_tight']}) 现存{len(self.queue)}"
                + f" | 规则跳过 {sum(self.stat_skip.values())}"
                + (f"（{dict(self.stat_skip)}）" if self.stat_skip else "")
                + f" | 分支主题 记{self.stat_said['recorded']} "
                f"不相关{self.stat_said['skipped']} "
                f"压不出{self.stat_said['failed']}"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--room", type=int, help="直播间 ID（不填则读 conf.yaml）")
    parser.add_argument(
        "--test", action="store_true", help="本地测试模式，从标准输入读弹幕"
    )
    args = parser.parse_args()

    logger.remove()
    logger.add(sys.stderr, diagnose=False)

    # 桥日志落盘：只打到 stderr（控制台窗口），进程一关就丢，事后无法
    # 排查「这条弹幕被拦了吗 / 抽词命中没 / 预查查到没」。落成按天分文件、留 7 天。
    # enqueue=True 让写盘走后台线程，不阻塞桥的 asyncio 事件循环（抽词/ws 都靠它）。
    _log_dir = os.path.join(PROJECT_ROOT, "logs")
    os.makedirs(_log_dir, exist_ok=True)
    logger.add(
        os.path.join(_log_dir, "bridge_{time:YYYY-MM-DD}.log"),
        rotation="00:00",
        retention="7 days",
        encoding="utf-8",
        enqueue=True,
        diagnose=False,
    )

    room_ids, sessdata, character_name = [], "", ""
    if args.room:
        room_ids = [args.room]
    else:
        try:
            from src.open_llm_vtuber.config_manager.utils import (
                read_yaml,
                validate_config,
            )

            cfg = validate_config(read_yaml(os.path.join(PROJECT_ROOT, "conf.yaml")))
            room_ids = list(cfg.live_config.bilibili_live.room_ids)
            sessdata = cfg.live_config.bilibili_live.sessdata or ""
            # 角色名给点名判据用（「沈清寒」→ 观众喊「清寒」也算点名）
            character_name = getattr(cfg.character_config, "character_name", "") or ""
        except Exception as e:
            logger.error("读取 conf.yaml 失败：{}", type(e).__name__)

    if not args.test and not room_ids:
        logger.error(
            "没有直播间 ID，请在 conf.yaml 的 live_config.bilibili_live.room_ids 填入，或用 --room 指定"
        )
        return

    bridge = LiveBridge(
        room_ids, sessdata, test_mode=args.test, character_name=character_name
    )
    write_pid_file()
    try:
        asyncio.run(bridge.main())
    except KeyboardInterrupt:
        logger.info("弹幕桥已停止")
    finally:
        # 正常退出、Ctrl+C、异常退出都走到这里；被强杀时删不掉，
        # 但时间戳过了 90 秒控制台就不会再认它
        remove_pid_file()
        # 2026-12-07：直播收尾——临时记忆按提及次数晋升或归档。
        # 放在 finally 里是因为「下播」最常发生在 Ctrl+C / 关窗口，
        # 那些路径不会走正常返回。失败只告警，不能因为收尾失败就吞掉退出。
        try:
            from rag.rag_activity import (
                rag_activity_close_session,
                rag_activity_session_stats,
            )

            before = rag_activity_session_stats()
            res = rag_activity_close_session()
            logger.info(
                f"直播收尾：晋升 {res['promoted']} 条 / 归档 {res['archived']} 条 "
                f"/ 已有长期 {res['kept']} 条"
                f"（收尾前 临时 {before.get('live_session', 0)} 条）"
            )
        except Exception as e:  # noqa: BLE001
            logger.warning(f"直播收尾失败（不影响退出）：{type(e).__name__}: {e}")


if __name__ == "__main__":
    main()

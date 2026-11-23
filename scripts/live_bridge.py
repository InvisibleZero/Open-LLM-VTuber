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
from typing import Optional

import websockets
from loguru import logger

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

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
MIN_CHAR = 2                 # 少于这个字数忽略（单个"啊"没意义）
MAX_CHAR = 60                # 超过这个字数忽略（防刷长文）
USER_COOLDOWN = 20.0         # 同一用户两条弹幕的最小间隔（秒）
DANMAKU_COOLDOWN = 6.0       # 两条对话之间的最小间隔（秒），太短会撞上服务端的会话清理竞态
WAIT_REPLY_TIMEOUT = 30.0    # 等 AI 说完的超时（秒），超时后强制解阻塞
QUEUE_MAX = 6                # 待处理弹幕上限
DUPLICATE_WINDOW = 60.0      # 复读检测窗口（秒）
GIFT_MIN_INTERVAL = 8.0      # 两次礼物致谢的最小间隔（秒）

# 敏感词：命中直接丢弃、不喂给 AI（B 站直播审核严格，宁可错杀）
# 这里是唯一一份名单 —— 控制台「弹幕桥 → 敏感词黑名单」编辑的就是它。
# （以前还会追加项目根的 sensitive_words.txt，2026-11-02 取消：界面删不掉的第二来源，
#   等于「界面上删了、直播里还在拦」）
DEFAULT_SENSITIVE = [
    "加微信", "加qq", "私聊", "代练", "刷单", "返利", "博彩", "赌球",
    "网址", "http", "www.", ".com", ".cn",
]

URL_PATTERN = re.compile(r"(https?://|www\.|\b\w+\.(com|cn|net|top|xyz)\b)", re.I)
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


class LiveBridge:
    def __init__(self, room_ids, sessdata="", test_mode=False):
        self.room_ids = room_ids
        self.sessdata = sessdata
        self.test_mode = test_mode

        self.ws: Optional[websockets.WebSocketClientProtocol] = None
        self.queue: asyncio.Queue = asyncio.Queue(maxsize=QUEUE_MAX)
        self.busy = False
        self.reply_done = asyncio.Event()
        self.last_reply_time = 0.0
        self.last_gift_time = 0.0
        self.last_user_time = defaultdict(float)
        self.recent_msgs = deque(maxlen=200)
        self.sensitive = load_sensitive_words()
        self.running = True

    # ---------- 连接后端 ----------
    async def connect_proxy(self):
        while self.running:
            try:
                self.ws = await websockets.connect(PROXY_URL, ping_interval=20, ping_timeout=10)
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
                    data = json.loads(raw)
                except Exception:
                    continue
                mtype = data.get("type")
                if mtype == "backend-synth-complete":
                    logger.debug("本轮语音合成完成")
                    self.reply_done.set()
                elif mtype == "full-text":
                    text = data.get("text", "")
                    if text and text not in ("Connection established", "Thinking..."):
                        logger.info(f"[AI] {text[:80]}")
                elif mtype == "error":
                    logger.warning(f"[后端错误] {str(data)[:120]}")
                    self.reply_done.set()
        except Exception as e:
            logger.warning(f"与主服务的连接断开：{e}")
            self.ws = None

    # ---------- 过滤 ----------
    def should_skip(self, uname: str, text: str) -> Optional[str]:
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

    # ---------- 入队 ----------
    async def on_danmaku(self, uname: str, text: str):
        reason = self.should_skip(uname, text)
        if reason:
            logger.debug(f"跳过 [{uname}] {text[:20]} —— {reason}")
            return
        self.remember(uname, text)
        payload = {"kind": "danmaku", "uname": uname, "text": text.strip()}
        await self._enqueue(payload)

    async def on_gift(self, uname: str, gift_name: str, num: int):
        now = time.time()
        if now - self.last_gift_time < GIFT_MIN_INTERVAL:
            return
        self.last_gift_time = now
        payload = {"kind": "gift", "uname": uname, "text": f"送出了 {gift_name} x{num}"}
        await self._enqueue(payload)

    async def _enqueue(self, payload):
        """排队。

        2026-11-02：原来这里有个 priority 形参，礼物传 True，但函数体压根没用它 ——
        礼物并不插队，只是限了个最小间隔。与其留个看着像「优先」的死参数，
        不如老实删掉：礼物和普通弹幕排同一条队，靠 GIFT_MIN_INTERVAL 控密度。
        """
        if self.queue.full():
            try:
                dropped = self.queue.get_nowait()
                logger.warning(f"队列已满，丢弃：{dropped.get('text', '')[:20]}")
            except asyncio.QueueEmpty:
                pass
        await self.queue.put(payload)
        logger.info(f"入队 [{payload['uname']}] {payload['text'][:30]}（队列 {self.queue.qsize()}）")

    # ---------- 消费 ----------
    async def worker(self):
        while self.running:
            payload = await self.queue.get()
            # 等上一条说完
            while self.busy:
                await asyncio.sleep(0.3)
            gap = time.time() - self.last_reply_time
            if gap < DANMAKU_COOLDOWN:
                await asyncio.sleep(DANMAKU_COOLDOWN - gap)

            await self._speak(payload)
            self.queue.task_done()

    async def _speak(self, payload):
        if not self.ws:
            logger.warning("主服务未连接，跳过这条")
            return
        # 只发「谁说了什么」，不拼句子：
        # 以前这里拼成「观众「X」在弹幕里说：…」，等于在桥这个进程里又造了一处
        # 提示词拼装点；现在抬头由 prompt_stack 统一加，且观众原话永远只是数据。
        # 礼物致谢这类「这一轮的任务」走 task_hint，由企划层交给模型，
        # 不塞进观众原话里（塞进去就变成「数据里夹着指令」）。
        body = {"type": "text-input", "text": payload["text"],
                "sender": {"uid": str(payload.get("uid") or ""),
                           "name": str(payload.get("uname") or "")}}
        if payload["kind"] == "gift":
            body["task_hint"] = "这条是礼物 / 舰长 / SC，用一句话表示感谢。"

        self.busy = True
        self.reply_done.clear()
        try:
            await self.ws.send(json.dumps(body, ensure_ascii=False))
            logger.info(f"发送给 AI：{payload['uname']} {payload['text'][:40]}")
            try:
                await asyncio.wait_for(self.reply_done.wait(), timeout=WAIT_REPLY_TIMEOUT)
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
                asyncio.create_task(bridge.on_danmaku(message.uname, message.msg))

            def _on_gift(self, client, message):
                try:
                    asyncio.create_task(
                        bridge.on_gift(message.uname, message.gift_name, message.num)
                    )
                except Exception as e:
                    logger.debug(f"礼物处理异常：{e}")

            def _on_buy_guard(self, client, message):
                try:
                    asyncio.create_task(
                        bridge.on_gift(message.uname, "舰长", 1)
                    )
                except Exception as e:
                    logger.debug(f"舰长处理异常：{e}")

            def _on_super_chat(self, client, message):
                try:
                    asyncio.create_task(
                        bridge.on_gift(message.uname, "醒目留言", 1)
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
        logger.info("测试模式：从标准输入读弹幕，格式「昵称 内容」（留空则用默认观众名）")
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
        if self.test_mode:
            await self.run_test()
        else:
            await self.run_bilibili()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--room", type=int, help="直播间 ID（不填则读 conf.yaml）")
    parser.add_argument("--test", action="store_true", help="本地测试模式，从标准输入读弹幕")
    args = parser.parse_args()

    room_ids, sessdata = [], ""
    if args.room:
        room_ids = [args.room]
    else:
        try:
            from src.open_llm_vtuber.config_manager.utils import read_yaml, validate_config

            cfg = validate_config(read_yaml(os.path.join(PROJECT_ROOT, "conf.yaml")))
            room_ids = list(cfg.live_config.bilibili_live.room_ids)
            sessdata = cfg.live_config.bilibili_live.sessdata or ""
        except Exception as e:
            logger.error(f"读取 conf.yaml 失败：{e}")

    if not args.test and not room_ids:
        logger.error("没有直播间 ID，请在 conf.yaml 的 live_config.bilibili_live.room_ids 填入，或用 --room 指定")
        return

    bridge = LiveBridge(room_ids, sessdata, test_mode=args.test)
    write_pid_file()
    try:
        asyncio.run(bridge.main())
    except KeyboardInterrupt:
        logger.info("弹幕桥已停止")
    finally:
        # 正常退出、Ctrl+C、异常退出都走到这里；被强杀时删不掉，
        # 但时间戳过了 90 秒控制台就不会再认它
        remove_pid_file()


if __name__ == "__main__":
    main()

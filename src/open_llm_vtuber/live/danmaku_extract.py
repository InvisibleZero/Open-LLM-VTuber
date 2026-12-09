# -*- coding: utf-8 -*-
"""弹幕队列的旁路提取器：入队就挂 pending，后台串行逐条抽词，消费方直接拿结果。

为什么放在桥这一层、而不是等主 AI 收到消息再抽：
    弹幕是实时滚动的。等主 AI 决定回哪一条时再抽，抽词就落在首音路径上
    （+33 ms 起步、模型冷启动时 +1500 ms）。而在桥里提前抽，等排到这条
    要开口时结果早就在了。

**串行的范围：只在「0.5B 的多次抽词之间」，不是 0.5B 挡主模型**
    0.5B 与主模型（14B）是**并行**的两个模型：各有各的 runner、各占各的显存，
    抽词既不占 14B 的算力，也不挡 14B 生成。真正会排队的是「桥的抽词」与
    「主服务的百科改写」——这两者打的是同一个 0.5B。串行保证主服务来抢时
    最多等一条（约 33 ms），而不是排在五条后面。
    并发抽词看着快，实际是把自己的延迟转嫁给前台，所以这里故意不做并发。

**脏标记（`extract` 字段）三态**
    `pending` 还没抽 / `done` 抽完了（`entity` 可能是 None，代表这句没东西可抽）
    / `failed` 抽挂了或积压被丢。
    「done + entity 为空」和「pending」必须能分开——前者是结论，后者是未知。

**为什么不只抽词，还把百科查完**
    主 AI 那一轮如果要现查，它就得等网络（实测萌娘 658~2500 ms），那才是真正
    拖住首音的东西——0.5B 只忙 38 ms。桥在排到这条之前有充足空档（等上一条
    说完 + 冷却间隔），把「抽词 → 查百科 → 压成口语」全做完，主服务拿到就是
    成品，**零等待**。这样 0.5B 与主模型才是真的并行：各算各的，谁也不等谁。
"""

import asyncio
import time
from collections import deque
from typing import Any, Callable, Deque, Dict, Optional

from loguru import logger

DANMAKU_EXTRACT_PENDING = "pending"
DANMAKU_EXTRACT_DONE = "done"
DANMAKU_EXTRACT_FAILED = "failed"


def _default_extract(text: str) -> Optional[str]:
    """默认抽词：闸门放行的走规则优先，其余交给模型。

    **规则只对规范问句强，对真实弹幕很弱。** 实测（400 条真实 VTuber 弹幕）：
      · 纯模型          抽中 1.0%（4 条，全是真专名）
      · 规则优先 + 破例  抽中 14.0%（56 条，全是「要不要来康康」「谁都打」这种）
      · 负样本（带货）   纯模型 0% → 规则优先 32.5%（「什么时候能发货」「送啥」）
    所以规则**只在闸门已经放行时**用——那时候句子是「专名 + 疑问」的结构，规则 4/4、0 ms。
    闸门没放行的句子一律交模型：模型的精度是 100%，规则的是随机。

    为什么不给 `deny:no_domain` 破例：「星露谷物语好玩吗」这类句子里没有类别词，
    闸门必然 deny，曾经破例让规则去抽——结果真实弹幕多抽了 13 个百分点的垃圾。
    而这类句子交给模型同样能抽对（few-shot 里就有这个例子），破例是纯亏。

    **2026-12-04 再次验证（标准答案评估⑯ 后）**：一度改成「规则优先 + 模型兜底」，
    94 条标准答案上 B 层 15→29/30 看着很香，但 A 层样本对「带问号的弹幕」采样不足；
    400 条真实弹幕回归立刻暴露会查 **52/400（基线 3~5）**——规则把「没开吗」「纸巾节？」
    这类问句也抽成近整句去查。**回退到本版。** 教训：评估的 A 层 84 条里「未抽中」
    只有 24 条随机样本，问句占比远低于真实弹幕，测不出这个。
    """
    from ..mcpp.tool_gate import tool_gate_decide

    try:
        from ..mcpp.tool_entity import tool_entity_extract

        verdict = tool_gate_decide(text)
        if verdict.get("allow"):
            plan = tool_entity_extract(text, verdict.get("domain"))
            got = (plan or {}).get("args", {}).get("query")
            if got:
                return got
    except Exception as e:                                # noqa: BLE001
        logger.debug(f"规则抽参不可用，退回小模型：{e}")

    try:
        from ..mcpp.tool_small_llm import tool_small_llm_extract
        return tool_small_llm_extract(text)
    except Exception as e:                                # noqa: BLE001
        logger.warning(f"抽词模块不可用，本条按未抽处理：{e}")
        return None


class DanmakuExtractWorker:
    """带脏标记的串行提取器。

    用法：
        w = DanmakuExtractWorker()
        asyncio.create_task(w.run())
        w.submit(payload)      # payload 与主队列里是同一个 dict
        # 之后 payload["entity"] / payload["extract"] 会被就地写好
    """

    def __init__(
        self,
        extract: Optional[Callable[[str], Optional[str]]] = None,
        lookup: Optional[Callable[[str, str], Optional[str]]] = None,
        max_backlog: int = 30,
        idle_sleep: float = 0.05,
        extract_timeout: float = 6.0,
        lookup_timeout: float = 8.0,
    ) -> None:
        self._extract = extract or _default_extract
        # lookup(entity, 原句) -> 能直接念的一句话；None 表示没查到。
        # 给了就在抽到 entity 后顺带查完，主服务拿到的就是成品。
        self._lookup = lookup
        # **单条硬超时**：抽词和预查都不能无限等。实测出现过预查 17.3 秒，
        # 串行下后面所有弹幕全停摆。超时就当没查到，继续下一条
        # （线程还在后台跑，但它自己的 HTTP 超时会收尾）。
        self._extract_timeout = extract_timeout
        self._lookup_timeout = lookup_timeout
        self._items: Deque[Dict[str, Any]] = deque()
        self._wake = asyncio.Event()
        self._max_backlog = max_backlog
        self._idle_sleep = idle_sleep
        self._running = False
        # 可追踪：桥每隔一段会把这几个数打进日志
        self.stat = {"submitted": 0, "done": 0, "hit": 0,
                     "empty": 0, "failed": 0, "dropped": 0, "ms_total": 0,
                     "lookup_hit": 0, "lookup_miss": 0, "lookup_ms": 0,
                     "timeout": 0}

    # ---------------- 对外 ----------------

    def submit(self, payload: Dict[str, Any]) -> str:
        """入队等抽。返回脏标记初值（便于调用方立刻判断）。"""
        payload["entity"] = None
        payload["extract"] = DANMAKU_EXTRACT_PENDING
        if len(self._items) >= self._max_backlog:
            # 积压说明抽词跟不上弹幕速度。丢最旧的——它多半已经被消费掉了。
            old = self._items.popleft()
            old["extract"] = DANMAKU_EXTRACT_FAILED
            self.stat["dropped"] += 1
            logger.warning(
                f"抽词积压超过 {self._max_backlog} 条，丢弃："
                f"{(old.get('text') or '')[:20]}"
            )
        self._items.append(payload)
        self.stat["submitted"] += 1
        self._wake.set()
        return DANMAKU_EXTRACT_PENDING

    def backlog(self) -> int:
        return len(self._items)

    def stop(self) -> None:
        self._running = False
        self._wake.set()

    async def run(self) -> None:
        """串行主循环：取一条、抽一条、写回，再取下一条。"""
        self._running = True
        logger.info("弹幕抽词器已启动（串行，一次一条）")
        while self._running:
            if not self._items:
                self._wake.clear()
                try:
                    await asyncio.wait_for(self._wake.wait(), timeout=1.0)
                except asyncio.TimeoutError:
                    pass
                continue

            payload = self._items.popleft()
            text = (payload.get("text") or "").strip()
            if not text:
                payload["extract"] = DANMAKU_EXTRACT_DONE
                continue

            t0 = time.time()
            ent: Optional[str] = None
            try:
                # 放线程里跑：0.5B 是同步 HTTP，别把桥的 ws 循环挡住。
                # 再加一层硬超时：等不到就放弃，队列不能因为一条卡死。
                ent = await asyncio.wait_for(
                    asyncio.to_thread(self._extract, text),
                    timeout=self._extract_timeout,
                )
            except asyncio.TimeoutError:
                payload["extract"] = DANMAKU_EXTRACT_FAILED
                self.stat["failed"] += 1
                self.stat["timeout"] += 1
                logger.warning(f"抽词超时 {self._extract_timeout}s，跳过：{text[:20]}")
            except Exception as e:                        # noqa: BLE001
                payload["extract"] = DANMAKU_EXTRACT_FAILED
                self.stat["failed"] += 1
                logger.warning(f"抽词失败（这条按未抽处理）：{e}")
            else:
                payload["entity"] = ent
                payload["extract"] = DANMAKU_EXTRACT_DONE
                self.stat["done"] += 1
                if ent:
                    self.stat["hit"] += 1
                else:
                    self.stat["empty"] += 1

                # 抽到词就顺带把百科查完——这一步放在桥里，主 AI 就不用等网络
                if ent and self._lookup:
                    t1 = time.time()
                    try:
                        txt = await asyncio.wait_for(
                            asyncio.to_thread(self._lookup, ent, text),
                            timeout=self._lookup_timeout,
                        )
                    except asyncio.TimeoutError:
                        txt = None
                        self.stat["timeout"] += 1
                        logger.warning(
                            f"预查超时 {self._lookup_timeout}s，跳过（{ent}）"
                        )
                    except Exception as e:                # noqa: BLE001
                        txt = None
                        logger.warning(f"预查百科失败（{ent}）：{e}")
                    payload["lookup_text"] = txt or ""
                    payload["lookup_ms"] = round((time.time() - t1) * 1000)
                    self.stat["lookup_ms"] += payload["lookup_ms"]
                    if txt:
                        self.stat["lookup_hit"] += 1
                        logger.info(
                            f"预查命中「{ent}」{payload['lookup_ms']} ms：{txt[:30]}"
                        )
                    else:
                        self.stat["lookup_miss"] += 1
                        logger.info(
                            f"预查未命中「{ent}」{payload['lookup_ms']} ms"
                        )
            self.stat["ms_total"] += round((time.time() - t0) * 1000)

            if self._idle_sleep:
                await asyncio.sleep(self._idle_sleep)

    def stat_line(self) -> str:
        s = self.stat
        n = max(1, s["done"])
        nl = max(1, s["lookup_hit"] + s["lookup_miss"])
        return (f"抽词 提交{s['submitted']} 完成{s['done']} 命中{s['hit']} "
                f"无{s['empty']} 失败{s['failed']} 超时{s['timeout']} "
                f"丢{s['dropped']} 平均{s['ms_total'] // n}ms | 预查 "
                f"中{s['lookup_hit']} 空{s['lookup_miss']} "
                f"平均{s['lookup_ms'] // nl}ms 积压{self.backlog()}")

# -*- coding: utf-8 -*-
"""一轮对话的时间戳：从「收到这条消息」到「第一段音频就绪」花在哪。

为什么单独一个文件、而不是并进 `panel_events`：那套是异步攒批 + 14 天轮转，
适合高频事件；这里一轮只写一条，而看的人（调首音时）要**立刻**看到，
所以直接追加单文件 `logs/timing/YYYY-MM-DD.jsonl`，一行一轮。

六个刻度（对应台账第 6 条的 S1~S5 + T1）：

| 刻度 | 字段 | 记在哪 | 含义 |
| --- | --- | --- | --- |
| S1 | `at_message` | 消息分发 | 主服务收到这条输入 |
| S2 | `after_prompt` | prompt 组装完 | 人设/历史/记忆/检索拼装完毕 |
| S3 | `first_token` | provider 首个 chunk | 模型开始吐字 |
| S4 | `done` | 生成器耗尽 | 整段生成结束 |
| S5 | `sentence1` / `text_ms` | 首句切出 | **第一句文本**就绪（能开始合成） |
| T1 | `tts1` / `to_first_audio_ms` | 首段合成完 | **第一段音频**就绪 = 首音 |

**时序（2026-12-01 修）**：原来 `end()` 在生成器耗尽时就落盘，而首段音频由
`asyncio.create_task` 并行合成（2~4 秒），生成只有 200ms —— 落盘时 `tts1`
还没来，`to_first_audio_ms` 永远 null，之后 `_cur` 已清空，这个数永久丢失。
现在拆成两段：生成结束只把记录移进 `_pending`，等 `tts1` 到达再落盘；
等不到就留到下一轮 `begin()` 时按「缺首段」落盘（`audio_pending: true`）。
**数据宁可晚到，不能到不了。**

**只记录，不改控制流**：拿不到时间就写 null，任何异常都吞掉——
埋点把直播搞挂是本项目最不能接受的事（第 1 条的教训）。

作用域用模块级「当前这一轮」，不用 contextvar：`tts_manager` 的合成任务不是
Agent 的子任务（它由消息分发那边 create_task），contextvar 传不过去。
同一时刻只有一个主播在说话，所以单个「当前轮」够用；控制台对话测试与直播
同时跑时两条记录会混，属已知限制。
"""

import json
import os
import threading
import time
from datetime import datetime

# 本文件在 src/open_llm_vtuber/utils/ 下，往上四层才是项目根（logs/ 在根上）
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
TIMING_DIR = os.path.join(ROOT, "logs", "timing")
KEEP_DAYS = 14

_lock = threading.Lock()
_cur = None            # 生成中的这一轮
_waiting = {}          # {seq: row}：生成已结束、还在等首段音频的轮次
_incoming = None       # S1：消息到达时刻，等 begin() 来认领
_seq = 0
_INCOMING_TTL = 2.0    # 认领有效期（秒）：超过就当它是上一条没人接的残留
_WAITING_MAX = 8       # 最多同时等 8 轮；再多说明 TTS 出了大问题，按缺音频落盘
_WAITING_TTL_MS = 30000.0


def _now():
    return time.perf_counter() * 1000.0


def turn_timing_note_arrival():
    """S1：消息刚进来时打一下。`begin()` 会认领这个时刻当 t0 的起点。

    为什么不在 begin 里直接记：`chat()` 之前还有消息分发、任务创建几步，
    这几步正是「到达→开始生成」要量的差值。但它只有几毫秒，量出来通常 <10ms，
    所以别指望这里有大数字 —— 它的价值是**证明链路从这一刻开始算**。
    """
    global _incoming
    try:
        with _lock:
            _incoming = _now()
    except Exception:
        pass


def turn_timing_begin(trace_id=None):
    """开一轮。只会把**等太久**的旧记录按「缺音频」落盘，绝不动刚等上的那一轮。

    2026-12-01 踩过的坑：原来是单个 `_pending`，下一轮一开始就无条件收割，
    而 TTS 合成（1.3s）比一轮生成（0.7s）慢 —— 收割时首段音频还没到，
    按序号一查已经丢了，于是连续 5 轮 `to_first_audio_ms` 全是 null。
    """
    global _cur, _seq, _incoming
    drop = []
    try:
        with _lock:
            now = _now()
            stale = [s for s, r in _waiting.items()
                     if now - r.get("_t0", now) > _WAITING_TTL_MS]
            if len(_waiting) - len(stale) >= _WAITING_MAX:
                rest = [s for s in sorted(_waiting) if s not in stale]
                stale += rest[: len(_waiting) - len(stale) - _WAITING_MAX + 1]
            for s in dict.fromkeys(stale):
                row = _waiting.pop(s, None)
                if row is not None:
                    drop.append(row)
            recv, _incoming = _incoming, None
            if recv is not None and (now - recv) > _INCOMING_TTL * 1000.0:
                recv = None          # 太久没被认领，说明不是这条消息留下的
            _seq += 1
            _cur = {"seq": _seq, "trace_id": trace_id, "_t0": recv if recv else now,
                    "silent_segments": 0,   # 0 = 确无静音段（不是「没埋」）
                    "segments": 0,          # 这一轮要送合成的段数
                    "started_at": datetime.now().astimezone().isoformat(
                        timespec="milliseconds")}
            if recv:
                _cur["at_message"] = round(now - recv, 1)
            seq = _cur["seq"]
        for row in drop:
            _flush_row(row)
        return seq
    except Exception:
        return None


def turn_timing_seq():
    """当前这一轮的序号；没有就 None。

    TTS 合成是 create_task 起的后台任务，等它跑完时对话可能已经进到下一轮了。
    所以 `speak()` 必须**在排队那一刻**把序号抄下来，合成完再按序号回填 ——
    否则首段音频会被记到下一轮头上（实测出现过 `tts1 < sentence1` 的倒挂）。

    **2026-12-02 补**：`_cur` 在生成器耗尽时就清空了，而消费句子（speak）可能晚于
    这个时刻，于是 `speak()` 抄到 None，静音记录里 `turn=null`，事后没法归到哪一轮。
    这里加一条回落：`_cur` 没了但还有「生成完、等音频」那一轮，就认最新的一条，
    且只认 10 秒内的——更早的是上一轮遗留，认了会记错人。
    """
    with _lock:
        if _cur is not None:
            return _cur["seq"]
        if _waiting:
            seq = max(_waiting)
            if _now() - _waiting[seq].get("_t0", 0) <= 10000.0:
                return seq
        return None


def turn_timing_count_segment():
    """记一段「要送合成」。轮级累加，用来和 silent_segments 算哑句率。

    不计在 speak 之外：只有真正进合成队列的段才算，空文本段（只有字幕）不算。
    """
    try:
        with _lock:
            cur = _cur or (_waiting[max(_waiting)] if _waiting else None)
            if cur is not None:
                cur["segments"] = int(cur.get("segments") or 0) + 1
    except Exception:
        pass


def turn_timing_count_silent(turn_seq=None):
    """记一次「这段没合成出来」。只累加轮级计数，段级明细在 logs/tts_fail。

    为什么不当事件写：一轮可能 3 段全哑，写 3 条事件就变成「一段一跳」；
    轮级要的只是「这轮哑了几句」，明细要的才是逐段原因。
    """
    try:
        with _lock:
            target = None
            if turn_seq is not None:
                target = _waiting.get(turn_seq)
                if target is None and _cur is not None and _cur.get("seq") == turn_seq:
                    target = _cur
            if target is None:
                target = _cur
            if target is None:
                return
            target["silent_segments"] = int(target.get("silent_segments") or 0) + 1
    except Exception:
        pass


def turn_timing_mark(name, turn_seq=None, **fields):
    """记一个刻度。**同名只记第一次**（tts1 是第一段，不是最后一段）。

    `turn_seq` 给了就只往那一轮上记：`_pending`（生成完、等音频）优先，
    其次 `_cur`。别再退回「谁在台上就记给谁」—— 那会把上一轮的音频记到下一轮。
    """
    global _waiting
    flush = None
    try:
        with _lock:
            waited = _waiting.get(turn_seq) if turn_seq is not None else None
            if turn_seq is None:
                target = _cur          # 同步刻度（S1/S2/S3/S5）：永远只认正在生成的那一轮
            elif waited is not None:
                target = waited        # 异步刻度（T1）：先找「生成完、等音频」的那一轮
            elif _cur is not None and _cur.get("seq") == turn_seq:
                target = _cur
            else:
                target = None          # 序号对不上：这一轮的记录已经落盘或还没开始
            if target is None:
                return
            if name in target:
                return
            target[name] = round(_now() - target["_t0"], 1)
            if fields:
                target.update(fields)
            if name == "tts1" and waited is not None:
                flush, _ = target, _waiting.pop(turn_seq, None)
        if flush is not None:
            _flush_row(flush)
    except Exception:
        pass


def turn_timing_end():
    """生成结束。有首段就落盘，没有就挂进 `_waiting` 等首段（按序号查，不会串轮）。"""
    global _cur
    row = None
    try:
        with _lock:
            cur, _cur = _cur, None
            if cur is None:
                return
            cur["done"] = round(_now() - cur["_t0"], 1)
            if "tts1" in cur:
                row = cur
            else:
                _waiting[cur["seq"]] = cur
        if row is not None:
            _flush_row(row)
    except Exception:
        pass


def _complain(msg):
    """埋点自己的错必须看得见：「静默不落盘」比「落一版错数」更难查（第 1 条的教训）。"""
    try:
        from loguru import logger
        logger.warning(msg)
    except Exception:
        print(msg, file=__import__("sys").stderr)


def _flush_row(row):
    """落盘。缺首段也照落，但必须标出来——`null` 的含义要固定，别混（第 1 条的教训）。"""
    try:
        row = dict(row)
        row.pop("_t0", None)
        row["text_ms"] = row.get("sentence1")
        row["to_first_audio_ms"] = row.get("tts1")
        if row["to_first_audio_ms"] is None:
            row["audio_pending"] = True
        _append(row)
    except Exception as e:                                  # noqa: BLE001
        _complain(f"turn_timing 落盘失败：{type(e).__name__}: {e}｜row={row}")


def _append(row):
    os.makedirs(TIMING_DIR, exist_ok=True)
    day = datetime.now().strftime("%Y-%m-%d")
    path = os.path.join(TIMING_DIR, f"{day}.jsonl")
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    _purge()


def _purge():
    """超过 KEEP_DAYS 的按文件删掉。失败不管——清不动只是占点盘。"""
    try:
        cutoff = time.time() - KEEP_DAYS * 86400
        for name in os.listdir(TIMING_DIR):
            if not name.endswith(".jsonl"):
                continue
            p = os.path.join(TIMING_DIR, name)
            if os.path.getmtime(p) < cutoff:
                os.remove(p)
    except Exception:
        pass


def turn_timing_current():
    """给调试/自检用：正在生成的那一轮，没有就给一个还在等音频的。"""
    with _lock:
        cur = _cur
        if cur is None and _waiting:
            cur = _waiting[sorted(_waiting)[-1]]
        if cur is None:
            return None
        return {k: v for k, v in cur.items() if not k.startswith("_")}

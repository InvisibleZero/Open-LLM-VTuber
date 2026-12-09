import asyncio
import json
import os
import re
import time
import uuid
from datetime import datetime
from typing import List, Optional, Dict
from loguru import logger

from ..agent.output_types import DisplayText, Actions
from ..live2d_model import Live2dModel
from ..tts.tts_interface import TTSInterface
from ..utils.stream_audio import prepare_audio_payload
from ..utils.turn_timing import (turn_timing_mark, turn_timing_seq,
                                 turn_timing_count_silent, turn_timing_count_segment)
from .types import WebSocketSend


def _wav_ms(path: str) -> Optional[int]:
    """音频时长（毫秒）。读不出来就返回 None——埋点不许因此抛错。"""
    try:
        import wave
        with wave.open(path, "rb") as w:
            return int(w.getnframes() / max(w.getframerate(), 1) * 1000)
    except Exception:
        return None


# ---------------------------------------------------------------- 合成失败的可见性
#
# 失败一直是「悄悄发一条静音包」：字幕照走、没声音，日志里只有 index_tts 那条 error。
# 事后想问「刚才那场有哪几段是哑的」只能翻 debug 日志数行，而且分不清是
# 「本来就没文字」还是「文字有、没合成出来」。
# 这里留一份可数的记录：logs/tts_fail/YYYY-MM-DD.jsonl，一行一段失败。
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
_TTS_FAIL_DIR = os.path.join(_PROJECT_ROOT, "logs", "tts_fail")
_TTS_FAIL_KEEP_DAYS = 30


def _note_silent(text: str, turn_seq: Optional[int], seq: int, kind: str) -> None:
    """一段音频没合成出来：告警一次 + 落一行 jsonl。绝不抛错（同埋点口径）。"""
    logger.warning(
        f"TTS 静音段 turn={turn_seq} seq={seq} 原因={kind or '未知'} 「{text[:16]}」"
    )
    turn_timing_count_silent(turn_seq)
    try:
        os.makedirs(_TTS_FAIL_DIR, exist_ok=True)
        row = {
            "ts": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "turn": turn_seq,
            "seq": seq,
            "kind": kind or "unknown",
            "chars": len(text),
            "text": text[:40],
        }
        day = datetime.now().strftime("%Y-%m-%d")
        with open(os.path.join(_TTS_FAIL_DIR, f"{day}.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        cutoff = time.time() - _TTS_FAIL_KEEP_DAYS * 86400
        for name in os.listdir(_TTS_FAIL_DIR):
            p = os.path.join(_TTS_FAIL_DIR, name)
            if name.endswith(".jsonl") and os.path.getmtime(p) < cutoff:
                os.remove(p)
    except Exception as e:                                  # noqa: BLE001
        logger.warning(f"tts_fail 落盘失败：{type(e).__name__}: {e}")


class TTSTaskManager:
    """Manages TTS tasks and ensures ordered delivery to frontend while allowing parallel TTS generation"""

    def __init__(self) -> None:
        self.task_list: List[asyncio.Task] = []
        self._lock = asyncio.Lock()
        # Queue to store ordered payloads
        self._payload_queue: asyncio.Queue[Dict] = asyncio.Queue()
        # Task to handle sending payloads in order
        self._sender_task: Optional[asyncio.Task] = None
        # Counter for maintaining order
        self._sequence_counter = 0
        self._next_sequence_to_send = 0

    async def speak(
        self,
        tts_text: str,
        display_text: DisplayText,
        actions: Optional[Actions],
        live2d_model: Live2dModel,
        tts_engine: TTSInterface,
        websocket_send: WebSocketSend,
    ) -> None:
        """
        Queue a TTS task while maintaining order of delivery.

        Args:
            tts_text: Text to synthesize
            display_text: Text to display in UI
            actions: Live2D model actions
            live2d_model: Live2D model instance
            tts_engine: TTS engine instance
            websocket_send: WebSocket send function
        """
        if len(re.sub(r'[\s.,!?，。！？\'"』」）】\s]+', "", tts_text)) == 0:
            logger.debug("Empty TTS text, sending silent display payload")
            # Get current sequence number for silent payload
            current_sequence = self._sequence_counter
            self._sequence_counter += 1

            # Start sender task if not running
            if not self._sender_task or self._sender_task.done():
                self._sender_task = asyncio.create_task(
                    self._process_payload_queue(websocket_send)
                )

            await self._send_silent_payload(display_text, actions, current_sequence)
            return

        logger.debug(
            f"🏃Queuing TTS task for: '''{tts_text}''' (by {display_text.name})"
        )

        # Get current sequence number
        current_sequence = self._sequence_counter
        self._sequence_counter += 1
        turn_timing_count_segment()

        # Start sender task if not running
        if not self._sender_task or self._sender_task.done():
            self._sender_task = asyncio.create_task(
                self._process_payload_queue(websocket_send)
            )

        # Create and queue the TTS task
        # 轮次序号在这里抄下来：合成是后台任务，跑完时对话可能已经进下一轮，
        # 到那时再问「现在是第几轮」会问错（实测出现过 tts1 早于 sentence1 的倒挂）。
        task = asyncio.create_task(
            self._process_tts(
                tts_text=tts_text,
                display_text=display_text,
                actions=actions,
                live2d_model=live2d_model,
                tts_engine=tts_engine,
                sequence_number=current_sequence,
                turn_seq=turn_timing_seq(),
            )
        )
        self.task_list.append(task)

    async def _process_payload_queue(self, websocket_send: WebSocketSend) -> None:
        """
        Process and send payloads in correct order.
        Runs continuously until all payloads are processed.
        """
        buffered_payloads: Dict[int, Dict] = {}

        while True:
            try:
                # Get payload from queue
                payload, sequence_number = await self._payload_queue.get()
                buffered_payloads[sequence_number] = payload

                # Send payloads in order
                while self._next_sequence_to_send in buffered_payloads:
                    next_payload = buffered_payloads.pop(self._next_sequence_to_send)
                    await websocket_send(json.dumps(next_payload))
                    self._next_sequence_to_send += 1

                self._payload_queue.task_done()

            except asyncio.CancelledError:
                break

    async def _send_silent_payload(
        self,
        display_text: DisplayText,
        actions: Optional[Actions],
        sequence_number: int,
    ) -> None:
        """Queue a silent audio payload"""
        audio_payload = prepare_audio_payload(
            audio_path=None,
            display_text=display_text,
            actions=actions,
        )
        await self._payload_queue.put((audio_payload, sequence_number))

    async def _process_tts(
        self,
        tts_text: str,
        display_text: DisplayText,
        actions: Optional[Actions],
        live2d_model: Live2dModel,
        tts_engine: TTSInterface,
        sequence_number: int,
        turn_seq: Optional[int] = None,
    ) -> None:
        """Process TTS generation and queue the result for ordered delivery"""
        audio_file_path = None
        try:
            audio_file_path = await self._generate_audio(tts_engine, tts_text)
            if audio_file_path:
                # 第一段**有声**音频就绪的时刻 = 首音（后面只剩下载和前端播放的几十毫秒）。
                # 只记第一次：turn_timing_mark 对同名刻度是「先到先得」。
                turn_timing_mark("tts1", turn_seq=turn_seq, audio_ms=_wav_ms(audio_file_path))
            else:
                # 静音段不记 tts1：把静音算成首音，会让 to_first_audio_ms 很好看，
                # 而观众什么都没听见 —— 这个数就失去了意义。
                _note_silent(tts_text, turn_seq, sequence_number,
                             getattr(tts_engine, "last_error_kind", ""))
            payload = prepare_audio_payload(
                audio_path=audio_file_path,
                display_text=display_text,
                actions=actions,
            )
            # Queue the payload with its sequence number
            await self._payload_queue.put((payload, sequence_number))

        except Exception as e:
            logger.error(f"Error preparing audio payload: {e}")
            # Queue silent payload for error case
            payload = prepare_audio_payload(
                audio_path=None,
                display_text=display_text,
                actions=actions,
            )
            await self._payload_queue.put((payload, sequence_number))

        finally:
            if audio_file_path:
                tts_engine.remove_file(audio_file_path)
                logger.debug("Audio cache file cleaned.")

    async def _generate_audio(self, tts_engine: TTSInterface, text: str) -> Optional[str]:
        """合成一段音频。失败重试一次——但**超时不重试**。

        为什么区别对待：`conn` / `http5xx` 是几千分之一秒就能判定的偶发失败，重试一次
        几乎不花时间；`timeout` 意味着已经等了整整一个超时窗口（10 秒），再试一次
        就是把观众的静默从 10 秒拉到 20 秒，而且成了的概率很低。
        """
        last_kind = ""
        for attempt in (1, 2):
            try:
                path = await tts_engine.async_generate_audio(
                    text=text,
                    file_name_no_ext=(
                        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_"
                        f"{str(uuid.uuid4())[:8]}"
                    ),
                )
            except Exception as e:                          # noqa: BLE001
                logger.error(f"TTS 合成抛异常（第 {attempt} 次）：{e}")
                path = None
            if path:
                return path
            last_kind = getattr(tts_engine, "last_error_kind", "") or "error"
            if last_kind == "timeout" or attempt == 2:
                break
            logger.warning(f"TTS 合成失败（{last_kind}），重试一次：「{text[:12]}」")
            await asyncio.sleep(0.3)
        return None

    def clear(self) -> None:
        """Clear all pending tasks and reset state"""
        self.task_list.clear()
        if self._sender_task:
            self._sender_task.cancel()
        self._sequence_counter = 0
        self._next_sequence_to_send = 0
        # Create a new queue to clear any pending items
        self._payload_queue = asyncio.Queue()

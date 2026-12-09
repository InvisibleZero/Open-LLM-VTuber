"""IndexTTS-2 client for Open-LLM-VTuber.

IndexTTS-2 needs torch 2.8 / transformers 4.52 and pulls the Qwen emotion
model, so it lives in its own venv and runs as a small HTTP service
(Projects/TTS/index-tts/tts_server.py). This adapter only speaks HTTP, so the
VTuber environment stays untouched.

Start the service first:
    E:\\_AI\\z_Tools\\IndexTTS服务.bat
"""

import os

import requests
from loguru import logger

from .tts_interface import TTSInterface

# Local calls must never go through the system proxy.
os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1,::1")
os.environ.setdefault("no_proxy", "localhost,127.0.0.1,::1")

# 冷启动宽限：首次推理实测 29 秒（43 字），warm 超时（20 秒）接不住。
# 只在「还没成功合成过 / 刚发现服务连不上」时发一次，发完就回落到 warm 超时——
# 否则引擎卡死时每一句都要等 60 秒，比 120 秒的旧行为好不了多少。
_COLD_TIMEOUT = 60.0


class TTSEngine(TTSInterface):
    def __init__(
        self,
        api_url: str = "http://127.0.0.1:9880/tts",
        speaker: str = "",
        emo_alpha: float = 1.0,
        emo_vector: str = "",
        emo_audio: str = "",
        use_emo_text: bool = False,
        interval_silence: int = 200,
        max_tokens: int = 120,
        timeout: int = 120,
    ):
        self.api_url = api_url
        self.speaker = speaker
        self.emo_alpha = emo_alpha
        self.emo_vector = emo_vector
        self.emo_audio = emo_audio
        self.use_emo_text = use_emo_text
        self.interval_silence = interval_silence
        self.max_tokens = max_tokens
        self.timeout = timeout
        # warm = 至少成功合成过一句。False 时下一句给一次冷启动宽限（_COLD_TIMEOUT），
        # 宽限只发一次（_cold_left），发完不论成败都回落到 self.timeout。
        self._warm = False
        self._cold_left = 1
        # 上一次失败属于哪一类（last_error_kind），给上层决定「要不要重试」：timeout / conn / httpNNN / ""。
        # 不用异常传递是因为 generate_audio 的返回值约定不能改（面板试听等也在用）。
        self.last_error_kind = ""
        self.session = requests.Session()
        self.session.trust_env = False  # ignore HTTP_PROXY from the shell
        self.file_extension = "wav"

        base = api_url.rsplit("/", 1)[0]
        try:
            r = self.session.get(base + "/health", timeout=5)
            info = r.json()
            if not info.get("ok"):
                logger.warning(f"IndexTTS service not ready: {info}")
            else:
                logger.info(
                    f"IndexTTS ready: device={info.get('device')} "
                    f"load={info.get('load_time')}s voices={info.get('voices')}"
                )
        except Exception as e:
            logger.error(
                f"IndexTTS service unreachable at {base}: {e}. "
                "Start it with z_Tools\\IndexTTS服务.bat"
            )

    def _vector(self):
        raw = (self.emo_vector or "").strip()
        if not raw:
            return None
        try:
            vals = [float(x) for x in raw.replace("，", ",").split(",") if x.strip()]
            if len(vals) != 8:
                logger.warning(f"emo_vector needs 8 values, got {len(vals)}; ignored")
                return None
            return vals
        except ValueError:
            logger.warning(f"emo_vector parse failed: {raw!r}; ignored")
            return None

    def generate_audio(self, text: str, file_name_no_ext=None) -> str:
        file_name = self.generate_cache_file_name(file_name_no_ext, self.file_extension)
        payload = {
            "text": text,
            "speaker": self.speaker,
            "client": "vtuber",          # 服务端据此区分「主播真实对话」和面板试听
            "emo_alpha": self.emo_alpha,
            "interval_silence": self.interval_silence,
            "max_tokens": self.max_tokens,
        }
        vec = self._vector()
        if vec:
            payload["emo_vector"] = vec
        if self.emo_audio:
            payload["emo_audio"] = self.emo_audio
        if self.use_emo_text:
            payload["use_emo_text"] = True
            payload["emo_text"] = text

        self.last_error_kind = ""
        if self._warm:
            tmo = self.timeout
        elif self._cold_left > 0:
            self._cold_left -= 1
            tmo = max(self.timeout, _COLD_TIMEOUT)
        else:
            tmo = self.timeout
        try:
            r = self.session.post(self.api_url, json=payload, timeout=tmo)
        except requests.exceptions.Timeout:
            # 卡死：不再重试（重试只会把 10 秒变 20 秒），也不放开冷启动宽限——
            # 引擎「活着但很慢」和「刚重启、正在加载」在这一层分不出来，
            # 而前者更常见，选它。真重启了，下一句会抛连接错误，那时再给宽限。
            self.last_error_kind = "timeout"
            logger.error(f"IndexTTS 超时 {tmo:.0f}s（warm={self._warm}）: {text[:16]}")
            return None
        except Exception as e:
            self.last_error_kind = "conn"
            self._warm = False        # 服务可能重启过，下一句重新给一次冷启动宽限
            self._cold_left = 1
            logger.error(f"IndexTTS request failed: {e}")
            return None

        if r.status_code != 200:
            self.last_error_kind = f"http{r.status_code}"
            logger.error(f"IndexTTS {r.status_code}: {r.text[:300]}")
            return None

        self._warm = True

        with open(file_name, "wb") as f:
            f.write(r.content)
        logger.debug(
            f"IndexTTS {r.headers.get('X-Elapsed')}s "
            f"voice={r.headers.get('X-Voice')} bytes={len(r.content)}"
        )
        return file_name

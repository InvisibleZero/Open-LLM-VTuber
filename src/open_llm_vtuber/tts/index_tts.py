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

        try:
            r = self.session.post(self.api_url, json=payload, timeout=self.timeout)
        except Exception as e:
            logger.error(f"IndexTTS request failed: {e}")
            return None

        if r.status_code != 200:
            logger.error(f"IndexTTS {r.status_code}: {r.text[:300]}")
            return None

        with open(file_name, "wb") as f:
            f.write(r.content)
        logger.debug(
            f"IndexTTS {r.headers.get('X-Elapsed')}s "
            f"voice={r.headers.get('X-Voice')} bytes={len(r.content)}"
        )
        return file_name

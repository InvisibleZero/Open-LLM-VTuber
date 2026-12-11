# -*- coding: utf-8 -*-
"""IndexTTS-2 合成请求：无代理 POST 与 /tts 参数整理。

从 panel.py 的语音合成域抽出，刻意不依赖 panel / panel_events：
- 端口探测、健康探针、HTTP 打开、音频时长、base64、URL 解码全部由调用方注入；
- 本模块只做参数判定与请求编排，不 import 任何面板代码，也不自行发请求。

关键行为（与旧 panel 逐字一致，勿改）：
- no_proxy_bytes 用 ensure_ascii=False 的 UTF-8 JSON POST，固定 Content-Type，
  以空 ProxyHandler 绕开系统代理；优先读 X-Elapsed，缺省才用 time 差值；
  X-Voice 原样返回（空则空串），由上层 unquote；
- synth 先探端口，再探健康（超时 1.2 秒），热身中拒绝，文本为空拒绝；
  emo_vector 先逐项截到非负，长度 8 且存在正值才随请求发送；
  emo_alpha / interval_silence / max_tokens / timeout 分别按 float / int 转换；
- 返回 audio 为 raw 的 base64 ASCII，elapsed 四舍五入两位，duration 原样透传。
"""

import json

DEFAULT_TIMEOUT = 300
HEALTH_TIMEOUT = 1.2


def no_proxy_bytes(url, data, timeout=DEFAULT_TIMEOUT, *,
                   urllib_module, time_module):
    """POST JSON 并读回字节；绕过系统代理，返回 (raw, elapsed, voice)。"""
    body = json.dumps(data, ensure_ascii=False).encode("utf-8")
    req = urllib_module.request.Request(
        url, data=body, method="POST",
        headers={"Content-Type": "application/json"})
    opener = urllib_module.request.build_opener(
        urllib_module.request.ProxyHandler({}))
    t0 = time_module.time()
    with opener.open(req, timeout=timeout) as r:
        raw = r.read()
        elapsed = float(r.headers.get("X-Elapsed")
                        or (time_module.time() - t0))
        return raw, elapsed, r.headers.get("X-Voice") or ""


def synth(body, *, port_open, health, no_proxy_bytes, wav_duration_bytes,
          port, base64_module, unquote):
    """整理 /tts 请求参数并合成；运行态不满足时抛 RuntimeError（文案不变）。"""
    if not port_open(port):
        raise RuntimeError("IndexTTS-2 服务没启动，先点「启动服务」")
    h = health(HEALTH_TIMEOUT)
    if not h or not h.get("ok"):
        raise RuntimeError("模型还在加载，等状态变成「就绪」再试")
    if ((h.get("warm") or {}).get("state")) == "running":
        raise RuntimeError("服务刚加载完，正在热身（首次要比平时多 20 秒左右），"
                           "等状态从「预热中」变成「就绪」再点")

    text = (body.get("text") or "").strip()
    if not text:
        raise RuntimeError("文本为空")

    vec = [max(0.0, float(x)) for x in (body.get("emo_vector") or [])]
    payload = {
        "text": text,
        "speaker": body.get("speaker") or "",
        "emo_alpha": float(body.get("emo_alpha", 1.0)),
        "interval_silence": int(body.get("interval_silence", 200)),
        "max_tokens": int(body.get("max_tokens", 120)),
    }
    if len(vec) == 8 and any(v > 0 for v in vec):
        payload["emo_vector"] = vec

    raw, elapsed, voice = no_proxy_bytes(
        f"http://127.0.0.1:{port}/tts", payload,
        timeout=int(body.get("timeout", DEFAULT_TIMEOUT)))
    dur = wav_duration_bytes(raw)
    return {"ok": True,
            "audio": base64_module.b64encode(raw).decode("ascii"),
            "elapsed": round(elapsed, 2),
            "voice": unquote(voice),
            "duration": dur}

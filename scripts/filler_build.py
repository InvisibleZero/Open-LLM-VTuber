"""垫话池：工具慢的时候先播一句，别让观众以为断流。

**为什么做成出包验收的一环**：垫话是「用当前音色预合成」的音频资产。换音色/
情感以后，旧音频就不配套了（听起来像两个人）。所以它必须跟包绑定——
出包时生成、验收时校验；否则上线才发现「垫话是上一个音色」，只能事后补。

预算依据（见 `tool_guard.TOOL_BUDGETS`）：一句垫话约 1.5 秒，连播 2~3 句
盖 3.5~4.5 秒；最长工具预算是 2.5 秒，所以总时长必须 ≥ 2.5 秒。

用法：
    python scripts/filler_build.py            # 缺才生成（speaker 变了会重建）
    python scripts/filler_build.py --force    # 强制重生成
    python scripts/filler_build.py --check    # 只校验，不生成（验收脚本用这个）
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
import wave

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONF = os.path.join(ROOT, "conf.yaml")
OUT_DIR = os.path.join(ROOT, "assets", "filler")
META = os.path.join(OUT_DIR, "_meta.json")

# 一句话 4~6 字，念出来约 1~1.5 秒；6 句打散，避免同一句反复播被听出来
PHRASES = [
    "我看看啊",
    "等我一下",
    "这个得查查",
    "让我想想",
    "稍等，我翻一下",
    "嗯，我查查",
]
MIN_ITEMS = 5
MIN_TOTAL_SECONDS = 2.5      # 要盖住最长工具预算（web_search 2.5s）
TTS_URL = "http://127.0.0.1:9880/tts"
TTS_DIR = r"E:\_AI\Projects\TTS\index-tts"
TTS_PY = os.path.join(TTS_DIR, ".venv", "Scripts", "python.exe")


def _index_conf():
    """读 conf.yaml 里 index_tts 的合成参数。"""
    data = yaml.safe_load(open(CONF, encoding="utf-8"))
    return data["character_config"]["tts_config"]["index_tts"]


def _payload(text, cfg):
    vec = (cfg.get("emo_vector") or "").strip()
    vector = [float(x) for x in vec.split(",")] if vec else []
    body = {
        "text": text,
        "speaker": cfg.get("speaker") or "",
        "client": "vtuber_filler",
        "emo_alpha": float(cfg.get("emo_alpha") or 1.0),
        "interval_silence": int(cfg.get("interval_silence") or 200),
        "max_tokens": int(cfg.get("max_tokens") or 120),
    }
    if len(vector) == 8:
        body["emo_vector"] = vector
    return body


def _port_open(port):
    s = socket.socket()
    s.settimeout(0.5)
    r = s.connect_ex(("127.0.0.1", port))
    s.close()
    return r == 0


def ensure_tts_running(wait_ready=180):
    """TTS 没起就起一下。验收时都靠这一步，不要求人工先开服务。"""
    if _port_open(9880):
        return True
    print("  TTS(9880) 没起，正在拉起 ...", flush=True)
    logp = os.path.join(ROOT, "logs", "filler_tts.log")
    os.makedirs(os.path.dirname(logp), exist_ok=True)
    lf = open(logp, "w", encoding="utf-8")
    subprocess.Popen([TTS_PY, "tts_server.py", "--port", "9880"],
                     cwd=TTS_DIR, stdout=lf, stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < wait_ready:
        if _port_open(9880):
            time.sleep(4)        # 端口先开、模型后加载，再稳一下
            return True
        time.sleep(2)
    return False


def _wav_seconds(path):
    try:
        with wave.open(path, "rb") as w:
            return round(w.getnframes() / float(w.getframerate()), 2)
    except Exception:
        return 0.0


def _post(body, timeout=180):
    req = urllib.request.Request(
        TTS_URL, data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with op.open(req, timeout=timeout) as r:
        return r.read()


def _speaker_now(cfg):
    return str(cfg.get("speaker") or "")


def check(verbose=True, *, speaker=None):
    """只校验：filler 存在、数量够、speaker 与当前 conf 一致、总时长够。

    返回 {"ok": bool, "reason": str, "items": [...], "total_seconds": float}。
    """
    if not os.path.isfile(META):
        return {"ok": False, "reason": "没有 _meta.json（没生成过）",
                "items": [], "total_seconds": 0.0}
    try:
        meta = json.load(open(META, encoding="utf-8"))
    except Exception as e:                                  # noqa: BLE001
        return {"ok": False, "reason": f"_meta.json 读坏了：{e}",
                "items": [], "total_seconds": 0.0}

    actual_speaker = meta.get("speaker")
    if speaker is None:
        want_speaker = _speaker_now(_index_conf())
        matches = actual_speaker == want_speaker
    else:
        want_speaker = speaker
        matches = bool(speaker) and os.path.normcase(actual_speaker or "") == os.path.normcase(speaker)
    if not matches:
        return {"ok": False,
                "reason": "音色变了：垫话是旧音色合成的，要重生成",
                "items": [], "total_seconds": meta.get("total_seconds") or 0.0}

    items = meta.get("items") or []
    missing = [it["file"] for it in items
               if not os.path.isfile(os.path.join(OUT_DIR, it["file"]))]
    if missing:
        return {"ok": False, "reason": f"音频缺失：{missing}",
                "items": items, "total_seconds": 0.0}
    if len(items) < MIN_ITEMS:
        return {"ok": False, "reason": f"句数 {len(items)} < {MIN_ITEMS}",
                "items": items, "total_seconds": meta.get("total_seconds") or 0.0}

    total = round(sum(_wav_seconds(os.path.join(OUT_DIR, it["file"]))
                      for it in items), 2)
    if total < MIN_TOTAL_SECONDS:
        return {"ok": False,
                "reason": f"总时长 {total}s < {MIN_TOTAL_SECONDS}s（盖不住工具延迟）",
                "items": items, "total_seconds": total}
    if verbose:
        print(f"  垫话 {len(items)} 句，共 {total}s，音色 {os.path.basename(want_speaker)}")
    return {"ok": True, "reason": "ok", "items": items, "total_seconds": total}


def build(force=False):
    """合成垫话。已经是当前音色且文件齐全就不重做（除非 force）。"""
    if not force:
        got = check(verbose=False)
        if got["ok"]:
            print("  垫话已是最新，跳过生成。")
            return got

    if not ensure_tts_running():
        return {"ok": False, "reason": "TTS 起不来", "items": [], "total_seconds": 0.0}

    cfg = _index_conf()
    os.makedirs(OUT_DIR, exist_ok=True)
    items = []
    for i, text in enumerate(PHRASES, 1):
        name = f"filler_{i:02d}.wav"
        path = os.path.join(OUT_DIR, name)
        print(f"  合成 [{i}/{len(PHRASES)}] {text} ...", flush=True)
        try:
            content = _post(_payload(text, cfg))
        except Exception as e:                              # noqa: BLE001
            return {"ok": False, "reason": f"合成失败：{type(e).__name__}: {e}",
                    "items": items, "total_seconds": 0.0}
        with open(path, "wb") as f:
            f.write(content)
        items.append({"file": name, "text": text,
                      "seconds": _wav_seconds(path), "chars": len(text)})

    total = round(sum(x["seconds"] for x in items), 2)
    meta = {"version": 1, "speaker": _speaker_now(cfg),
            "emo_vector": cfg.get("emo_vector") or "",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "items": items, "total_seconds": total}
    with open(META, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f"  生成完成：{len(items)} 句，共 {total}s → {OUT_DIR}")
    return {"ok": True, "reason": "ok", "items": items, "total_seconds": total}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="强制重新合成")
    ap.add_argument("--check", action="store_true", help="只校验不生成")
    args = ap.parse_args()

    if args.check:
        got = check()
        print(("通过" if got["ok"] else "未通过") + f"：{got['reason']}")
        return 0 if got["ok"] else 1
    got = build(force=args.force)
    print(("通过" if got["ok"] else "未通过") + f"：{got['reason']}")
    return 0 if got["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

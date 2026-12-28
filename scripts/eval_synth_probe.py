"""合成层探针（坑 9）—— 三件只有真 TTS 才能测的事。

对应 `评估覆盖矩阵.md` 的坑 9。切句层（坑 8）已经能由首段字数推首音，
所以坑 9 只剩这三件**必须起 13G IndexTTS** 的事：

| 探针 | 问的问题 | 为什么不能进 57 秒门禁 |
|---|---|---|
| 超长句 | 120 字无标点 / 200 字带句读，合成会失败还是截断？ | 单次合成 5~30 秒，还要冷启动 |
| 音色漂移 | 换 `speaker` 后同一句话的声音真的换了吗？ | 要两个音色各合成一次 |
| 降级 | TTS 连不上时客户端返回什么？会不会把整轮对话拖挂？ | 不需要 TTS，但放一起才叫「合成层体检」 |

    python scripts/eval_synth_probe.py            # 前提：9880 已起且就绪
    python scripts/eval_synth_probe.py --json     # 机器读
    python scripts/eval_synth_probe.py --no-wait  # 不等热身，直接测（可能首句超时）
    python scripts/eval_synth_probe.py --thresholds thresholds.json  # 显式阈值输入

退出码：0 全过 / 1 有 fail / 2 跑不了（服务没起、模型没加载完、没有音色）。

## 设计上的三个取舍

1. **不自己起 TTS**：起 13G 服务要 20~40 秒且会常驻，探针只做「检测 + 提示」
   （`z_Tools\\IndexTTS服务.bat`）。会话里的常驻进程活不过命令结束，起了也白起。
2. **复用 panel 的 HTTP 工具**：`no_proxy_bytes` 已经是「绕代理 + 读 X-Elapsed/X-Voice」的
   唯一实现，探针不再抄第二份。只额外包一层检查状态码 —— 它原来不查。
3. **音色漂移用「同文本两个音色 md5 是否相同」判**：这是能自动化、且直接对应现象
   （换音色但声音没换）的最小判据。声音像不像不在这里判（那要人听）。
"""

import argparse
import hashlib
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import panel  # noqa: E402 (repository path bootstrap above)

LONG_NOPUNCT = "她" + "说" * 118  # 120 字，一个标点都没有
LONG_PUNCT = "".join(["沈清寒今天心情不错，想和你们聊两句。"] * 10)[
    :200
]  # 200 字带句读
VOICE_TEXT = "今天的直播就到这里，明天见。"  # 20 字，音色对比用

# 语速窗口：正常中文 3~10 字/秒。低于 0.10 秒/字 = 音频比文本长太多（重复/卡住），
# 高于 0.40 秒/字 = 文本没念完就结束（截断）。这两头都是「合成坏了」的典型形状。
# 默认探针规则；阈值可由 `--thresholds` 显式传入，不再隐式读取已失效的旧基线文件。
SEC_PER_CHAR_MIN = 0.10
SEC_PER_CHAR_MAX = 0.40
ELAPSED_MAX_S = 180
DEGRADE_MS_MAX = 3000


def _synth_thresholds(thresholds_path=None):
    """返回 `(阈值字典, 来源)`。来源进报告 —— 静默用默认值会让「阈值未提供」看不出来。

    未显式传入时只用默认探针规则（`default`）；显式传入时只读该文件（`input`）。
    """
    defaults = {
        "sec_per_char_min": SEC_PER_CHAR_MIN,
        "sec_per_char_max": SEC_PER_CHAR_MAX,
        "elapsed_max_s": ELAPSED_MAX_S,
        "degrade_ms_max": DEGRADE_MS_MAX,
    }
    if thresholds_path is None:
        return defaults, "default"
    with open(thresholds_path, encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        raise ValueError("阈值文件必须是 JSON 对象")
    section = raw.get("synth")
    nested = section.get("thresholds") if isinstance(section, dict) else None
    data = nested if isinstance(nested, dict) else raw
    th = dict(defaults)
    for key in defaults:
        if key in data:
            value = data[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("阈值 {} 必须是数字".format(key))
            th[key] = value
    return th, "input"


def _post_wav(base, payload, timeout):
    """POST /tts，返回 `(raw, elapsed, voice, status)`。**必须看状态码** ——
    服务端 500 时 `panel.no_proxy_bytes` 会把错误页当 wav 读回来。"""
    import urllib.error
    import urllib.request

    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        base + "/tts",
        data=body,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    t0 = time.time()
    try:
        with opener.open(req, timeout=timeout) as r:
            raw = r.read()
            return (
                raw,
                float(r.headers.get("X-Elapsed") or (time.time() - t0)),
                r.headers.get("X-Voice") or "",
                r.status,
            )
    except urllib.error.HTTPError as e:
        return (b"", time.time() - t0, "", e.code)


def _health(base):
    try:
        return panel.no_proxy_open(base + "/health", timeout=5)
    except Exception:  # noqa: BLE001
        return None


def _wait_ready(base, timeout=120):
    """等 `warm.state` 从 running 变掉。刚加载完的首句会多 20 秒，测出来的是假慢。"""
    t0 = time.time()
    while time.time() - t0 < timeout:
        h = _health(base)
        if h and h.get("ok") and (h.get("warm") or {}).get("state") != "running":
            return h
        time.sleep(3)
    return _health(base)


def probe_long(base, th):
    """超长句：能不能合成完、有没有截断。"""
    out = []
    for pid, text in (("long_nopunct", LONG_NOPUNCT), ("long_punct", LONG_PUNCT)):
        raw, elapsed, voice, status = _post_wav(
            base,
            {"text": text, "speaker": "", "client": "probe", "max_tokens": 400},
            timeout=int(th.get("elapsed_max_s", 180)) + 60,
        )
        dur = panel.wav_duration_bytes(raw) if raw else None
        chars = len(text)
        item = {
            "id": pid,
            "chars": chars,
            "status": status,
            "elapsed": round(elapsed, 2),
            "voice": panel.unquote(voice) if voice else "",
            "bytes": len(raw),
            "duration": dur,
        }
        lo, hi = th["sec_per_char_min"], th["sec_per_char_max"]
        if status != 200:
            item.update(ok=False, why="HTTP %d（合成失败）" % status)
        elif not dur:
            item.update(ok=False, why="返回的不是可解析 wav")
        else:
            per = dur / chars
            item["sec_per_char"] = round(per, 3)
            item["ok"] = lo <= per <= hi and elapsed <= th.get("elapsed_max_s", 180)
            item["why"] = (
                ""
                if item["ok"]
                else (
                    "语速异常 {:.3f} 秒/字（窗口 {:.2f}~{:.2f}）：{}".format(
                        per, lo, hi, "疑似重复/卡住" if per < lo else "疑似截断"
                    )
                    if not (lo <= per <= hi)
                    else "耗时 {:.1f}s 超 {:.0f}s".format(
                        elapsed, th.get("elapsed_max_s", 180)
                    )
                )
            )
        out.append(item)
    return out


def probe_voice(base, health):
    """音色漂移：同文本换音色，输出必须不同。"""
    voices = (health or {}).get("voices") or []
    if len(voices) < 2:
        return [
            {
                "id": "voice_switch",
                "ok": None,
                "why": "可用音色 %d 个，至少 2 个才能测（%s）"
                % (len(voices), "、".join(voices[:3]) or "无"),
            }
        ]
    a, b = voices[0], voices[1]
    res = {}
    for tag, spk in (("a", a), ("b", b)):
        raw, elapsed, voice, status = _post_wav(
            base, {"text": VOICE_TEXT, "speaker": spk, "client": "probe"}, timeout=180
        )
        res[tag] = {
            "speaker": spk,
            "status": status,
            "elapsed": round(elapsed, 2),
            "voice": panel.unquote(voice) if voice else "",
            "md5": hashlib.md5(raw).hexdigest()[:12] if raw else "",
            "bytes": len(raw),
        }
    ok = (
        res["a"]["status"] == 200
        and res["b"]["status"] == 200
        and res["a"]["md5"]
        and res["b"]["md5"]
        and res["a"]["md5"] != res["b"]["md5"]
    )
    why = (
        ""
        if ok
        else (
            "两个音色输出完全相同（md5 {}）—— 服务端没换参考音频".format(
                res["a"]["md5"]
            )
            if res["a"]["md5"] == res["b"]["md5"]
            else "至少一个音色合成失败（%d/%d）"
            % (res["a"]["status"], res["b"]["status"])
        )
    )
    return [{"id": "voice_switch", "ok": ok, "why": why, "a": res["a"], "b": res["b"]}]


def probe_degrade(th):
    """降级：TTS 连不上时客户端返回 None、不抛、不拖。

    用 1 号端口（必定拒绝连接）构造客户端，**不碰真服务** —— 这样 TTS 没起时
    这一项也能跑，是探针里唯一不依赖 13G 模型的部分。
    """
    from open_llm_vtuber.tts.index_tts import TTSEngine

    try:
        # 构造时会 GET /health（连接拒绝约 2 秒），**不计入**合成耗时 ——
        # 否则「客户端构造慢」会算成「降级慢」，两项混在一起就说不清是哪一半。
        eng = TTSEngine(api_url="http://127.0.0.1:1/tts", speaker="x", timeout=5)
        t0 = time.time()
        got = eng.generate_audio("测试一下降级")
    except Exception as e:  # noqa: BLE001
        return [
            {
                "id": "degrade",
                "ok": False,
                "why": "客户端抛异常（调用方会被拖挂）：{}: {}".format(
                    type(e).__name__, e
                ),
            }
        ]
    ms = round((time.time() - t0) * 1000)
    limit = int(th.get("degrade_ms_max", DEGRADE_MS_MAX))
    ok = got is None and eng.last_error_kind == "conn" and ms < limit
    why = ""
    if not ok:
        why = (
            "返回 %r（应为 None）/ last_error_kind=%r（应为 conn）/ 耗时 %dms（应 <%d）"
            % (got, eng.last_error_kind, ms, limit)
        )
    return [
        {
            "id": "degrade",
            "ok": ok,
            "why": why,
            "ms": ms,
            "last_error_kind": eng.last_error_kind,
            "returned": got,
        }
    ]


def main():
    ap = argparse.ArgumentParser(description="合成层探针（坑 9）")
    ap.add_argument("--base", default="http://127.0.0.1:%d" % panel.INDEX_PORT)
    ap.add_argument("--no-wait", action="store_true", help="不等热身直接测")
    ap.add_argument("--json", action="store_true")
    ap.add_argument(
        "--thresholds", metavar="PATH", help="显式阈值 JSON 文件；缺省使用默认探针阈值"
    )
    args = ap.parse_args()

    report = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "base": args.base,
        "probes": [],
        "verdict": "pass",
        "error": None,
    }
    try:
        th, th_from = _synth_thresholds(args.thresholds)
    except (OSError, ValueError) as e:
        print("阈值输入无效：{}".format(e), file=sys.stderr)
        return 2
    report["thresholds"] = th
    report["thresholds_from"] = th_from

    health = _health(args.base)
    ready = bool(health and health.get("ok"))
    if not ready:
        report["health"] = {"ok": False}
        # 服务没起：合成两项跑不了，但降级项照样能测 —— 这正是「跑不了」与「不过」的区别。
        report["probes"] += probe_degrade(th)
        report["verdict"] = "blocked"
        report["error"] = (
            "9880 不可用或模型未加载：先跑 z_Tools\\IndexTTS服务.bat，"
            "等状态变「就绪」再测"
        )
    else:
        if not args.no_wait:
            health = _wait_ready(args.base) or health
        report["health"] = {
            k: health.get(k) for k in ("ok", "device", "load_time", "calls")
        }
        report["health"]["voices"] = len(health.get("voices") or [])
        report["probes"] += probe_long(args.base, th)
        report["probes"] += probe_voice(args.base, health)
        report["probes"] += probe_degrade(th)

    fails = [p["id"] for p in report["probes"] if p.get("ok") is False]
    if report["verdict"] != "blocked":
        report["verdict"] = "fail" if fails else "pass"

    path = os.path.join(
        ROOT,
        "logs",
        "probe",
        "synth_probe_{}.json".format(time.strftime("%Y%m%d_%H%M%S")),
    )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(
            "合成层探针　{}　阈值来自 {}".format(
                report["base"], report["thresholds_from"]
            )
        )
        if report["error"]:
            print("  {}".format(report["error"]))
        for p in report["probes"]:
            mark = {True: "PASS", False: "FAIL", None: "SKIP"}[p.get("ok")]
            extra = ""
            if p["id"].startswith("long"):
                extra = " %d 字 / %ss / %.1fKB / %.2f 秒/字" % (
                    p["chars"],
                    p.get("elapsed"),
                    p.get("bytes", 0) / 1024.0,
                    p.get("sec_per_char") or 0,
                )
            elif p["id"] == "voice_switch":
                extra = " md5 {} vs {}".format(
                    (p.get("a") or {}).get("md5"), (p.get("b") or {}).get("md5")
                )
            elif p["id"] == "degrade":
                extra = " {}ms / {}".format(p.get("ms"), p.get("last_error_kind"))
            print(
                "  %s  %-13s%s%s"
                % (mark, p["id"], extra, ("  ← " + p["why"]) if p.get("why") else "")
            )
        print("  结论：{}　结果：{}".format(report["verdict"], path))

    if report["verdict"] == "blocked":
        return 2
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())

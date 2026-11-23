# -*- coding: utf-8 -*-
"""跑测命令：一套固定问句，跑一遍，出结果，跟上一份比。

**它回答的是「这次改动有没有让东西变差」**，不是「有没有改好」。
所以三件事必须固定死，否则两次结果不能比：

1. 问句集固定（`tests/probe_cases.jsonl`，改它等于破坏可比性）；
2. 每轮上下文清空（`bench=true`，不走 chat_test_history）；
3. 第一条热身不计入（冷启动 29 秒 vs 之后 5 秒，混在一起平均值能差 5 秒）。

用法：

    python scripts/run_bench.py                    # 跑一遍，存结果，跟上一份比
    python scripts/run_bench.py --tts              # 连语音合成一起测（默认不测）
    python scripts/run_bench.py --limit 5          # 只跑前 5 条（调脚本时用）
    python scripts/run_bench.py --durable 3        # 连跑 3 轮，只看稳定性不比数字
    python scripts/run_bench.py --concurrent 5     # 5 路并发压测（查线程安全与排队）
    python scripts/run_bench.py --cases tests/duty_cases.jsonl   # 换测试集（契约测试）
    python scripts/run_bench.py --base http://127.0.0.1:12394

结果落在 `logs/probe/<日期>_<时分秒>.json`，只增不改。
"""

import argparse
import concurrent.futures
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASES = os.path.join(ROOT, "tests", "probe_cases.jsonl")
RESULT_DIR = os.path.join(ROOT, "logs", "probe")

# 劣化阈值。延迟看中位数（单次抖动不该判死），质量看字数与音频长度。
SLOW_RATIO = 0.15        # 中位数耗时劣化超过 15% → 标红
QUALITY_DELTA = 5        # 字数 / 音频秒数变化超过 5 → 标红（看方向）


def read_cases(path=CASES):
    """读测试集。返回 (cases, head)。pending 的跳过并单独报告。"""
    cases, pending, head = [], [], {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("_head"):
                head = row
                continue
            if row.get("pending"):
                pending.append(row)
                continue
            cases.append(row)
    return cases, pending, head


def probe(base_url, timeout=5):
    """探一下控制台在不在。不在就没必要往下跑。"""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(base_url.rstrip("/") + "/api/turns/recent?limit=1", timeout=timeout) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError):
        return False


def preflight(base_url, need_tts):
    """跑之前问清楚三件事：Ollama 起没起、模型在不在、TTS 起没起。

    这三样任何一样不对，跑完 20 条只会得到 20 条 500 —— 而报错看起来像「模型名写错了」，
    能让人往错方向查半小时。一次 /api/state 就能拦住，代价 2 秒。
    """
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(base_url.rstrip("/") + "/api/state", timeout=30) as r:
            st = json.loads(r.read().decode("utf-8", "replace"))
    except Exception as e:
        return {"ok": False, "msg": f"取不到控制台状态：{type(e).__name__}: {e}"}

    conf = st.get("conf") or {}
    model = conf.get("llm.model")
    models = st.get("models") or []
    index = st.get("index") or {}
    tts_on = bool(index.get("running"))

    if not models:
        return {"ok": False, "msg": "Ollama 没起或读不到模型列表（用 ollama app.exe，别用 serve）"}
    if model and model not in models:
        return {"ok": False, "msg": f"当前配置的模型「{model}」不在 Ollama 列表里",
                "model": model, "models": models[:5]}
    if need_tts and not tts_on:
        return {"ok": False, "msg": "指定了 --tts，但 IndexTTS 没起（控制台语音页先「启动服务」）",
                "model": model}
    return {"ok": True, "model": model, "models_count": len(models), "tts": tts_on}


def ask(base_url, prompt, tts, timeout=240, sender=None):
    """问一句，返回这一轮的原始测量。

    计时口径：
      wall_ms   HTTP 往返（从发出到收到 JSON）——含模型 + 合成 + 序列化
      gen_ms    模型这一段的耗时（由 chat_test 自己计）
      synth_ms  语音合成耗时（由 index_synth 自己计）
    """
    req_body = {"prompt": prompt, "tts": tts, "bench": True}
    if sender:
        req_body["sender"] = sender       # 身份与回应义务由测试集给出（见 duty_cases.jsonl）
    body = json.dumps(req_body).encode("utf-8")
    req = urllib.request.Request(base_url.rstrip("/") + "/api/chat/say", data=body,
                                 headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    t0 = time.perf_counter()
    try:
        with opener.open(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
        wall_ms = round((time.perf_counter() - t0) * 1000)
        return {
            "ok": bool(data.get("ok")),
            "wall_ms": wall_ms,
            "gen_ms": round(float(data.get("elapsed") or 0) * 1000),
            "synth_ms": (round(float(data["tts_elapsed"]) * 1000)
                         if data.get("tts_elapsed") else None),
            "audio_s": data.get("duration"),
            "chars": len(data.get("reply") or ""),
            "reply": (data.get("reply") or "")[:200],
            "tts_error": data.get("tts_error"),
            "trace_id": data.get("trace_id"),
        }
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = json.loads(e.read().decode("utf-8", "replace")).get("msg", "")
        except Exception:
            pass
        return {"ok": False, "wall_ms": round((time.perf_counter() - t0) * 1000),
                "error": f"HTTP {e.code} {detail}"[:300]}
    except Exception as e:
        return {"ok": False, "wall_ms": round((time.perf_counter() - t0) * 1000),
                "error": f"{type(e).__name__}: {e}"[:300]}


def summarize(rows):
    """汇总。用中位数不用平均值——一次冷启动或一次 GC 就能把平均值带偏。"""
    ok = [r for r in rows if r.get("ok")]
    def med(key):
        vals = [r[key] for r in ok if r.get(key) is not None]
        return round(statistics.median(vals)) if vals else None
    return {
        "cases": len(rows),
        "ok": len(ok),
        "failed": len(rows) - len(ok),
        "wall_ms_median": med("wall_ms"),
        "gen_ms_median": med("gen_ms"),
        "synth_ms_median": med("synth_ms"),
        "chars_median": med("chars"),
        "audio_s_median": round(statistics.median(
            [r["audio_s"] for r in ok if r.get("audio_s")]), 2)
        if any(r.get("audio_s") for r in ok) else None,
        "tts_missing": sum(1 for r in ok if r.get("tts_error")),
    }


def previous_result():
    """上一份结果（按文件名排序，日期时间格式天然可比）。"""
    try:
        names = sorted(n for n in os.listdir(RESULT_DIR) if n.endswith(".json"))
    except OSError:
        return None
    for name in reversed(names):
        try:
            with open(os.path.join(RESULT_DIR, name), encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            continue
        if data.get("valid") is False:   # 有失败的那份不当基线，但仍留在目录里作证据
            continue
        if (data.get("concurrent") or 0) > 1:   # 并发结果的延迟不可与串行比
            continue
        return name, data
    return None


def compare(now, before, before_name):
    """跟上一份比。返回 [(指标, 上一版, 这一版, 变化, 是否标红)]。"""
    rows = []
    for key, label, worse_is_bigger in (
        ("wall_ms_median", "总耗时中位数", True),
        ("gen_ms_median", "模型耗时中位数", True),
        ("synth_ms_median", "合成耗时中位数", True),
        ("chars_median", "回答字数中位数", None),
        ("audio_s_median", "音频秒数中位数", None),
    ):
        a, b = before.get("summary", {}).get(key), now.get("summary", {}).get(key)
        if a is None or b is None:
            rows.append((label, a, b, "—", False))
            continue
        if a == 0:
            delta = "—"
            red = False
        elif worse_is_bigger is None:
            delta = f"{(b - a) / max(a, 1e-9) * 100:+.0f}%"
            red = abs(b - a) > QUALITY_DELTA
        else:
            delta = f"{(b - a) / a * 100:+.0f}%"
            red = b > a * (1 + SLOW_RATIO)
        rows.append((label, a, b, delta, red))
    if now.get("summary", {}).get("failed"):
        rows.append(("失败条数", before.get("summary", {}).get("failed"),
                     now["summary"]["failed"], "—",
                     now["summary"]["failed"] > before.get("summary", {}).get("failed", 0)))
    return rows


def judge(case, r):
    """契约测试里「被正确拒绝」也是一种通过。

    不处理的话，`duty-reject-*` 那两条会拿到 500、被记成失败，
    整份结果变成 valid=false —— 而它们恰恰证明了校验逻辑是对的。
    """
    if case.get("expect") != "reject":
        return r
    want = case.get("want_error") or ""
    err = r.get("error") or ""
    hit = (not r.get("ok")) and (not want or want in err)
    r["expect"] = "reject"
    r["assert_ok"] = hit
    r["ok"] = hit
    r["error"] = None if hit else f"应被拒但没拒，或报错不含「{want}」：{err}"
    return r


def verify_senders(base_url, rows):
    """跑完核对：注入的 sender 有没有原样落进快照。

    HTTP 200 只证明请求被接受，证明不了存对了 —— 契约测试要验的是后者。
    这一步要等异步队列 flush，所以先睡一秒再拉。
    """
    # 被正确拒绝的条目压根没产生快照，不该要求核验 —— 否则会稳定报 2 条「不一致」
    need = [r for r in rows
            if (r.get("sender") or r.get("expect_sender")) and r.get("expect") != "reject"]
    if not need:
        return None
    time.sleep(1.2)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(base_url.rstrip("/") + "/api/turns/recent?limit=200", timeout=20) as f:
            items = json.loads(f.read().decode("utf-8", "replace")).get("items") or []
    except Exception as e:
        return {"ok": False, "msg": f"取快照失败：{type(e).__name__}: {e}", "checks": []}
    by_trace = {t.get("trace_id"): t for t in items if t.get("trace_id")}
    checks = []
    for r in need:
        want = r.get("sender") or r.get("expect_sender") or {}
        want_duty = want.get("reply_duty") or "optional"
        got = ((by_trace.get(r.get("trace_id")) or {}).get("sender")) or {}
        checks.append({
            "id": r.get("id"),
            "want": {"ref": want.get("ref"), "reply_duty": want_duty},
            "got": {"ref": got.get("ref"), "reply_duty": got.get("reply_duty")},
            "ok": (got.get("ref") == want.get("ref")
                   and got.get("reply_duty") == want_duty),
        })
    return {"ok": all(c["ok"] for c in checks), "checks": checks}


def _run_concurrent(base_url, cases, tts, workers, quiet=False):
    """并发压测：N 路同时发。

    查的是**线程安全与排队行为**，不指望模型真并行 —— Ollama 自己有并行上限，
    并发数超过它就只会在队列里等，看到的是「排队时间随并发上升」，
    这正是要量的东西（真实直播间弹幕就是同时来的）。
    """
    rows = [None] * len(cases)

    def one(idx):
        case = cases[idx]
        r = ask(base_url, case["q"], tts, sender=case.get("sender"))
        r.update({"id": case.get("id"), "group": case.get("group"),
                  "q": case["q"], "sender": case.get("sender"),
                  "expect_sender": case.get("expect_sender")})
        judge(case, r)
        rows[idx] = r
        if not quiet:
            flag = "ok " if r.get("ok") else "FAIL"
            print(f"  [{idx + 1:2d}/{len(cases)}] {flag} {r.get('wall_ms'):>6}ms  "
                  f"{r.get('chars', '-'):>3} 字  {case['q'][:22]}")
        return r

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(one, range(len(cases))))
    return rows


def run_once(base_url, tts, limit, cases_path=None, concurrent=0, quiet=False):
    cases, pending, head = read_cases(cases_path or CASES)
    if limit:
        cases = cases[:limit]
    if not quiet:
        print(f"测试集 {head.get('name', '?')}：可跑 {len(cases)} 条"
              f"（另有 {len(pending)} 条 pending 跳过）")
        if not tts:
            print("未测语音合成（加 --tts 才测）。合成那一段的数字这次是空的。")
        if concurrent > 1:
            print(f"并发 {concurrent} 路：并发下总耗时上升是正常的，看的是失败率与退化幅度。")

    if cases:
        if not quiet:
            print(f"热身：{cases[0]['q'][:20]} …", end="", flush=True)
        warm = ask(base_url, cases[0]["q"], tts, sender=cases[0].get("sender"))
        if not quiet:
            print(f" {warm.get('wall_ms')}ms" + ("（失败，见下面）" if not warm.get("ok") else ""))

    t0 = time.perf_counter()
    if concurrent > 1:
        rows = _run_concurrent(base_url, cases, tts, concurrent, quiet)
    else:
        rows = []
        for i, case in enumerate(cases, 1):
            r = ask(base_url, case["q"], tts, sender=case.get("sender"))
            r.update({"id": case.get("id"), "group": case.get("group"),
                      "q": case["q"], "sender": case.get("sender"),
                      "expect_sender": case.get("expect_sender")})
            judge(case, r)
            rows.append(r)
            if not quiet:
                flag = "ok " if r.get("ok") else "FAIL"
                print(f"  [{i:2d}/{len(cases)}] {flag} {r.get('wall_ms'):>6}ms  "
                      f"{r.get('chars', '-'):>3} 字  {case['q'][:22]}")
                if not r.get("ok") and r.get("error"):
                    print(f"        ↳ {r['error']}")
    wall_s = round(time.perf_counter() - t0, 2)
    return rows, pending, head, wall_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:12394")
    ap.add_argument("--tts", action="store_true", help="连语音合成一起测")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cases", default="", help="换测试集文件（默认 tests/probe_cases.jsonl）")
    ap.add_argument("--concurrent", type=int, default=0,
                    help="N 路并发压测（默认 0 = 串行）")
    ap.add_argument("--durable", type=int, default=0,
                    help="连跑 N 轮只看稳定性，不出对比（默认 0 = 跑一遍出对比）")
    ap.add_argument("--skip-preflight", action="store_true",
                    help="跳过前置体检（只在明知环境有问题还要取证时用）")
    args = ap.parse_args()

    if not probe(args.base):
        print(f"控制台没在跑（{args.base}）。先起控制台再跑测。")
        return 2

    cases_file = args.cases or CASES
    if not os.path.exists(cases_file):
        print(f"测试集文件不存在：{cases_file}")
        return 2

    model, tts_state = None, None
    if not args.skip_preflight:
        pf = preflight(args.base, args.tts)
        if not pf.get("ok"):
            print(f"前置体检没过：{pf.get('msg')}")
            print("（确要带着问题取证，加 --skip-preflight；那份结果不会被当基线。）")
            return 3
        model, tts_state = pf.get("model"), pf.get("tts")
        print(f"前置体检通过：模型 {model} · TTS {'已起' if tts_state else '未起'}"
              f" · Ollama 里共 {pf.get('models_count')} 个模型")

    rounds = args.durable or 1
    all_rows = []
    for k in range(rounds):
        if rounds > 1:
            print(f"\n=== 第 {k + 1}/{rounds} 轮 ===")
        rows, pending, head, wall_s = run_once(args.base, args.tts, args.limit,
                                               cases_path=cases_file,
                                               concurrent=args.concurrent)
        all_rows.extend(rows)

    now = {
        "at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "base": args.base,
        # 模型名必须进结果：换了模型再跑，两份数字不能互相比。
        # 之前没这个字段，换模型后对比会得出「改动让它快了 12%」这种假结论。
        "model": model,
        "tts": args.tts,
        "tts_running": tts_state,
        "durable": rounds,
        "concurrent": args.concurrent,
        "cases_file": os.path.basename(cases_file),
        "cases_head": head,
        "pending": [p["id"] for p in pending],
        "rows": all_rows,
        "wall_s": wall_s,
        "summary": summarize(all_rows if rounds == 1 else all_rows[-len(rows):]),
    }
    now["valid"] = (now["summary"]["ok"] > 0 and now["summary"]["failed"] == 0)

    # 带身份的测试集才做落盘核验（跑测 bench-v1 没有 sender，跳过不浪费时间）
    sender_verify = verify_senders(args.base, all_rows)
    if sender_verify is not None:
        now["sender_verify"] = sender_verify

    os.makedirs(RESULT_DIR, exist_ok=True)
    path = os.path.join(RESULT_DIR, time.strftime("%Y-%m-%d_%H%M%S") + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(now, f, ensure_ascii=False, indent=1)

    s = now["summary"]

    def ms(v):
        return f"{v}ms" if v is not None else "—"

    print(f"\n合计 {s['cases']} 条：成功 {s['ok']}，失败 {s['failed']}"
          f" · 墙钟 {wall_s}s" + (f"（并发 {args.concurrent}）" if args.concurrent > 1 else ""))
    print(f"  总耗时中位数 {ms(s['wall_ms_median'])}"
          f" · 模型 {ms(s['gen_ms_median'])}"
          f" · 合成 {ms(s['synth_ms_median']) if s['synth_ms_median'] is not None else '未测'}")
    print(f"  回答 {s['chars_median'] if s['chars_median'] is not None else '—'} 字"
          f" · 音频 {s['audio_s_median'] if s['audio_s_median'] is not None else '—'}s"
          + (f" · 合成失败 {s['tts_missing']} 条" if s["tts_missing"] else ""))
    if now.get("sender_verify"):
        v = now["sender_verify"]
        checks = v.get("checks") or []
        bad = [c for c in checks if not c["ok"]]
        if not checks:
            print("  身份落盘核验：没有可核对的条（快照可能还没落盘或过了保留期）")
        else:
            print(f"  身份落盘核验：{len(checks) - len(bad)}/{len(checks)} 通过"
                  + ("" if not bad else f"  ← {len(bad)} 条不一致"))
            for c in bad[:4]:
                print(f"    {c['id']}：注入 {c['want']} → 落盘 {c['got']}")
    if not now["valid"]:
        print("  ⚠ 这份结果有失败，**不算基线**，下次不会拿它做对比（文件仍保留作证据）。")

    if rounds > 1:
        print("\n耐久模式：只看稳定性，不做前后对比")
        for k in range(rounds):
            part = all_rows[k * len(rows):(k + 1) * len(rows)]
            ps = summarize(part)
            print(f"  第 {k + 1} 轮：成功 {ps['ok']}/{ps['cases']}，"
                  f"总耗时中位数 {ps['wall_ms_median']}ms")
    elif args.concurrent > 1:
        print(f"\n并发 {args.concurrent} 路的结果**不进对比链**：并发下延迟必然上升，"
              "跟串行基线比只会得出假的「变慢了」。看失败率与 P95 就够了。")
        print(f"（串行基线可对照上一份：{previous_result()[0] if previous_result() else '还没有'}）")
    else:
        prev = previous_result()
        if prev and prev[0] != os.path.basename(path):
            name, before = prev
            if before.get("cases_file") and before["cases_file"] != now["cases_file"]:
                print(f"\n上一份用的是另一套测试集（{before['cases_file']}），不比。")
            elif before.get("model") and now["model"] and before["model"] != now["model"]:
                print(f"\n上一份用的是另一个模型（{before['model']}），不比。")
            else:
                print(f"\n对比上一份（{name}）：")
                for label, a, b, delta, red in compare(now, before, name):
                    print(f"  {'🔴' if red else '  '} {label:12s} {a} → {b}  ({delta})")
                if any(r[4] for r in compare(now, before, name)):
                    print("  有指标标红：按台账规矩，要么修回来，要么在第 4 段写清为什么可以接受。")
        elif now["valid"]:
            print("\n这是第一份有效结果 —— 它就是以后所有对比的参考基线。")
        else:
            print("\n没有可比对的上一份（这份也不够格当基线）。先修到一条不失败再来。")

    print(f"\n结果已存：{path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

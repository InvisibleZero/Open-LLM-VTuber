"""队列四档优先级 + 插入位置 + 溢出 + 过期 的独立验证（坑 3）。

为什么不走 `--test`：`--test` 要连主服务 ws（12393），而跑测时它可能没起。
这里只验**纯逻辑**：_classify / 插入位置 / 溢出 / 过期，不碰 ws、不碰抽词。

**为什么在 tests/ 而不是 z_Temp**：这 43 项是坑 3 唯一的判据，放在临时目录等于没进
评估体系（矩阵里坑 3 的缺口就是这么来的）。文件名不以 `test_` 开头是刻意的 ——
本文件是 standalone 脚本（顶层 `sys.exit`），pytest 直接收集会打断收集过程；
`tests/test_bridge_queue_cli.py` 用子进程跑它，把 43 项并进全套。
"""
import asyncio
import os
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import live_bridge as lb  # noqa: E402

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(("  PASS  " if cond else "  FAIL  ") + name + (("  | " + detail) if detail else ""))


async def main():
    b = lb.LiveBridge(room_ids=[], test_mode=True)
    # 抽词器不真跑：本次只验队列，不验抽词。
    b.extract_worker.submit = lambda payload: "pending"

    print("\n[1] 优先级判定")
    cases = [
        ({"kind": "danmaku", "text": "今天好累啊"}, lb.PRIO_MID, "普通陈述"),
        ({"kind": "danmaku", "text": "主播你今天吃饭了吗"}, lb.PRIO_HIGHISH, "点名+疑问"),
        ({"kind": "danmaku", "text": "主播这个游戏我玩过"}, lb.PRIO_MID, "点名但无疑问→不该升档"),
        ({"kind": "danmaku", "text": "这个游戏好玩吗"}, lb.PRIO_MID, "疑问但没点名"),
        ({"kind": "sc", "text": "谢谢主播", "paid_yuan": 30}, lb.PRIO_HIGH, "SC"),
        ({"kind": "guard", "text": "开通了舰长", "guard_level": 3}, lb.PRIO_HIGH, "舰长"),
        ({"kind": "gift", "text": "小花", "paid_yuan": 1.0}, lb.PRIO_HIGHISH, "付费1元"),
        ({"kind": "gift", "text": "免费", "paid_yuan": 0.0}, lb.PRIO_MID, "银瓜子→中"),
    ]
    for payload, want, why in cases:
        got = b._classify_priority(payload)
        check(f"_classify {why}", got == want, f"want={want} got={got}")

    print("\n[2] 插队位置：高优先级排到中优先级前面")
    b.queue.clear()
    # 用带疑问词的句子，否则 normal 档会把纯陈述删掉（那是策略本身的行为）
    for t in ["主播问题1吗", "主播问题2吗", "主播问题3吗"]:
        await b._enqueue({"kind": "danmaku", "uname": "u", "text": t})
    await b._enqueue({"kind": "sc", "uname": "vip", "text": "SC内容", "paid_yuan": 30})
    order = [p["text"] for p in b.queue]
    check("SC 排到队首", order[0] == "SC内容", str(order))
    check("普通弹幕顺序不变",
          order[1:] == ["主播问题1吗", "主播问题2吗", "主播问题3吗"], str(order))

    print("\n[3] 较高插在中之前、高之后")
    b.queue.clear()
    for t in ["这游戏叫什么", "现在几点了"]:      # 含疑问但无点名 → 中
        await b._enqueue({"kind": "danmaku", "uname": "u", "text": t})
    await b._enqueue({"kind": "danmaku", "uname": "u", "text": "主播在吗"})   # 点名+疑问 → 较高
    await b._enqueue({"kind": "sc", "uname": "vip", "text": "SC2", "paid_yuan": 50})
    order = [p["text"] for p in b.queue]
    check("顺序 = SC > 较高 > 中",
          order == ["SC2", "主播在吗", "这游戏叫什么", "现在几点了"], str(order))

    print("\n[4] 满了不丢高优先级（新策略：不再丢最旧，改按档删）")
    b.queue.clear()
    for k in ("dropped_tight", "dropped_normal"):
        b.stat_queue[k] = 0
    await b._enqueue({"kind": "sc", "uname": "vip", "text": "SC保命", "paid_yuan": 30})
    # 一半点名提问（较高）、一半纯陈述（该被删）
    for i in range(lb.QUEUE_MAX + 3):
        if i % 2 == 0:
            await b._enqueue({"kind": "danmaku", "uname": "u", "text": f"主播问题{i}吗"})
        else:
            await b._enqueue({"kind": "danmaku", "uname": "u", "text": f"我觉得还行{i}"})
    texts = [p["text"] for p in b.queue]
    check("SC 没被挤掉", "SC保命" in texts, str(len(texts)))
    check("高优先级不因队列满而丢", texts[0] == "SC保命", str(texts[0]))
    check("纯陈述被按档删（有计数）",
          b.stat_queue["dropped_tight"] + b.stat_queue["dropped_normal"] > 0,
          str(b.stat_queue))

    print("\n[4b] 硬保底：全是较高也能被挡住（不让队列无限涨）")
    b.queue.clear()
    b.stat_queue["dropped_tight"] = 0
    for i in range(lb.QUEUE_MAX * 2 + 4):
        await b._enqueue({"kind": "danmaku", "uname": "u", "text": f"主播问题{i}吗"})
    check("队列不超过 QUEUE_MAX*2 + 1",
          len(b.queue) <= lb.QUEUE_MAX * 2 + 1, f"queue={len(b.queue)}")
    check("硬保底有删除计数", b.stat_queue["dropped_tight"] > 0,
          str(b.stat_queue["dropped_tight"]))

    print("\n[5] 过期移出：高不过期，中/较高过期")
    b.queue.clear()
    b.stat_queue["expired"] = 0
    old = time.time() - 100
    b.queue.append({"kind": "danmaku", "uname": "u", "text": "老中",
                    "prio": lb.PRIO_MID, "enqueued_at": old})
    b.queue.append({"kind": "danmaku", "uname": "u", "text": "老较高",
                    "prio": lb.PRIO_HIGHISH, "enqueued_at": old})
    b.queue.append({"kind": "sc", "uname": "vip", "text": "老SC",
                    "prio": lb.PRIO_HIGH, "enqueued_at": old})
    # 用点名提问，否则 normal 档会把它删掉
    await b._enqueue({"kind": "danmaku", "uname": "u", "text": "主播新的吗"})
    b._drop_expired()
    texts = [p["text"] for p in b.queue]
    check("过期的中被移出", "老中" not in texts, str(texts))
    check("过期的较高被移出", "老较高" not in texts, str(texts))
    check("过期的 SC 保留", "老SC" in texts, str(texts))
    check("新弹幕保留", "主播新的吗" in texts, str(texts))
    check("过期计数 = 2", b.stat_queue["expired"] == 2, str(b.stat_queue["expired"]))

    print("\n[6] 过期扫全队列（不只队首）")
    b.queue.clear()
    old = time.time() - 100
    b.queue.append({"kind": "sc", "uname": "vip", "text": "队首SC",
                    "prio": lb.PRIO_HIGH, "enqueued_at": old})
    b.queue.append({"kind": "danmaku", "uname": "u", "text": "中间的老中",
                    "prio": lb.PRIO_MID, "enqueued_at": old})
    b._drop_expired()
    texts = [p["text"] for p in b.queue]
    check("排在中间的过期项也被移出", "中间的老中" not in texts, str(texts))

    print("\n[7] 礼物分档（真付金额换算）")
    b.queue.clear()
    b.last_gift_time = 0

    def find(sub):
        """按文本找，不能用 queue[-1]：高优先级会插到前面，取末位会取错。"""
        return next((p for p in b.queue if sub in p.get("text", "")), {})

    # 银瓜子 5000 个 = 免费，不该算钱
    await b.on_gift("u", "小心心", 5, coin_type="silver", total_coin=5000)
    p = find("小心心")
    check("银瓜子 paid_yuan=0", p.get("paid_yuan", 0) == 0, str(p.get("paid_yuan")))
    check("银瓜子落中优先级", p.get("prio") == lb.PRIO_MID, str(p.get("prio")))
    # 金瓜子 10000 = 10 元
    b.last_gift_time = 0
    await b.on_gift("u", "打Call", 1, coin_type="gold", total_coin=10000)
    p = find("打Call")
    check("金瓜子 10000 → 10 元", abs(p.get("paid_yuan", 0) - 10.0) < 1e-6, str(p.get("paid_yuan")))
    check("10 元落较高优先级", p.get("prio") == lb.PRIO_HIGHISH, str(p.get("prio")))
    # 舰长
    b.last_gift_time = 0
    await b.on_gift("u", "舰队", 1, coin_type="gold", total_coin=198000, guard_level=3)
    p = find("舰长")
    check("舰长落高优先级", p.get("prio") == lb.PRIO_HIGH, str(p.get("prio")))
    check("舰长 kind=guard", p.get("kind") == "guard", str(p.get("kind")))
    check("舰长排在最前", b.queue[0].get("kind") == "guard", str([x.get("text") for x in b.queue]))

    print("\n[8] 付费礼物不受 8 秒限流，免费礼物受限")
    b.queue.clear()
    b.last_gift_time = time.time()   # 刚送过
    await b.on_gift("u", "免费礼物", 1, coin_type="silver", total_coin=0)
    check("免费礼物被限流丢弃", len(b.queue) == 0, f"queue={len(b.queue)}")
    await b.on_gift("u", "付费礼物", 1, coin_type="gold", total_coin=10000)
    check("付费礼物不受限流", len(b.queue) == 1, f"queue={len(b.queue)}")

    print("\n[9] 动态删除：三档压力")
    b.queue.clear()
    for k in b.stat_queue:
        b.stat_queue[k] = 0

    # idle 档（队列 ≤1）：只删明确刷屏，陈述句留着
    b.queue.clear()
    await b._enqueue({"kind": "danmaku", "uname": "u", "text": "kksk"})
    check("idle 档删刷屏 kksk", len(b.queue) == 0, f"queue={len(b.queue)}")
    await b._enqueue({"kind": "danmaku", "uname": "u", "text": "这游戏好难啊"})
    check("idle 档留陈述句", len(b.queue) == 1, f"queue={len(b.queue)}")
    await b._enqueue({"kind": "danmaku", "uname": "u", "text": "2333"})
    check("idle 档删 2333", len(b.queue) == 1, f"queue={len(b.queue)}")

    # normal 档（2~4 条）：删「无疑问词且无指向」的陈述
    b.queue.clear()
    for t in ["主播你在玩什么", "这游戏真好玩", "主播几点下播"]:
        await b._enqueue({"kind": "danmaku", "uname": "u", "text": t})
    n_before = len(b.queue)
    await b._enqueue({"kind": "danmaku", "uname": "u", "text": "我觉得还行吧"})
    check("normal 档删无指向陈述", len(b.queue) == n_before,
          f"{n_before}->{len(b.queue)}")
    await b._enqueue({"kind": "danmaku", "uname": "u", "text": "过几天能恢复吗"})
    check("normal 档留含疑问词的", len(b.queue) == n_before + 1,
          f"{n_before}->{len(b.queue)}")

    # tight 档（≥5 条）：只留该升较高的
    b.queue.clear()
    for i in range(5):
        await b._enqueue({"kind": "danmaku", "uname": "u", "text": f"主播问题{i}吗"})
    n_tight = len(b.queue)
    await b._enqueue({"kind": "danmaku", "uname": "u", "text": "我觉得还行吧"})
    check("tight 档删无指向陈述", len(b.queue) == n_tight, f"{n_tight}->{len(b.queue)}")
    await b._enqueue({"kind": "danmaku", "uname": "u", "text": "主播你在干嘛"})
    check("tight 档留点名提问", len(b.queue) == n_tight + 1,
          f"{n_tight}->{len(b.queue)}")

    # 付费永不删（哪怕 tight 档）
    b.queue.clear()
    for i in range(6):
        await b._enqueue({"kind": "danmaku", "uname": "u", "text": f"主播问题{i}吗"})
    await b._enqueue({"kind": "sc", "uname": "vip", "text": "SC内容", "paid_yuan": 30})
    texts = [p["text"] for p in b.queue]
    check("tight 档也留 SC", "SC内容" in texts, str(len(b.queue)))

    print("\n[10] 队列满时先清过期、清不掉也入队（允许超阈值）")
    b.queue.clear()
    old = time.time() - 100
    b.queue.append({"kind": "danmaku", "uname": "u", "text": "老中",
                    "prio": lb.PRIO_MID, "enqueued_at": old})
    for i in range(lb.QUEUE_MAX - 1):
        await b._enqueue({"kind": "danmaku", "uname": "u", "text": f"主播问题{i}吗"})
    n_full = len(b.queue)
    check(f"队列已满 {n_full}", n_full >= lb.QUEUE_MAX, str(n_full))
    await b._enqueue({"kind": "danmaku", "uname": "u", "text": "主播新问题吗"})
    check("过期项被清理（不再有老中）",
          not any(p["text"] == "老中" for p in b.queue),
          str([p["text"][:8] for p in b.queue]))
    # 没有过期项时，满了也照样入队 → 可以超过 QUEUE_MAX
    b.queue.clear()
    for i in range(lb.QUEUE_MAX + 1):
        await b._enqueue({"kind": "danmaku", "uname": "u", "text": f"主播问题{i}吗"})
    check("无过期项时允许超阈值", len(b.queue) > lb.QUEUE_MAX, f"queue={len(b.queue)}")

    print("\n[11] 空队列 worker 不崩（等唤醒）")
    b.queue.clear()
    b._queue_wake.clear()
    task = asyncio.create_task(b.worker())
    await asyncio.sleep(1.3)
    check("空队列 worker 存活", not task.done(), "task.done()=" + str(task.done()))
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass

    print("\n" + "=" * 50)
    print(f"PASS {len(PASS)}  FAIL {len(FAIL)}")
    if FAIL:
        print("失败项：")
        for f in FAIL:
            print("  -", f)
    return 1 if FAIL else 0


def run():
    """跑全部 11 组、返回退出码。命令行与 pytest（子进程）共用这一个入口。"""
    # Keep the standalone checker independent of local program state and tool setup.
    program = SimpleNamespace(live_program_current=lambda: {})
    with patch.object(lb, "build_lookup", return_value=None), patch.dict(
        sys.modules, {"live_program": program}
    ):
        return asyncio.run(main())


if __name__ == "__main__":
    raise SystemExit(run())

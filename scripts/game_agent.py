# -*- coding: utf-8 -*-
"""CLI 薄壳：把命令行参数翻译成 `GameRunner` 调用。

**这里没有任何游戏逻辑** —— 不读屏、不决策、不按键、不认识任何游戏词。
真正干活的是 `game_runner.GameRunner`，游戏怎么玩是 `games/<游戏>/adapter.py` 的事。

跑法：
    .venv/Scripts/python.exe scripts/game_agent.py --profile slay_the_spire --once
    .venv/Scripts/python.exe scripts/game_agent.py --profile slay_the_spire --live --rounds 10
    .venv/Scripts/python.exe scripts/game_agent.py --deck              # 打印当局账本
    .venv/Scripts/python.exe scripts/game_agent.py --init-run          # 重建账本
"""

import argparse
import json
import sys

from game_runner import GameRunner


def _print_rec(rec):
    """打印一轮记录。state 是 dict，直接 json 透传，不做任何解析。"""
    print(f"[{rec.get('ts')}] 轮{rec.get('round')} "
          f"截{rec.get('shot_ms', 0)}ms 读{rec.get('obs_ms', 0)}ms "
          f"决{rec.get('dec_ms', 0)}ms")
    print(f"  阶段 {rec.get('stage')}  动作 {rec.get('action')}")
    st = rec.get("state")
    if isinstance(st, dict):
        print("  状态 " + json.dumps(st, ensure_ascii=False)[:240])


def main():
    ap = argparse.ArgumentParser(description="AI 执行游戏")
    ap.add_argument("--profile", default="slay_the_spire", help="游戏配置 id 或文件路径")
    ap.add_argument("--live", action="store_true", help="真的按键（不加就只读）")
    ap.add_argument("--once", action="store_true", help="只跑一轮")
    ap.add_argument("--rounds", type=int, default=0, help="跑多少轮（0=一直跑）")
    ap.add_argument("--interval", type=float, default=2.0, help="两轮之间等几秒")
    ap.add_argument("--image", help="用现成截图，不抓屏（测配置用）")
    ap.add_argument("--deck", action="store_true", help="打印当局账本摘要后退出")
    ap.add_argument("--init-run", action="store_true", help="重建当局账本")
    args = ap.parse_args()

    runner = GameRunner(profile=args.profile, live=args.live, image=args.image)

    if args.init_run:
        print(runner.reset_run())
        return 0
    if args.deck:
        print(runner.deck_summary() or "（这个 profile 没声明 run_state）")
        return 0

    if args.once:
        _print_rec(runner.step())
    else:
        runner.run(rounds=args.rounds, interval=args.interval, on_step=_print_rec)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""真模型跑固定集（tests/tool_cases.jsonl），量「选错率」。

和 `test_tool_gate.py::test_fixed_case_set_under_threshold` 的区别：
    那个跑的是**意图闸纯函数**（零模型，判据 100% 可复现）；
    这个跑的是**真模型**：把真实工具列表塞给它，看它实际调不调、调哪个。
    两者不能互相替代——闸门判得对，不代表模型会照着做。

用法：
    python scripts/tool_cases_eval.py                  # 跑全部（time + moegirl）
    python scripts/tool_cases_eval.py --limit 8         # 先跑前 8 条看模型支不支持 tools
    python scripts/tool_cases_eval.py --with-search     # 加上 ddg-search 的 3 个工具
    python scripts/tool_cases_eval.py --tools-mode raw  # 不套中文描述（对照用）

默认只给 time + moegirl：固定集里 t29/t30 的期望是「search 默认不开」，
把 search 工具塞给模型再判它「不该调 search」是自相矛盾的。

判据沿用固定集：错误 ≤4 条（≤15%）。错误里会区分「调错域 / 该调没调 / 不该调乱调」。
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

OLLAMA = "http://127.0.0.1:11434"
OLLAMA_APP = r"E:\_AI\Ollama\ollama app.exe"
CASES = os.path.join(ROOT, "tests", "tool_cases.jsonl")
CONF = os.path.join(ROOT, "conf.yaml")

SYS = "你是直播间的助手。需要外部信息时调用工具；不需要时直接回答，不要为了聊天去查。"

# 场景化规则版：明确「什么话 → 调什么工具 / 不调」。对照实验用，验证
# 「选错率高到底是模型不行，还是 prompt 没告诉它什么时候用」。
SYS_RULES = """你是直播间的助手。严格按下面规则决定是否调用工具：
- 观众问现在几点、今天几号、星期几、时差、过去多久 → 调用 get_current_time 或 get_time_ago 或 convert_time。
- 观众问动漫、番剧、游戏、电影、角色、声优、作品、梗、出处是什么 → 先调 moegirl_search 找词条，再调 moegirl_page 取介绍。
- 观众闲聊、问候、说情绪、问你的身份、问你的看法 → 不要调用任何工具，直接回答。
- 不要用 search 工具回答上面这些，它只用于真正的新闻/热搜。"""

# few-shot 版：除了「什么时候调」，还给出「怎么输出调用」的样例。
# 实测差距最大的一版——模型不缺判断力，缺的是「输出 tool_call 结构」这个行为习惯
# （它的训练数据是纯对话，没有一条工具调用样本）。
SYS_FEWSHOT = """你是直播间的助手。观众问到需要外部信息的事（现在几点、某个作品/角色/概念是什么），必须调用工具，不要凭记忆编。

调用方式：直接调用工具，不要在正文里只说「我去查一下」却不动手。
例如观众问「现在几点了」→ 调用 get_current_time。
例如观众问「明日方舟是什么」→ 先调 moegirl_search，再调 moegirl_page。

观众只是闲聊、感叹、问候、问你的看法时，不要调用任何工具。"""

# 工具名 → 领域（判断「调到了哪个域」）
DOMAIN_OF = {
    "get_current_time": "time",
    "convert_time": "time",
    "get_time_ago": "time",
    "moegirl_search": "wiki",
    "moegirl_page": "wiki",
    "search": "search",
    "fetch_content": "search",
    "expand_link": "search",
}


def _port_open(p):
    with socket.socket() as probe_socket:
        probe_socket.settimeout(0.5)
        r = probe_socket.connect_ex(("127.0.0.1", p))
    return r == 0


def ensure_ollama(wait=90):
    if _port_open(11434):
        return True
    print("Ollama 没起，正在拉起 ...", flush=True)
    subprocess.Popen([OLLAMA_APP], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t0 = time.time()
    while time.time() - t0 < wait:
        if _port_open(11434):
            return True
        time.sleep(2)
    return False


def _read_cases():
    out = []
    with open(CASES, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not row.get("_head"):
                out.append(row)
    return out


def _model_name():
    import yaml

    conf = yaml.safe_load(open(CONF, encoding="utf-8"))
    ac = conf["character_config"]["agent_config"]
    return ac["llm_configs"]["ollama_llm"]["model"]


def _tools_schema(servers):
    """从真实 MCP server 拉工具，转 OpenAI tools 格式。"""
    import asyncio

    from open_llm_vtuber.mcpp.mcp_client import MCPClient
    from open_llm_vtuber.mcpp.server_registry import ServerRegistry
    from open_llm_vtuber.mcpp.tool_adapter import ToolAdapter

    async def _go():
        reg = ServerRegistry()
        client = MCPClient(reg)
        try:
            adapter = ToolAdapter(reg)
            _info, raw = await adapter.get_server_and_tool_info(servers)
            oa, _cl = adapter.format_tools_for_api(raw)
            return oa
        finally:
            try:
                await client.aclose()
            except Exception:  # noqa: BLE001
                pass

    return asyncio.run(_go())


def _chat(model, user, tools, sys_text=SYS, temperature=0.3):
    body = {
        "model": model,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": 128},
        "messages": [
            {"role": "system", "content": sys_text},
            {"role": "user", "content": user},
        ],
        "tools": tools,
    }
    req = urllib.request.Request(
        OLLAMA + "/api/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with op.open(req, timeout=180) as r:
        data = json.loads(r.read().decode("utf-8"))
    calls = (data.get("message") or {}).get("tool_calls") or []
    names = []
    for c in calls:
        fn = c.get("function") or {}
        if fn.get("name"):
            names.append(fn["name"])
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument(
        "--with-search",
        action="store_true",
        help="额外加载 ddg-search（默认只 time + moegirl）",
    )
    ap.add_argument("--model", default="", help="换模型跑（对照用，默认读 conf）")
    ap.add_argument(
        "--sys-mode",
        choices=["simple", "rules", "fewshot"],
        default="fewshot",
        help="system 风格：simple 极简 / rules 场景化规则 / fewshot 带调用样例",
    )
    ap.add_argument(
        "--temperature",
        type=float,
        default=0.3,
        help="采样温度。工具决策要求稳定，线上 0.8 太高，评测用 0 或 0.3",
    )
    ap.add_argument(
        "--tools-mode",
        choices=["zh", "raw"],
        default="zh",
        help="zh=套用 tool_descriptions.json 的中文描述（线上默认）；raw=用 MCP 原始英文描述",
    )
    args = ap.parse_args()

    if not ensure_ollama():
        print("Ollama 起不来，中止。")
        return 2

    servers = ["time", "moegirl"] + (["ddg-search"] if args.with_search else [])
    print(f"拉工具：{servers} ...", flush=True)
    try:
        tools = _tools_schema(servers)
    except Exception as e:  # noqa: BLE001
        print(f"拉工具失败：{type(e).__name__}: {e}")
        return 2

    if args.tools_mode == "zh":
        from open_llm_vtuber.mcpp.tool_manager import (
            ToolManager,
            load_tool_descriptions,
        )

        tm = ToolManager(
            formatted_tools_openai=tools, tool_descriptions=load_tool_descriptions()
        )
        tools = tm.get_formatted_tools("OpenAI")
        print("描述模式：zh（tool_descriptions.json）")
    else:
        print("描述模式：raw（MCP 原始描述）")
    print(f"共 {len(tools)} 个工具：{[t['function']['name'] for t in tools]}")

    model = args.model or _model_name()
    print(f"模型：{model}（首条要加载，可能 20 秒）\n")

    cases = _read_cases()
    if args.limit:
        cases = cases[: args.limit]

    rows = []
    sys_text = {"rules": SYS_RULES, "fewshot": SYS_FEWSHOT}.get(args.sys_mode, SYS)
    for i, c in enumerate(cases, 1):
        try:
            got = _chat(model, c["q"], tools, sys_text, args.temperature)
        except Exception as e:  # noqa: BLE001
            got = []
            err = f"{type(e).__name__}: {e}"
            print(f"  [{i:2d}] {c['id']} 调用出错：{err}")
        want = c["expect"]
        if want.startswith("call:"):
            want_dom = want.split(":", 1)[1]
            got_doms = [DOMAIN_OF.get(n, "?") for n in got]
            ok = want_dom in got_doms
            kind = "ok" if ok else ("wrong_domain" if got else "missed")
        else:
            ok = not got
            kind = "ok" if ok else "over_call"
        rows.append(
            {
                "id": c["id"],
                "q": c["q"],
                "want": want,
                "got": got,
                "ok": ok,
                "kind": kind,
            }
        )
        flag = "ok " if ok else "BAD"
        print(f"  [{i:2d}] {flag} {c['id']:<4} 期望 {want:<22} 实际 {got or '不调'}")

    bad = [r for r in rows if not r["ok"]]
    print(
        f"\n合计 {len(rows)} 条：对 {len(rows) - len(bad)} / 错 {len(bad)}"
        f"（{'通过' if len(bad) <= 4 else '未通过'}，阈值 ≤4）"
    )
    if bad:
        from collections import Counter

        print("错误类型分布：", dict(Counter(r["kind"] for r in bad)))
        for r in bad:
            print(f"  - {r['id']} {r['q']}  期望 {r['want']} 实际 {r['got'] or '不调'}")

    out = os.path.join(
        ROOT, "logs", "probe", f"tool_cases_eval_{time.strftime('%Y%m%d_%H%M%S')}.json"
    )
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model": model,
                "servers": servers,
                "tools": len(tools),
                "tools_mode": args.tools_mode,
                "sys_mode": args.sys_mode,
                "passed": len(bad) <= 4,
                "rows": rows,
            },
            f,
            ensure_ascii=False,
            indent=1,
        )
    print("结果：" + out)
    return 0 if len(bad) <= 4 else 1


if __name__ == "__main__":
    sys.exit(main())

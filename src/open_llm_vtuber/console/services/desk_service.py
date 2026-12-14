"""桌宠客户端（官方 Electron 版）的探测、CDP 注入与启动编排。

从 panel.py 的桌宠域抽出，刻意不依赖 panel / panel_events：
- 文件系统探测、tasklist、CDP 传输、Popen、sleep、端口探测、日志、环境变量、
  DESK 缓存容器全部由调用方注入；
- 本模块只做判定与编排，不 import 任何面板代码，也不自行启动客户端。

关键行为（与旧 panel 逐字一致，勿改）：
- exe 先看约定安装目录，再扫 %LOCALAPPDATA%\\Programs 下名字含 vtuber 的目录；
- tasklist 拉全量按 "vtuber-electron" 片段匹配，空输出回退 GBK 解码；
- CDP 只注入 type=page 且带 webSocketDebuggerUrl 的标签页，最多收 30 条回包；
- DESK 状态缓存 5 秒，force 绕过；payload 的键与取值不变；
- desk_start 先校验 mode、找 exe、必要时拉起主服务，再区分「已运行无调试端口」
  与「自己启动」；启动后等 60×0.5 秒端口、50×0.5 秒渲染，再 1.2/1.0 秒缓冲
  注入并校验，桌宠没铺满时回退窗口模式。
"""

import json

MAIN_PORT = 12393
DESK_CDP = 9222
CACHE_TTL = 5
LAUNCH_POLLS = 60
LAUNCH_INTERVAL = 0.5
READY_POLLS = 50
READY_INTERVAL = 0.5
READY_SETTLE = 1.2
VERIFY_SETTLE = 1.0
CDP_LIST_TIMEOUT = 3
CDP_REPLY_LIMIT = 30
FIXED_EXE = r"E:\_AI\z_Tools\open-llm-vtuber\open-llm-vtuber-electron.exe"


def desk_exe(*, isfile, isdir, listdir, expandvars, join, fixed=FIXED_EXE):
    """找客户端 exe：先看约定安装目录，再扫 %LOCALAPPDATA%\\Programs。"""
    if isfile(fixed):
        return fixed
    base = expandvars(r"%LOCALAPPDATA%\Programs")
    if isdir(base):
        for d in sorted(listdir(base)):
            if "vtuber" not in d.lower():
                continue
            sub = join(base, d)
            for f in sorted(listdir(sub)):
                if f.lower().endswith(".exe") and "vtuber" in f.lower():
                    return join(sub, f)
    return ""


def desk_proc_running(*, run, creationflags, timeout=8):
    """tasklist 里有没有客户端进程。

    不能用 /FI 过滤：Image Name 列会截断到 25 字符，完整名反而查不到，
    所以拉全量再按片段比对。中文 Windows 下输出是 GBK，遇到解不了的字节
    会抛 UnicodeDecodeError，不带 errors 的话整段被 except 吞掉，永远 False。
    """
    try:
        out = run(
            ["tasklist"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            creationflags=creationflags,
        )
        txt = (out.stdout or "").lower()
        if not txt:
            out = run(
                ["tasklist"],
                capture_output=True,
                timeout=timeout,
                creationflags=creationflags,
            )
            txt = (out.stdout or b"").decode("gbk", "replace").lower()
        return "vtuber-electron" in txt
    except Exception:  # noqa: BLE001
        return False


def desk_cdp(
    expr,
    *,
    port,
    list_url,
    ws_connect=None,
    timeout=8,
    dumps=json.dumps,
    loads=json.loads,
):
    """在客户端渲染进程里执行一段 JS（客户端需带 --remote-debugging-port 启动）。"""
    try:
        tabs = loads(list_url(f"http://127.0.0.1:{port}/json/list", CDP_LIST_TIMEOUT))
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "msg": f"调试端口没开（{type(e).__name__}）"}
    page = next(
        (t for t in tabs if t.get("type") == "page" and t.get("webSocketDebuggerUrl")),
        None,
    )
    if not page:
        return {"ok": False, "msg": "客户端里没有可注入的页面"}
    if ws_connect is None:

        def ws_connect(url, t):
            import websocket

            return websocket.create_connection(
                url,
                timeout=t,
                http_proxy_host="",
                http_no_proxy=["127.0.0.1", "localhost"],
            )

    try:
        ws = ws_connect(page["webSocketDebuggerUrl"], timeout)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "msg": f"连不上调试通道：{e}"}
    try:
        ws.send(
            dumps(
                {
                    "id": 1,
                    "method": "Runtime.evaluate",
                    "params": {"expression": expr, "returnByValue": True},
                }
            )
        )
        for _ in range(CDP_REPLY_LIMIT):
            msg = loads(ws.recv())
            if msg.get("id") != 1:
                continue
            res = msg.get("result") or {}
            if res.get("exceptionDetails"):
                desc = (res["exceptionDetails"].get("exception") or {}).get(
                    "description"
                ) or ""
                return {"ok": False, "msg": "JS 抛错：" + desc[:120].replace("\n", " ")}
            return {"ok": True, "value": (res.get("result") or {}).get("value")}
        return {"ok": False, "msg": "CDP 没回包"}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "msg": f"注入失败：{e}"}
    finally:
        try:
            ws.close()
        except Exception:  # noqa: BLE001
            pass


def desk_status(force, *, state, now, exe, proc_running, port_open, port, basename):
    """客户端状态，DESK 缓存 5 秒；force 时强制重新探测。"""
    if not force and state.get("_at") and now - state["_at"] < CACHE_TTL:
        return state["_st"]
    path = exe()
    st = {
        "installed": bool(path),
        "exe": path,
        "name": basename(path) if path else "",
        "running": proc_running(),
        "debug": port_open(port),
        "mode": state.get("mode") or "",
    }
    state["_at"], state["_st"] = now, st
    return st


def desk_start(
    mode,
    *,
    state,
    exe,
    port_open,
    start_server,
    proc_running,
    cdp,
    popen,
    sleep,
    log,
    env,
    dirname,
    devnull,
    new_process_group,
    detached_process,
    port,
    main_port,
    loads=json.loads,
):
    if mode not in ("pet", "window"):
        return {"ok": False, "msg": "mode 只能是 pet 或 window"}
    path = exe()
    if not path:
        return {
            "ok": False,
            "msg": "没找到桌宠客户端。先装 open-llm-vtuber-1.2.1-setup.exe，"
            "装到 E:\\_AI\\z_Tools\\open-llm-vtuber 最省事",
        }
    pre = ""
    if not port_open(main_port):
        r = start_server()
        pre = f"，{r['msg']}"
        log(f"桌宠要连主服务，先拉起 12393：{r['msg']}", "desk")
    if proc_running() and not port_open(port):
        return {
            "ok": False,
            "msg": "客户端已经在跑，但不是从面板启动的（没开调试端口），"
            "注入不进去。用右下角托盘 → Pet Mode 切，"
            "或先退出客户端再点这里",
        }
    if not proc_running():
        child_env = dict(env)
        child_env["NO_PROXY"] = child_env["no_proxy"] = "localhost,127.0.0.1,::1"
        # 这两个会把 Electron 拖进 Node 模式，启动直接报 bad option 退出（实测 rc=9）
        for k in ("ELECTRON_RUN_AS_NODE", "NODE_OPTIONS"):
            child_env.pop(k, None)
        args = [
            path,
            f"--remote-debugging-port={port}",
            "--remote-allow-origins=*",
            "--no-sandbox",
            "--disable-gpu-sandbox",
        ]
        p = popen(
            args,
            cwd=dirname(path),
            env=child_env,
            creationflags=new_process_group | detached_process,
            stdout=devnull,
            stderr=devnull,
        )
        state["proc"] = p
        log(f"已启动桌宠客户端 PID={p.pid}（调试端口 {port}）", "desk")
        for _ in range(LAUNCH_POLLS):
            sleep(LAUNCH_INTERVAL)
            if port_open(port):
                break
    else:
        log("客户端已在跑，直接切模式", "desk")
    # 等前端真正就绪：window.api 挂上还不够，React 的 useEffect 要等首帧渲染完
    # 才注册 pre-mode-changed 监听。注入早了事件石沉大海，窗口会卡在 opacity=0
    # 的中间态（踩过）。
    r = {"msg": "超时"}
    ok_api = False
    ready_js = (
        "!!(window.api && window.api.setMode"
        " && document.querySelector('canvas')"
        " && document.querySelector('canvas').width > 0)"
    )
    for _ in range(READY_POLLS):
        r = cdp(ready_js)
        if r.get("ok") and r.get("value"):
            ok_api = True
            break
        sleep(READY_INTERVAL)
    if not ok_api:
        return {
            "ok": False,
            "msg": f"客户端起来了，但页面没渲染完（{r.get('msg')}）。"
            "用托盘菜单切，或关掉客户端重试",
        }
    sleep(READY_SETTLE)
    r = cdp(f"window.api.setMode('{mode}'); 'ok'")
    if not r.get("ok"):
        return {"ok": False, "msg": f"切模式失败：{r.get('msg')}"}
    # 校验真切过去了；万一没成，退回窗口模式，别留个看不见的透明窗口
    sleep(VERIFY_SETTLE)
    chk = cdp("JSON.stringify({w: innerWidth, sw: screen.availWidth})")
    try:
        info = loads(chk.get("value") or "{}")
        if mode == "pet" and info.get("w", 0) < info.get("sw", 1) * 0.9:
            cdp("window.api.setMode('window'); 'ok'")
            return {
                "ok": False,
                "msg": "桌宠模式没生效（窗口没铺满），已退回窗口模式，再点一次试试",
            }
    except Exception:  # noqa: BLE001
        pass
    state["mode"] = mode
    state["_at"] = 0
    log(f"已切到{'桌宠' if mode == 'pet' else '窗口'}模式", "desk")
    return {"ok": True, "msg": f"已切到{'桌宠' if mode == 'pet' else '窗口'}模式{pre}"}

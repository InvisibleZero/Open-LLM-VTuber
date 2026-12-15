"""AI 执行游戏的管理门面（框架）。

## 定位

这是「外部世界」和「某个具体游戏」之间唯一的大门。外部（直播桥 / 控制台 /
CLI）只跟 `GameRunner` 打交道，用几个通用动词驱动：

    runner = GameRunner(profile="slay_the_spire", live=False)
    runner.prepare()             # 找游戏窗口
    runner.step()                # 跑一轮，返回通用记录 dict
    runner.run(rounds=10)        # 同步跑 N 轮（rounds=0 一直跑）
    runner.start()               # 后台线程循环
    runner.stop()                # 停
    runner.status()              # {running, rounds, last_stage, last_action, ...}
    runner.deck_summary()        # 当局资源摘要（游戏开了账本才有）
    runner.reset_run()           # 重建当局账本

**外部不需要知道「手牌」「敌人」「battle」「地图」是什么** —— 那些全在
`games/<游戏>/adapter.py` 里。本类（以及整个 scripts/ 通用层）只出现
「状态 state / 动作 action / 界面分类 scene」这种抽象词。

## 分层

    GameRunner（本类，通用门面）
      ├── _Host           借给 adapter 的能力：chat / json_from / log / grab
      ├── adapter         游戏专属：读屏问什么、怎么清洗、怎么决策、怎么按键
      └── 底层工具         截图 / 窗口 / 切前台 / 模型调用 / 日志（全部无游戏词）

## 数据流（一轮 step）

    截图（PrintWindow，不受遮挡）→ PIL.Image + base64
      → adapter.observe(host, prof, im, b64) → state（dict，本类不解析）
      → adapter.sane(prof, state) → 不物理可能就重读（最多 2 次）
      → adapter.decide(host, prof, state) → action（字符串，本类不解析）
      → dry_run ? 只记录 : 切前台 → adapter.before_input → 按 adapter.action_keys 按键
      → 写一条 jsonl 日志 + 存一张截图（复盘「当时看到的对不对」）

## 扩展点（换游戏只动这些）

    1. game_profiles/<新游戏>.yaml   配置
    2. games/<新游戏>/adapter.py      实现 observe/sane/decide/action_keys
    3. games/<新游戏>/kb.py           知识库查询（可选）
    4. game_kb/<新游戏>/*.json        数据

通用层（本文件 + game_kb.py + run_state.py）一行都不用改。
"""

import base64
import io
import json
import os
import re
import sys
import threading
import time
import urllib.request

import yaml
from loguru import logger

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
# 让 `from game_kb import ...` / `import games.xxx` 都能找到
for _d in (_PROJECT_ROOT, _SCRIPTS_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)
PROFILE_DIR = os.path.join(_PROJECT_ROOT, "game_profiles")
LOG_DIR = os.path.join(_PROJECT_ROOT, "logs", "game_agent")

OLLAMA = "http://127.0.0.1:11434"
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

SHOT_WIDTH = 960  # 640 能读数、320 会读错；960 更稳


# ================================================================ 底层工具
# 这些是「能力」，不是「游戏逻辑」：换游戏全都有用。


def profile_load(name):
    """按 id 读配置。也允许直接给文件路径。缺关键字段直接报错。"""
    path = name if os.path.isfile(name) else os.path.join(PROFILE_DIR, name + ".yaml")
    if not os.path.isfile(path):
        raise SystemExit(f"找不到游戏配置：{path}")
    with open(path, "r", encoding="utf-8") as f:
        prof = yaml.safe_load(f) or {}
    for k in ("id", "label", "window_title", "observe", "rules", "actions"):
        if k not in prof:
            raise SystemExit(f"配置缺字段 {k}：{path}")
    prof["_path"] = path
    return prof


def window_find(keyword):
    """按标题关键字找窗口。返回 (hwnd, rect) 或 (None, None)。

    **必须排除最小化的窗口**：最小化时 `IsWindowVisible` 仍为真，但
    `GetWindowRect` 返回 (-32000,-32000,-31840,-31972) —— 实测就这样
    截到一张 160x28 的任务栏截图，然后读屏全乱。
    如果**只**找到最小化的匹配窗口，就把它恢复（否则会误报「没找到游戏」）。
    """
    import win32con
    import win32gui

    shown, iconic = [], []

    def _cb(hwnd, _):
        if not win32gui.IsWindowVisible(hwnd):
            return
        title = win32gui.GetWindowText(hwnd)
        if not title or keyword.lower() not in title.lower():
            return
        left, top, right, bottom = win32gui.GetWindowRect(hwnd)
        area = max(1, (right - left) * (bottom - top))
        (iconic if win32gui.IsIconic(hwnd) else shown).append((hwnd, title, area))

    win32gui.EnumWindows(_cb, None)
    pool = shown or iconic
    if not pool:
        return None, None
    pool.sort(key=lambda x: -x[2])  # 面积最大的那个才是游戏主窗口
    hwnd, title, area = pool[0]
    if not shown:  # 全是最小化的 → 恢复一个
        logger.info(f"游戏窗口最小化了，恢复它：{title!r}")
        win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        time.sleep(0.5)
    logger.info(f"找到窗口：{title!r} hwnd={hwnd} 面积={area}")
    return hwnd, win32gui.GetWindowRect(hwnd)


def grab_window(hwnd=None, width=SHOT_WIDTH):
    """截窗口（没给 hwnd 就截全屏），缩到 `width` 宽，返回 (PIL.Image, b64)。

    **优先 PrintWindow 不用 BitBlt**（2026-12-08 实测）：BitBlt 从桌面抓像素，
    窗口被挡就抓到遮挡物；PrintWindow 直接问窗口内容，不受遮挡影响。
    """
    from PIL import Image

    im = _print_window(hwnd) if hwnd else _grab_rect(None)
    w, h = im.size
    if w > width:
        im = im.resize((width, int(h * width / w)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return im, base64.b64encode(buf.getvalue()).decode()


def _print_window(hwnd):
    """PrintWindow(hwnd, dc, 2) 抓窗口内容。失败或全黑退回 BitBlt。"""
    from ctypes import windll

    import numpy as np
    import win32gui
    import win32ui
    from PIL import Image

    left, top, right, bottom = win32gui.GetWindowRect(hwnd)
    w, h = right - left, bottom - top
    if w <= 0 or h <= 0:
        raise RuntimeError(f"窗口尺寸非法：{(left, top, right, bottom)}")

    hwnd_dc = win32gui.GetWindowDC(hwnd)
    mfc_dc = win32ui.CreateDCFromHandle(hwnd_dc)
    save_dc = mfc_dc.CreateCompatibleDC()
    bmp = win32ui.CreateBitmap()
    bmp.CreateCompatibleBitmap(mfc_dc, w, h)
    save_dc.SelectObject(bmp)
    ok = windll.user32.PrintWindow(hwnd, save_dc.GetSafeHdc(), 2)  # 2=完整内容
    bits = bmp.GetBitmapBits(True)
    im = Image.frombuffer("RGB", (w, h), bits, "raw", "BGRX", 0, 1)

    win32gui.DeleteObject(bmp.GetHandle())
    save_dc.DeleteDC()
    mfc_dc.DeleteDC()
    win32gui.ReleaseDC(hwnd, hwnd_dc)

    if not ok or np.asarray(im).mean() < 3:
        logger.warning("PrintWindow 抓不到内容，退回抓桌面")
        return _grab_rect((left, top, right, bottom))
    return im


def _grab_rect(rect=None):
    """BitBlt 抓一块区域。rect=None 抓整个桌面。"""
    import win32gui
    import win32ui
    from PIL import Image

    hdesktop = win32gui.GetDesktopWindow()
    left, top, right, bottom = rect or win32gui.GetWindowRect(hdesktop)
    w, h = right - left, bottom - top
    if w <= 0 or h <= 0:
        raise RuntimeError(f"窗口尺寸非法：{rect}")

    hwnd_dc = win32gui.GetWindowDC(hdesktop)
    mfc_dc = win32ui.CreateDCFromHandle(hwnd_dc)
    save_dc = mfc_dc.CreateCompatibleDC()
    bmp = win32ui.CreateBitmap()
    bmp.CreateCompatibleBitmap(mfc_dc, w, h)
    save_dc.SelectObject(bmp)
    save_dc.BitBlt((0, 0), (w, h), mfc_dc, (left, top), 0x00CC0020 | 0x40000000)
    bits = bmp.GetBitmapBits(True)
    im = Image.frombuffer("RGB", (w, h), bits, "raw", "BGRX", 0, 1)

    win32gui.DeleteObject(bmp.GetHandle())
    save_dc.DeleteDC()
    mfc_dc.DeleteDC()
    win32gui.ReleaseDC(hdesktop, hwnd_dc)
    return im


def _chat(model, system, user, images=None, num_predict=200, timeout=180, num_gpu=99):
    """调 Ollama。返回 (content, 耗时 ms)。"""
    body = {
        "model": model,
        "stream": False,
        "keep_alive": "10m",
        "options": {
            "temperature": 0,
            "num_predict": num_predict,
            "num_ctx": 4096,
            "num_gpu": num_gpu,
            "num_thread": 8,
        },
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    if images:
        body["messages"][1]["images"] = images
    req = urllib.request.Request(
        OLLAMA + "/api/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with _OPENER.open(req, timeout=timeout) as r:
        d = json.loads(r.read().decode("utf-8"))
    return ((d.get("message") or {}).get("content") or "").strip(), (
        time.time() - t0
    ) * 1000


def _json_from(text):
    """从模型输出里抠 JSON。模型爱包 ```json 或前后带话。"""
    if not text:
        return None
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL) or re.search(
        r"\{.*\}", text, re.DOTALL
    )
    if not m:
        return None
    try:
        obj = json.loads(m.group(0) if m.group(0).startswith("{") else m.group(1))
        return obj if isinstance(obj, dict) else None
    except Exception:  # noqa: BLE001
        return None


_VK_CODES = {
    "left": 0x25,
    "up": 0x26,
    "right": 0x27,
    "down": 0x28,
    "enter": 0x0D,
    "return": 0x0D,
    "esc": 0x1B,
    "escape": 0x1B,
    "space": 0x20,
    "tab": 0x09,
    "backspace": 0x08,
}


def _vk_of(key):
    """把动作里的按键名翻成 Windows 虚拟键码。"""
    k = str(key or "").strip().lower()
    if k in _VK_CODES:
        return _VK_CODES[k]
    if len(k) == 1 and (k.isalpha() or k.isdigit()):
        return ord(k.upper())
    raise ValueError(f"不认识的按键 {key!r}")


def _post_keys(hwnd, keys):
    """后台发按键：直接往窗口投 WM_KEYDOWN/UP，**不需要窗口在前台**。

    为什么要有这条路：SetForegroundWindow 受 Windows 前台锁限制，一旦被拒绝
    （错误 5「拒绝访问」），整条前台按键链路就失效了。但 PostMessage 依然能送达。
    2026-12-08 实测：就是靠它把一局从第 8 回合一路按到角色死亡。

    顺带的好处：游戏放后台也能操作，可以用电脑干别的。
    """
    import win32api
    import win32con

    for k in keys:
        vk = _vk_of(k)
        win32api.PostMessage(hwnd, win32con.WM_KEYDOWN, vk, 0x001E0001)
        time.sleep(0.03)
        win32api.PostMessage(hwnd, win32con.WM_KEYUP, vk, 0xC01E0001)
        time.sleep(0.15)


def _ensure_focus(hwnd):
    """确保游戏窗口在前台，否则按键会打到别的窗口。

    **绝不用鼠标点击激活** —— 点击会让游戏退出「纯键盘模式」（不同游戏含义可能
    不同，但「别用鼠标激活窗口」是通用纪律）。只能窗口 API：最小化→恢复→SetForeground。
    """
    if not hwnd:
        return True
    import win32con
    import win32gui

    try:
        if win32gui.GetForegroundWindow() == hwnd:
            return True
        win32gui.ShowWindow(hwnd, win32con.SW_MINIMIZE)
        time.sleep(0.12)
        win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        time.sleep(0.12)
        try:
            win32gui.SetForegroundWindow(hwnd)
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.15)
        ok = win32gui.GetForegroundWindow() == hwnd
        if not ok:
            logger.warning("切前台失败，本期不按键（防止按键打到别的窗口）")
        return ok
    except Exception as e:  # noqa: BLE001
        logger.warning(f"切前台异常：{e}")
        return False


def _step_line(rec):
    """一轮 → **一行**摘要。卡住时只 grep 这一行就能判断卡在哪：

        [轮12] battle act=play_card_2 keys=2,space changed=false hp=67/70 en=2/3 敌=20/38

    为什么单独一行：jsonl 里有几十个字段，人眼扫不动；而「动作有没有生效」
    看 changed 就够。再配合 prompt/dec_raw 两个字段定位是「没读到」还是「读错了」。
    """
    st = rec.get("state") or {}
    enemies = st.get("enemies") or []

    def _enemy_short(e):
        s2 = str(e)
        m = re.search(r"(\d+\s*/\s*\d+)", s2)
        return m.group(1) if m else s2[:8]

    return "[轮%d] %s act=%s keys=%s changed=%s hp=%s en=%s 敌=%s%s%s" % (
        rec.get("round"),
        st.get("scene") or rec.get("stage"),
        rec.get("action"),
        ",".join(rec.get("keys") or []) or "-",
        rec.get("changed"),
        st.get("hp"),
        st.get("energy"),
        "|".join(_enemy_short(e) for e in enemies[:3]) or "-",
        " [选牌待确认]" if st.get("target_arrow") else "",
        " [地图覆盖层]" if st.get("map_overlay") else "",
    )


def _log_write(rec, im=None):
    """一帧一条 jsonl + 一张图（图留着才能复盘「当时看到的对不对」）。"""
    os.makedirs(LOG_DIR, exist_ok=True)
    day = time.strftime("%Y-%m-%d")
    if im is not None:
        d = os.path.join(LOG_DIR, day)
        os.makedirs(d, exist_ok=True)
        fn = os.path.join(d, f"{int(time.time() * 1000)}.jpg")
        try:
            im.save(fn)
            rec["image"] = fn
        except Exception:  # noqa: BLE001
            rec["image"] = None
    with open(os.path.join(LOG_DIR, f"{day}.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ================================================================ Host
class _Host:
    """借给 adapter 的能力。adapter 通过它跟外部世界交互，不直接 import 本模块，
    避免 adapter ↔ 通用层互相 import 成环。

    方法约定（adapter 用到的就这几个）：
        chat(model, system, user, images=, num_predict=, timeout=) -> (text, ms)
        json_from(text) -> dict | None
        log             = logger（打日志用）
    """

    def __init__(self):
        self.log = logger

    def chat(self, model, system, user, images=None, num_predict=200, timeout=180):
        return _chat(
            model, system, user, images=images, num_predict=num_predict, timeout=timeout
        )

    @staticmethod
    def json_from(text):
        return _json_from(text)


# ================================================================ 门面
class GameRunner:
    """AI 执行游戏的管理类。**外部只用这几个方法**，内部全部封装。

    状态机极简：
        prepare() → 找窗口
        step()    → 单轮（截图→读屏→决策→执行→日志）
        run/start → 循环
        stop      → 停

    所有「这个游戏具体怎么玩」的知识都委托给 adapter，本类一行游戏词都不写。
    """

    def __init__(self, profile="slay_the_spire", live=False, image=None):
        from games import load_adapter

        self.prof = profile_load(profile)
        self.live = bool(live)
        self.image = image  # 用现成截图跑（测配置用），不抓屏
        self.adapter = load_adapter(self.prof)
        self.host = _Host()

        self.hwnd = None
        self.rounds = 0  # 已跑轮数
        self.last = None  # 最近一条记录 dict
        self._prev_state = None  # 上一轮读到的状态（用来判断「动作有没有生效」）
        self._unchanged = 0  # 连续多少轮状态没变
        self._thread = None
        self._stop = threading.Event()
        self._live_guard = False  # 实模式下的安全开关（见 start）

    # ------------------------------------------------------------ 对外

    def prepare(self):
        """找游戏窗口，并把它顶到前台（否则按键送不进游戏）。

        **找不到就直接报错，绝不用全屏截图顶替**（2026-12-08 踩过）：
        窗口最小化时老版本只告警、退回全屏截图，抓到的是桌面/记事本，
        读屏把「文件/新建/关闭」当成游戏界面，决策一路 no_action 空转，
        日志上还看不出是抓错窗口。宁可停下报错。
        """
        if self.image:
            return None
        self.hwnd, rect = window_find(self.prof["window_title"])
        if not self.hwnd:
            raise RuntimeError(
                f"找不到游戏窗口 {self.prof['window_title']!r}"
                "（标题变了 / 被隐藏 / 游戏没启动）——拒绝用全屏截图顶替"
            )
        try:
            import win32con
            import win32gui

            if win32gui.IsIconic(self.hwnd):
                win32gui.ShowWindow(self.hwnd, win32con.SW_RESTORE)
                time.sleep(0.6)
                self.hwnd, rect = window_find(self.prof["window_title"])
            win32gui.SetForegroundWindow(self.hwnd)
        except Exception as exc:  # 前台的锁（Windows 允许拒绝）不该致命
            logger.warning(f"把游戏顶到前台失败（{exc}），按键可能送不进游戏")
        return self.hwnd

    def step(self):
        """跑一轮，返回通用记录 dict。**绝不自带任何游戏词**。"""
        self.prepare() if self.hwnd is None and not self.image else None
        rec = self._step_once()
        self.rounds += 1
        self.last = rec
        _log_write(rec, rec.pop("_im", None))
        logger.info(_step_line(rec))
        return rec

    def run(self, rounds=0, interval=2.0, on_step=None):
        """同步循环跑。rounds=0 一直跑到 stop()。on_step(rec) 每轮回调。"""
        self.prepare()
        n = 0
        while not self._stop.is_set():
            rec = self.step()
            n += 1
            if on_step:
                on_step(rec)
            if rounds and n >= rounds:
                break
            time.sleep(interval)
        return n

    def start(self, interval=2.0, on_step=None):
        """后台线程循环。返回 True 表示已启动。"""
        if self._thread and self._thread.is_alive():
            logger.warning("已经在跑，先 stop() 再 start()")
            return False
        self._stop.clear()
        self._thread = threading.Thread(
            target=self.run,
            kwargs={"interval": interval, "on_step": on_step},
            daemon=True,
        )
        self._thread.start()
        return True

    def stop(self):
        """停（后台线程下会在下一轮之间退出）。"""
        self._stop.set()

    def status(self):
        """给外部看的状态。全通用字段。"""
        last = self.last or {}
        return {
            "running": bool(self._thread and self._thread.is_alive()),
            "rounds": self.rounds,
            "live": self.live,
            "last_stage": last.get("stage"),
            "last_action": last.get("action"),
            "last_ts": last.get("ts"),
        }

    def deck_summary(self):
        """当局资源摘要（游戏在 profile 里声明了账本才有）。没账本返回空串。"""
        fn = getattr(self.adapter, "run_state_text", None)
        return fn(self.host, self.prof) if fn else ""

    def reset_run(self):
        """重建当局账本（初始值）。返回提示文字。"""
        import run_state as rsm

        try:
            os.remove(os.path.join(rsm.RUN_DIR, "current.json"))
        except FileNotFoundError:
            pass
        if getattr(self.adapter, "run_state_text", None) is None:
            return "这个 profile 没声明 run_state"
        # 触发一次确保建账（read 就能建）
        self.deck_summary()
        st = rsm.run_state_load()
        return f"已按初始配置重建账本：{st['run_id']}" if st else "账本没建成"

    # ------------------------------------------------------------ 内部

    def _step_once(self):
        """单轮内部实现：截图 → 读屏 → 校验重读 → 决策 → 执行。"""
        rec = {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "profile": self.prof["id"],
            "round": self.rounds,
            "stage": "ok",
            "shot_ms": 0,
            "obs_ms": 0,
            "dec_ms": 0,
            "action": None,
            "state": None,
            "executed": False,
            "dry_run": not self.live,
        }
        im = None
        try:
            if self.image:
                from PIL import Image

                im = Image.open(self.image).convert("RGB")
                w, h = im.size
                if w > SHOT_WIDTH:
                    im = im.resize(
                        (SHOT_WIDTH, int(h * SHOT_WIDTH / w)), Image.Resampling.LANCZOS
                    )
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=90)
                b64 = base64.b64encode(buf.getvalue()).decode()
            else:
                t0 = time.time()
                im, b64 = grab_window(self.hwnd)
                rec["shot_ms"] = round((time.time() - t0) * 1000)
        except Exception as e:  # noqa: BLE001
            rec["stage"] = "shot_failed"
            logger.warning(f"截图失败：{e}")
            return rec

        rec["_im"] = im

        state, obs_ms, obs_raw = self.adapter.observe(self.host, self.prof, im, b64)
        rec["obs_ms"] = round(obs_ms)

        # 读屏结果不物理可能 → 重新截图重读（不是重读同一张：多半还是同样答案）
        for attempt in range(2):
            ok, why = (
                self.adapter.sane(self.prof, state) if state else (False, "读屏失败")
            )
            if ok:
                break
            logger.info(f"读屏不合理（{why}），重新截图重读 {attempt + 1}/2")
            if self.image:
                break
            time.sleep(0.9)
            im, b64 = grab_window(self.hwnd)
            rec["_im"] = im
            state, obs_ms2, obs_raw = self.adapter.observe(
                self.host, self.prof, im, b64
            )
            rec["obs_ms"] = round(rec["obs_ms"] + obs_ms2)

        rec["state"] = state
        if not state:
            rec["stage"] = "observe_failed"
            return rec

        # **动作生效了吗**：拿这一轮的状态和上一轮比。
        # 这是「卡住」唯一可靠的信号 —— 按键发出去了、游戏没反应，日志里就是
        # changed=false 连着好几条。没有这一项，只能靠人工截图猜。
        prev = self._prev_state
        self._prev_state = state
        if prev is None:
            rec["changed"] = None  # 首轮没有比较对象（空值三分：省掉）
        else:
            truth = (
                "scene",
                "hp",
                "energy",
                "gold",
                "hand",
                "enemies",
                "selected_node",
            )
            same = json.dumps(
                [prev.get(k) for k in truth], ensure_ascii=False
            ) == json.dumps([state.get(k) for k in truth], ensure_ascii=False)
            rec["changed"] = not same
            self._unchanged = self._unchanged + 1 if same else 0
            rec["unchanged_streak"] = self._unchanged or None
            if self._unchanged >= 3:
                logger.warning(
                    f"连续 {self._unchanged} 轮状态没变（动作没生效）："
                    f"上一动作 {self.last.get('action') if self.last else '?'} → "
                    f"scene={state.get('scene')} hp={state.get('hp')} "
                    f"energy={state.get('energy')} hand={state.get('hand')} "
                    f"pending={state.get('pending_card')} "
                    f"arrow={state.get('target_arrow')} "
                    f"endbtn={state.get('end_turn_button')} "
                    f"options={len(state.get('options') or [])}"
                )

        prompt_fn = getattr(self.adapter, "last_prompt_info", None)
        if prompt_fn:
            rec["prompt"] = prompt_fn()
        action, dec_ms, dec_raw = self.adapter.decide(self.host, self.prof, state)
        rec["action"] = action
        rec["dec_ms"] = round(dec_ms)
        # 模型原始输出（截断到 120 字）：答「它到底说了什么」，
        # 以及「是不是被 num_predict 截断了」（长度顶格 + 动作非法 = 截断）
        rec["dec_raw"] = (dec_raw or "")[:120]
        if not action:
            rec["stage"] = "no_action"
            return rec

        if not self.live:
            rec["stage"] = "dry_run"
            return rec

        ok, keys, why = self._act(action, state)
        rec["executed"] = bool(ok)
        rec["keys"] = keys
        rec["keys_why"] = why
        rec["stage"] = "executed" if ok else "execute_failed"
        time.sleep(float(self.prof.get("settle_seconds") or 1.0))
        return rec

    def _act(self, action, state=None):
        """执行一个动作。按键序列由 adapter 决定，本类只负责发按键。

        两个可选钩子（都在 adapter 里，本类不知道它们干什么）：
            before_input(host, prof, hwnd, action)    按键前的准备
            after_input(host, prof, action, state)     按键后的记账
        """
        keys, why = self.adapter.action_keys(self.prof, action)
        if not keys:
            logger.warning(f"动作 {action!r} 无法执行：{why}")
            return False, [], why
        before = getattr(self.adapter, "before_input", None)
        if before:
            before(self.host, self.prof, self.hwnd, action, state)
        logger.info(f"执行 {action}（{why}）→ 按键 {' '.join(keys)}")

        # **后台发键优先**：有窗口句柄就直接投 PostMessage，不需要窗口在前台。
        # 前台锁把 SetForegroundWindow 拒掉时（错误 5「拒绝访问」），
        # 这是唯一还能把按键送达的路（2026-12-08 实测靠它跑完一整局）。
        sent = False
        if self.hwnd:
            try:
                _post_keys(self.hwnd, keys)
                sent = True
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"后台发键失败（{exc}），退回前台按键")

        if not sent:
            try:
                import pyautogui
            except ImportError:
                logger.error("pyautogui 没装，无法退回前台按键")
                return False, keys, why
            if self.hwnd and not _ensure_focus(self.hwnd):
                return False, keys, "切前台失败，没按键"
            for k in keys:
                pyautogui.keyDown(k)
                time.sleep(0.06)
                pyautogui.keyUp(k)
                time.sleep(0.25)
        after = getattr(self.adapter, "after_input", None)
        if after:
            try:
                after(self.host, self.prof, action, state)
            except Exception as e:  # noqa: BLE001
                logger.warning(f"after_input 记账失败（不影响继续玩）：{e}")
        return True, keys, why

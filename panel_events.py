"""控制台埋点写入器 —— 只负责「把一条事件写到磁盘」，不认识任何业务。

单独成文件的三条理由：

1. panel.py 已经 5400 行，再往里塞写盘逻辑会跟业务搅在一起；
2. 跑测脚本要 import 它读事件，不希望顺带启动整个控制台；
3. 它要能单独测 —— 第 9 条「后端分层与测试」从这里起步。

**写入必须异步。** 同步写盘时，一次 5.4 秒的语音合成里多 200 毫秒就是 4% 误差，
而且误差随日志量增长。埋点不能改变被测对象，否则「埋点后变慢了」会被误判成
「优化没效果」。

**空值语义（这条比字段本身更重要）**

    null      该字段所属的模块还没实现，占个位
    false/0   模块已实现，这次确实没有
    键不存在  埋点漏了，属于缺陷

三者混用会导致「记忆命中率 0%」这类假结论 —— 实际是「还没做」。
"""

import atexit
import hashlib
import json
import os
import queue
import re
import threading
import time
import uuid
from datetime import datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
EVENT_DIR = os.path.join(ROOT, "logs", "events")
TURN_DIR = os.path.join(ROOT, "logs", "turns")

QUEUE_MAX = 4000  # 积压上限，超了就丢新事件并计数
FLUSH_EVERY = 0.5  # 秒，攒批间隔
FLUSH_BATCH = 200  # 一次最多写多少条
KEEP_DAYS = 14  # 事件保留天数（给机器算趋势）
TURN_KEEP_DAYS = 7  # 轮次快照保留天数（含观众原文，短一些）
STRING_PREVIEW = 40  # 长字符串只留开头这么多字
STRING_LIMIT = 80  # 超过这个长度就改成「长度 + 指纹 + 开头」

# 快照是给人复盘用的，不能被摘要压掉：完整 prompt 压成「长度+指纹」就等于没存。
# 所以 turn 走自己的序列化路径，只有明确标了 `_long=True` 的字段才原样保留。
TURN_TARGET = "turns"

_queue = queue.Queue(maxsize=QUEUE_MAX)
_lock = threading.Lock()
_stats = {"written": 0, "dropped": 0, "errors": 0, "queued_peak": 0}
_context = {"code": None, "model": None, "config": None}
_worker = None

# 两个落盘目标各自的目录与保留天数。事件留 14 天看趋势，快照留 7 天——
# 复盘通常隔天做，而快照里有观众弹幕原文，留久了是隐私负担。
_TARGETS = {
    "events": (EVENT_DIR, KEEP_DAYS),
    TURN_TARGET: (TURN_DIR, TURN_KEEP_DAYS),
}
_current_day = {}  # target -> 已清理到哪一天


# ---------------------------------------------------------------- 上下文


def panel_events_set_context(code=None, model=None, config=None):
    """登记版本三元组，由 panel.py 在启动和每次保存配置后调用。

    没有这三样，昨天的数据和今天的数据不能比 —— 跑测协议的可比性靠它。
    """
    with _lock:
        if code is not None:
            _context["code"] = code
        if model is not None:
            _context["model"] = model
        if config is not None:
            _context["config"] = config


def panel_events_context():
    with _lock:
        return dict(_context)


_versions_lock = threading.Lock()
_versions_last = {}  # 目标文件 -> {key, day}；两个文件各算各的


def _versions_due(target="events"):
    """版本三元组只在「变了」或「这个文件的跨天第一条」时写。

    每条都带等于把同样三个值重复几千遍。按**目标文件**分开算，
    是为了让每份日志自己就能回答「这一天的数据是哪个版本产出的」——
    两个文件共用一份计数的话，events 的首条可能因为 turns 先写而拿不到版本。
    """
    ctx = panel_events_context()
    key = (ctx.get("code"), ctx.get("model"), ctx.get("config"))
    day = datetime.now().strftime("%Y-%m-%d")
    with _versions_lock:
        last = _versions_last.get(target)
        if last and last["key"] == key and last["day"] == day:
            return None
        _versions_last[target] = {"key": key, "day": day}
        return ctx


# ---------------------------------------------------------------- 摘要


def _credential_field(key):
    normalized = re.sub(r"[^a-z0-9]", "", str(key).lower())
    return any(
        normalized.endswith(suffix)
        for suffix in (
            "apikey",
            "secret",
            "clientsecret",
            "password",
            "token",
            "sessdata",
            "authorization",
            "cookie",
            "privatekey",
        )
    )


def _summarize(value, depth=0, *, config_metadata=False):
    """限制落盘大小；已知凭证字段在截断或摘要之前移除。

    配置正文、人设全文、音频字节都会从这里过。不压的话，一次「保存角色」
    就能往日志里写几十 KB。
    """
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        if len(value) <= STRING_LIMIT:
            return value
        return {
            "len": len(value),
            "md5": hashlib.md5(value.encode("utf-8", "replace")).hexdigest()[:12],
            "head": value[:STRING_PREVIEW],
        }
    if isinstance(value, (bytes, bytearray)):
        return {"bytes": len(value)}
    if isinstance(value, dict):
        if depth >= 2:
            return {"keys": len(value)}
        return {
            str(k): _summarize(v, depth + 1)
            for k, v in list(value.items())[:20]
            if not _credential_field(k) or (config_metadata and v is True)
        }
    if isinstance(value, (list, tuple)):
        if depth >= 2:
            return {"len": len(value)}
        return {
            "len": len(value),
            "head": [_summarize(v, depth + 1) for v in list(value)[:5]],
        }
    return _summarize(str(value), depth)


def panel_events_summarize(value):
    """对外暴露的摘要函数：业务侧要用同一套口径时调它，避免两种截断规则。"""
    return _summarize(value)


# ---------------------------------------------------------------- 写入


def _day_path(target, day):
    directory = _TARGETS[target][0]
    return os.path.join(directory, f"{day}.jsonl")


def _purge_old(target, today):
    """删掉超过保留天数的文件。只在跨天第一次写时跑一次，不每轮扫目录。"""
    directory, keep_days = _TARGETS[target]
    try:
        keep = set()
        for i in range(keep_days):
            keep.add(time.strftime("%Y-%m-%d", time.localtime(time.time() - i * 86400)))
        for name in os.listdir(directory):
            if not name.endswith(".jsonl"):
                continue
            if not name[:4].isdigit():  # marks.jsonl 这类不是按天切的，别误删
                continue
            if name[:-6] in keep:
                continue
            try:
                os.remove(os.path.join(directory, name))
            except OSError:
                pass
    except OSError:
        pass


def _encode(event):
    try:
        return json.dumps(event, ensure_ascii=False, default=str) + "\n"
    except (TypeError, ValueError):
        _stats["errors"] += 1
        return None


def _worker_loop():
    """后台线程：攒批写盘。攒批而不是逐条写，是为了把 open/write/close 摊薄。"""
    pending = []
    last_flush = time.time()
    while True:
        timeout = max(0.05, FLUSH_EVERY - (time.time() - last_flush))
        try:
            item = _queue.get(timeout=timeout)
            if item is None:
                pending and _flush(pending)
                return
            pending.append(item)
            while len(pending) < FLUSH_BATCH:
                try:
                    nxt = _queue.get_nowait()
                except queue.Empty:
                    break
                if nxt is None:
                    _flush(pending)
                    return
                pending.append(nxt)
        except queue.Empty:
            pass
        if pending and (
            time.time() - last_flush >= FLUSH_EVERY or len(pending) >= FLUSH_BATCH
        ):
            _flush(pending)
            pending = []
            last_flush = time.time()


def _flush(batch):
    if not batch:
        return
    day = time.strftime("%Y-%m-%d")
    groups = {}
    for item in batch:
        if not isinstance(item, dict):
            groups.setdefault("events", []).append(item)
            continue
        target = item.get("_target", "events")
        groups.setdefault(target, []).append(
            {k: v for k, v in item.items() if k != "_target"}
        )
    for target, items in groups.items():
        directory = _TARGETS[target][0]
        try:
            os.makedirs(directory, exist_ok=True)
            if _current_day.get(target) != day:
                _current_day[target] = day
                _purge_old(target, day)
            lines = [ln for ln in (_encode(e) for e in items) if ln]
            if not lines:
                continue
            with open(_day_path(target, day), "a", encoding="utf-8") as f:
                f.writelines(lines)
            _stats["written"] += len(lines)
        except OSError:
            _stats["errors"] += len(items)


def _ensure_worker():
    global _worker
    with _lock:
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(
                target=_worker_loop, name="panel-events", daemon=True
            )
            _worker.start()


def panel_events_write(event):
    """放一条完整事件进队列。字段由调用方自己组，这里只补时间与版本。"""
    _ensure_worker()
    if not isinstance(event, dict):
        return False
    event.setdefault(
        "ts", datetime.now().astimezone().isoformat(timespec="milliseconds")
    )
    if "versions" not in event:
        due = _versions_due(event.get("_target", "events"))
        if due is not None:
            event["versions"] = due
    try:
        _queue.put_nowait(event)
    except queue.Full:
        with _lock:
            _stats["dropped"] += 1
        return False
    qs = _queue.qsize()
    _stats["queued_peak"] = max(_stats["queued_peak"], qs)
    return True


def panel_events_trace_id():
    return uuid.uuid4().hex[:16]


_local = threading.local()


def _local_stack():
    st = getattr(_local, "stack", None)
    if st is None:
        st = []
        _local.stack = st
    return st


def panel_events_current_trace():
    """当前线程正在记录的 trace。没有活动跨度时返回 None。"""
    st = _local_stack()
    return st[-1]["trace_id"] if st else None


def panel_events_flush(timeout=5.0):
    """把队列排空并等落盘。跑测收尾和测试用，业务路径不要调。"""
    _ensure_worker()
    deadline = time.time() + timeout
    while not _queue.empty() and time.time() < deadline:
        time.sleep(0.02)
    time.sleep(FLUSH_EVERY + 0.1)
    return panel_events_health()


def panel_events_health():
    with _lock:
        return {
            "queued": _queue.qsize(),
            "queued_peak": _stats["queued_peak"],
            "written": _stats["written"],
            "dropped": _stats["dropped"],
            "errors": _stats["errors"],
        }


# ---------------------------------------------------------------- 计时


class _Span:
    """一次操作的时间跨度。用 with 写，异常也会落一条 status=fail。"""

    __slots__ = (
        "_done",
        "_marker",
        "discard",
        "fields",
        "kind",
        "min_duration_ms",
        "name",
        "parent",
        "span_id",
        "started",
        "status",
        "trace_id",
    )

    def __init__(self, name, kind="route", trace_id=None, parent=None, **fields):
        self.trace_id = trace_id or panel_events_trace_id()
        self.span_id = uuid.uuid4().hex[:8]
        self.parent = parent
        self.kind = kind
        self.name = name
        self.fields = dict(fields)
        self.started = time.perf_counter()
        self.status = "ok"
        self._done = False
        self.discard = False
        self.min_duration_ms = 0

    def set(self, key, value):
        self.fields[key] = value
        return self

    def update(self, mapping):
        if isinstance(mapping, dict):
            self.fields.update(mapping)
        return self

    def fail(self, message):
        self.status = "fail"
        self.fields["error"] = str(message)[:400]
        return self

    def finish(self):
        if self._done:
            return None
        self._done = True
        duration_ms = round((time.perf_counter() - self.started) * 1000, 1)
        # 轮询类路由只留慢的：/api/logs 一秒一条，全记的话一天几十万行，
        # 真实操作会被淹掉。快的不写，但慢的必须留下。
        if self.discard or (
            self.min_duration_ms and duration_ms < self.min_duration_ms
        ):
            return None
        event = {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent,
            "source": self.fields.pop("source", "panel"),
            "kind": self.kind,
            "name": self.name,
            "duration_ms": duration_ms,
            "status": self.status,
            "fields": {
                k: _summarize(
                    v,
                    config_metadata=(self.kind, self.name, k)
                    in {
                        ("config", "conf", "changes"),
                        ("route", "/api/save", "config_fields"),
                    },
                )
                for k, v in self.fields.items()
                if not _credential_field(k)
            },
        }
        panel_events_write(event)
        return event

    def __enter__(self):
        self._marker = {"trace_id": self.trace_id, "span_id": self.span_id}
        _local_stack().append(self._marker)
        return self

    def __exit__(self, exc_type, exc, tb):
        st = _local_stack()
        if st and st[-1] is getattr(self, "_marker", None):
            st.pop()
        elif st:
            st.pop()  # 顺序被打乱也弹掉一层，别让栈越积越深
        if exc is not None:
            # An exception message can quote rejected request or config values.
            self.fail(exc_type.__name__)
        self.finish()
        return False


def panel_events_span(name, kind="route", trace_id=None, parent=None, **fields):
    """开一个跨度。不给 trace_id 时自动挂到当前线程正在记录的那条链上。

    这样「请求 → 配置写入 → 子进程」自动同一条 trace，不用手工传 id，
    也不用在三个进程里各编一套编号规则。
    """
    st = _local_stack()
    if trace_id is None and st:
        trace_id = st[-1]["trace_id"]
        if parent is None:
            parent = st[-1]["span_id"]
    return _Span(name, kind=kind, trace_id=trace_id, parent=parent, **fields)


# ---------------------------------------------------------------- 轮次快照
#
# 和上面的「事件」是两种东西：
#   事件 = 一跳一条，给机器算（耗时、成功率、趋势）
#   快照 = 一轮一份，给人复盘（这一轮的输入、prompt、输出、音频分别长什么样）
#
# 快照**不摘要**。把 prompt 压成「长度+指纹」等于没存 —— 复盘要读原文。
# 代价是每轮十几 KB，靠 7 天保留 + 只存文本（音频存路径）控住。

MARK_FILE = os.path.join(TURN_DIR, "marks.jsonl")

# 症状枚举。自由文本事后没法聚合，你会得到一堆「感觉不对」。
TURN_SYMPTOMS = {
    "dirty": "说脏话",
    "off_topic": "跑题 / 答非所问",
    "repeat": "复读 / 模仿输入格式",
    "split": "分句或音频切错",
    "action": "动作表情没做好",
    "too_long": "回复太长",
    "other": "其他",
}


def panel_events_turn(turn):
    """写一份轮次快照。调用方给全量字段，这里只补时间、版本和目标目录。"""
    if not isinstance(turn, dict):
        return False
    event = dict(turn)
    event.setdefault(
        "ts", datetime.now().astimezone().isoformat(timespec="milliseconds")
    )
    event["_target"] = TURN_TARGET
    if "versions" not in event:
        due = _versions_due(TURN_TARGET)
        if due is not None:
            event["versions"] = due
    event.setdefault("trace_id", panel_events_trace_id())
    return panel_events_write(event)


def panel_events_turn_mark(trace_id, symptom, note=""):
    """标记某轮为质量故障。同步写 —— 标记是低频人工操作，不能丢。

    不回头改原快照文件（jsonl 只增不改），marks 单独一份，读的时候 join。
    """
    if not trace_id:
        return {"ok": False, "msg": "缺 trace_id"}
    if symptom not in TURN_SYMPTOMS:
        return {
            "ok": False,
            "msg": f"未知症状：{symptom}",
            "allowed": list(TURN_SYMPTOMS),
        }
    row = {
        "trace_id": trace_id,
        "symptom": symptom,
        "note": str(note or "")[:300],
        "ts": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    try:
        os.makedirs(TURN_DIR, exist_ok=True)
        with open(MARK_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    except OSError as e:
        return {"ok": False, "msg": f"写入失败：{e}"}
    return {"ok": True, "mark": row}


def panel_events_marks():
    """读全部标记，返回 {trace_id: [mark, ...]}。"""
    out = {}
    try:
        with open(MARK_FILE, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                out.setdefault(row.get("trace_id"), []).append(row)
    except OSError:
        pass
    return out


def _turn_files_desc():
    """按天切分的快照文件，从新到旧。"""
    try:
        names = sorted(
            (
                n
                for n in os.listdir(TURN_DIR)
                if n.endswith(".jsonl") and n[:4].isdigit()
            ),
            reverse=True,
        )
    except OSError:
        return []
    return [os.path.join(TURN_DIR, n) for n in names]


def panel_events_turn_recent(limit=50):
    """最近 N 轮的精简视图，给日志页列表用。

    只回摘要不完整快照：一屏 50 条 × 十几 KB 的 prompt 会把页面拖死，
    完整内容点开某一条时再取。
    """
    marks = panel_events_marks()
    rows = []
    for path in _turn_files_desc():
        try:
            with open(path, encoding="utf-8") as f:
                lines = f.readlines()
        except OSError:
            continue
        for line in reversed(lines):
            line = line.strip()
            if not line:
                continue
            try:
                t = json.loads(line)
            except ValueError:
                continue
            sent = t.get("sender") or {}
            audio = t.get("audio") or {}
            out = t.get("output") or {}
            rows.append(
                {
                    "trace_id": t.get("trace_id"),
                    "ts": t.get("ts"),
                    "channel": t.get("channel"),
                    "sender": {
                        "ref": sent.get("ref"),
                        "name": sent.get("name"),
                        "reply_duty": sent.get("reply_duty"),
                    },
                    "input_head": str((t.get("input") or {}).get("raw", ""))[:60],
                    "output_head": str(out.get("text", ""))[:60],
                    "chars": out.get("chars"),
                    # 检索只回摘要：命中几条、注入多少字、花多久。完整候选点开再看
                    "recall": {
                        "status": (t.get("recall") or {}).get("status"),
                        "items": len((t.get("recall") or {}).get("items") or []),
                        "sources": (t.get("recall") or {}).get("sources"),
                        "inject_tokens": (t.get("recall") or {}).get("inject_tokens"),
                        "retrieval_ms": (t.get("durations") or {}).get("retrieval_ms"),
                    },
                    "total_ms": (t.get("durations") or {}).get("total_ms"),
                    "audio_s": audio.get("duration_s"),
                    "audio_missing": bool(audio.get("missing")),
                    "status": t.get("status", "ok"),
                    "marks": marks.get(t.get("trace_id"), []),
                }
            )
            if len(rows) >= limit:
                return rows
        if len(rows) >= limit:
            break
    return rows


def panel_events_turn_get(trace_id):
    """按 trace_id 取完整快照。日志页点开某一条时调。"""
    if not trace_id:
        return None
    for path in _turn_files_desc():
        try:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or trace_id not in line:
                        continue
                    try:
                        t = json.loads(line)
                    except ValueError:
                        continue
                    if t.get("trace_id") == trace_id:
                        t["marks"] = panel_events_marks().get(trace_id, [])
                        return t
        except OSError:
            continue
    return None


atexit.register(lambda: (_queue.put_nowait(None) if not _queue.full() else None))

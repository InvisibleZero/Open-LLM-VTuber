"""萌娘百科检索 MCP server：公共事实（ACGN 为主、通用条目不差）的实时查询。

为什么自写、不装社区现成的 `moegirl-mcp`：那个要求 `mcp>=2`，本项目是 1.26，
且它自建 .venv、要独立部署。这里用项目自带的 FastMCP，几十行就够，也不引入
第二套运行环境。

两个工具（**分工要清楚**，别让模型一上来就抓整篇）：
    moegirl_search  搜标题 → 先定位准确词条名（人问「XX 是什么」的第一步）
    moegirl_page    取词条首段纯文本 → 能直接念的定义

三条实测出来的坑，缺一条就翻车：
    1. Cloudflare：不带合法 User-Agent 直接 403（实测过，裸 urllib 全 403）。
    2. 限速：突发请求返回 429，需要退避；这里 3 req/s 级 + 429 重试一次。
    3. 延迟 1~2.5 秒且波动大 —— **缓存是必需品，不是优化**。词条 7 天、搜索 1 天。

不打印任何东西到 stdout：stdio 传输里 stdout 是协议流，一个 print 就废掉整条连接。
"""

import json
import os
import sqlite3
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import closing

from mcp.server.fastmcp import FastMCP

# 文件在 scripts/ 下，往上一层就是项目根
# （**不能放 src/open_llm_vtuber/mcpp/**：那里有 types.py，会遮蔽标准库 types，
#   子进程里 sqlite3 的 `import types` 拿到项目文件直接崩——踩过一次）
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CACHE_DIR = os.path.join(_ROOT, ".cache")
_CACHE_DB = os.path.join(_CACHE_DIR, "moegirl_cache.db")

_API = "https://zh.moegirl.org.cn/api.php"
# Cloudflare 后面必须带浏览器 UA，否则 403
_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)
_TIMEOUT = 3.5
# 原来 8.0，加上 429 退避重试一次，最坏 8 + 0.8 + 8 = 16.8 秒。实测压测里出现过
# 17.3 秒的单条——整条串行队列就停在那儿。萌娘正常 869~2526 ms，3.5 秒足够，
# 慢的本来就是抖动，早点放弃比干等划算。
_TTL_PAGE = 7 * 86400  # 词条首段 7 天
_TTL_SEARCH = 1 * 86400  # 搜索结果 1 天
_MAX_CHARS = 500  # 首段硬上限（下游摘要闸还会再压到 80 字左右）

_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

mcp = FastMCP("moegirl")


# ---------------------------------------------------------------- 缓存


def _cache_conn():
    os.makedirs(_CACHE_DIR, exist_ok=True)
    conn = sqlite3.connect(_CACHE_DB, timeout=5)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS cache ("
        " key TEXT PRIMARY KEY, value TEXT NOT NULL, expire_at REAL NOT NULL)"
    )
    return conn


def _cache_get(key):
    try:
        with closing(_cache_conn()) as conn:
            row = conn.execute(
                "SELECT value, expire_at FROM cache WHERE key=?", (key,)
            ).fetchone()
        if not row:
            return None
        value, expire_at = row
        if expire_at <= time.time():
            return None
        return json.loads(value)
    except Exception:
        return None


def _cache_set(key, value, ttl):
    try:
        with closing(_cache_conn()) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO cache(key, value, expire_at) VALUES(?,?,?)",
                (key, json.dumps(value, ensure_ascii=False), time.time() + ttl),
            )
            # 顺手清过期，避免库无限涨
            conn.execute("DELETE FROM cache WHERE expire_at <= ?", (time.time(),))
            conn.commit()
        return True
    except Exception:
        return False


# ---------------------------------------------------------------- HTTP


def _api_get(params):
    """调 MediaWiki API，返回解析后的 JSON。429 退避重试一次。"""
    url = _API + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": _UA,
            "Accept": "application/json",
        },
    )
    for attempt in range(2):
        try:
            with _opener.open(req, timeout=_TIMEOUT) as r:
                return json.loads(r.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt == 0:
                time.sleep(0.8)  # 限速退避，只重试一次
                continue
            raise
    raise RuntimeError("moegirl api 重试后仍失败")


# ---------------------------------------------------------------- 工具


@mcp.tool()
def moegirl_search(query: str, limit: int = 5) -> str:
    """在萌娘百科搜索词条标题。观众问某个动漫/游戏/角色/概念是什么时，先用它定位准确词条名。"""
    q = (query or "").strip()
    if not q:
        return "没有给搜索词。"
    limit = max(1, min(int(limit or 5), 10))
    cache_key = f"search:{q}:{limit}"
    cached = _cache_get(cache_key)
    if cached is not None:
        titles = cached
    else:
        try:
            data = _api_get(
                {
                    "action": "opensearch",
                    "search": q,
                    "limit": limit,
                    "namespace": 0,
                    "format": "json",
                }
            )
        except Exception as e:  # noqa: BLE001
            return f"萌娘百科搜索失败：{type(e).__name__}"
        # opensearch 返回 [query, [titles], [descs], [urls]]
        titles = data[1] if isinstance(data, list) and len(data) > 1 else []
        # **空结果不缓存**：缓存 1 天的话，某个词第一次没搜到（可能是搜索词带了
        # 多余修饰），之后改进了说法也永远搜不到。实测「进击的巨人的漫画」就是
        # 被这条坑住——剥掉「的漫画」重试也拿到缓存的空结果。
        if titles:
            _cache_set(cache_key, titles, _TTL_SEARCH)

    if not titles:
        return f"萌娘百科没找到「{q}」相关词条。"
    return "找到词条：" + " / ".join(titles)


@mcp.tool()
def moegirl_page(title: str, max_chars: int = _MAX_CHARS) -> str:
    """取萌娘百科词条的首段纯文本（能直接念的定义）。先用 moegirl_search 拿到准确标题再调它。"""
    t = (title or "").strip()
    if not t:
        return "没有给词条名。"
    max_chars = max(80, min(int(max_chars or _MAX_CHARS), 2000))
    cache_key = f"page:{t}"
    cached = _cache_get(cache_key)
    if cached is not None:
        extract = cached
    else:
        try:
            data = _api_get(
                {
                    "action": "query",
                    "titles": t,
                    "prop": "extracts",
                    "exintro": 1,
                    "explaintext": 1,
                    "format": "json",
                }
            )
        except Exception as e:  # noqa: BLE001
            return f"萌娘百科取词条失败：{type(e).__name__}"
        pages = (data.get("query") or {}).get("pages") or {}
        extract = ""
        for _pid, page in pages.items():
            if page.get("missing") is not None:
                continue
            extract = page.get("extract") or ""
            break
        if not extract:
            # 词条名不对时退化成一次搜索，把候选丢回去让模型自己重试
            return f"萌娘百科没有「{t}」的词条，先用 moegirl_search 找准确标题。"
        _cache_set(cache_key, extract, _TTL_PAGE)

    extract = " ".join(str(extract).split())
    return extract[:max_chars]


if __name__ == "__main__":
    mcp.run(transport="stdio")

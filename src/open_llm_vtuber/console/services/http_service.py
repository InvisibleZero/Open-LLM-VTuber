# -*- coding: utf-8 -*-
"""本机 HTTP 访问与 Ollama 模型列表。

从 panel.py 的工具函数域抽出，刻意不依赖 panel / panel_events：
- 模型列表的 base 与 ``open_url`` 回调由调用方注入（panel 传自己的
  ``no_proxy_open``），服务不 import 面板代码；
- 本模块不自行决定端口或服务地址，只按调用方给的 URL 发请求。

关键行为（与旧 panel 逐字一致，勿改）：
- 绕过系统代理：每次新建空 ``ProxyHandler`` 的 opener；
- 有 data 时按 JSON 编码并带 ``Content-Type: application/json``；
- 响应按 UTF-8 解码（坏字节替换），空响应当 ``{}``；
- Ollama 列表请求固定 3 秒超时，任何异常都返回空列表，保留 name 原值。
"""

import json
import urllib.request


def no_proxy_open(url, data=None, timeout=10, method=None):
    """绕过系统代理访问本机服务。"""
    body = None
    headers = {}
    if data is not None:
        body = json.dumps(data).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, headers=headers,
                                 method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace") or "{}")


def ollama_models(*, base, open_url):
    try:
        data = open_url(base + "/api/tags", timeout=3)
        return [m.get("name") for m in data.get("models", [])]
    except Exception:
        return []

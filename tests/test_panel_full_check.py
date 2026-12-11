# -*- coding: utf-8 -*-
"""静态契约：console/services 不反向依赖面板，且服务内部依赖图无环。

只读源码做 AST 分析，不 import 被测模块、不联网、不写文件、不启动服务。
"""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVICES_DIR = ROOT / "src" / "open_llm_vtuber" / "console" / "services"
FORBIDDEN = {"panel", "panel_events"}
SERVICE_PACKAGE = ("open_llm_vtuber", "console", "services")


def _service_sources():
    return sorted(SERVICES_DIR.glob("*.py"))


def _parse(path):
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _forbidden_hits(tree):
    """返回 (行号, 命中名称)，覆盖 import / from-import 的任意嵌套层级。"""
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if any(part in FORBIDDEN for part in alias.name.split(".")):
                    hits.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if any(part in FORBIDDEN for part in module.split(".")):
                hits.append((node.lineno, module))
                continue
            if node.level:
                for alias in node.names:
                    if alias.name in FORBIDDEN:
                        hits.append((node.lineno, f"{'.' * node.level} -> {alias.name}"))
    return hits


def _absolute_targets(module, stems):
    parts = (module or "").split(".")
    if tuple(parts[: len(SERVICE_PACKAGE)]) == SERVICE_PACKAGE and len(parts) > len(
        SERVICE_PACKAGE
    ):
        return {parts[len(SERVICE_PACKAGE)]} & stems
    return set()


def _local_targets(stem, tree, stems):
    """服务模块之间（同包）的依赖边；指向包外的 import 不算边。"""
    edges = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                head = module.split(".")[0]
                if head:
                    if head in stems:
                        edges.add(head)
                else:
                    for alias in node.names:
                        if alias.name in stems:
                            edges.add(alias.name)
            else:
                edges |= _absolute_targets(module, stems)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                edges |= _absolute_targets(alias.name, stems)
    edges.discard(stem)
    return edges


def _find_cycle(graph):
    white, gray, black = 0, 1, 2
    color = {node: white for node in graph}
    stack = []

    def walk(node):
        color[node] = gray
        stack.append(node)
        for nxt in sorted(graph[node]):
            if color[nxt] == gray:
                return stack[stack.index(nxt):] + [nxt]
            if color[nxt] == white:
                found = walk(nxt)
                if found:
                    return found
        stack.pop()
        color[node] = black
        return None

    for node in sorted(graph):
        if color[node] == white:
            found = walk(node)
            if found:
                return found
    return None


def test_services_do_not_import_panel():
    violations = []
    for path in _service_sources():
        for lineno, name in _forbidden_hits(_parse(path)):
            violations.append(f"{path.name}:{lineno} -> {name}")
    assert not violations, "console/services 反向依赖 panel/panel_events：\n" + "\n".join(
        violations
    )


def test_service_dependency_graph_has_no_cycle():
    sources = _service_sources()
    assert sources, f"未找到服务模块：{SERVICES_DIR}"
    stems = {path.stem for path in sources} - {"__init__"}
    graph = {}
    for path in sources:
        if path.stem in stems:
            graph[path.stem] = _local_targets(path.stem, _parse(path), stems)
    cycle = _find_cycle(graph)
    assert cycle is None, "服务内部依赖成环：" + " -> ".join(cycle or [])

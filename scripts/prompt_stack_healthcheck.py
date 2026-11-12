# -*- coding: utf-8 -*-
"""提示词栈的静态体检：依赖图、跨层引用、死代码、命名违规。

给（full check）第 2、3、5 项出证据，不靠人肉 grep。

    python scripts/prompt_stack_healthcheck.py
    python scripts/prompt_stack_healthcheck.py --json

判据（任一命中即算问题）：
  · 反向依赖：下层模块 import 上层（rag → prompt_stack、prompt_stack → panel）
  · 循环依赖：A → B → A
  · 前缀越界：prompt_stack 里出现别的模块的前缀（lora_ / train_ / panel_ / seed_）
  · 泛化词：独立成词的 system / data / info / manager / util / utils / common / helper
  · 死代码：模块内定义但全项目零引用的函数与常量（`_` 开头的内部符号也查）
"""

import argparse
import ast
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

SCAN_DIRS = ["prompt_stack", "rag", "scripts", "tests", "src"]
ROOT_FILES = ["panel.py", "run_server.py", "panel_events.py"]

# 分层：数字越小越底层。下层不许 import 上层。
LAYER = {"prompt_stack": 1, "rag": 1, "panel_events": 1,
         "scripts": 2, "src": 2, "panel": 2, "tests": 3}

GENERIC_WORDS = {"system", "data", "info", "manager", "util", "utils", "common", "helper"}
PREFIX_OWNERS = ("lora_", "train_", "panel_", "seed_", "voice_", "persona_lib_")


def _py_files():
    out = [os.path.join(ROOT, f) for f in ROOT_FILES if os.path.isfile(os.path.join(ROOT, f))]
    for d in SCAN_DIRS:
        for base, dirs, files in os.walk(os.path.join(ROOT, d)):
            dirs[:] = [x for x in dirs if x not in ("__pycache__", ".venv", ".tmp", "node_modules")]
            for fn in files:
                if fn.endswith(".py"):
                    out.append(os.path.join(base, fn))
    return out


def _module_name(path):
    rel = os.path.relpath(path, ROOT)
    parts = rel[:-3].split(os.sep)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _imports(path):
    """返回该文件 import 的顶层模块名集合（只认项目内的）。"""
    try:
        tree = ast.parse(open(path, encoding="utf-8", errors="ignore").read())
    except SyntaxError:
        return set()
    got = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                got.add(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level:                      # 相对导入先不管
                continue
            if node.module:
                got.add(node.module.split(".")[0])
    return {x for x in got if x in LAYER}


def dependency_check():
    edges, problems = [], []
    for path in _py_files():
        src = _module_name(path)
        for dst in _imports(path):
            if src == dst:
                continue
            edges.append([src, dst])
            if LAYER.get(dst, 9) > LAYER.get(src, 9) and dst != "tests":
                problems.append(f"反向依赖：{src} → {dst}（下层 import 上层）")

    # 循环：只在模块级做粗糙检测
    graph = {}
    for a, b in edges:
        graph.setdefault(a, set()).add(b)
    seen_cycles = set()
    for a in graph:
        stack = [(a, [a])]
        while stack:
            node, path = stack.pop()
            for nxt in graph.get(node, ()):
                if nxt == a and len(path) > 1:
                    key = tuple(sorted(path))
                    if key not in seen_cycles:
                        seen_cycles.add(key)
                        problems.append("循环依赖：" + " → ".join(path + [a]))
                elif nxt not in path and len(path) < 6:
                    stack.append((nxt, path + [nxt]))
    return {"edges": len(edges), "problems": problems,
            "prompt_stack_imports": sorted({b for a, b in edges if a == "prompt_stack"}),
            "into_prompt_stack": sorted({a for a, b in edges if b == "prompt_stack"})}


def naming_check():
    """只查**模块级定义**：函数名、类名、大写常量。

    不查局部变量 —— 宪法管的是「用户靠名字认字段」，`data = json.loads(...)`
    这种一次性载荷变量改了也没人受益，属于「无差别重命名运动」。
    """
    problems = []
    for path in _py_files():
        rel = os.path.relpath(path, ROOT)
        try:
            tree = ast.parse(open(path, encoding="utf-8", errors="ignore").read())
        except SyntaxError:
            continue
        for node in tree.body:
            names = []
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names = [node.name]
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name) and t.id.isupper():
                        names.append(t.id)
            for name in names:
                base = name.strip("_").lower()
                if base in GENERIC_WORDS:
                    problems.append(f"泛化词：{rel}:{getattr(node, 'lineno', '?')} {name}")
        if rel.startswith("prompt_stack"):
            text = open(path, encoding="utf-8", errors="ignore").read()
            for pref in PREFIX_OWNERS:
                if re.search(rf"\b{pref}", text):
                    problems.append(f"前缀越界可疑：{rel} 出现 {pref}")
    return {"problems": problems}


def dead_code_check():
    """模块内定义、全项目零引用的函数/常量。

    跳过两类，否则噪音淹掉信号：
      · `tests/` 里的用例函数是运行器反射调用的，静态引用数必然是 1；
      · 存量文件（panel.py / panel_events.py / rag/）不属本轮改动，
        它们的死代码单列成 `legacy`，不混进「本轮引入」里。
    """
    files = [p for p in _py_files() if not os.path.basename(p).startswith("test_")]
    legacy_files = {"panel.py", "panel_events.py", "run_server.py"}
    corpus = {}
    for p in files:
        corpus[p] = open(p, encoding="utf-8", errors="ignore").read()

    defined = {}
    for p in files:
        try:
            tree = ast.parse(corpus[p])
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                defined.setdefault(node.name, []).append(p)
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name) and t.id.isupper():
                        defined.setdefault(t.id, []).append(p)

    dead = []
    for name, places in defined.items():
        if name.startswith("__"):
            continue
        hits = sum(len(re.findall(rf"\b{re.escape(name)}\b", text))
                   for text in corpus.values())
        if hits <= len(places):        # 只有定义处自己那次
            rels = [os.path.relpath(x, ROOT) for x in places]
            legacy = any(r.split(os.sep)[0] in legacy_files
                         or r.startswith("rag" + os.sep)
                         or r.startswith("src" + os.sep) for r in rels)
            dead.append({"name": name, "defined_in": rels, "refs": hits,
                         "scope": "legacy" if legacy else "本轮"})
    mine = [x for x in dead if x["scope"] == "本轮"]
    return {"count": len(dead), "mine": len(mine), "dead": dead}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    dep = dependency_check()
    naming = naming_check()
    dead = dead_code_check()
    out = {"dependency": dep, "naming": naming, "dead_code": dead}

    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=1))
        return 0 if not (dep["problems"] or naming["problems"]) else 1

    print(f"依赖：{dep['edges']} 条边；prompt_stack 依赖 {dep['prompt_stack_imports']}；"
          f"被 {dep['into_prompt_stack']} 依赖")
    print(f"依赖问题：{len(dep['problems'])}")
    for x in dep["problems"]:
        print("  -", x)
    print(f"命名问题：{len(naming['problems'])}")
    for x in naming["problems"]:
        print("  -", x)
    print(f"疑似死代码：共 {dead['count']}，其中**本轮引入 {dead['mine']}**（其余为存量）")
    for x in dead["dead"]:
        if x["scope"] == "本轮":
            print(f"  - [本轮] {x['name']}（{x['defined_in']}）")
    for x in dead["dead"]:
        if x["scope"] == "legacy":
            print(f"  - [存量] {x['name']}（{x['defined_in']}）")
    return 0 if not (dep["problems"] or naming["problems"] or dead["mine"]) else 1


if __name__ == "__main__":
    sys.exit(main())

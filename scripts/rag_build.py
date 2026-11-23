# -*- coding: utf-8 -*-
"""重建世界观索引。改了 world.md 就跑一次，别指望它自动同步。

用法：

    python scripts/rag_build.py
    python scripts/rag_build.py --md E:/_AI/Workspaces/World/shenqinghan/world.md \
                               --db E:/_AI/Workspaces/World/shenqinghan/world.db

退出码：0 成功 / 2 语料解析出 0 条或有行被跳过（跳过就要看一眼，可能是格式写坏了）。
"""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from rag.rag_world import rag_index_build  # noqa: E402

DEFAULT_DIR = os.path.normpath(os.path.join(ROOT, "..", "..", "..",
                                            "Workspaces", "World", "shenqinghan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default=os.path.join(DEFAULT_DIR, "world.md"))
    ap.add_argument("--db", default=os.path.join(DEFAULT_DIR, "world.db"))
    a = ap.parse_args()

    meta = rag_index_build(a.md, a.db)
    print(f"语料  : {a.md}")
    print(f"索引  : {a.db}")
    print(f"chunk : {meta['chunk_count']} 条，{meta['dim']} 维，"
          f"{meta['model']}，内容 hash {meta['content_hash']}")
    print(f"耗时  : {meta['build_ms']}ms")
    if meta["skipped"]:
        print(f"跳过 {len(meta['skipped'])} 行（格式不对，必须看一眼）：")
        for cid, why in meta["skipped"][:10]:
            print(f"  - {cid}  {why}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

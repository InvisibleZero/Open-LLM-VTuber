"""测试默认指向仓库自带的最小世界观 fixture，避免依赖开发机外部目录。"""

import os
from pathlib import Path

_FIXTURE_WORLD = Path(__file__).resolve().parent / "fixtures" / "world"
os.environ.setdefault("VTUBER_WORLD_DIR", str(_FIXTURE_WORLD))

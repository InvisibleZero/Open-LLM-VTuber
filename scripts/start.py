import json
import sys
from pathlib import Path


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _error(message):
    print(message, file=sys.stderr)
    return 2


def main():
    root = Path(__file__).resolve().parent.parent
    config = root / "doc" / "node0.json"

    try:
        raw = config.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return _error("配置不可用")

    try:
        data = json.loads(raw)
    except ValueError:
        return _error("配置结构错误")

    if not isinstance(data, dict):
        return _error("配置结构错误")

    for key in ("project", "purpose", "boundary"):
        if not _text(data.get(key)):
            return _error("配置结构错误")

    routes = data.get("routes")
    if not isinstance(routes, list):
        return _error("配置结构错误")

    for item in routes:
        if not isinstance(item, dict) or not all(
            _text(item.get(key)) for key in ("label", "path", "action")
        ):
            return _error("配置结构错误")

    print("项目:", data["project"])
    print("用途:", data["purpose"])
    print("边界:", data["boundary"])

    for item in routes:
        rel = item["path"]
        print("-", item["label"])
        print("  路径:", rel)

        try:
            target = (root / rel).resolve()
            target.relative_to(root)
            available = target.is_file()
        except (OSError, ValueError):
            available = False

        if available:
            print("  动作:", item["action"])
        else:
            print("  该项不可用")

    return 0


if __name__ == "__main__":
    sys.exit(main())

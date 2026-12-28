import sys
from pathlib import Path


GUIDE = (
    "本地项目导览（独立运行）\n"
    "- Node 0\n"
    "- Open-LLM-VTuber\n"
    "- doc/node0.json\n"
    "- doc/optimization-map.md\n"
)


def main():
    root = Path(__file__).resolve().parents[1]
    if not (root / "doc" / "node0.json").is_file():
        return 2
    sys.stdout.write(GUIDE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

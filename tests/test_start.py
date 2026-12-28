from __future__ import annotations

import subprocess
from pathlib import Path

import scripts.start as start

GUIDE_MARKERS = (
    "Node 0",
    "Open-LLM-VTuber",
    "doc/node0.json",
    "doc/optimization-map.md",
    "独立运行",
)
EXTERNAL_MARKER = "外部导航合成标记_OK_7f3a"


def _write_fake_navigation(home: Path) -> Path:
    home.mkdir(parents=True, exist_ok=True)
    navigation = home / "navigation.py"
    navigation.write_text(
        f"import sys\nsys.stdout.write({EXTERNAL_MARKER!r} + '\\n')\n",
        encoding="utf-8",
    )
    return navigation


def _invoke(
    monkeypatch, tmp_path, capsys, *, with_config: bool = True, home: Path | None = None
):
    root = tmp_path / "project"
    scripts_dir = root / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)
    start_file = scripts_dir / "start.py"
    start_file.write_text("# placeholder for __file__ resolution\n", encoding="utf-8")

    if with_config:
        (root / "doc").mkdir(parents=True, exist_ok=True)
        (root / "doc" / "node0.json").write_text("{}\n", encoding="utf-8")

    monkeypatch.setattr(start, "__file__", str(start_file))
    if home is None:
        monkeypatch.delenv("CHANGE_ACCEPTANCE_HOME", raising=False)
    else:
        monkeypatch.setenv("CHANGE_ACCEPTANCE_HOME", str(home))

    code = start.main()
    captured = capsys.readouterr()
    return code, captured.out, captured.err, root


def _assert_local_guide(code: int, out: str, err: str) -> None:
    assert code == 0
    for marker in GUIDE_MARKERS:
        assert marker in out
    assert "Traceback" not in err
    assert EXTERNAL_MARKER not in out


def test_local_guide_when_home_unset(monkeypatch, tmp_path, capsys):
    code, out, err, _ = _invoke(monkeypatch, tmp_path, capsys)
    _assert_local_guide(code, out, err)


def test_missing_node0_config_exits_2(monkeypatch, tmp_path, capsys):
    code, _, _, _ = _invoke(monkeypatch, tmp_path, capsys, with_config=False)
    assert code == 2


def test_external_home_missing_falls_back_to_local_guide(monkeypatch, tmp_path, capsys):
    home = tmp_path / "missing-external-home"
    code, out, err, _ = _invoke(monkeypatch, tmp_path, capsys, home=home)
    _assert_local_guide(code, out, err)
    assert "Traceback" not in out
    assert "FileNotFoundError" not in out


def test_external_navigation_is_ignored(monkeypatch, tmp_path, capsys):
    home = tmp_path / "external-home"
    _write_fake_navigation(home)

    code, out, err, _ = _invoke(monkeypatch, tmp_path, capsys, home=home)

    _assert_local_guide(code, out, err)


def test_reject_navigation_inside_project(monkeypatch, tmp_path, capsys):
    root = tmp_path / "project"
    home = root / "vendor" / "nav-home"
    _write_fake_navigation(home)

    code, out, err, _ = _invoke(monkeypatch, tmp_path, capsys, home=home)

    _assert_local_guide(code, out, err)
    assert EXTERNAL_MARKER not in out


def test_tool_exception_falls_back_to_local_guide(monkeypatch, tmp_path, capsys):
    home = tmp_path / "external-home"
    _write_fake_navigation(home)

    def raise_timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="navigation.py", timeout=8)

    monkeypatch.setattr(subprocess, "run", raise_timeout)
    if hasattr(start, "run"):
        monkeypatch.setattr(start, "run", raise_timeout)

    code, out, err, _ = _invoke(monkeypatch, tmp_path, capsys, home=home)

    _assert_local_guide(code, out, err)
    assert "TimeoutExpired" not in out
    assert "TimeoutExpired" not in err
    assert "Traceback" not in out
    assert "Traceback" not in err

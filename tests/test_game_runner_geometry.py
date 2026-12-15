"""Window geometry contracts exercised without reading or controlling a real desktop."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import game_runner


def test_window_find_picks_largest_visible_match(monkeypatch):
    windows = {1: (0, 0, 40, 60), 2: (-30, 5, 30, 60), 3: (0, 0, 100, 100)}

    def enum_windows(callback, context):
        for handle in windows:
            callback(handle, context)

    show = Mock()
    monkeypatch.setitem(sys.modules, "win32con", SimpleNamespace(SW_RESTORE=9))
    monkeypatch.setitem(
        sys.modules,
        "win32gui",
        SimpleNamespace(
            EnumWindows=enum_windows,
            IsWindowVisible=lambda _: True,
            GetWindowText=lambda _: "Test Game",
            GetWindowRect=windows.__getitem__,
            IsIconic=lambda handle: handle == 3,
            ShowWindow=show,
        ),
    )
    assert game_runner.window_find("game") == (2, windows[2])
    show.assert_not_called()


def test_print_window_rejects_invalid_geometry_before_touching_dc(monkeypatch):
    rect = (-6, 3, -6, 41)
    acquire_dc = Mock()
    monkeypatch.setattr("ctypes.windll", object(), raising=False)
    monkeypatch.setitem(sys.modules, "win32ui", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "win32gui",
        SimpleNamespace(GetWindowRect=lambda _: rect, GetWindowDC=acquire_dc),
    )
    with pytest.raises(RuntimeError, match="窗口尺寸非法") as exc:
        game_runner._print_window(32)
    assert str(rect) in str(exc.value)
    acquire_dc.assert_not_called()

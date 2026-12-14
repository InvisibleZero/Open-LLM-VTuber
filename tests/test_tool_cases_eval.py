"""Exercise the local tool evaluation probe without opening a socket."""

from unittest.mock import MagicMock

import pytest

from scripts import tool_cases_eval


@pytest.mark.parametrize(("connect_code", "expected"), [(0, True), (10061, False)])
def test_tool_cases_eval_port_probe_status(monkeypatch, connect_code, expected):
    probe_socket = MagicMock()
    probe_socket.__enter__.return_value = probe_socket
    probe_socket.connect_ex.return_value = connect_code
    monkeypatch.setattr(tool_cases_eval.socket, "socket", lambda: probe_socket)

    assert tool_cases_eval._port_open(12345) is expected
    probe_socket.settimeout.assert_called_once_with(0.5)
    probe_socket.connect_ex.assert_called_once_with(("127.0.0.1", 12345))
    probe_socket.__exit__.assert_called_once_with(None, None, None)


def test_tool_cases_eval_port_probe_releases_socket_on_error(monkeypatch):
    probe_socket = MagicMock()
    probe_socket.__enter__.return_value = probe_socket
    probe_socket.connect_ex.side_effect = OSError("probe failed")
    monkeypatch.setattr(tool_cases_eval.socket, "socket", lambda: probe_socket)

    with pytest.raises(OSError, match="probe failed"):
        tool_cases_eval._port_open(12345)
    probe_socket.__exit__.assert_called_once()

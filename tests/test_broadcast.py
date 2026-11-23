# -*- coding: utf-8 -*-
"""开播 / 停播的编排测试：分阶段报错、停播不碰主服务。

不真的起服务、不真的连直播间：把 pack_go_on_air / start_server / 桥启停都换成记录器。

    python tests/test_broadcast.py
"""

import os
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import panel                                              # noqa: E402
import prompt_stack.prompt_bundle as pb                   # noqa: E402


class _fake:
    """把四个外部动作换成可编程的假实现。"""

    def __init__(self, *, pack_ok=True, server_running=False, start_ok=True,
                 bridge_ok=True, active="pb_test"):
        self.pack_ok, self.server_running, self.start_ok = pack_ok, server_running, start_ok
        self.bridge_ok, self.active = bridge_ok, active
        self.calls = []

    def __enter__(self):
        self.old = (pb.prompt_bundle_state, panel.pack_go_on_air, panel.port_open,
                    panel.start_server, panel.live_bridge_start, panel.live_bridge_stop)
        pb.prompt_bundle_state = lambda: {"active": self.active}
        panel.pack_go_on_air = lambda body: (
            self.calls.append(("pack", body.get("id"))) or
            ({"ok": True, "msg": "已上播"} if self.pack_ok else {"ok": False, "msg": "包没过门槛"}))
        panel.port_open = lambda port, *a, **k: self.server_running
        panel.start_server = lambda: (self.calls.append(("server",)) or
                                      ({"ok": True} if self.start_ok else {"ok": False, "msg": "端口没起来"}))
        panel.live_bridge_start = lambda: (self.calls.append(("bridge",)) or
                                           ({"ok": True} if self.bridge_ok
                                            else {"ok": False, "msg": "还没填直播间号"}))
        panel.live_bridge_stop = lambda: (self.calls.append(("bridge_stop",)) or
                                          ({"ok": True, "msg": "已停"} if self.bridge_ok
                                           else {"ok": False, "msg": "弹幕桥没在运行"}))
        return self

    def __exit__(self, *a):
        (pb.prompt_bundle_state, panel.pack_go_on_air, panel.port_open,
         panel.start_server, panel.live_bridge_start, panel.live_bridge_stop) = self.old
        return False


def test_no_active_pack_refused_before_anything():
    with _fake(active="") as f:
        r = panel.broadcast_start({})
    assert r["ok"] is False and r["stage"] == "pack"
    assert "先出包" in r["msg"]
    assert f.calls == [], "没有 Pack 时不该写配置或起服务"


def test_pack_rejected_stops_before_server():
    with _fake(pack_ok=False) as f:
        r = panel.broadcast_start({})
    assert r["ok"] is False and r["stage"] == "pack"
    assert "包没过门槛" in r["msg"]
    assert [c[0] for c in f.calls] == ["pack"]


def test_happy_path_pack_then_server_then_bridge():
    with _fake(pack_ok=True, server_running=False) as f:
        r = panel.broadcast_start({})
    assert r["ok"] is True, r
    assert [c[0] for c in f.calls] == ["pack", "server", "bridge"]


def test_server_already_running_skips_start():
    with _fake(server_running=True) as f:
        r = panel.broadcast_start({})
    assert r["ok"] is True
    assert [c[0] for c in f.calls] == ["pack", "bridge"]


def test_server_start_failure_reports_stage_server():
    with _fake(server_running=False, start_ok=False) as f:
        r = panel.broadcast_start({})
    assert r["ok"] is False and r["stage"] == "server"
    assert "配置已上播" in r["msg"] and "主服务没起来" in r["msg"]
    assert ("bridge",) not in f.calls


def test_bridge_failure_reports_half_state():
    with _fake(bridge_ok=False) as f:
        r = panel.broadcast_start({})
    assert r["ok"] is False and r["stage"] == "bridge"
    assert "配置已上播" in r["msg"] and "还没填直播间号" in r["msg"]


def test_explicit_pack_id_wins():
    with _fake(active="pb_other") as f:
        panel.broadcast_start({"id": "pb_chosen"})
    assert ("pack", "pb_chosen") in f.calls


def test_stop_only_touches_bridge():
    with _fake() as f:
        r = panel.broadcast_stop({})
    assert r["ok"] is True
    assert [c[0] for c in f.calls] == ["bridge_stop"], f.calls


def test_stop_when_bridge_down_reports_clearly():
    with _fake(bridge_ok=False) as f:
        r = panel.broadcast_stop({})
    assert r["ok"] is False and "没在运行" in r["msg"]


def test_routes_registered():
    assert "/api/broadcast/start" in panel.POST_ROUTES
    assert "/api/broadcast/stop" in panel.POST_ROUTES


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = []
    for fn in fns:
        try:
            fn()
            print("PASS", fn.__name__)
        except Exception:
            failed.append(fn.__name__)
            print("FAIL", fn.__name__)
            traceback.print_exc()
    print(f"\n{len(fns) - len(failed)}/{len(fns)} tests passed")
    sys.exit(1 if failed else 0)

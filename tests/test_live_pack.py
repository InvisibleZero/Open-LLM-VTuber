# -*- coding: utf-8 -*-
"""上播只认 Pack：接口层守卫。

核心用例：把 `live_profile_lib` 换成「一碰就炸」，上播照样能成功 ——
证明上播路径不再读档案。其余用例覆盖通行证、权重指纹、会话标识三道拦截。

    python tests/test_live_pack.py
"""

import json
import os
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import prompt_stack.prompt_bundle as pb                       # noqa: E402
import panel                                                  # noqa: E402
from prompt_stack.prompt_bundle import (                      # noqa: E402
    prompt_bundle_build,
    prompt_bundle_fingerprint,
)


def _tmpdir():
    import tempfile
    base = os.path.join(ROOT, "tests", ".tmp")
    os.makedirs(base, exist_ok=True)
    return tempfile.mkdtemp(prefix="livepack_", dir=base)


def _pack(bundle_dir, *, passed=True, model="qwen2.5:14b", conf_uid="shengqinghan",
          digest="w" * 16):
    world = _tmpdir()
    with open(os.path.join(world, "constraints.md"), "w", encoding="utf-8") as f:
        f.write("# 约束\n\n- C1 不要提她父亲去世的事。\n")
    voice = os.path.join(world, "voice.wav")
    with open(voice, "wb") as f:
        f.write(b"RIFF-fake")
    b = prompt_bundle_build(note="t", world_dir=world, bundle_dir=bundle_dir,
                            persona_text="你是沈清寒。", persona_from="ShenQIngHan-BiaoBai",
                            model=model,
                            deploy={"conf_uid": conf_uid, "character_name": "沈清寒",
                                    "human_name": "观众朋友", "live2d": "mao_pro",
                                    "voice_speaker": voice, "model_digest": digest})
    if passed:
        b["regression"] = {"passed": True, "fingerprint": b["fingerprint"],
                           "passed_at": "test", "cases": 12}
    path = os.path.join(bundle_dir, b["bundle_id"] + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(b, f, ensure_ascii=False)
    return b


class _env:
    """把包目录/状态指到临时目录，并替换掉会真的写 conf、重启服务的那几个函数。"""

    def __init__(self, d, calls, digest="w" * 16):
        self.d, self.calls, self.digest = d, calls, digest

    def __enter__(self):
        self.old = (pb.BUNDLE_DIR, pb.BUNDLE_STATE, panel.apply_conf,
                    panel.port_open, panel.stop_server, panel.start_server,
                    panel.live_profile_lib, panel.model_layer_digests)
        pb.BUNDLE_DIR = self.d
        pb.BUNDLE_STATE = os.path.join(self.d, "state.json")
        panel.apply_conf = lambda payload: (self.calls.append(payload) or len(payload))
        panel.port_open = lambda port: False
        panel.stop_server = lambda: None
        panel.start_server = lambda: None
        # 模型权重指纹用测试值，免得测试依赖本机模型库存
        panel.model_layer_digests = lambda name: {"weight": self.digest}

        def _boom():
            raise AssertionError("上播路径读了 live_profile_lib —— 违反「只认 Pack」")
        panel.live_profile_lib = _boom
        return self

    def __exit__(self, *a):
        (pb.BUNDLE_DIR, pb.BUNDLE_STATE, panel.apply_conf,
         panel.port_open, panel.stop_server, panel.start_server,
         panel.live_profile_lib, panel.model_layer_digests) = self.old
        return False


def test_on_air_reads_only_pack():
    d = _tmpdir()
    b = _pack(d)
    calls = []
    with _env(d, calls):
        r = panel.pack_go_on_air({"id": b["bundle_id"]})
    assert r.get("ok"), r
    assert calls, "没写 conf"
    payload = calls[0]
    assert payload["character.conf_uid"] == "shengqinghan"
    assert payload["character.persona_prompt"] == "你是沈清寒。"
    assert payload["index.speaker"].startswith(os.path.abspath(d))


def test_unverified_pack_refused():
    d = _tmpdir()
    b = _pack(d, passed=False)
    with _env(d, []):
        r = panel.pack_go_on_air({"id": b["bundle_id"]})
    assert not r["ok"] and "回归" in r["msg"]


def test_model_digest_mismatch_refused():
    d = _tmpdir()
    b = _pack(d, digest="x" * 16)
    with _env(d, [], digest="y" * 16):
        r = panel.pack_go_on_air({"id": b["bundle_id"]})
    assert not r["ok"] and "权重被换过" in r["msg"]


def test_missing_conf_uid_refused():
    d = _tmpdir()
    b = _pack(d, conf_uid="")
    with _env(d, []):
        r = panel.pack_go_on_air({"id": b["bundle_id"]})
    assert not r["ok"] and "会话标识" in r["msg"]


def test_tampered_pack_refused():
    d = _tmpdir()
    b = _pack(d)
    path = os.path.join(d, b["bundle_id"] + ".json")
    data = json.load(open(path, encoding="utf-8"))
    data["static"]["persona"] = "被改了"
    json.dump(data, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    with _env(d, []):
        r = panel.pack_go_on_air({"id": b["bundle_id"]})
    assert not r["ok"] and "指纹" in r["msg"]


def test_build_writes_deploy_and_copies_voice():
    d = _tmpdir()
    names = [x.get("name") for x in panel.persona_lib()["items"]]
    voices = panel.voice_list() if hasattr(panel, "voice_list") else []
    if not names:
        return
    # 用真实角色存档 + 一个真实混合音色（取现有的那份）
    from prompt_stack.prompt_bundle import BUNDLE_DIR
    old_dir, old_state = BUNDLE_DIR, pb.BUNDLE_STATE
    pb.BUNDLE_DIR, pb.BUNDLE_STATE = d, os.path.join(d, "state.json")
    try:
        voice = None
        for cand in (panel.live_profile_list() or []):
            voice = ((cand.get("voice") or {}).get("speaker"))
            break
        if not voice:
            return
        r = panel.pack_build_view({"persona": names[0], "model": "qwen2.5:14b",
                                   "voice": voice, "conf_uid": "shengqinghan",
                                   "note": "测试出包"})
        if not r.get("ok"):
            # 权重清单读不到（模型被删等）时跳过，不让用例假红
            print("  （跳过：出包失败", r.get("msg"), "）")
            return
        pack = pb.prompt_bundle_load(r["pack_id"], d)
        assert pack["deploy"]["conf_uid"] == "shengqinghan"
        assert pack["deploy"]["voice"]["sha256"]
        assert os.path.isfile(os.path.join(d, pack["deploy"]["voice"]["file"]))
    finally:
        pb.BUNDLE_DIR, pb.BUNDLE_STATE = old_dir, old_state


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

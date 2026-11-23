# -*- coding: utf-8 -*-
"""直播档案 ↔ 提示词包的绑定规则。

上线用的是「包」，档案只是「谁 + 哪个模型 + 哪个音色」；两边对不上就不许上播。
这组用例只调判定函数，不写真档案、不上播。

    python tests/test_live_profile_bundle.py
"""

import json
import os
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import prompt_stack.prompt_bundle as pb                     # noqa: E402
import panel                                                # noqa: E402
from prompt_stack.prompt_bundle import prompt_bundle_build  # noqa: E402


def _tmpdir():
    import tempfile
    base = os.path.join(ROOT, "tests", ".tmp")
    os.makedirs(base, exist_ok=True)
    return tempfile.mkdtemp(prefix="lp_bundle_", dir=base)


def _bundle(model="qwen2.5:14b", persona="你是沈清寒。"):
    """造一个已验包（绕过真实 conf：直接改 bundle 里的字段再重算指纹）。"""
    d = _tmpdir()
    world = os.path.join(d, "world")
    os.makedirs(world, exist_ok=True)
    with open(os.path.join(world, "constraints.md"), "w", encoding="utf-8") as f:
        f.write("# 约束\n\n- C1 不要提她父亲去世的事。\n")
    b = prompt_bundle_build(note="t", world_dir=world, bundle_dir=d)
    b["params"] = dict(b["params"], model=model)
    b["static"] = dict(b["static"], persona=persona)
    b["fingerprint"] = pb.prompt_bundle_fingerprint(b)
    # 造一个「已验」的包：判定顺序是先看通行证，没通行证就到不了模型/指纹那几条
    b["regression"] = {"passed": True, "fingerprint": b["fingerprint"],
                       "passed_at": "test", "cases": 12}
    path = os.path.join(d, b["bundle_id"] + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(b, f, ensure_ascii=False)
    return d, b


def _profile(model="qwen2.5:14b", bundle=None):
    """档案记录：只有「谁/模型/音色」，**没有**人设正文（正文归包）。"""
    it = {"id": "t", "label": "测试档",
          "model": {"name": model, "weight": "w"},
          "persona": {"from": "某份角色存档", "character_name": "沈清寒"},
          "voice": {"speaker": "x"}}
    if bundle:
        it["prompt_bundle"] = {"bundle_id": bundle["bundle_id"],
                               "fingerprint": bundle["fingerprint"],
                               "persona_from": bundle["static"].get("persona_from"),
                               "persona_hash": "x", "constraints_hash": "y",
                               "model": bundle["params"]["model"]}
    return it


class _patched:
    def __init__(self, d):
        self.d, self.state = d, os.path.join(d, "state.json")

    def __enter__(self):
        self.old_dir, self.old_state = pb.BUNDLE_DIR, pb.BUNDLE_STATE
        pb.BUNDLE_DIR, pb.BUNDLE_STATE = self.d, self.state
        return self

    def __exit__(self, *a):
        pb.BUNDLE_DIR, pb.BUNDLE_STATE = self.old_dir, self.old_state
        return False


def test_no_bundle_refused():
    it = _profile()
    b, err, warn = panel.live_profile_bundle_check(it)
    assert b is None and "没绑提示词包" in err


def test_model_mismatch_refused():
    d, bundle = _bundle(model="qwen2.5:14b")
    with _patched(d):
        it = _profile(model="lora_test_7b:latest", bundle=bundle)
        b, err, warn = panel.live_profile_bundle_check(it)
    assert b is None
    assert "不是一个模型" in err, err
    assert "qwen2.5:14b" in err and "lora_test_7b" in err


def test_same_model_passes_without_warning():
    d, bundle = _bundle(model="qwen2.5:14b")
    with _patched(d):
        b, err, warn = panel.live_profile_bundle_check(_profile(bundle=bundle))
    assert err is None and b is not None and warn == []


def test_archive_persona_snapshot_has_no_prompt():
    """档案只记「谁」，不记「怎么说话」——正文的唯一权威在包里。"""
    names = [x.get("name") for x in panel.persona_lib()["items"]]
    if not names:
        return
    snap = panel.live_profile_persona_snapshot(names[0])
    assert "prompt" not in snap, snap.keys()
    assert snap["from"] == names[0]


def test_persona_for_bundle_reads_archive_not_conf():
    names = [x.get("name") for x in panel.persona_lib()["items"]]
    if not names:
        return
    got = panel.persona_for_bundle(names[0])
    assert got["name"] == names[0] and got["text"].strip()


def test_payload_takes_persona_from_bundle():
    """上播写进 conf 的 persona_prompt 必须来自包，不是档案。"""
    d, bundle = _bundle(model="qwen2.5:14b", persona="包里的人设正文。")

    tmp_voice_dir = os.path.join(d, "blend")
    os.makedirs(tmp_voice_dir, exist_ok=True)
    speaker = os.path.join(tmp_voice_dir, "v.wav")
    open(speaker, "w").close()

    old = (panel.INDEX_BLEND, panel.model_layer_digests)
    panel.INDEX_BLEND = tmp_voice_dir
    panel.model_layer_digests = lambda name: {"weight": "w"}
    try:
        it = _profile(bundle=bundle)
        it["voice"] = {"speaker": speaker, "name": "v", "emo": {}}
        payload, warnings = panel.live_profile_payload(it, bundle)
    finally:
        panel.INDEX_BLEND, panel.model_layer_digests = old
    assert payload["character.persona_prompt"] == "包里的人设正文。"
    assert payload["llm.model"] == "qwen2.5:14b"


def test_fingerprint_mismatch_refused():
    d, bundle = _bundle()
    with _patched(d):
        it = _profile(bundle=bundle)
        it["prompt_bundle"]["fingerprint"] = "deadbeefdeadbeef"
        b, err, warn = panel.live_profile_bundle_check(it)
    assert b is None and "指纹" in err


def test_unverified_bundle_refused():
    d, bundle = _bundle()
    # 去掉通行证
    path = os.path.join(d, bundle["bundle_id"] + ".json")
    data = json.load(open(path, encoding="utf-8"))
    data["regression"] = None
    json.dump(data, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    with _patched(d):
        it = _profile(bundle=bundle)
        b, err, warn = panel.live_profile_bundle_check(it)
    assert b is None and "回归" in err


def test_snapshot_none_when_no_verified_bundle():
    d = _tmpdir()
    with _patched(d):
        assert panel.live_profile_bundle_snapshot() is None


def test_profile_onair_is_retired():
    """直播档案不再是上播入口：这条路必须拒，且不做任何写操作。"""
    d, bundle = _bundle(model="qwen2.5:14b")
    calls = []
    with _patched(d):
        it = _profile(model="qwen2.5:14b", bundle=bundle)
        old = (panel.live_profile_lib, panel.apply_conf)
        panel.live_profile_lib = lambda: {"items": [it]}
        panel.apply_conf = lambda payload: calls.append(payload)
        try:
            r = panel.live_profile_go_on_air({"id": "t"})
        finally:
            panel.live_profile_lib, panel.apply_conf = old
    assert r.get("ok") is False
    assert "退役" in r["msg"]
    assert calls == [], "退役入口居然还写 conf"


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

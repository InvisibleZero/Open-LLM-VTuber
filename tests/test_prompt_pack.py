# -*- coding: utf-8 -*-
"""线上 Pack（三期）：deploy 段、音色自带、上播 payload 只认包。

    python tests/test_prompt_pack.py
"""

import json
import os
import shutil
import sys
import tempfile
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import prompt_stack.prompt_bundle as pb                       # noqa: E402
from prompt_stack.prompt_bundle import (                      # noqa: E402
    PromptBundleError,
    pack_conf_payload,
    prompt_bundle_build,
    prompt_bundle_fingerprint,
    prompt_bundle_load,
    prompt_bundle_voice_check,
)


def _tmpdir():
    base = os.path.join(ROOT, "tests", ".tmp")
    os.makedirs(base, exist_ok=True)
    return tempfile.mkdtemp(prefix="pack_", dir=base)


def _voice(path, payload=b"RIFFfakewav"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(payload)
    return path


def _build(bundle_dir, speaker, conf_uid="shengqinghan", model="qwen2.5:14b"):
    d = _tmpdir()
    with open(os.path.join(d, "constraints.md"), "w", encoding="utf-8") as f:
        f.write("# 约束\n\n- C1 不要提她父亲去世的事。\n- C9 每次回答不超过 45 字。\n")
    b = prompt_bundle_build(
        note="t", world_dir=d, bundle_dir=bundle_dir,
        persona_text="你是沈清寒。", persona_from="ShenQIngHan-BiaoBai",
        deploy={"conf_uid": conf_uid, "character_name": "沈清寒",
                "human_name": "观众朋友", "live2d": "mao_pro",
                "voice_speaker": speaker, "model_digest": "w" * 16})
    b["params"] = dict(b["params"], model=model)
    b["fingerprint"] = prompt_bundle_fingerprint(b)
    path = os.path.join(bundle_dir, b["bundle_id"] + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(b, f, ensure_ascii=False)
    return b


def test_deploy_frozen_into_pack():
    d = _tmpdir()
    spk = _voice(os.path.join(_tmpdir(), "blend_x.wav"))
    b = _build(d, spk)
    dep = b["deploy"]
    assert dep["conf_uid"] == "shengqinghan"
    assert dep["character_name"] == "沈清寒" and dep["live2d"] == "mao_pro"
    assert dep["voice"]["sha256"] and dep["voice"]["file"].startswith("_voices/")
    assert "voice_speaker" not in dep          # 原始路径不留在包里


def test_voice_copied_and_deduped():
    d = _tmpdir()
    spk = _voice(os.path.join(_tmpdir(), "blend_x.wav"))
    a = _build(d, spk)
    b = _build(d, spk, conf_uid="other")
    store = os.path.join(d, "_voices")
    assert len(os.listdir(store)) == 1, os.listdir(store)
    assert a["deploy"]["voice"]["file"] == b["deploy"]["voice"]["file"]


def test_pack_self_contained_after_source_removed():
    d, src_dir = _tmpdir(), _tmpdir()
    spk = _voice(os.path.join(src_dir, "blend_x.wav"))
    b = _build(d, spk)
    os.remove(spk)                              # 删掉源音色
    got = prompt_bundle_load(b["bundle_id"], d)  # 包还能加载
    assert got["deploy"]["voice"]["sha256"] == b["deploy"]["voice"]["sha256"]


def test_tampered_voice_rejected():
    d = _tmpdir()
    spk = _voice(os.path.join(_tmpdir(), "blend_x.wav"))
    b = _build(d, spk)
    voice_path = os.path.join(d, b["deploy"]["voice"]["file"].replace("/", os.sep))
    with open(voice_path, "wb") as f:
        f.write(b"DIFFERENT")
    try:
        prompt_bundle_load(b["bundle_id"], d)
    except PromptBundleError as e:
        assert "音色" in str(e), e
        return
    raise AssertionError("音色被换过应当拒绝加载")


def test_missing_voice_rejected():
    d = _tmpdir()
    spk = _voice(os.path.join(_tmpdir(), "blend_x.wav"))
    b = _build(d, spk)
    os.remove(os.path.join(d, b["deploy"]["voice"]["file"].replace("/", os.sep)))
    try:
        prompt_bundle_load(b["bundle_id"], d)
    except PromptBundleError as e:
        assert "音色" in str(e), e
        return
    raise AssertionError("音色缺失应当拒绝加载")


def test_voice_change_changes_fingerprint():
    d = _tmpdir()
    a = _build(d, _voice(os.path.join(_tmpdir(), "v1.wav"), b"AAA"))
    b = _build(d, _voice(os.path.join(_tmpdir(), "v2.wav"), b"BBB"), conf_uid="x")
    assert a["fingerprint"] != b["fingerprint"]


def test_payload_all_keys_from_pack():
    d = _tmpdir()
    b = _build(d, _voice(os.path.join(_tmpdir(), "blend_x.wav")))
    payload = pack_conf_payload(b, d)
    assert payload["character.conf_uid"] == "shengqinghan"
    assert payload["character.persona_prompt"] == "你是沈清寒。"
    assert payload["llm.model"] == "qwen2.5:14b"
    assert payload["llm.temperature"] == b["params"]["temperature"]
    assert payload["character.character_name"] == "沈清寒"
    assert payload["character.live2d_model_name"] == "mao_pro"
    assert payload["index.speaker"].startswith(os.path.abspath(d))


def test_conf_uid_independent_of_pack_id():
    d = _tmpdir()
    a = _build(d, _voice(os.path.join(_tmpdir(), "v.wav")))
    b = _build(d, _voice(os.path.join(_tmpdir(), "v.wav")))
    assert a["bundle_id"] != b["bundle_id"]
    assert a["deploy"]["conf_uid"] == b["deploy"]["conf_uid"] == "shengqinghan"


def test_old_pack_without_deploy_still_loads():
    """兼容：三期之前出的包没有 deploy，不该被音色校验卡住。"""
    d = _tmpdir()
    b = _build(d, _voice(os.path.join(_tmpdir(), "v.wav")))
    b["deploy"] = {}
    b["fingerprint"] = prompt_bundle_fingerprint(b)
    with open(os.path.join(d, b["bundle_id"] + ".json"), "w", encoding="utf-8") as f:
        json.dump(b, f, ensure_ascii=False)
    assert prompt_bundle_voice_check(b, d) == ""
    assert prompt_bundle_load(b["bundle_id"], d)["deploy"] == {}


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
    shutil.rmtree(os.path.join(ROOT, "tests", ".tmp"), ignore_errors=True)
    print(f"\n{len(fns) - len(failed)}/{len(fns)} tests passed")
    sys.exit(1 if failed else 0)

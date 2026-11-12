# -*- coding: utf-8 -*-
"""出包分发的测试：产物可复现、被改过就拒、原件漂移能报出来。

    python tests/test_prompt_stack_bundle.py
"""

import json
import os
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import prompt_stack.prompt_bundle as pb            # noqa: E402
from prompt_stack.prompt_bundle import (            # noqa: E402
    PromptBundleError,
    prompt_bundle_activate,
    prompt_bundle_build,
    prompt_bundle_diff,
    prompt_bundle_drift,
    prompt_bundle_fingerprint,
    prompt_bundle_load,
    prompt_bundle_spec,
)
from prompt_stack.prompt_turn import prompt_turn_build   # noqa: E402


def _tmpdir():
    import tempfile
    base = os.path.join(ROOT, "tests", ".tmp")
    os.makedirs(base, exist_ok=True)
    return tempfile.mkdtemp(prefix="bundle_", dir=base)


def _world(text="- C1 不要提她父亲去世的事，也不要假设他还在。\n- C2 不要替她做决定。"):
    # 注意行首要带「- 」：解析器只认 markdown 列表里的 C 行，
    # 这也是线上 constraints.md 的实际格式。
    d = _tmpdir()
    with open(os.path.join(d, "constraints.md"), "w", encoding="utf-8") as f:
        f.write("# 约束\n\n" + text + "\n")
    return d


def _build(world=None, bundle_dir=None, note="t"):
    return prompt_bundle_build(note=note, world_dir=world or _world(),
                               bundle_dir=bundle_dir or _tmpdir())


# ---------------------------------------------------------------- 产物

def test_build_writes_file_with_fingerprint():
    d = _tmpdir()
    b = _build(bundle_dir=d)
    assert os.path.isfile(os.path.join(d, b["bundle_id"] + ".json"))
    assert b["fingerprint"] and len(b["fingerprint"]) == 16
    assert b["regression"] is None            # 出包时还没验
    assert b["static"]["constraints"].startswith("C1")


def test_fingerprint_is_deterministic_for_same_content():
    w, d = _world(), _tmpdir()
    a = _build(world=w, bundle_dir=d)
    b = dict(a, bundle_id="pb_20990101_000000")
    assert prompt_bundle_fingerprint(a) == prompt_bundle_fingerprint(b)


def test_tampered_bundle_rejected():
    d = _tmpdir()
    b = _build(bundle_dir=d)
    path = os.path.join(d, b["bundle_id"] + ".json")
    data = json.load(open(path, encoding="utf-8"))
    data["static"]["constraints"] = "C1 什么都不用管"
    json.dump(data, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    try:
        prompt_bundle_load(b["bundle_id"], d)
    except PromptBundleError as e:
        assert "指纹" in str(e)
        return
    raise AssertionError("手改过的包应当被拒")


def test_load_missing_bundle_raises():
    try:
        prompt_bundle_load("pb_20990101_000000", _tmpdir())
    except PromptBundleError:
        return
    raise AssertionError("不存在的包应当报错")


def test_bad_bundle_id_rejected():
    try:
        prompt_bundle_load("../../etc/passwd", _tmpdir())
    except PromptBundleError:
        return
    raise AssertionError("非法 id 应当报错")


# ---------------------------------------------------------------- 上线门槛

def test_activate_requires_regression_pass():
    d = _tmpdir()
    b = _build(bundle_dir=d)
    with _patched_state(d):
        try:
            prompt_bundle_activate(b["bundle_id"], d)
        except PromptBundleError as e:
            assert "回归" in str(e)
            return
    raise AssertionError("没通过回归的包不许上线")


def test_activate_after_pass_and_read_back():
    d = _tmpdir()
    b = _build(bundle_dir=d)
    path = os.path.join(d, b["bundle_id"] + ".json")
    data = json.load(open(path, encoding="utf-8"))
    data["regression"] = {"passed": True, "fingerprint": data["fingerprint"],
                          "passed_at": "2026-11-12T13:00:00", "cases": 12}
    json.dump(data, open(path, "w", encoding="utf-8"), ensure_ascii=False)

    with _patched_state(d):
        prompt_bundle_activate(b["bundle_id"], d)
        assert pb.prompt_bundle_state()["active"] == b["bundle_id"]


def test_stale_regression_rejected():
    """回归结论是给旧版本做的，包内容变了就不能拿它上线。"""
    d = _tmpdir()
    b = _build(bundle_dir=d)
    path = os.path.join(d, b["bundle_id"] + ".json")
    data = json.load(open(path, encoding="utf-8"))
    data["regression"] = {"passed": True, "fingerprint": "deadbeefdeadbeef"}
    json.dump(data, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    with _patched_state(d):
        try:
            prompt_bundle_activate(b["bundle_id"], d)
        except PromptBundleError as e:
            assert "指纹" in str(e)
            return
    raise AssertionError("过期的回归结论不许上线")


# ---------------------------------------------------------------- 一致性与漂移

def test_compose_uses_bundle_text_not_original():
    w = _world()
    d = _tmpdir()
    b = _build(world=w, bundle_dir=d)
    # 出包之后原件被改（注意：这里改的是约束文件）
    with open(os.path.join(w, "constraints.md"), "w", encoding="utf-8") as f:
        f.write("C1 全新的约束\n")
    built = prompt_turn_build(sender={"ref": "bilibili:1"}, utterance="在吗",
                              bundle=b, prefetched_rag={"memory": "", "world": ""})
    assert "不要提她父亲去世" in built["system"]
    assert "全新的约束" not in built["system"]
    assert built["bundle"]["bundle_id"] == b["bundle_id"]


def test_without_bundle_reads_original():
    w = _world()
    built = prompt_turn_build(sender={"ref": "bilibili:1"}, utterance="在吗",
                              bundle=False, world_dir=w,
                              prefetched_rag={"memory": "", "world": ""})
    assert built["bundle"] is None
    assert "不要提她父亲去世" in built["system"]


def test_drift_reports_changed_source():
    w, d = _world(), _tmpdir()
    _build(world=w, bundle_dir=d)
    assert prompt_bundle_drift(bundle_dir=d, world_dir=w) == []
    with open(os.path.join(w, "constraints.md"), "w", encoding="utf-8") as f:
        f.write("C1 改了\n")
    drift = prompt_bundle_drift(bundle_dir=d, world_dir=w)
    assert drift and "constraints" in drift[0]["changed"]


def test_diff_points_at_changed_layer():
    w, d = _world(), _tmpdir()
    a = _build(world=w, bundle_dir=d)
    b = dict(a, bundle_id="pb_20990102_000000")
    b["static"] = dict(a["static"], persona=a["static"]["persona"] + "\n多了一句。")
    b["fingerprint"] = prompt_bundle_fingerprint(b)
    changes = prompt_bundle_diff(a, b)
    assert any(x["part"] == "static.persona" for x in changes)
    assert changes[0]["chars_delta"] >= 0


def test_spec_from_bundle_is_usable():
    b = _build()
    spec = prompt_bundle_spec(b)
    assert len(spec["layers"]) == 8 and spec["by_id"]["constraints"]


# ---------------------------------------------------------------- 埋点：坏包必须看得出来

def test_broken_bundle_is_visible_not_silent():
    """包被改坏 → 不抛错、退回读原件，但**必须留下原因**。

    静默降级是这里最危险的失败：线上看起来正常，其实已经在读原件了。
    """
    d = _tmpdir()
    b = _build(bundle_dir=d)
    path = os.path.join(d, b["bundle_id"] + ".json")
    data = json.load(open(path, encoding="utf-8"))
    data["static"]["persona"] += "（被手改了）"
    json.dump(data, open(path, "w", encoding="utf-8"), ensure_ascii=False)

    old_dir, old_state = pb.BUNDLE_DIR, pb.BUNDLE_STATE
    pb.BUNDLE_DIR = d
    pb.BUNDLE_STATE = os.path.join(d, "state.json")
    json.dump({"active": b["bundle_id"]}, open(pb.BUNDLE_STATE, "w", encoding="utf-8"))
    try:
        built = prompt_turn_build(sender={"ref": "bilibili:1"}, utterance="在吗",
                                  prefetched_rag={"memory": "", "world": ""})
        assert built["bundle"] is None, "坏包不该被当成生效包"
        assert "指纹" in (built["bundle_error"] or ""), built["bundle_error"]
        health = pb.prompt_bundle_health()
        assert health["active"] == b["bundle_id"] and health["error"]
    finally:
        pb.BUNDLE_DIR, pb.BUNDLE_STATE = old_dir, old_state


def test_health_clean_when_no_bundle():
    old_state = pb.BUNDLE_STATE
    d = _tmpdir()
    pb.BUNDLE_STATE = os.path.join(d, "state.json")
    try:
        assert pb.prompt_bundle_active() is None
        assert pb.prompt_bundle_health()["error"] is None
    finally:
        pb.BUNDLE_STATE = old_state


def test_build_ms_recorded():
    built = prompt_turn_build(sender={"ref": "bilibili:1"}, utterance="在吗",
                              bundle=False, prefetched_rag={"memory": "", "world": ""})
    assert isinstance(built["build_ms"], float) and built["build_ms"] < 2000


def test_concurrent_builds_agree():
    """8 线程同时拼同一轮：不崩、哈希一致（回归要能在压测下重复）。"""
    import threading
    out, errs = [], []

    def run():
        try:
            b = prompt_turn_build(sender={"ref": "bilibili:1"}, utterance="在吗",
                                  bundle=False, marker="ZZTOP",
                                  prefetched_rag={"memory": "", "world": ""})
            out.append(b["system_hash"])
        except Exception as e:                      # noqa: BLE001
            errs.append(repr(e))

    threads = [threading.Thread(target=run) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errs, errs
    assert len(set(out)) == 1, out


class _patched_state:
    """把 state 文件指到临时目录，别动真项目那份。"""

    def __init__(self, d):
        self.path = os.path.join(d, "state.json")

    def __enter__(self):
        self.old = pb.BUNDLE_STATE
        pb.BUNDLE_STATE = self.path
        return self

    def __exit__(self, *a):
        pb.BUNDLE_STATE = self.old
        return False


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

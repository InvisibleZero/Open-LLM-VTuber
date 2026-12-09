# -*- coding: utf-8 -*-
"""企划层独立测试：读写、热切换、大类/小类合并、当前对象(subject)、v1→v2 迁移。

**为什么单独一个文件**：企划是唯一不进包、可拆卸的内容——每场直播都可能换，
不能每场重新打包，所以要能脱离 prompt_stack 单独回归。本文件不 import
prompt_stack 的任何东西，只测 live_program 自己。

直接跑：`python tests/test_live_program.py`（不装 pytest 也行）
"""

import contextlib
import importlib
import json
import os
import sys
import tempfile
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

program_mod = importlib.import_module("live_program.store")


@contextlib.contextmanager
def _swap(module, **attrs):
    """临时替换模块属性（本文件不依赖 pytest）。"""
    old = {k: getattr(module, k) for k in attrs}
    for k, v in attrs.items():
        setattr(module, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(module, k, v)


def _tmpdir():
    """临时目录放在工作区内：系统临时目录在这个环境里不可写。"""
    base = os.path.join(ROOT, "tests", ".tmp")
    os.makedirs(base, exist_ok=True)
    return tempfile.mkdtemp(prefix="live_program_", dir=base)


def _use_tmp_program(tmp_dir):
    return _swap(program_mod,
                 LIVE_PROGRAM_LIB=os.path.join(tmp_dir, "lib.json"),
                 LIVE_PROGRAM_STATE=os.path.join(tmp_dir, "state.json"))


def _reset_cache():
    with program_mod._cache_lock:
        program_mod._cache.update({"lib_mtime": None, "state_mtime": None, "item": None})


# ---------------------------------------------------------------- 基本读写

def test_program_ensure_migrates_defaults():
    with _swap(program_mod, LIVE_PROGRAM_LIB=os.path.join(_tmpdir(), "lib.json"),
               LIVE_PROGRAM_STATE=os.path.join(_tmpdir(), "state.json")):
        lib = program_mod.live_program_ensure()
        # 按 LIVE_PROGRAM_DEFAULT_ITEMS 动态比对，不硬编码条数
        assert ([x["id"] for x in lib["items"]]
                == [x["id"] for x in program_mod.LIVE_PROGRAM_DEFAULT_ITEMS])
        assert os.path.isfile(program_mod.LIVE_PROGRAM_LIB)


def test_program_current_defaults_when_no_state():
    with _use_tmp_program(_tmpdir()):
        _reset_cache()
        program_mod.live_program_ensure()
        cur = program_mod.live_program_current()
        # 没设 on_air → 默认局 chat，再落到它的小类 chat.talk
        assert cur["id"] == "chat.talk" and cur["source"] == "default"
        assert cur["category"] == "chat"


def test_program_switch_is_hot_and_visible():
    tmp = _tmpdir()
    with _use_tmp_program(tmp):
        _reset_cache()
        program_mod.live_program_ensure()
        program_mod.live_program_current()          # 先读一次，让缓存热起来
        program_mod.live_program_set("game")
        cur = program_mod.live_program_current()
        # 切大类 = 落到该大类第一个小类（当前对象是小类的分支，停在大类上没对象归属）
        assert cur["id"] == "game.play" and cur["source"] == "on_air"
        assert cur["category"] == "game"            # 大类仍可读出
        assert cur["max_chars_per_segment"] == 30


def test_program_set_rejects_unknown_id():
    with _use_tmp_program(_tmpdir()):
        _reset_cache()
        program_mod.live_program_ensure()
        try:
            program_mod.live_program_set("nope")
        except ValueError:
            return
    raise AssertionError("切到不存在的企划应当报错")


def test_program_falls_back_when_air_id_removed():
    with _use_tmp_program(_tmpdir()):
        _reset_cache()
        lib = program_mod.live_program_ensure()
        program_mod.live_program_set("video")
        lib["items"] = [x for x in lib["items"] if x["id"] != "video"]
        program_mod.live_program_write(lib)
        cur = program_mod.live_program_current()
        # 默认局 chat 也落到它的小类 chat.talk（对象归属需要小类）
        assert cur["source"] == "default" and cur["id"] == "chat.talk"
        assert cur["category"] == "chat"


def test_program_write_rejects_bad_policy():
    with _use_tmp_program(_tmpdir()):
        _reset_cache()
        lib = program_mod.live_program_ensure()
        lib["items"][0]["rag_policy"] = "whatever"
        try:
            program_mod.live_program_write(lib)
        except ValueError:
            return
    raise AssertionError("不合法的 rag_policy 应当被拒")


def test_lib_file_is_valid_json_after_write():
    tmp = _tmpdir()
    with _use_tmp_program(tmp):
        _reset_cache()
        program_mod.live_program_ensure()
        with open(program_mod.LIVE_PROGRAM_LIB, encoding="utf-8") as f:
            data = json.load(f)
        assert (data["version"] == 2
                and len(data["items"]) == len(program_mod.LIVE_PROGRAM_DEFAULT_ITEMS))


# ---------------------------------------------------------------- 大类/小类 + 当前对象

def test_subject_set_and_read():
    with _use_tmp_program(_tmpdir()):
        _reset_cache()
        program_mod.live_program_ensure()
        program_mod.live_program_set("game")
        program_mod.live_program_set_subject("明日方舟", "game")
        cur = program_mod.live_program_current()
        assert cur["subject"] == "明日方舟"
        assert cur["subject_kind"] == "game"
        assert cur["verb"] == "玩"


def test_switch_clears_subject():
    """换企划清空 subject —— 否则「在玩明日方舟」会串到下一局。"""
    with _use_tmp_program(_tmpdir()):
        _reset_cache()
        program_mod.live_program_ensure()
        program_mod.live_program_set("game")
        program_mod.live_program_set_subject("明日方舟", "game")
        program_mod.live_program_set("video")
        cur = program_mod.live_program_current()
        assert cur["subject"] == "" and cur["subject_kind"] == ""


def test_subcategory_inherits_category():
    """小类没自己写的字段继承大类（game.play 的 max_chars 继承 30）。"""
    with _use_tmp_program(_tmpdir()):
        _reset_cache()
        program_mod.live_program_ensure()
        program_mod.live_program_set("game.play")
        cur = program_mod.live_program_current()
        assert cur["category"] == "game" and cur["sub"] == "play"
        assert cur["verb"] == "玩"
        assert cur["max_chars_per_segment"] == 30


def test_subject_kind_validated():
    with _use_tmp_program(_tmpdir()):
        _reset_cache()
        program_mod.live_program_ensure()
        try:
            program_mod.live_program_set_subject("x", "whatever")
        except ValueError:
            return
    raise AssertionError("非法 subject_kind 应当被拒")


def test_v1_lib_migrates_to_v2():
    """老 v1 扁平库 → 自动升 v2，并留 .v1.bak 备份。"""
    tmp = _tmpdir()
    lib_path = os.path.join(tmp, "lib.json")
    with open(lib_path, "w", encoding="utf-8") as f:
        json.dump({"version": 1, "items": [
            {"id": "chat", "label": "杂谈", "note": "", "task_text": "聊",
             "style_override": "", "max_chars_per_segment": 0, "rag_policy": "on"},
        ]}, f, ensure_ascii=False)
    with _swap(program_mod, LIVE_PROGRAM_LIB=lib_path,
               LIVE_PROGRAM_STATE=os.path.join(tmp, "state.json")):
        _reset_cache()
        lib = program_mod.live_program_ensure()
        assert lib["version"] == 2
        assert os.path.isfile(lib_path + ".v1.bak")
        assert any(x["id"] == "game.play" for x in lib["items"])


def test_subjects_are_branch_of_subcategory():
    """候选对象挂在**小类**上，current 只返回当前小类的那一份。"""
    with _use_tmp_program(_tmpdir()):
        _reset_cache()
        lib = program_mod.live_program_ensure()
        for x in lib["items"]:
            if x["id"] == "game.play":
                x["subjects"] = ["明日方舟", "原神"]
            if x["id"] == "video.watch":
                x["subjects"] = ["进击的巨人"]
        program_mod.live_program_write(lib)
        program_mod.live_program_set("game.play")
        cur = program_mod.live_program_current()
        assert cur["subjects"] == ["明日方舟", "原神"]
        program_mod.live_program_set("video.watch")
        cur = program_mod.live_program_current()
        assert cur["subjects"] == ["进击的巨人"]      # 不串到游戏小类


def test_subject_kind_inferred_from_category():
    """类型不用手填：游戏→game / 视频→video / 杂谈→topic。"""
    with _use_tmp_program(_tmpdir()):
        _reset_cache()
        program_mod.live_program_ensure()
        for pid, want in (("game.play", "game"), ("video.watch", "video"),
                          ("chat.talk", "topic")):
            program_mod.live_program_set(pid)
            program_mod.live_program_set_subject("某对象")
            assert program_mod.live_program_current()["subject_kind"] == want


def test_option_add_and_remove():
    with _use_tmp_program(_tmpdir()):
        _reset_cache()
        program_mod.live_program_ensure()
        program_mod.live_program_set("game.play")
        r = program_mod.live_program_subject_option_add("game.play", "明日方舟")
        assert r["ok"] and not r["existed"]
        assert program_mod.live_program_current()["subjects"] == ["明日方舟"]
        # 幂等：重复加不报错、不重复
        r = program_mod.live_program_subject_option_add("game.play", "明日方舟")
        assert r["existed"] and r["subjects"] == ["明日方舟"]
        program_mod.live_program_subject_option_add("game.play", "原神")
        # 删的正好是当前对象 → **自动选剩下的第一个**，不是清空
        program_mod.live_program_set_subject("明日方舟")
        r = program_mod.live_program_subject_option_remove("game.play", "明日方舟")
        assert r["switched"] is True and r["subject"] == "原神"
        assert program_mod.live_program_current()["subject"] == "原神"
        assert program_mod.live_program_current()["subjects"] == ["原神"]
        # 只剩一个都删没了 → 才清空（回到未设置，模型遇到指代会反问）
        r = program_mod.live_program_subject_option_remove("game.play", "原神")
        assert r["switched"] is False and r["subject"] == ""
        assert program_mod.live_program_current()["subject"] == ""
        assert program_mod.live_program_current()["subjects"] == []


def test_option_add_rejects_category_and_bad_subjects_type():
    with _use_tmp_program(_tmpdir()):
        _reset_cache()
        lib = program_mod.live_program_ensure()
        try:
            program_mod.live_program_subject_option_add("game", "明日方舟")
        except ValueError:
            pass
        else:
            raise AssertionError("对象挂在大类上应当被拒")
        lib["items"][0]["subjects"] = "不是列表"
        try:
            program_mod.live_program_write(lib)
        except ValueError:
            return
    raise AssertionError("subjects 不是字符串列表时应当整体拒绝写入")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = []
    for fn in fns:
        try:
            fn()
            print("PASS", fn.__name__)
        except Exception:
            failed.append(fn.__name__)
            traceback.print_exc()
    print(f"\n{len(fns) - len(failed)}/{len(fns)} passed")
    sys.exit(1 if failed else 0)

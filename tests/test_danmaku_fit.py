# -*- coding: utf-8 -*-
"""弹幕与企划匹配判据的单测。

核心原则：**只判强信号**。判错成 mismatch 的代价是「主播不理人」，
比判成 unknown（照常回一句）严重得多。所以边界全部往 unknown 偏。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "src"))

from open_llm_vtuber.live.danmaku_fit import (      # noqa: E402
    danmaku_fit_classify,
    danmaku_fit_should_drop,
)


def test_game_program_video_danmaku_is_mismatch():
    """游戏局里说「这部番」——没有指代对象。"""
    assert danmaku_fit_classify("这部番真好看", "game") == "mismatch"
    assert danmaku_fit_classify("这个电影我看过", "game") == "mismatch"


def test_game_program_game_danmaku_matches():
    assert danmaku_fit_classify("这游戏恐怖吗", "game") == "match"
    assert danmaku_fit_classify("这游戏血瓶无限的嘛", "game") == "match"


def test_video_program_game_danmaku_is_mismatch():
    assert danmaku_fit_classify("这游戏恐怖吗", "video") == "mismatch"
    assert danmaku_fit_classify("这部番真好看", "video") == "match"


def test_topic_program_any_referent_is_mismatch():
    """杂谈局里指代具体载体 —— 这就是用户说的「莫名其妙弹幕」。"""
    assert danmaku_fit_classify("这游戏恐怖吗", "topic") == "mismatch"
    assert danmaku_fit_classify("这部番真好看", "topic") == "mismatch"


def test_no_referent_word_is_unknown():
    """没有指代词 → 判不了。哪怕提到游戏，也可能是在聊别的。"""
    for q in ("明日方舟是什么游戏", "游戏真好玩", "我昨天看了个电影"):
        assert danmaku_fit_classify(q, "topic") == "unknown"


def test_referent_without_type_is_unknown():
    """只说「这个好难」，没说是什么 —— 可能就在评论当前对象，绝不能清。"""
    for q in ("这个好难啊", "这个我玩过", "那个太强了"):
        assert danmaku_fit_classify(q, "topic") == "unknown"


def test_no_program_is_unknown():
    """没设企划（subject_kind 为空）→ 一律 unknown。"""
    for kind in (None, "", " "):
        assert danmaku_fit_classify("这游戏恐怖吗", kind) == "unknown"


def test_should_drop_only_on_mismatch():
    assert danmaku_fit_should_drop("这部番真好看", "game") is True
    assert danmaku_fit_should_drop("这游戏恐怖吗", "game") is False
    assert danmaku_fit_should_drop("这个好难啊", "game") is False
    assert danmaku_fit_should_drop("这游戏恐怖吗", None) is False


def test_real_danmaku_sample():
    """真实弹幕抽样：这些是指代当前游戏的，游戏局里必须留住。"""
    keep = ["这游戏有丧尸吗？", "这游戏300多吗", "有玩过的吗，这游戏恐怖吗",
            "这游戏是想背刺狗狗？"]
    for q in keep:
        assert danmaku_fit_classify(q, "game") == "match", q


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    bad = 0
    for fn in fns:
        try:
            fn()
            print(f"  ✓ {fn.__name__}")
        except AssertionError as e:
            bad += 1
            print(f"  ✗ {fn.__name__}: {e}")
    print(f"\n{len(fns) - bad}/{len(fns)} 通过")
    sys.exit(1 if bad else 0)

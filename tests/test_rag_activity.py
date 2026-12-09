# -*- coding: utf-8 -*-
"""活动记录单测：写入、累加、当前对象归档、语义召回、空表兜底。

**不加载真模型**：所有用例都传一个假 encoder（按关键词打 one-hot），
所以测试是纯 SQLite + 数学，秒级完成。
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag import rag_activity as act   # noqa: E402

_WORDS = ["恐怖", "明日方舟", "怪物猎人", "塞尔达"]


def fake_encoder(texts):
    """含哪个词就把哪维置 1；都没命中就落到第 0 维。确定性、不用模型。"""
    out = []
    for t in texts:
        v = np.zeros(len(_WORDS), dtype=np.float32)
        for i, w in enumerate(_WORDS):
            if w in t:
                v[i] = 1.0
        if v.sum() == 0:
            v[0] = 1.0
        out.append(v / float(np.linalg.norm(v)))
    return np.array(out)


def _db(tmp_path):
    return str(tmp_path / "world.db")


def test_write_and_list(tmp_path):
    db = _db(tmp_path)
    r = act.rag_activity_write("明日方舟", "game", "在玩明日方舟", "game.play",
                               True, db_path=db, encoder=fake_encoder)
    assert r["ok"] and r["created"]
    rows = act.rag_activity_list(db_path=db)
    assert len(rows) == 1
    assert rows[0]["keyword"] == "明日方舟"
    assert rows[0]["program_id"] == "game.play"


def test_duplicate_increments_not_duplicates(tmp_path):
    db = _db(tmp_path)
    for _ in range(3):
        act.rag_activity_write("明日方舟", "game", "在玩明日方舟", "game.play",
                               True, db_path=db, encoder=fake_encoder)
    rows = act.rag_activity_list(db_path=db)
    assert len(rows) == 1
    assert rows[0]["mention_count"] == 3


def test_new_current_archives_old_current(tmp_path):
    """换对象（明日方舟→生化危机）→ 旧 current 归档，当前只剩一条。"""
    db = _db(tmp_path)
    act.rag_activity_write("明日方舟", "game", "在玩", "game.play",
                           True, db_path=db, encoder=fake_encoder)
    r = act.rag_activity_write("生化危机", "game", "在玩", "game.play",
                               True, db_path=db, encoder=fake_encoder)
    assert len(r["archived"]) == 1
    cur = act.rag_activity_current(db_path=db)
    assert cur["keyword"] == "生化危机"
    active = act.rag_activity_list(db_path=db, status="active")
    assert len(active) == 1


def test_recall_finds_history(tmp_path):
    """「上次那个恐怖游戏」能召回到含「恐怖」的那条。"""
    db = _db(tmp_path)
    act.rag_activity_write("恐怖游戏", "game", "观众问恐怖游戏推荐", "game.play",
                           False, db_path=db, encoder=fake_encoder)
    act.rag_activity_write("明日方舟", "game", "在玩明日方舟", "game.play",
                           True, db_path=db, encoder=fake_encoder)
    hits = act.rag_activity_recall("上次那个恐怖游戏", db_path=db,
                                   encoder=fake_encoder)
    assert hits
    assert any("恐怖" in h["keyword"] or "恐怖" in (h["context"] or "")
               for h in hits)
    assert all(h["score"] >= act.RAG_ACTIVITY_MIN_SCORE for h in hits)


def test_empty_keyword_rejected(tmp_path):
    r = act.rag_activity_write("  ", "game", "", "game.play",
                               db_path=_db(tmp_path), encoder=fake_encoder)
    assert r["ok"] is False


def test_list_on_missing_db_returns_empty(tmp_path):
    assert act.rag_activity_list(db_path=str(tmp_path / "nope.db")) == []
    assert act.rag_activity_recall("x", db_path=str(tmp_path / "nope.db"),
                                   encoder=fake_encoder) == []
    assert act.rag_activity_current(db_path=str(tmp_path / "nope.db")) is None


def test_same_keyword_merges_across_programs(tmp_path):
    """按作品名唯一：既玩过也看过 → **一条记忆两个来源**，不是两条。"""
    db = _db(tmp_path)
    act.rag_activity_write("翌日系列", "game", "自己在玩", "game.play",
                           True, db_path=db, encoder=fake_encoder)
    r = act.rag_activity_write("翌日系列", "video", "看别人玩", "video.watch",
                               False, db_path=db, encoder=fake_encoder)
    assert r["created"] is False                       # 累加，不新增
    rows = act.rag_activity_list(db_path=db)
    assert len(rows) == 1
    assert rows[0]["mention_count"] == 2
    src = [x for x in rows[0]["source_programs"].split(",") if x]
    assert sorted(src) == ["game.play", "video.watch"]


def test_list_filters_by_any_source(tmp_path):
    """按小类查询时，来源里含它就算——跨来源的作品在两个小类下都能查到。"""
    db = _db(tmp_path)
    act.rag_activity_write("明日方舟", "game", "在玩", "game.play",
                           True, db_path=db, encoder=fake_encoder)
    act.rag_activity_write("翌日系列", "game", "自己玩", "game.play",
                           True, db_path=db, encoder=fake_encoder)
    act.rag_activity_write("翌日系列", "video", "看人玩", "video.watch",
                           False, db_path=db, encoder=fake_encoder)
    g = [x["keyword"] for x in act.rag_activity_list(db_path=db,
                                                    program_id="game.play")]
    v = [x["keyword"] for x in act.rag_activity_list(db_path=db,
                                                    program_id="video.watch")]
    assert sorted(g) == ["明日方舟", "翌日系列"]
    assert v == ["翌日系列"]          # 同一条记录，来源含 video.watch 就能查到
    assert len(act.rag_activity_list(db_path=db)) == 2      # 全量也只有两条记忆


def test_remove_source_keeps_other_sources(tmp_path):
    """在小类里删对象只摘该来源：另一个来源还在，记录继续活着。"""
    db = _db(tmp_path)
    act.rag_activity_write("翌日系列", "game", "自己玩", "game.play",
                           True, db_path=db, encoder=fake_encoder)
    act.rag_activity_write("翌日系列", "video", "看人玩", "video.watch",
                           False, db_path=db, encoder=fake_encoder)
    r = act.rag_activity_remove_source("翌日系列", "game.play", db_path=db)
    assert r["removed"] is True and r["archived"] is False
    assert r["sources"] == ["video.watch"]
    rows = act.rag_activity_list(db_path=db, status="active")
    assert len(rows) == 1
    src = [x for x in rows[0]["source_programs"].split(",") if x]
    assert src == ["video.watch"]
    # 摘掉最后一个来源才整条归档
    r2 = act.rag_activity_remove_source("翌日系列", "video.watch", db_path=db)
    assert r2["archived"] is True
    assert act.rag_activity_list(db_path=db, status="active") == []


def test_archive_program_only_detaches_not_kills(tmp_path):
    """删小类只摘来源：作品还在别的小类里就继续活着。"""
    db = _db(tmp_path)
    act.rag_activity_write("翌日系列", "game", "自己玩", "game.play",
                           True, db_path=db, encoder=fake_encoder)
    act.rag_activity_write("翌日系列", "video", "看人玩", "video.watch",
                           False, db_path=db, encoder=fake_encoder)
    n = act.rag_activity_archive_program("game.play", db_path=db)
    assert n == 0                                  # 还有别的来源，不算归档
    alive = act.rag_activity_list(db_path=db, status="active")
    assert len(alive) == 1
    assert "game.play" not in alive[0]["source_programs"]
    # 摘到空 → 整条归档
    assert act.rag_activity_archive_program("video.watch", db_path=db) == 1
    assert act.rag_activity_list(db_path=db, status="active") == []

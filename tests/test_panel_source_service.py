# -*- coding: utf-8 -*-
"""panel 训练素材源（三源同构）特征测试。

先对旧 panel 的同名函数跑通并记录基线，再把只读层（配置 + 查询）迁到
console/services/source_config_service.py 与 source_query_service.py；
同一批用例保持通过，证明：

- source_dir 按 SLUG_RE 校验 seeds 库名，corpus / live 各只有一份目录；
- sources_cfg 头一回打开时的默认值（有库就勾上训练库）与存盘后读回一致，
  sources_cfg_save 只覆盖 body 里出现的 kind / 字段；
- source_questions 按 role 过滤（seeds 只出训练题、regression 只出回归题）、
  同编号去重、corpus 在缺 questions.jsonl 时回落 daily.jsonl、want 夹紧到 1..10；
- source_books 的老师名优先取头行、条数只数非空答案、按 mtime 倒序；
- source_answer_aid 只由 id + 答案正文决定，不含行号；
- source_answer_map 一个编号挂多行、跳过空答案与头行；
- source_best_book 覆盖最多优先、平手取最近改的；
- answer_matches 有 q_hash 比指纹、无指纹比正文、两者都没有判「不算过期」；
- source_coverage 的命中口径 = 编号 + 问句未改 + 答案非空，且 lack 数够 want；
- source_summary 的字段、regression 插在 corpus 之前、目录不存在时 on=False；
- source_page 的过滤、分页、失效 book 回退、writable 只看问题清单在不在。

用例只用 tmp_path 假素材，不读真实训练库 / 语料 / 直播台账，不启动任何服务。
"""

import hashlib
import json
import os
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import panel  # noqa: E402


# ---------------------------------------------------------------- 假素材

def _touch(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _touch_daily(path, rows):
    _touch(path, rows)


@pytest.fixture
def src_env(monkeypatch, tmp_path):
    """把三源目录与开关文件全指向 tmp_path；返回各处路径。"""
    seeds = tmp_path / "seeds"
    corpus = tmp_path / "corpus"
    live = tmp_path / "live"
    chat = tmp_path / "chat_history"
    for d in (seeds, corpus, live, chat):
        d.mkdir()
    cfg = tmp_path / "train_sources.json"
    monkeypatch.setattr(panel, "SEED_DIR", str(seeds))
    monkeypatch.setattr(panel, "CORPUS_DIR", str(corpus))
    monkeypatch.setattr(panel, "LIVE_DIR", str(live))
    monkeypatch.setattr(panel, "SOURCE_CFG", str(cfg))
    monkeypatch.setattr(panel, "CHAT_HIST_DIR", str(chat))
    return types.SimpleNamespace(seeds=seeds, corpus=corpus, live=live,
                                 chat=chat, cfg=cfg, root=tmp_path)


@pytest.fixture
def lib_dir(src_env):
    """一本带 meta.json 的训练库。"""
    d = src_env.seeds / "liba"
    d.mkdir()
    (d / "meta.json").write_text(json.dumps({"display": "库A"}), encoding="utf-8")
    return d


# ---------------------------------------------------------------- 配置层

def test_source_dir_validates_slug(src_env):
    assert panel.source_dir("seeds", "liba") == str(src_env.seeds / "liba")
    assert panel.source_dir("seeds", "Lib A") == ""       # 大写 / 空格非法
    assert panel.source_dir("seeds", "") == ""
    assert panel.source_dir("corpus") == str(src_env.corpus)
    assert panel.source_dir("live") == str(src_env.live)
    assert panel.source_dir("nope") == ""
    # regression 复用训练库目录
    assert panel.source_dir("regression", "liba") == str(src_env.seeds / "liba")


def test_sources_cfg_defaults_when_no_lib(src_env):
    out = panel.sources_cfg()
    assert set(out) == {"seeds", "corpus", "live"}
    assert out["seeds"] == {"on": False, "lib": ""}
    assert out["corpus"] == {"on": False, "lib": ""}
    assert out["live"] == {"on": False, "lib": ""}


def test_sources_cfg_first_run_picks_first_lib(src_env, lib_dir):
    out = panel.sources_cfg()
    assert out["seeds"] == {"on": True, "lib": "liba"}
    assert out["corpus"]["on"] is False


def test_sources_cfg_save_only_touches_given_fields(src_env, lib_dir):
    panel.sources_cfg_save({"corpus": {"on": True}})
    out = panel.sources_cfg()
    assert out["corpus"]["on"] is True
    assert out["seeds"] == {"on": True, "lib": "liba"}   # 未被 body 提到，原样保留
    # 再改 lib，不动 on
    r = panel.sources_cfg_save({"seeds": {"lib": " liba "}})
    assert r["ok"] is True and r["msg"] == "已保存"
    assert panel.sources_cfg()["seeds"]["lib"] == "liba"
    assert src_env.cfg.is_file()


# ---------------------------------------------------------------- 查询层

def test_source_questions_seeds_filters_regression_and_clamps_want(src_env, lib_dir):
    _touch(lib_dir / "questions.jsonl", [
        {"id": "a", "q": " 问一 ", "want": 99},
        {"id": "b", "q": "回归题", "role": "regression"},
        {"id": "a", "q": "重复编号", "want": 1},          # 同 id 去重
        {"id": "c", "q": "", "want": 1},                  # 空问题跳过
        {"id": "d", "q": "问二", "want": -5},             # 夹到 1
    ])
    rows = panel.source_questions("seeds", "liba")
    assert [r["q"] for r in rows] == ["问一", "问二"]
    assert [r["want"] for r in rows] == [10, 1]
    assert all(r["role"] == "train" for r in rows)
    assert rows[0]["src"] == "" and rows[0]["at"] == ""


def test_source_questions_regression_only(src_env, lib_dir):
    _touch(lib_dir / "questions.jsonl", [
        {"id": "a", "q": "训练题"},
        {"id": "b", "q": "回归题", "role": "regression"},
    ])
    assert [r["q"] for r in panel.source_questions("regression", "liba")] == ["回归题"]


def test_source_questions_corpus_daily_fallback(src_env):
    _touch_daily(src_env.corpus / "daily.jsonl", [
        {"text": "  真人问一  ", "ts": "2026-01-02 03:04", "conf": "c1"},
        {"text": "", "ts": "x", "conf": "c1"},
    ])
    rows = panel.source_questions("corpus")
    assert len(rows) == 1
    expect_id = hashlib.md5("0|真人问一".encode("utf-8")).hexdigest()[:12]
    assert rows[0] == {"id": expect_id, "q": "真人问一", "at": "2026-01-02 03:04",
                       "src": "c1", "want": panel.SOURCE_WANT_DEFAULT,
                       "role": "train"}


def test_source_questions_missing_file_returns_empty(src_env, lib_dir):
    assert panel.source_questions("seeds", "liba") == []
    assert panel.source_questions("live") == []


def test_source_books_teacher_head_count_and_order(src_env, lib_dir):
    ad = lib_dir / "answers"
    _touch(ad / "old.jsonl", [
        {"_head": 1, "teacher": "qwen2.5:14b"},
        {"id": "a", "a": "答一"},
        {"id": "b", "a": "  "},           # 空答案不计数
    ])
    _touch(ad / "new.jsonl", [{"id": "a", "a": "答"}])   # 无头行 → 老师取文件名
    os.utime(ad / "old.jsonl", (1000, 1000))
    os.utime(ad / "new.jsonl", (2000, 2000))
    (ad / "skip.txt").write_text("x", encoding="utf-8")

    books = panel.source_books("seeds", "liba")
    assert [b["book"] for b in books] == ["new.jsonl", "old.jsonl"]   # mtime 倒序
    assert books[0]["teacher"] == "new"
    assert books[0]["count"] == 1
    assert books[1]["teacher"] == "qwen2.5:14b"
    assert books[1]["count"] == 1


def test_source_books_missing_answers_dir(src_env, lib_dir):
    assert panel.source_books("seeds", "liba") == []


def test_source_answer_aid_content_based(src_env):
    row = {"id": "a", "a": "同一句"}
    aid0 = panel.source_answer_aid(row, 0)
    aid9 = panel.source_answer_aid(row, 9)
    assert aid0 == aid9                                    # 不含行号
    assert panel.source_answer_aid({"id": "a", "a": "同一句", "aid": "fixed"}) == "fixed"
    assert aid0 != panel.source_answer_aid({"id": "a", "a": "另一句"})


def test_source_answer_map_groups_multiple_and_skips(src_env, lib_dir):
    _touch(lib_dir / "answers" / "t.jsonl", [
        {"_head": 1, "teacher": "t"},
        {"id": "a", "a": "第一"},
        {"id": "a", "a": "第二"},
        {"id": "b", "a": ""},              # 空答案跳过
        {"id": "", "a": "孤儿"},            # 无编号跳过
    ])
    am = panel.source_answer_map("seeds", "liba", "t.jsonl")
    assert list(am) == ["a"]
    assert [r["a"] for r in am["a"]] == ["第一", "第二"]
    assert all(r["aid"] for r in am["a"])
    assert panel.source_answer_map("seeds", "liba", "") == {}
    assert panel.source_answer_map("seeds", "liba", "../evil.jsonl") == {}


def test_source_best_book_max_count_tie_newest(src_env, lib_dir):
    ad = lib_dir / "answers"
    _touch(ad / "one.jsonl", [{"id": "a", "a": "x"}])
    _touch(ad / "two.jsonl", [{"id": "a", "a": "x"}, {"id": "b", "a": "y"}])
    os.utime(ad / "one.jsonl", (2000, 2000))     # 更新但更少
    os.utime(ad / "two.jsonl", (1000, 1000))
    assert panel.source_best_book("seeds", "liba") == "two.jsonl"
    # 平手 → 最近的（books 已按 mtime 倒序，max 保留第一个）
    _touch(ad / "two.jsonl", [{"id": "a", "a": "x"}])
    os.utime(ad / "two.jsonl", (1000, 1000))
    assert panel.source_best_book("seeds", "liba") == "one.jsonl"


def test_answer_matches_hash_text_and_empty(src_env):
    q = "问题正文"
    qh = hashlib.md5(q.encode("utf-8")).hexdigest()[:12]
    assert panel.answer_matches({"q_hash": qh}, q) is True
    assert panel.answer_matches({"q_hash": qh}, "改过") is False
    assert panel.answer_matches({"q": " 问题正文 "}, q) is True
    assert panel.answer_matches({"q": "别的"}, q) is False
    assert panel.answer_matches({}, q) is True          # 无指纹无正文 → 不算过期
    assert panel.answer_matches({"q": "   "}, q) is True


def test_source_coverage_counts_lack(src_env, lib_dir):
    _touch(lib_dir / "questions.jsonl", [
        {"id": "a", "q": "问题A", "want": 2},
        {"id": "b", "q": "问题B", "want": 1},
    ])
    _touch(lib_dir / "answers" / "t.jsonl", [
        {"_head": 1, "teacher": "t"},
        {"id": "a", "a": "答一"},
        {"id": "a", "a": "答二"},
        {"id": "b", "a": ""},
    ])
    cov = panel.source_coverage("seeds", "liba")
    assert cov == {"total": 2, "hit": 1, "todo": 1, "lack": 1, "book": "t.jsonl"}


def test_source_coverage_stale_answer_not_counted(src_env, lib_dir):
    _touch(lib_dir / "questions.jsonl", [{"id": "a", "q": "新问句", "want": 1}])
    _touch(lib_dir / "answers" / "t.jsonl", [
        {"_head": 1, "teacher": "t"},
        {"id": "a", "q": "旧问句", "q_hash": "000000000000", "a": "旧答"},
    ])
    cov = panel.source_coverage("seeds", "liba", "t.jsonl")
    assert cov["hit"] == 0 and cov["lack"] == 1


def test_source_summary_shape_and_regression_order(src_env, lib_dir):
    _touch(lib_dir / "questions.jsonl", [
        {"id": "a", "q": "训练题", "want": 1},
        {"id": "b", "q": "回归题", "role": "regression", "want": 1},
    ])
    _touch(lib_dir / "answers" / "t.jsonl", [
        {"_head": 1, "teacher": "t"},
        {"id": "a", "a": "答"},
    ])
    out = panel.source_summary()
    kinds = [x["kind"] for x in out]
    assert kinds == ["seeds", "regression", "corpus", "live"]
    seeds = out[0]
    assert seeds["label"] == "训练库" and seeds["book_teacher"] == "t"
    assert seeds["total"] == 1 and seeds["hit"] == 1
    assert seeds["exists"] is True and seeds["on"] is True
    reg = out[1]
    assert reg["kind"] == "regression" and reg["on"] is False
    assert reg["total"] == 1 and reg["hit"] == 0
    # 没有目录的源 on 一律 False
    assert out[2]["on"] is False and out[2]["exists"] is True
    assert out[3]["exists"] is True


def test_source_page_filters_pages_and_writable(src_env, lib_dir):
    _touch(lib_dir / "questions.jsonl", [
        {"id": "a", "q": "苹果好吃吗", "want": 1},
        {"id": "b", "q": "香蕉甜不甜", "want": 1},
        {"id": "c", "q": "无关问题", "want": 1},
    ])
    _touch(lib_dir / "answers" / "t.jsonl", [
        {"_head": 1, "teacher": "t"},
        {"id": "c", "a": "这里提到苹果"},          # 答案命中关键词
    ])
    q = {"kind": ["seeds"], "lib": ["liba"], "q": ["苹果"], "page": ["1"], "size": ["10"]}
    p = panel.source_page(q)
    assert p["ok"] is True and p["kind"] == "seeds" and p["lib"] == "liba"
    assert p["total"] == 2 and p["pages"] == 1 and p["page"] == 1
    assert [i["id"] for i in p["items"]] == ["a", "c"]
    assert p["writable"] is True
    assert p["book"] == "t.jsonl"
    # 分页：size 下限 10、page 超界夹到最后一页
    q2 = {"kind": ["seeds"], "lib": ["liba"], "size": ["1"], "page": ["99"]}
    p2 = panel.source_page(q2)
    assert p2["size"] == 10 and p2["page"] == 1 and p2["total"] == 3
    # 不存在的 book 当没选 → 回退到覆盖最多的那本
    q3 = {"kind": ["seeds"], "lib": ["liba"], "book": ["gone.jsonl"]}
    assert panel.source_page(q3)["book"] == "t.jsonl"
    # 未知 kind 拒绝
    assert panel.source_page({"kind": ["nope"]})["ok"] is False


def test_source_page_marks_stale_answers(src_env, lib_dir):
    _touch(lib_dir / "questions.jsonl", [{"id": "a", "q": "新问句", "want": 1}])
    _touch(lib_dir / "answers" / "t.jsonl", [
        {"_head": 1, "teacher": "t"},
        {"id": "a", "q": "旧问句", "q_hash": "000000000000", "a": "旧答"},
    ])
    p = panel.source_page({"kind": ["seeds"], "lib": ["liba"]})
    item = p["items"][0]
    assert item["stale"] == 1
    assert item["answers"][0]["stale"] is True
    assert item["answers"][0]["from"] == "t"


# ---------------------------------------------------------------- 迁移后：服务隔离与兼容名

def test_services_never_import_panel():
    import ast

    from open_llm_vtuber.console.services import (
        source_config_service, source_query_service)
    for mod in (source_config_service, source_query_service):
        tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
        imported = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.append(node.module or "")
        assert not any(n == "panel" or n.startswith("panel.") or "panel_events" in n
                       for n in imported), imported
        assert "panel" not in mod.__dict__
        assert "panel_events" not in mod.__dict__


def test_service_files_stay_under_500_lines():
    from open_llm_vtuber.console.services import (
        source_config_service, source_query_service)
    for mod in (source_config_service, source_query_service):
        n = len(Path(mod.__file__).read_text(encoding="utf-8").splitlines())
        assert n < 500, f"{mod.__name__} 已 {n} 行"


def test_query_service_works_with_injected_fakes(tmp_path):
    """不经 panel，直接给服务注入假目录 / 假读取也能跑。"""
    from open_llm_vtuber.console.services import source_query_service as qs

    (tmp_path / "questions.jsonl").write_text("{}", encoding="utf-8")
    rows = [
        {"id": "a", "q": "问一", "want": 2},
        {"id": "a", "q": "重复"},
        {"id": "b", "q": "回归", "role": "regression"},
    ]
    got = qs.source_questions(
        "seeds", "lib", source_dir=lambda kind, lib="": str(tmp_path),
        read_jsonl=lambda p: rows, qfile="questions.jsonl",
        want_default=3, row_id=lambda i, q: f"r{i}",
        want_of=lambda r: qs.source_want(r, want_default=3, want_max=10))
    assert [r["q"] for r in got] == ["问一"]

    cov = qs.source_coverage(
        "seeds", "lib", "t.jsonl",
        questions=lambda kind, lib="": [{"id": "a", "q": "问一", "want": 2}],
        best_book=lambda kind, lib="": "t.jsonl",
        answer_map=lambda kind, lib, book: {"a": [{"q_hash": "h", "q": "问一"}]},
        matches=lambda row, q: row.get("q_hash") == "h")
    assert cov == {"total": 1, "hit": 0, "todo": 1, "lack": 1, "book": "t.jsonl"}


def test_panel_keeps_constants_and_wrappers():
    constants = ("SOURCE_KINDS", "SOURCE_EDITABLE", "SOURCE_LABEL", "SOURCE_HINT",
                 "SOURCE_QFILE", "SOURCE_TAG", "SOURCE_WANT_DEFAULT",
                 "SOURCE_WANT_MAX", "SOURCE_CFG", "LIVE_DIR", "CHAT_HIST_DIR")
    for name in constants:
        assert hasattr(panel, name), name
    wrappers = ("sources_cfg", "sources_cfg_save", "source_dir", "_source_row_id",
                "source_want", "source_questions", "source_books",
                "source_answer_aid", "source_answer_map", "source_best_book",
                "answer_matches", "source_coverage", "source_summary",
                "source_page", "_source_qfile_path", "_source_write_jsonl")
    for name in wrappers:
        assert callable(getattr(panel, name)), name


def test_wrappers_resolve_panel_globals_at_call_time(monkeypatch, tmp_path):
    """外部换掉 panel.source_dir / panel._answer_read_jsonl 仍生效。"""
    monkeypatch.setattr(panel, "source_dir", lambda kind, lib="": "")
    assert panel.source_questions("seeds", "liba") == []
    assert panel.source_books("seeds", "liba") == []

    (tmp_path / "questions.jsonl").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(panel, "_answer_read_jsonl",
                        lambda p: [{"id": "x", "q": "注入的问题", "want": 1}])
    monkeypatch.setattr(panel, "source_dir", lambda kind, lib="": str(tmp_path))
    got = panel.source_questions("corpus")
    assert [r["q"] for r in got] == ["注入的问题"]
    monkeypatch.setattr(panel, "source_best_book", lambda kind, lib="": "注入本")
    assert panel.source_coverage("corpus")["book"] == "注入本"

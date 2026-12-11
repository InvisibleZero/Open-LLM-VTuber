# -*- coding: utf-8 -*-
"""panel 训练素材源（写侧九个函数）特征测试。

第一阶段先对旧 panel 的同名入口跑通并记录基线；随后把这些函数迁到
console/services/source_mutation_service.py，panel 只留同名签名兼容包装。
同一批用例保持通过，证明：

- _source_write_jsonl 先写 .tmp 再整份替换：中途序列化失败时目标文件不动，
  内容 UTF-8、LF 换行、中文不转义；
- source_item_save 新增 / 修改问题，want 夹到 1..10，regression tab 新增的题
  role=regression，其余 role=train；问题清单不存在、空问题、超长、旧编号失效
  都返回 ok=False 且不写盘；
- source_answer_save 新增 / 按 aid 改第一条命中，改时沿用原 aid，手写行
  edited=1 / teacher=manual，答案本缺头行时补头行，book 只取 basename；
- answer_book_ensure 只在答案本缺失时建一本只有头行的空本，本名由调用方定；
- source_book_delete 改为 .bak 保留原文，不直接删；改名失败返回 ok=False；
- source_answer_delete 只删第一条命中（重复答案不连带删），问题本身保留；
- source_item_delete 同时清掉问题行和各答案本里的同编号答案，头行保留；
- corpus_merge_questions 把 daily.jsonl 的新问句并进 questions.jsonl，
  按去空白后的问句去重，已有文件只在有新增时重写；
- source_import_live 只收 human 行、长度 >= 2、坏 JSON / 非列表文件跳过，
  按「配置目录|文件|行号」算编号去重，重复扫描不重复收；
- panel 的 source_dir / _answer_read_jsonl / _source_write_jsonl / source_summary /
  source_best_book / source_books / answer_fingerprint / answer_entry / log
  仍是调用时解析的替换点。

所有用例只用 tmp_path 假素材，不读真实训练库 / 语料 / 直播台账，
不启动训练、服务或直播。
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


# ---------------------------------------------------------------- 工具

def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _read_jsonl(path):
    if not path.is_file():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _row_id(idx, q):
    return hashlib.md5(f"{idx}|{q}".encode("utf-8")).hexdigest()[:12]


# ---------------------------------------------------------------- 假素材

@pytest.fixture
def env(monkeypatch, tmp_path):
    """三源目录、直播记录目录、开关文件全指向 tmp_path。"""
    seeds = tmp_path / "seeds"
    corpus = tmp_path / "corpus"
    live = tmp_path / "live"
    chat = tmp_path / "chat_history"
    for d in (seeds, corpus, live, chat):
        d.mkdir()
    monkeypatch.setattr(panel, "SEED_DIR", str(seeds))
    monkeypatch.setattr(panel, "CORPUS_DIR", str(corpus))
    monkeypatch.setattr(panel, "LIVE_DIR", str(live))
    monkeypatch.setattr(panel, "CHAT_HIST_DIR", str(chat))
    monkeypatch.setattr(panel, "SOURCE_CFG", str(tmp_path / "train_sources.json"))
    return types.SimpleNamespace(seeds=seeds, corpus=corpus, live=live,
                                 chat=chat, root=tmp_path)


@pytest.fixture
def lib_dir(env):
    """一本训练库（meta.json 让 seeds_list 认得它）。"""
    d = env.seeds / "liba"
    d.mkdir()
    (d / "meta.json").write_text(json.dumps({"display": "库A"}), encoding="utf-8")
    return d


@pytest.fixture
def qfile(lib_dir):
    p = lib_dir / "questions.jsonl"
    _write_jsonl(p, [
        {"id": "q1", "q": "问题一", "want": 1, "src": "manual", "at": "t0"},
        {"id": "q2", "q": "问题二", "want": 2, "src": "manual", "at": "t0"},
    ])
    return p


# ---------------------------------------------------------------- JSONL 原子写

def test_write_jsonl_content_and_no_tmp_left(tmp_path):
    p = tmp_path / "sub" / "questions.jsonl"
    panel._source_write_jsonl(str(p), [{"q": "中文", "n": 1}, {"q": "第二"}])
    assert p.read_text(encoding="utf-8") == (
        '{"q": "中文", "n": 1}\n{"q": "第二"}\n')
    assert not (tmp_path / "sub" / "questions.jsonl.tmp").exists()
    raw = p.read_bytes()
    assert b"\r\n" not in raw              # 固定 LF，跨平台一致


def test_write_jsonl_failure_leaves_target_intact(tmp_path):
    p = tmp_path / "questions.jsonl"
    p.write_text('{"old": 1}\n', encoding="utf-8")
    with pytest.raises(TypeError):
        # object() 不可 JSON 序列化：在替换之前就炸，目标文件必须保持原样
        panel._source_write_jsonl(str(p), [{"bad": object()}])
    assert p.read_text(encoding="utf-8") == '{"old": 1}\n'
    assert (tmp_path / "questions.jsonl.tmp").exists()   # 残留的是 .tmp，不是正式文件


# ---------------------------------------------------------------- 问题增改

def test_item_save_adds_question_with_role_and_clamped_want(env, lib_dir, qfile):
    out = panel.source_item_save(
        {"kind": "seeds", "lib": "liba", "q": "  新问题  ", "want": "99"})
    assert out["ok"] is True
    assert out["want"] == 10
    assert out["msg"] == "已加：新问题"
    assert out["id"] == _row_id(2, "新问题")
    rows = _read_jsonl(qfile)
    assert rows[-1] == {"id": out["id"], "q": "新问题", "src": "manual",
                        "at": rows[-1]["at"], "want": 10, "role": "train"}
    assert out["sources"] == panel.source_summary()


def test_item_save_regression_tab_marks_role(env, lib_dir, qfile):
    out = panel.source_item_save(
        {"kind": "regression", "lib": "liba", "q": "回归题", "want": 2})
    assert out["ok"] is True and out["want"] == 2
    assert _read_jsonl(qfile)[-1]["role"] == "regression"


def test_item_save_edits_existing_and_keeps_other_fields(env, lib_dir, qfile):
    out = panel.source_item_save(
        {"kind": "seeds", "lib": "liba", "id": "q2", "q": "改后问题", "want": 5})
    assert out["ok"] is True and out["msg"] == "已改：改后问题"
    row = next(r for r in _read_jsonl(qfile) if r["id"] == "q2")
    assert row == {"id": "q2", "q": "改后问题", "want": 5, "src": "manual", "at": "t0"}


def test_item_save_rejects_bad_input_without_writing(env, lib_dir, qfile):
    before = qfile.read_text(encoding="utf-8")
    cases = [
        {"kind": "nope", "lib": "liba", "q": "x"},
        {"kind": "seeds", "lib": "Lib A", "q": "x"},
        {"kind": "seeds", "lib": "liba", "q": "   "},
        {"kind": "seeds", "lib": "liba", "q": "x" * 501},
        {"kind": "seeds", "lib": "liba", "id": "gone", "q": "x"},
    ]
    for body in cases:
        out = panel.source_item_save(body)
        assert out["ok"] is False, body
    assert qfile.read_text(encoding="utf-8") == before  # 一条都没落盘
    assert panel.source_item_save(
        {"kind": "seeds", "lib": "liba", "q": "x" * 500})["ok"] is True


def test_item_save_requires_question_file(env, lib_dir):
    assert panel.source_item_save(
        {"kind": "seeds", "lib": "liba", "q": "x"}) == {
        "ok": False, "msg": "这个源还没有问题清单，先导入一次再编辑"}


# ---------------------------------------------------------------- 答案增改

def test_answer_save_adds_head_row_and_fields(env, lib_dir, qfile):
    out = panel.source_answer_save({
        "kind": "seeds", "lib": "liba", "id": "q1", "a": "  答案一  ",
        "persona_prompt": "人设", "style_system": "风格"})
    assert out["ok"] is True and out["msg"] == "已加答案"
    assert out["id"] == "q1" and out["aid"]
    rows = _read_jsonl(lib_dir / "answers" / "manual.jsonl")
    assert rows[0]["_head"] == 1 and rows[0]["teacher"] == "manual"
    assert rows[0]["adopted_from"] == "manual"
    body = rows[1]
    ph = hashlib.md5("人设".encode("utf-8")).hexdigest()[:12]
    sh = hashlib.md5("风格".encode("utf-8")).hexdigest()[:12]
    assert body["id"] == "q1" and body["q"] == "问题一" and body["a"] == "答案一"
    assert body["ph"] == ph and body["sh"] == sh
    assert body["edited"] == 1 and body["teacher"] == "manual"
    assert body["aid"] == out["aid"]
    assert body["q_hash"] == hashlib.md5("问题一".encode()).hexdigest()[:12]


def test_answer_save_appends_second_and_replaces_by_aid(env, lib_dir, qfile):
    first = panel.source_answer_save(
        {"kind": "seeds", "lib": "liba", "id": "q1", "a": "第一条", "book": "t.jsonl"})
    second = panel.source_answer_save(
        {"kind": "seeds", "lib": "liba", "id": "q1", "a": "第二条", "book": "t.jsonl"})
    assert first["aid"] != second["aid"]
    rows = _read_jsonl(lib_dir / "answers" / "t.jsonl")
    assert [r["a"] for r in rows if not r.get("_head")] == ["第一条", "第二条"]

    out = panel.source_answer_save({
        "kind": "seeds", "lib": "liba", "id": "q1", "a": "改第一条",
        "book": "t.jsonl", "aid": first["aid"]})
    assert out["ok"] is True and out["msg"] == "已改答案"
    assert out["aid"] == first["aid"]                  # 编号沿用，不新算
    rows = _read_jsonl(lib_dir / "answers" / "t.jsonl")
    entries = [r for r in rows if not r.get("_head")]
    assert [r["a"] for r in entries] == ["改第一条", "第二条"]
    assert entries[0]["aid"] == first["aid"]
    assert sum(1 for r in rows if r.get("_head")) == 1  # 头行没被重复插


def test_answer_save_book_path_is_basename_only(env, lib_dir, qfile):
    out = panel.source_answer_save({
        "kind": "seeds", "lib": "liba", "id": "q1", "a": "越界测试",
        "book": "../../evil.jsonl"})
    assert out["ok"] is True
    assert (lib_dir / "answers" / "evil.jsonl").is_file()
    assert not (env.root / "evil.jsonl").exists()


def test_answer_save_rejects_bad_input(env, lib_dir, qfile):
    cases = [
        {"kind": "nope", "lib": "liba", "id": "q1", "a": "x"},
        {"kind": "seeds", "lib": "liba", "id": "", "a": "x"},
        {"kind": "seeds", "lib": "liba", "id": "q1", "a": "  "},
        {"kind": "seeds", "lib": "liba", "id": "q1", "a": "x" * 2001},
        {"kind": "seeds", "lib": "liba", "id": "gone", "a": "x"},
    ]
    for body in cases:
        assert panel.source_answer_save(body)["ok"] is False, body
    assert not (lib_dir / "answers").exists() or not any(
        p.is_file() for p in (lib_dir / "answers").iterdir())


# ---------------------------------------------------------------- 答案本

def test_answer_book_ensure_creates_once(env, lib_dir):
    p = lib_dir / "answers" / "teacher-a.jsonl"
    got = panel.answer_book_ensure("seeds", "liba", "teacher-a.jsonl", "teacher:a")
    assert got == str(p)
    rows = _read_jsonl(p)
    assert rows[0]["_head"] == 1 and rows[0]["teacher"] == "teacher:a"
    assert rows[0]["created_at"]
    before = p.read_text(encoding="utf-8")
    assert panel.answer_book_ensure("seeds", "liba", "teacher-a.jsonl", "别的老师") == str(p)
    assert p.read_text(encoding="utf-8") == before     # 已存在不覆盖


def test_answer_book_ensure_no_dir_or_book(env, lib_dir):
    assert panel.answer_book_ensure("seeds", "Lib A", "t.jsonl", "t") == ""
    assert panel.answer_book_ensure("seeds", "liba", "", "t") == ""
    assert panel.answer_book_ensure("nope", "", "t.jsonl", "t") == ""


def test_book_delete_renames_to_bak(env, lib_dir, qfile):
    book = lib_dir / "answers" / "t.jsonl"
    _write_jsonl(book, [{"_head": 1, "teacher": "t"},
                        {"id": "q1", "a": "答一"}, {"id": "q2", "a": "答二"}])
    out = panel.source_book_delete(
        {"kind": "seeds", "lib": "liba", "book": "t.jsonl"})
    assert out["ok"] is True
    assert "2 条" in out["msg"]
    assert not book.exists()
    assert _read_jsonl(lib_dir / "answers" / "t.jsonl.bak")[0]["_head"] == 1
    # 再删一次 / 名字不合法 / 没这本书
    assert panel.source_book_delete(
        {"kind": "seeds", "lib": "liba", "book": "t.jsonl"})["msg"] == "这本答案本已经不在了"
    assert panel.source_book_delete(
        {"kind": "seeds", "lib": "liba", "book": "t"})["ok"] is False
    assert panel.source_book_delete(
        {"kind": "nope", "lib": "liba", "book": "t.jsonl"})["ok"] is False


def test_book_delete_rename_error_reports(env, lib_dir, monkeypatch):
    book = lib_dir / "answers" / "t.jsonl"
    _write_jsonl(book, [{"_head": 1}])

    def _boom(*a, **k):
        raise OSError("锁住了")

    monkeypatch.setattr(panel.os, "replace", _boom)
    out = panel.source_book_delete({"kind": "seeds", "lib": "liba", "book": "t.jsonl"})
    assert out["ok"] is False and "锁住了" in out["msg"]
    assert book.is_file()                              # 失败不伤原文件


# ---------------------------------------------------------------- 删除答案 / 条目

def test_answer_delete_only_first_match_and_keeps_question(env, lib_dir, qfile):
    _write_jsonl(lib_dir / "answers" / "t.jsonl", [
        {"_head": 1, "teacher": "t"},
        {"id": "q1", "a": "重复"},
        {"id": "q1", "a": "重复"},        # 同文同 aid：只删第一条
        {"id": "q2", "a": "留着"},
    ])
    aid = panel.source_answer_aid({"id": "q1", "a": "重复"})
    out = panel.source_answer_delete(
        {"kind": "seeds", "lib": "liba", "id": "q1", "aid": aid, "book": "t.jsonl"})
    assert out["ok"] is True
    entries = [r for r in _read_jsonl(lib_dir / "answers" / "t.jsonl") if not r.get("_head")]
    assert [(r["id"], r["a"]) for r in entries] == [("q1", "重复"), ("q2", "留着")]
    assert len(_read_jsonl(qfile)) == 2                # 问题没动


def test_answer_delete_searches_books_and_reports_missing(env, lib_dir, qfile, monkeypatch):
    _write_jsonl(lib_dir / "answers" / "a.jsonl", [{"_head": 1}, {"id": "q2", "a": "乙"}])
    _write_jsonl(lib_dir / "answers" / "b.jsonl", [{"_head": 1}, {"id": "q2", "a": "丙"}])
    aid = panel.source_answer_aid({"id": "q2", "a": "丙"})
    # 没有「最佳本」时（source_best_book 返回空）才逐本找
    monkeypatch.setattr(panel, "source_best_book", lambda kind, lib="": "")
    out = panel.source_answer_delete(
        {"kind": "seeds", "lib": "liba", "id": "q2", "aid": aid})
    assert out["ok"] is True
    assert [r["a"] for r in _read_jsonl(lib_dir / "answers" / "a.jsonl") if not r.get("_head")] == ["乙"]
    assert [r for r in _read_jsonl(lib_dir / "answers" / "b.jsonl") if not r.get("_head")] == []
    # 再删同一条 → 已经不在了；缺 id/aid 也拒绝
    assert panel.source_answer_delete(
        {"kind": "seeds", "lib": "liba", "id": "q2", "aid": aid})["ok"] is False
    assert panel.source_answer_delete(
        {"kind": "seeds", "lib": "liba", "id": "q2"})["ok"] is False


def test_item_delete_removes_questions_and_linked_answers(env, lib_dir, qfile):
    _write_jsonl(lib_dir / "answers" / "a.jsonl", [
        {"_head": 1}, {"id": "q1", "a": "一"}, {"id": "q2", "a": "二"}])
    _write_jsonl(lib_dir / "answers" / "b.jsonl", [
        {"_head": 1}, {"id": "q1", "a": "一"}, {"id": "q2", "a": "二"}])
    out = panel.source_item_delete({"kind": "seeds", "lib": "liba", "ids": ["q1", "q1"]})
    assert out["ok"] is True and out["msg"] == "已删 1 条"
    assert [r["id"] for r in _read_jsonl(qfile)] == ["q2"]
    for name in ("a.jsonl", "b.jsonl"):
        rows = _read_jsonl(lib_dir / "answers" / name)
        assert rows[0]["_head"] == 1
        assert [r["id"] for r in rows if not r.get("_head")] == ["q2"]


def test_item_delete_errors(env, lib_dir, qfile):
    assert panel.source_item_delete(
        {"kind": "seeds", "lib": "liba", "ids": ["gone"]}) == {
        "ok": False, "msg": "这几条已经不在了"}
    assert panel.source_item_delete(
        {"kind": "seeds", "lib": "liba", "ids": []})["ok"] is False
    assert panel.source_item_delete({"kind": "nope", "ids": ["q1"]})["ok"] is False
    assert panel.source_item_delete(
        {"kind": "seeds", "lib": "liba", "ids": ["q1"]})["ok"] is True


# ---------------------------------------------------------------- 合并 / 直播导入

def test_corpus_merge_questions_dedupes_and_writes(env):
    qp = env.corpus / "questions.jsonl"
    _write_jsonl(qp, [{"id": "old", "q": "已有 问题", "want": 1}])
    _write_jsonl(env.corpus / "daily.jsonl", [
        {"text": "已有问题", "ts": "t1", "conf": "c1"},      # 去空白后重复
        {"text": "新问题", "ts": "t2", "conf": "c2"},
        {"text": "   ", "ts": "t3", "conf": "c2"},
    ])
    out = panel.corpus_merge_questions()
    assert out["ok"] is True and out["msg"] == "并入 1 条"
    rows = _read_jsonl(qp)
    assert [r["q"] for r in rows] == ["已有 问题", "新问题"]
    assert rows[1] == {"id": _row_id(1, "新问题"), "q": "新问题",
                       "src": "c2", "at": "t2", "want": panel.SOURCE_WANT_DEFAULT}


def test_corpus_merge_questions_no_daily_or_nothing_new(env):
    _write_jsonl(env.corpus / "questions.jsonl", [{"id": "a", "q": "老问题"}])
    before = (env.corpus / "questions.jsonl").read_text(encoding="utf-8")
    out = panel.corpus_merge_questions()
    assert out["ok"] is True and out["msg"] == "没有新条目可并入"
    assert (env.corpus / "questions.jsonl").read_text(encoding="utf-8") == before


def test_corpus_merge_questions_missing_dir(env, monkeypatch):
    monkeypatch.setattr(panel, "CORPUS_DIR", "")
    assert panel.corpus_merge_questions() == {"ok": False, "msg": "这个源还没建目录"}


def test_source_import_live_human_only_and_idempotent(env):
    conf = env.chat / "conf1"
    conf.mkdir()
    (conf / "a.json").write_text(json.dumps([
        {"role": "human", "content": " 真人一句话 ", "timestamp": "2026-01-01T10:00:00"},
        {"role": "ai", "content": "模型回答"},
        {"role": "human", "content": "短"},
        {"role": "human", "content": ""},
    ], ensure_ascii=False), encoding="utf-8")
    (conf / "bad.json").write_text("{not json", encoding="utf-8")
    (conf / "list.txt").write_text("[]", encoding="utf-8")
    (conf / "obj.json").write_text("{}", encoding="utf-8")    # 非列表跳过
    (env.chat / "not_dir.txt").write_text("x", encoding="utf-8")

    out = panel.source_import_live()
    assert out["ok"] is True and "新收 1 条" in out["msg"]
    qp = env.live / panel.SOURCE_QFILE
    rows = _read_jsonl(qp)
    pid = hashlib.md5("conf1|a.json|0".encode("utf-8")).hexdigest()[:12]
    assert rows == [{"id": pid, "q": "真人一句话", "src": "conf1",
                     "at": "2026-01-01T10:00", "extra": "a.json",
                     "want": panel.SOURCE_WANT_DEFAULT}]
    # 再扫一次：编号已存在，不重复收
    out2 = panel.source_import_live()
    assert "新收 0 条" in out2["msg"]
    assert len(_read_jsonl(qp)) == 1


def test_source_import_live_missing_root(env, monkeypatch, tmp_path):
    missing = tmp_path / "nope"
    monkeypatch.setattr(panel, "CHAT_HIST_DIR", str(missing))
    out = panel.source_import_live()
    assert out["ok"] is False and str(missing) in out["msg"]


# ---------------------------------------------------------------- 动态替换点

def test_panel_path_resolver_is_replacement_point(env, lib_dir, qfile, monkeypatch):
    monkeypatch.setattr(panel, "source_dir", lambda kind, lib="": "")
    assert panel.source_item_save(
        {"kind": "seeds", "lib": "liba", "q": "x"})["ok"] is False
    assert panel.source_book_delete(
        {"kind": "seeds", "lib": "liba", "book": "t.jsonl"})["msg"] == "这个源还没建目录"
    assert panel.source_item_delete(
        {"kind": "seeds", "lib": "liba", "ids": ["q1"]})["ok"] is False
    assert panel.corpus_merge_questions()["msg"] == "这个源还没建目录"
    assert panel.answer_book_ensure("seeds", "liba", "t.jsonl", "t") == ""


def test_panel_io_and_summary_are_replacement_points(env, lib_dir, qfile, monkeypatch):
    writes = []
    monkeypatch.setattr(panel, "_source_write_jsonl",
                        lambda p, rows: writes.append((p, list(rows))))
    monkeypatch.setattr(panel, "source_summary", lambda: ["哨兵"])
    out = panel.source_item_save(
        {"kind": "seeds", "lib": "liba", "q": "注入问题", "want": 2})
    assert out["ok"] is True and out["sources"] == ["哨兵"]
    assert writes and writes[0][0] == str(qfile)
    assert writes[0][1][-1]["q"] == "注入问题"

    # 读取也走替换点：给一行别的 id，编辑必须命中它而不是磁盘内容
    monkeypatch.setattr(panel, "_answer_read_jsonl",
                        lambda p: [{"id": "z", "q": "旧", "want": 1}])
    out2 = panel.source_item_save(
        {"kind": "seeds", "lib": "liba", "id": "z", "q": "新", "want": 1})
    assert out2["ok"] is True
    assert writes[-1][1] == [{"id": "z", "q": "新", "want": 1}]


def test_panel_answer_dependencies_and_log_are_replacement_points(
        env, lib_dir, qfile, monkeypatch):
    logs = []
    monkeypatch.setattr(panel, "log", lambda text, tag="panel": logs.append((text, tag)))
    monkeypatch.setattr(panel, "answer_fingerprint",
                        lambda p, s: ("PH", "SH"))
    monkeypatch.setattr(panel, "answer_entry",
                        lambda qid, q, a, ph, sh: {"id": qid, "q": q, "a": a,
                                                   "ph": ph, "sh": sh, "edited": 0})
    out = panel.source_answer_save(
        {"kind": "seeds", "lib": "liba", "id": "q1", "a": "答", "book": "t.jsonl"})
    assert out["ok"] is True
    rows = _read_jsonl(lib_dir / "answers" / "t.jsonl")
    body = next(r for r in rows if not r.get("_head"))
    assert body["ph"] == "PH" and body["sh"] == "SH"
    assert body["edited"] == 1 and body["teacher"] == "manual"
    assert logs and logs[-1][1] == panel.SOURCE_TAG

    # book 探测与 aid 计算也走替换点
    monkeypatch.setattr(panel, "source_best_book", lambda kind, lib="": "best.jsonl")
    _write_jsonl(lib_dir / "answers" / "best.jsonl",
                 [{"_head": 1}, {"id": "q1", "a": "best答"}])
    monkeypatch.setattr(panel, "source_answer_aid", lambda row, idx=0: "FIXED")
    aid = panel.source_answer_aid({"id": "q1", "a": "best答"})
    assert aid == "FIXED"
    out2 = panel.source_answer_delete(
        {"kind": "seeds", "lib": "liba", "id": "q1", "aid": "FIXED"})
    assert out2["ok"] is True
    assert [r for r in _read_jsonl(lib_dir / "answers" / "best.jsonl")
            if not r.get("_head")] == []


# ---------------------------------------------------------------- 迁移后：服务隔离与直接注入

def test_mutation_service_never_imports_panel():
    import ast

    from open_llm_vtuber.console.services import source_mutation_service as ms
    tree = ast.parse(Path(ms.__file__).read_text(encoding="utf-8"))
    imported = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.append(node.module or "")
    assert not any(n == "panel" or n.startswith("panel.") or "panel_events" in n
                   for n in imported), imported
    assert "panel" not in ms.__dict__
    assert "panel_events" not in ms.__dict__


def test_mutation_service_file_stays_under_500_lines():
    from open_llm_vtuber.console.services import source_mutation_service as ms
    n = len(Path(ms.__file__).read_text(encoding="utf-8").splitlines())
    assert n < 500, f"{ms.__name__} 已 {n} 行"


def test_mutation_service_runs_with_injected_fakes(tmp_path):
    """不经 panel，直接把假目录 / 假写入交给服务也能跑。"""
    from open_llm_vtuber.console.services import source_mutation_service as ms

    base = tmp_path / "src"
    base.mkdir()
    qp = base / "questions.jsonl"
    qp.write_text(json.dumps({"id": "a", "q": "问", "want": 1},
                             ensure_ascii=False) + "\n", encoding="utf-8")
    calls = []

    def fake_write_jsonl(path, rows):
        calls.append((path, list(rows)))

    out = ms.source_item_save(
        {"kind": "seeds", "lib": "lib", "q": "新问", "want": 2},
        editable=("seeds",),
        qfile_path=lambda kind, lib: (str(qp), str(base)),
        read_jsonl=lambda p: _read_jsonl(Path(p)), write_jsonl=fake_write_jsonl,
        summary=lambda: ["假汇总"], row_id=_row_id,
        want_default=3, want_max=10, now=lambda: "2026-01-01 00:00",
        label={"seeds": "训练库"}, tag="train", log=lambda *a: None)
    assert out["ok"] is True and out["sources"] == ["假汇总"]
    assert calls[0][0] == str(qp)
    assert calls[0][1][-1]["q"] == "新问" and calls[0][1][-1]["at"] == "2026-01-01 00:00"

    out2 = ms.source_import_live(
        chat_hist_dir=str(base), live_dir=str(tmp_path / "live"),
        qfile="questions.jsonl", isdir=os.path.isdir, listdir=os.listdir,
        makedirs=os.makedirs, isfile=os.path.isfile, read_jsonl=lambda p: [],
        write_jsonl=fake_write_jsonl, summary=lambda: [], want_default=3,
        tag="train", log=lambda *a: None,
        open_file=open, loads=json.loads)
    assert out2["ok"] is True and "新收 0 条" in out2["msg"]


def test_write_jsonl_calls_makedirs_then_replace(tmp_path):
    from open_llm_vtuber.console.services import source_mutation_service as ms

    seen = []
    p = tmp_path / "d" / "x.jsonl"

    def fake_makedirs(path, exist_ok=False):
        seen.append(("makedirs", path, exist_ok))
        os.makedirs(path, exist_ok=exist_ok)

    def fake_replace(src, dst):
        seen.append(("replace", src, dst))
        Path(dst).write_text(Path(src).read_text(encoding="utf-8"), encoding="utf-8")

    ms.source_write_jsonl(str(p), [{"q": "x"}],
                          makedirs=fake_makedirs, replace=fake_replace,
                          open_file=open)
    assert seen[0][0] == "makedirs" and seen[0][2] is True
    assert seen[-1] == ("replace", str(p) + ".tmp", str(p))
    assert p.read_text(encoding="utf-8") == '{"q": "x"}\n'


def test_panel_wrappers_keep_public_signatures():
    """同名入口的参数表与迁移前一致（路由按位置/关键字调用，不能悄悄改）。"""
    import inspect

    expected = {
        "_source_write_jsonl": ["path", "rows"],
        "source_item_save": ["body"],
        "source_answer_save": ["body"],
        "answer_book_ensure": ["kind", "lib", "book", "teacher"],
        "source_book_delete": ["body"],
        "source_answer_delete": ["body"],
        "source_item_delete": ["body"],
        "corpus_merge_questions": [],
        "source_import_live": [],
    }
    for name, params in expected.items():
        sig = inspect.signature(getattr(panel, name))
        assert list(sig.parameters) == params, name


def test_book_delete_only_touches_answers_basename(env, lib_dir, qfile):
    """body.book 带路径也只按文件名在 answers/ 下找，不能跳出源目录。"""
    _write_jsonl(lib_dir / "answers" / "victim.jsonl",
                 [{"_head": 1}, {"id": "q1", "a": "答"}])
    out = panel.source_book_delete(
        {"kind": "seeds", "lib": "liba", "book": "../../victim.jsonl"})
    assert out["ok"] is True
    assert (lib_dir / "answers" / "victim.jsonl.bak").is_file()
    assert not (env.root / "victim.jsonl").exists()
    assert not (env.root / "victim.jsonl.bak").exists()

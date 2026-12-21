import json
import re

import pytest

from scripts import optimization_case as op


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(op, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(op, "CASE_DIR", op.LOG_DIR / "cases")
    return op


def call(capsys, *argv):
    capsys.readouterr()
    code = op.main(list(argv))
    return code, capsys.readouterr().out


def no_symptom(path):
    assert path.exists(), f"日志不存在: {path}"
    text = path.read_text(encoding="utf-8")
    assert "fake" not in text, "日志包含 fake"
    lines = text.splitlines()
    assert len(lines) == 2, f"日志应为两行，实际 {len(lines)} 行"


def test_new(env, capsys):
    code, out = call(capsys, "--new", "fake")
    assert code == 0
    data = json.loads(out)
    assert re.fullmatch(r"case_[0-9a-f]{32}", data["case_id"])
    assert data["run_id"]
    assert data["status"] == "awaiting_evidence"
    assert data["authorized"] is False
    assert (op.CASE_DIR / f"{data['case_id']}.json").is_file()
    no_symptom(op.LOG_DIR / f"{data['run_id']}.jsonl")


def test_show_same_case_new_run(env, capsys):
    code, out = call(capsys, "--new", "fake")
    assert code == 0
    first = json.loads(out)
    code, out = call(capsys, "--show", first["case_id"])
    assert code == 0
    second = json.loads(out)
    assert second["case_id"] == first["case_id"]
    assert second["run_id"] != first["run_id"]
    assert second["status"] == "awaiting_evidence"
    assert second["authorized"] is False
    no_symptom(op.LOG_DIR / f"{second['run_id']}.jsonl")


@pytest.mark.parametrize("bad", ["", "   ", "../x", "..\\x", "case_" + "a" * 32])
def test_show_bad_case(env, capsys, bad):
    assert op.main(["--show", bad]) == 2
    capsys.readouterr()


@pytest.mark.parametrize("bad", ["", "   "])
def test_new_blank(env, capsys, bad):
    assert op.main(["--new", bad]) == 2
    capsys.readouterr()


def test_corrupt_case_file(env, capsys):
    code, out = call(capsys, "--new", "fake")
    assert code == 0
    cid = json.loads(out)["case_id"]
    (op.CASE_DIR / f"{cid}.json").write_text("{broken", encoding="utf-8")
    assert op.main(["--show", cid]) == 2
    capsys.readouterr()


def test_log_dir_is_file(tmp_path, monkeypatch, capsys):
    log = tmp_path / "logs"
    log.write_text("x", encoding="utf-8")
    monkeypatch.setattr(op, "LOG_DIR", log)
    monkeypatch.setattr(op, "CASE_DIR", tmp_path / "cases")
    assert op.main(["--new", "fake"]) == 2
    capsys.readouterr()

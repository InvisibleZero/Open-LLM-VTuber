import json
from scripts import optimization_case as op
from scripts import optimization_link as link

FP = "fp"


def _env(tmp_path, monkeypatch):
    log, turns = tmp_path / "logs" / "optimization", tmp_path / "logs" / "turns"
    turns.mkdir(parents=True)
    monkeypatch.setattr(op, "LOG_DIR", log)
    monkeypatch.setattr(op, "CASE_DIR", log / "cases")
    monkeypatch.setattr(link, "_load_bundle", lambda *a, **k: ({}, FP))
    return turns


def _case(capsys):
    assert op.main(["--new", "demo"]) == 0
    return json.loads(capsys.readouterr().out)["case_id"]


def _turn(path, trace="t", bundle="b", fp=FP, text="reply"):
    rec = {
        "trace_id": trace,
        "prompt": {
            "bundle": {"bundle_id": bundle, "fingerprint": fp},
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "hi"},
            ],
        },
        "output": {"text": text},
    }
    path.write_text(json.dumps(rec) + "\n", encoding="utf-8")


def test_link_show_and_tamper(tmp_path, monkeypatch, capsys):
    turns = _env(tmp_path, monkeypatch)
    case, p = _case(capsys), turns / "x.jsonl"
    _turn(p)
    assert op.main(["--link", case, "--bundle", "b", "--trace", "t"]) == 0
    assert op.main(["--link", case, "--bundle", "b", "--trace", "t"]) == 0
    assert op.main(["--show", case]) == 0
    _turn(p, text="tampered")
    assert op.main(["--show", case]) == 2


def test_bad_fingerprint_blocked(tmp_path, monkeypatch, capsys):
    turns = _env(tmp_path, monkeypatch)
    case, p = _case(capsys), turns / "x.jsonl"
    _turn(p, fp="wrong")
    assert op.main(["--link", case, "--bundle", "b", "--trace", "t"]) != 0


def test_duplicate_trace_blocked(tmp_path, monkeypatch, capsys):
    turns = _env(tmp_path, monkeypatch)
    case, p = _case(capsys), turns / "x.jsonl"
    _turn(p)
    p.write_text(p.read_text(encoding="utf-8") * 2, encoding="utf-8")
    assert op.main(["--link", case, "--bundle", "b", "--trace", "t"]) != 0


def test_supplement_child_definition_passes_plan_source(tmp_path, monkeypatch, capsys):
    import io
    import json
    import sys
    from scripts.optimization_plan import optimization_plan_source

    turns = _env(tmp_path, monkeypatch)
    parent = _case(capsys)
    capsys.readouterr()

    _turn(turns / "a.jsonl", trace="t", bundle="b")
    op.main(["--link", parent, "--bundle", "b", "--trace", "t"])
    capsys.readouterr()

    monkeypatch.setattr(
        sys,
        "stdin",
        io.StringIO(
            json.dumps(
                {
                    "reviewer": "agent",
                    "relevance": "insufficient",
                    "rationale": "x",
                }
            )
        ),
    )
    op.main(["--define", parent])
    capsys.readouterr()

    _turn(turns / "b.jsonl", trace="u", bundle="b")
    op.main(["--supplement", parent, "--bundle", "b", "--trace", "u"])
    out_text = capsys.readouterr().out.strip()
    child = json.loads(out_text[out_text.find("{") :])["case_id"]
    assert child != parent
    assert op.main(["--supplement", parent, "--bundle", "b", "--trace", "u"]) == 0
    assert json.loads(capsys.readouterr().out)["case_id"] == child

    monkeypatch.setattr(
        sys,
        "stdin",
        io.StringIO(
            json.dumps(
                {
                    "reviewer": "agent",
                    "relevance": "related",
                    "rationale": "valid",
                    "observed": "observed",
                    "expected": "expected",
                    "positive": "positive",
                    "negative": "negative",
                    "metric": "metric",
                }
            )
        ),
    )
    op.main(["--define", child])
    capsys.readouterr()

    child_errors, _child_warnings = optimization_plan_source(
        {"source_case": child}, tmp_path
    )
    assert not child_errors
    parent_errors, _parent_warnings = optimization_plan_source(
        {"source_case": parent}, tmp_path
    )
    assert parent_errors

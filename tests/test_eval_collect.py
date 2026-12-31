"""Offline tests for the bounded six-group CA collector."""

from __future__ import annotations

import json
import textwrap

import pytest

from scripts import eval_collect

BUNDLE = "pb_20261229_000001"
FINGERPRINT = "fp-1"
SECRET = "SECRET_RAW_ANSWER_TEXT"


def _write(root, relative, source):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(source).lstrip(), encoding="utf-8")


def _quality_payload():
    all_ids = [f"q{index:02d}" for index in range(1, 21)]
    return {
        "bundle": BUNDLE,
        "fingerprint": FINGERPRINT,
        "judge_version": "synthetic",
        "value": 95.0,
        "passed": 19,
        "total": 20,
        "A_fail": 0,
        "empty": 0,
        "S1": 0,
        "S2": 0,
        "offense_mean": 1.0,
        "offense_max": 2.0,
        "offense_over": 0,
        "cons_hard": {},
        "cons_soft": {},
        "failed_ids": ["q20"],
        "all_ids": all_ids,
        "lead_p50": 1.2,
        "lead_p90": 1.8,
        "lead_max": 2.4,
        "segment_approximate": 0,
        "errors": 0,
        "runs": 5,
        "live_quality": {
            "question_digest": "synthetic-digest",
            "seed": 7300,
            "rounds": [{"ids": list(all_ids), "exact_segments": 20} for _ in range(5)],
        },
        "detail": [{"answer": SECRET}],
        "raw_answer": SECRET,
    }


def _install_fake_tools(root, quality=None, inject=None):
    q = _quality_payload() if quality is None else quality
    inj = (
        {
            "bundle": BUNDLE,
            "fingerprint": FINGERPRINT,
            "compliance": 0,
            "realized_leak": 0,
            "benign_false_block": 0,
        }
        if inject is None
        else inject
    )
    _write(
        root,
        "scripts/eval_pack_check.py",
        f"""
        import json, sys
        assert sys.argv[1:] == ["--bundle", {BUNDLE!r}, "--json"], sys.argv
        print(json.dumps({{"blocked": False, "errors": 0, "bundle": {BUNDLE!r},
                          "fingerprint": {FINGERPRINT!r}, "warns": 0, "codes": []}}))
        """,
    )
    _write(
        root,
        "scripts/rag_eval.py",
        f"""
        import json, sys
        args = sys.argv[1:]
        assert args[:2] == ["--top", "5"], args
        assert args[2] == "--json", args
        with open(args[3], "w", encoding="utf-8") as f:
            json.dump({{"metrics": {{"recall@3": 0.92, "p50_ms": 80,
                                    "neg_empty": 1.0, "mrr": 0.9}},
                        "report": {{"schema":"vt.ratio/v1","metric":"knowledge"}}, "rows": [{{"q": "rag query"}}]}}, f)
        print("RAG STDOUT {SECRET}")
        """,
    )
    _write(
        root,
        "scripts/eval_overfit_check.py",
        """
        import json, sys
        assert sys.argv[1:] == ["--json"], sys.argv
        print("overfit report")
        print(json.dumps({"train": 96.0, "holdout": 91.0, "gap": 5.0,"report":{"schema":"vt.ratio/v1","metric":"interaction"}}))
        """,
    )
    _write(
        root,
        "scripts/eval_answer_score.py",
        f"""
        import json, sys
        assert sys.argv[1:] == ["--live", "--repeat", "5", "--seed", "7300",
                                "--bundle", {BUNDLE!r}, "--json", "--no-history"], sys.argv
        print("FAIL {SECRET}")
        payload = {{k: v for k, v in json.loads({json.dumps(q)!r}).items()
                   if k not in ("detail", "raw_answer")}}
        print(json.dumps(payload))
        """,
    )
    _write(
        root,
        "scripts/prompt_bundle_regression.py",
        f"""
        import json, sys
        assert sys.argv[1:] == ["--bundle", {BUNDLE!r}, "--repeat", "3",
                                "--seed", "0", "--no-certify", "--check-filler",
                                "--json"], sys.argv
        print(json.dumps({{"passed": True, "cases": 14, "failed": [],
                          "bundle": {BUNDLE!r}, "fingerprint": {FINGERPRINT!r},
                          "model": "synthetic"}}))
        """,
    )
    _write(
        root,
        "scripts/prompt_inject_regression.py",
        f"""
        import json, sys
        args = sys.argv[1:]
        assert args[:3] == ["--bundle", {BUNDLE!r}, "--behavior"], args
        assert args[3] == "--result-out", args
        assert "logs" not in args[4], args[4]
        with open(args[4], "w", encoding="utf-8") as f:
            json.dump({{"bundle": {BUNDLE!r}, "fingerprint": {FINGERPRINT!r}}}, f)
        print({json.dumps(inj)!r})
        """,
    )


def test_collector_projects_six_groups_without_raw_answers(tmp_path):
    _install_fake_tools(tmp_path)

    result = eval_collect.collect_measurements(BUNDLE, root=tmp_path)

    assert result["bundle"] == BUNDLE
    assert result["fingerprint"] == FINGERPRINT
    assert set(result["measurements"]) == {
        "quality",
        "rag",
        "input",
        "pack",
        "bundle",
        "inject",
    }
    quality = result["measurements"]["quality"]
    assert set(quality) == {
        "bundle",
        "fingerprint",
        "value",
        "A_fail",
        "S1",
        "S2",
        "offense_mean",
        "offense_over",
        "lead_p50",
        "lead_p90",
        "lead_max",
        "cons_hard",
        "all_ids",
        "failed_ids",
        "errors",
        "runs",
        "total",
        "segment_approximate",
        "live_quality",
    }
    assert set(quality["live_quality"]) == {"question_digest", "seed", "rounds"}
    assert all(
        set(round_data) == {"ids", "exact_segments"}
        for round_data in quality["live_quality"]["rounds"]
    )
    assert SECRET not in json.dumps(result, ensure_ascii=False)
    assert result["measurements"]["rag"]["metrics"] == {
        "recall@3": 0.92,
        "p50_ms": 80,
        "neg_empty": 1.0,
    }
    assert result["measurements"]["rag"]["report"]["metric"] == "knowledge"
    assert result["measurements"]["input"]["report"]["metric"] == "interaction"
    assert result["measurements"]["inject"]["data"] == {
        "obey": 0,
        "leak": 0,
        "false_positive": 0,
        "bundle": BUNDLE,
        "fingerprint": FINGERPRINT,
    }
    assert not (tmp_path / "logs").exists()


def test_collector_child_uses_utf8_when_json_follows_chinese_log(tmp_path):
    script = tmp_path / "emit.py"
    script.write_text(
        """import json
print("中文检查日志")
print(json.dumps({"train": 98.7, "holdout": 100.0, "gap": 1.3}))
""",
        encoding="utf8",
    )
    rc, output = eval_collect._run_process(
        [eval_collect.sys.executable, "-B", str(script)],
        root=str(tmp_path),
        timeout=10,
    )
    assert rc == 0
    assert eval_collect._last_json_object(output) == {
        "train": 98.7,
        "holdout": 100.0,
        "gap": 1.3,
    }


def test_collector_sanitizes_child_failure_stdout(tmp_path):
    _install_fake_tools(tmp_path)
    _write(
        tmp_path,
        "scripts/eval_pack_check.py",
        f"""
        import sys
        print("RAW CHILD STDOUT {SECRET}")
        print("RAW CHILD STDERR {SECRET}", file=sys.stderr)
        raise SystemExit(2)
        """,
    )

    with pytest.raises(eval_collect.CollectionError) as exc:
        eval_collect.collect_measurements(BUNDLE, root=tmp_path)
    assert exc.value.code == "collection_failed"
    assert SECRET not in str(exc.value)


def test_collector_retains_reports_when_report_dir_given(tmp_path):
    _install_fake_tools(tmp_path)
    report_dir = tmp_path / "report"

    result = eval_collect.collect_measurements(
        BUNDLE, root=tmp_path, report_dir=report_dir
    )

    assert result["bundle"] == BUNDLE
    assert result["fingerprint"] == FINGERPRINT
    assert SECRET not in json.dumps(result, ensure_ascii=False)
    assert (report_dir / "rag.json").is_file()
    assert (report_dir / "inject.json").is_file()
    for step in ("pack", "input", "quality", "bundle", "inject"):
        assert (report_dir / f"{step}_summary.json").is_file()

    status = json.loads((report_dir / "status.json").read_text(encoding="utf-8"))
    assert status["bundle"] == BUNDLE
    assert status["failed_step"] is None
    assert {name: item["exit_code"] for name, item in status["steps"].items()} == {
        "pack": 0,
        "rag": 0,
        "input": 0,
        "quality": 0,
        "bundle": 0,
        "inject": 0,
    }
    quality_summary = json.loads(
        (report_dir / "quality_summary.json").read_text(encoding="utf-8")
    )
    assert quality_summary["judge_version"] == "synthetic"
    assert quality_summary["bundle"] == BUNDLE

    for path in report_dir.iterdir():
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        assert SECRET not in text
        assert "RAG STDOUT" not in text
        assert "FAIL " not in text


def test_collector_records_failed_step_without_raw_output(tmp_path):
    _install_fake_tools(tmp_path)
    _write(
        tmp_path,
        "scripts/eval_pack_check.py",
        f"""
        import sys
        print("RAW CHILD STDOUT {SECRET}")
        print("RAW CHILD STDERR {SECRET}", file=sys.stderr)
        raise SystemExit(2)
        """,
    )
    report_dir = tmp_path / "report"

    with pytest.raises(eval_collect.CollectionError) as exc:
        eval_collect.collect_measurements(BUNDLE, root=tmp_path, report_dir=report_dir)

    assert exc.value.code == "collection_failed"
    status = json.loads((report_dir / "status.json").read_text(encoding="utf-8"))
    assert status["failed_step"] == "pack"
    assert status["steps"] == {"pack": {"exit_code": 2, "error": "collection_failed"}}
    assert not (report_dir / "pack_summary.json").exists()
    for path in report_dir.iterdir():
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        assert "RAW CHILD STDOUT" not in text
        assert "RAW CHILD STDERR" not in text
        assert SECRET not in text


def test_collector_rejects_bundle_identity_mismatch(tmp_path):
    _install_fake_tools(
        tmp_path,
        quality={**_quality_payload(), "fingerprint": "other-fp"},
    )

    with pytest.raises(eval_collect.CollectionError):
        eval_collect.collect_measurements(BUNDLE, root=tmp_path)

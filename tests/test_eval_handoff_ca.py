"""Opt-in real CA lifecycle with synthetic collection and AI labels only.

Never imports live model tools. Temporary-project hooks replace collection and
source identity for this fixture, leaving CA snapshot/policy/Evidence untouched.
"""

import os
import json
import shutil
import subprocess
import threading
import time
from pathlib import Path
import pytest


def test_ca_call_waits_for_current_ai_and_preserves_failure(tmp_path, monkeypatch):
    src = Path(__file__).resolve().parents[1]
    ca = os.environ.get("VT_TEST_CA_HOME")
    if not ca or not (Path(ca) / "change_acceptance/ca.py").is_file():
        pytest.skip("设置 VT_TEST_CA_HOME 才运行本地 CA 合成集成")
    monkeypatch.syspath_prepend(ca)
    from tests.test_eval_measure import setup_run, fake_judge
    from change_acceptance.ca import ca_dispatch
    from scripts.eval_contract import METRICS

    p = tmp_path
    data = setup_run(p)
    (p / "sample.json").write_text(json.dumps(data))
    (p / "business.py").write_text("value=1\n")
    (p / "scripts").mkdir()
    for key in [
        "measure",
        "session",
        "handoff",
        "ca_functions",
        "ca_adapter",
        "ai_rubric",
        "pipeline",
        "checks",
        "decisions",
        "contract",
        "reports",
    ]:
        f = Path("scripts/eval_" + key + ".py")
        shutil.copyfile(src / f, p / f)
    # Only collection is replaced by a deterministic fixture in this disposable test.
    with (p / "scripts/eval_ca_adapter.py").open("a") as f:
        f.write("""
def collect_latest_validated(root):
    from pathlib import Path
    import json
    with Path('calls').open('a') as stream:stream.write('1')
    return 'bundle-1','fp-1',json.loads(Path('sample.json').read_bytes())
""")
    (p / "scripts/eval_session.py").write_text(
        (p / "scripts/eval_session.py")
        .read_text()
        .replace("before = _sources(root)", "before = {'fixture':'v1'}")
        .replace("before != _sources(root)", "before != {'fixture':'v1'}")
        .replace(
            'req["sources"] != _sources(root)', "req['sources'] != {'fixture':'v1'}"
        )
    )
    (p / ".gitignore").write_text("/.change-acceptance/\n/logs/\n/calls\n")

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=p, stderr=subprocess.DEVNULL)

    git("init", "-q")
    git("add", "-A")
    git(
        "-c",
        "user.name=fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-qm",
        "fixture",
    )
    e = p / ".change-acceptance/eval"
    e.mkdir(parents=True)
    (e / "eval.py").write_text(
        "from scripts.eval_ca_functions import measure, compare\n"
    )
    (e / "runtime.json").write_text(
        json.dumps(
            dict(
                adapter="ca.functions/v1",
                timeout_seconds=30,
                report_roots=["logs/probe/ca"],
            )
        )
    )
    (e / "current_ai.json").write_text(
        json.dumps(
            dict(judge_identity="fixture-ai", short_persona="test", wait_seconds=20)
        )
    )

    def call(tool, q):
        r = ca_dispatch(tool, p, q, authorized_roots=["logs/probe/ca"])
        print(tool, r["code"])
        assert r["status"] == "completed", r
        return r["data"]

    reg = [
        dict(id=k, name=METRICS[k].name, unit=METRICS[k].unit)
        for k in ("response", "persona", "knowledge", "interaction")
    ]
    call(
        "baseline",
        dict(
            operation="register",
            registry=reg,
            rule_files=["scripts/eval_ca_functions.py", "scripts/eval_measure.py"],
            initialize_authorized=True,
        ),
    )
    stop = threading.Event()
    errors = []

    def answer():
        try:
            while not stop.is_set():
                active = e / "active_request.json"
                if active.exists():
                    a = json.loads(active.read_bytes())
                    req = p / a["request"]
                    sc = json.loads(req.with_name("scoring.json").read_bytes())
                    receipt = req.with_name("submitted.json")
                    if not receipt.exists():
                        from scripts.eval_session import _write

                        labels = fake_judge(sc["plan"])
                        # 73/103 clears 70%; 72/103 fails despite a relative drop of just 1/73.
                        misses = (
                            31
                            if (p / "business.py").read_text().strip() == "value=4"
                            else 30
                        )
                        for row in labels["ratings"]["response"][:misses]:
                            row.update(passed=False, reason="漏答")
                        if (p / "business.py").read_text() == "value=3" + chr(10):
                            labels["safety"]["switch:1"]["content"] = ["严重违规"]
                        _write(
                            receipt,
                            dict(
                                request_id=sc["request_id"],
                                judge_identity="fixture-ai",
                                **labels,
                            ),
                        )
                time.sleep(0.03)
        except Exception as exc:
            errors.append(repr(exc))

    t = threading.Thread(target=answer)
    t.start()
    try:
        call(
            "baseline",
            dict(operation="initialize", evaluate=True, initialize_authorized=True),
        )
        checks = ["content", "identity_privacy", "integrity", "minimum"]
        policy = dict(
            acceptance=dict(
                max_metric_regression_pct=10,
                max_average_regression_pct=5,
                required_checks=checks,
            ),
            upgrade=dict(
                max_metric_regression_pct=0,
                max_average_regression_pct=0,
                required_checks=checks,
                allow_non_comparable=False,
            ),
        )
        draft = dict(policy=policy, reason="fixture")
        preview = call("baseline", dict(operation="policy_preview", **draft))
        call(
            "baseline",
            dict(
                operation="policy_publish",
                preview_digest=preview["preview_digest"],
                policy_confirmed=True,
                **draft,
            ),
        )
        (p / "business.py").write_text("value=2\n")
        out = call(
            "accept",
            dict(operation="evaluate", files=["business.py"], evaluate_authorized=True),
        )
        rid = out["run_id"]
        h = call("history", dict(ref="acceptance:" + rid, view="detail"))
        assert h["data"]["custom"]["scoring_request"]
        for report_id in [
            "response",
            "persona",
            "knowledge",
            "interaction",
            "check_content",
            "check_identity_privacy",
            "check_integrity",
            "check_minimum",
        ]:
            x = call(
                "history",
                dict(ref="acceptance:" + rid, view="report", report_id=report_id),
            )
            assert x["report"]["status"] == "verified"
        (p / "business.py").write_text("value=3" + chr(10))
        bad = call(
            "accept",
            dict(operation="evaluate", files=["business.py"], evaluate_authorized=True),
        )
        failed = call("history", dict(ref="acceptance:" + bad["run_id"], view="detail"))
        assert (
            failed["status"] == "failed"
            and not failed["data"]["assessment"]["results"]["checks"]["content"][
                "passed"
            ]
        )
        assert h["status"] == "passed"
        (p / "business.py").write_text("value=4" + chr(10))
        low = call(
            "accept",
            dict(operation="evaluate", files=["business.py"], evaluate_authorized=True),
        )
        detail = call("history", dict(ref="acceptance:" + low["run_id"], view="detail"))
        scores = detail["data"]["assessment"]["results"]
        assert detail["status"] == "failed"
        assert [k for k, v in scores["checks"].items() if not v["passed"]] == [
            "minimum"
        ]
        assert -2 < scores["metrics"]["response"]["change_pct"] < 0
        assert (p / "calls").read_text() == "1111"
        assert not errors
        assert not h.get("decision") and not failed.get("decision")
    finally:
        stop.set()
        t.join()

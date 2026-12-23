import io
import json
import runpy
import sys

from scripts import optimization_case as case


def _run_case(argv, monkeypatch, capsys, stdin_text=None):
    if stdin_text is not None:
        monkeypatch.setattr(sys, "stdin", io.StringIO(stdin_text))
    try:
        returned = case.main(argv)
        rc = 0 if returned is None else returned
    except SystemExit as exc:
        if exc.code is None:
            rc = 0
        elif isinstance(exc.code, int):
            rc = exc.code
        else:
            rc = 1
    return rc, capsys.readouterr().out


def _json(stdout):
    return json.loads(stdout)


def test_cross_case(tmp_path, monkeypatch, capsys):
    runpy.run_path("tests/test_first_loop.py")["test_first_loop"](
        tmp_path, monkeypatch, capsys
    )

    plans = list(tmp_path.rglob("*.plan.json"))
    assert len(plans) == 1
    plan_path = plans[0]
    plan_bytes = plan_path.read_bytes()
    plan = json.loads(plan_bytes)
    bundle_id = plan["design"]["bundle_id"]
    run_id_a = plan_path.name[:32]
    capsys.readouterr()

    rc, out = _run_case(["--new", "second"], monkeypatch, capsys)
    assert rc == 0, out
    bid = _json(out)["case_id"]

    rc, out = _run_case(
        ["--link", bid, "--bundle", bundle_id, "--trace", "t1"],
        monkeypatch,
        capsys,
    )
    assert rc == 0, out

    review = dict(
        reviewer="agent",
        relevance="related",
        rationale="ok",
        observed="blue",
        expected="blue",
        positive="blue",
        negative="red",
        metric="exact_match",
    )
    rc, out = _run_case(["--define", bid], monkeypatch, capsys, json.dumps(review))
    assert rc == 0, out

    def show(*extra):
        rc, stdout = _run_case(["--show", bid, *extra], monkeypatch, capsys)
        assert rc == 0, stdout
        return _json(stdout)

    base = show()
    assert base["history"]["items"] == []
    assert base["experiments"] == []
    assert base["authorized"] is False

    payload = show(
        "--feature",
        "question.wording",
        "--feature",
        "question.wording",
    )
    items = payload["history"]["items"]
    hits = [item for item in items if item.get("run_id") == run_id_a]
    assert len(hits) == 1
    hit = hits[0]
    assert hit.get("same_case", payload.get("same_case")) is False
    assert hit.get("status", payload.get("status")) == "refute"
    features = hit.get("features", payload.get("features"))
    assert features["question.wording"] == "direct"
    assert payload["experiments"] == []
    assert payload["authorized"] is False

    miss = show("--feature", "memory.retrieval")
    assert miss["history"]["items"] == []

    unknown = show("--feature", "unknown.feature")
    assert "unknown.feature" in unknown["history"]["unknown_features"]

    rc, _ = _run_case(["--show", bid, "--feature"], monkeypatch, capsys)
    assert rc != 0
    assert plan_path.read_bytes() == plan_bytes

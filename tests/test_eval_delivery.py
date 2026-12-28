import json
import runpy

from scripts import eval_store, optimization_case


def test_eval_delivery(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("CHANGE_ACCEPTANCE_HOME", raising=False)
    runpy.run_path("tests/test_first_loop.py")["test_first_loop"](
        tmp_path, monkeypatch, capsys
    )

    plan_paths = list(tmp_path.rglob("*.plan.json"))
    assert len(plan_paths) == 1
    plan_path = plan_paths[0]
    plan_bytes = plan_path.read_bytes()
    plan = json.loads(plan_bytes)
    rid = plan_path.name[:32]
    source_case = plan["source_case"]

    capsys.readouterr()
    optimization_case.main(["--show", source_case])
    item = json.loads(capsys.readouterr().out)["history"]["items"][0]
    assert item["eval"]["status"] == "missing"

    _, baseline, report = runpy.run_path("tests/test_eval_receipt.py")["_case"]()
    design = plan["design"]

    report["bundle"] = design["bundle_id"]
    identity = report["bundle_identity"]
    identity["bundle"] = design["bundle_id"]
    identity["fingerprint"] = design["fingerprint"]
    identity["model"] = design["model"]

    for step in report["steps"]:
        if step["id"] not in ("pack", "quality", "bundle", "inject"):
            continue
        data = step["data"]
        data["bundle"] = design["bundle_id"]
        data["fingerprint"] = design["fingerprint"]
        data["model"] = design["model"]

    baseline_bytes = json.dumps(baseline).encode("utf-8")
    report_bytes = json.dumps(report).encode("utf-8")

    calls = []

    def evaluate(plan_arg, baseline_arg):
        calls.append((plan_arg, baseline_arg))
        return report_bytes

    eval_store.record(tmp_path, rid, baseline_bytes, evaluate)

    assert calls == [(plan_bytes, baseline_bytes)]

    record_dir = tmp_path / "logs" / "optimization" / "eval_records" / rid
    assert {path.name for path in record_dir.iterdir()} == {
        "receipt.json",
        "baseline.json",
        "report.json",
    }

    capsys.readouterr()
    optimization_case.main(["--show", source_case])
    item = json.loads(capsys.readouterr().out)["history"]["items"][0]
    assert item["status"] == "refute"
    assert item["eval"]["gate"] == "passed"
    assert item["eval"]["summary_status"] == "unavailable"
    assert item["eval"]["metrics"]["pass_rate"]["value"] == 85

    (record_dir / "report.json").write_bytes(report_bytes + b" ")

    capsys.readouterr()
    optimization_case.main(["--show", source_case])
    item = json.loads(capsys.readouterr().out)["history"]["items"][0]
    assert item["eval"]["status"] == "unverified"
    assert item["status"] == "refute"

import json
import runpy

import scripts.eval_receipt
from scripts.eval_history import enrich


def test_eval_history_enrich(tmp_path, monkeypatch):
    monkeypatch.delenv("CHANGE_ACCEPTANCE_HOME", raising=False)
    d = runpy.run_path("tests/test_eval_receipt.py")
    plan, base, report = d["_encoded"](d["_case"]())

    receipt_path = tmp_path / "r.json"
    scripts.eval_receipt.capture(
        "x", plan, base, lambda p, b: report, receipt_path
    )
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))

    node = {
        "authorized": False,
        "history": {
            "items": [{"run_id": "x", "status": "refute"}]
        },
    }

    ok = enrich(node, lambda run_id: (receipt, plan, base, report))
    ok_item = ok["history"]["items"][0]
    assert ok_item["status"] == "refute"
    assert ok_item["eval"]["gate"] == "passed"
    assert ok_item["eval"]["metrics"]["pass_rate"]["baseline"] == 90

    missing = enrich(node, lambda run_id: None)
    assert missing["history"]["items"][0]["eval"]["status"] == "missing"

    tampered = enrich(
        node,
        lambda run_id: (receipt, plan, base, report + b" "),
    )
    assert tampered["history"]["items"][0]["eval"] == {"status": "unverified"}
    assert ok_item["eval"]["summary_status"] == "unavailable"
    assert ok_item["eval"]["metrics"]["pass_rate"]["value"] == 85
    assert ok["authorized"] is False
    assert "eval" not in node["history"]["items"][0]

    print("SAMPLE " + json.dumps(ok))

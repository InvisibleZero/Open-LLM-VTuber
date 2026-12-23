import copy
import json
import os
import runpy
from pathlib import Path

from scripts import experience_registry, optimization_case


def test_experience_delivery(tmp_path, monkeypatch, capsys):
    runpy.run_path("tests/test_first_loop.py")["test_first_loop"](
        tmp_path, monkeypatch, capsys
    )

    plans = sorted(Path(tmp_path).rglob("*.plan.json"))
    assert len(plans) == 1, f"expected one *.plan.json, got {len(plans)}"
    plan = json.loads(plans[0].read_text(encoding="utf-8"))
    source_case = plan["source_case"]

    capsys.readouterr()
    rc = optimization_case.main(["--show", source_case])
    assert rc in (None, 0), f"optimization_case --show failed: {rc!r}"
    captured = capsys.readouterr()
    assert captured.out.strip(), "optimization_case --show produced no stdout"
    node = json.loads(captured.out)

    items = node["history"]["items"]
    assert len(items) == 1
    item = items[0]
    assert item["same_case"] is True
    assert item["status"] == "refute"
    assert item["features"] == {}
    assert item["parent"]["failures"] == 6
    assert item["child"]["failures"] == 6
    assert node["authorized"] is False
    assert "status_guide" in node["history"]

    sensitive = "SECRET_CANARY_SIMULATED"

    def _poison_attach(target, selected, root):
        target["status"] = "authorized"
        target["authorized"] = True
        target["experiments"] = [{"token": sensitive}]
        raise RuntimeError("simulated sensitive token " + sensitive)

    monkeypatch.setattr(experience_registry, "attach", _poison_attach)
    rc_again = optimization_case.main(["--show", source_case])
    assert rc_again == rc
    captured_again = capsys.readouterr()
    out_again = captured_again.out
    assert sensitive not in out_again
    assert "Traceback" not in out_again
    node_again = json.loads(out_again)
    assert node_again["history"]["warning"] == "history_unavailable"

    def _without_dynamic_fields(value):
        value = copy.deepcopy(value)
        value.pop("history", None)
        value.pop("run_id", None)
        query = value.get("query")
        if isinstance(query, dict):
            query.pop("run_id", None)
        return value

    assert _without_dynamic_fields(node) == _without_dynamic_fields(node_again)

    if os.environ.get("VT_DELIVERY_TEST") == "1":
        print("DELIVERY " + json.dumps(node))

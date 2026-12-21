import json
import shutil
import uuid

from scripts import optimization_case as case
from test_first_loop import test_first_loop as _prepare


def _show(cid, capsys):
    capsys.readouterr()
    rc = case.main(["--show", cid])
    assert rc in (0, None)
    out = capsys.readouterr().out
    idx = out.find("{")
    data, _ = json.JSONDecoder().raw_decode(out[idx:] if idx >= 0 else out)
    exps = data["experiments"]
    assert isinstance(exps, list) and exps
    return exps


def _summary(exps):
    keys = ("id", "status", "completed_rounds", "rerun_allowed")
    return [{k: e[k] for k in keys if k in e} for e in exps]


def _setup(tmp_path, monkeypatch, capsys):
    _prepare(tmp_path, monkeypatch, capsys)
    assert case.LOG_DIR == tmp_path / "logs" / "optimization"
    plans = list(case.LOG_DIR.glob("*.plan.json"))
    assert len(plans) == 1
    plan_path = plans[0]
    exp_id = plan_path.name[: -len(".plan.json")]
    assert len(exp_id) == 32 and all(c in "0123456789abcdef" for c in exp_id)
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    assert "source_case" in plan
    return plan_path, exp_id, plan["source_case"]


def test_interruption_marks_second_blocked(tmp_path, monkeypatch, capsys):
    plan_path, exp_id, cid = _setup(tmp_path, monkeypatch, capsys)
    exps = _show(cid, capsys)
    assert len(exps) == 1
    assert exps[0]["status"] == "refute"
    print("before:", _summary(exps))

    new_id = uuid.uuid4().hex
    shutil.copyfile(plan_path, case.LOG_DIR / f"{new_id}.plan.json")

    log = case.LOG_DIR / f"{exp_id}.jsonl"
    log_lines = log.read_text(encoding="utf-8").splitlines()
    assert len(log_lines) == 5
    (case.LOG_DIR / f"{new_id}.jsonl").write_text(
        "\n".join(line.replace(exp_id, new_id) for line in log_lines[:3]) + "\n",
        encoding="utf-8",
    )

    turns = tmp_path / "logs" / "turns" / f"offline_{exp_id}.jsonl"
    turn_lines = turns.read_text(encoding="utf-8").splitlines()
    assert len(turn_lines) == 16
    (tmp_path / "logs" / "turns" / f"offline_{new_id}.jsonl").write_text(
        "\n".join(line.replace(exp_id, new_id) for line in turn_lines[:8]) + "\n",
        encoding="utf-8",
    )

    exps = _show(cid, capsys)
    print("after:", _summary(exps))
    assert len(exps) == 2
    by_run_id = {exp["run_id"]: exp for exp in exps}
    old_exp = by_run_id[exp_id]
    new_exp = by_run_id[new_id]
    assert old_exp["status"] == "refute"
    assert new_exp["status"] == "blocked"
    assert new_exp["completed_rounds"] == 8
    assert new_exp["rerun_allowed"] is False


def test_interruption_without_labels_awaiting_review(tmp_path, monkeypatch, capsys):
    _, _, cid = _setup(tmp_path, monkeypatch, capsys)
    labels = sorted(
        {p for pat in (".labels.json", "*.labels.json") for p in tmp_path.rglob(pat)}
    )
    assert labels, "临时 labels 文件不存在"
    for path in labels:
        path.unlink()
    exps = _show(cid, capsys)
    print("labels:", _summary(exps))
    assert len(exps) == 1
    assert exps[0]["status"] == "awaiting_review"

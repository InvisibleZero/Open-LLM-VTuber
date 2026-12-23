import inspect
import json
from pathlib import Path

from scripts import optimization_case
from scripts.experience_view import view

try:
    from tests.test_first_loop import test_first_loop as exercise
except Exception:
    import runpy

    path = Path(__file__).resolve().parent / "test_first_loop.py"
    if not path.exists():
        path = Path.cwd() / "tests" / "test_first_loop.py"
    exercise = runpy.run_path(str(path))["test_first_loop"]


def _run_exercise(exercise, tmp_path, monkeypatch, capsys):
    available = {"tmp_path": tmp_path, "monkeypatch": monkeypatch, "capsys": capsys}
    params = inspect.signature(exercise).parameters
    return exercise(*(available[name] for name in params if name in available))


def test_experience_view_against_first_loop(tmp_path, monkeypatch, capsys):
    _run_exercise(exercise, tmp_path, monkeypatch, capsys)
    plans = list(tmp_path.rglob("*.plan.json"))
    assert len(plans) == 1
    plan = plans[0]
    data = json.loads(plan.read_text(encoding="utf-8"))
    source_case = data["source_case"]
    root = plan.parents[2]
    run_id = plan.name[:32]

    capsys.readouterr()
    optimization_case.main(["--show", str(source_case)])
    captured = capsys.readouterr()
    node = json.loads(captured.out)

    feature = "integration_feature"
    result = view(
        node,
        [feature],
        {feature: {"question_wording": "direct"}},
        root,
    )
    item = next(
        item for item in result["history"]["items"] if item["run_id"] == run_id
    )
    assert item["status"] == "refute"
    assert item["same_case"] is True

    capsys.readouterr()
    print(json.dumps(result["history"], ensure_ascii=False, indent=2))

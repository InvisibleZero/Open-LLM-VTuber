"""Read-only diagnostic wording view over optimization plans."""

import json
import re
from pathlib import Path

from scripts.optimization_review import optimization_review_run

_PLAN = re.compile(r"^[0-9a-f]{32}\.plan\.json$")
_VARIABLE = "question_wording"
_MODES = {"direct", "context"}


def _project(value):
    if type(value) is not dict:
        return None
    failures = value.get("failures")
    qualified = value.get("case3_qualified")
    if type(failures) is not int or type(qualified) is not int:
        return None
    if not (0 <= failures <= 6) or not (0 <= qualified <= 2):
        return None
    return {"failures": failures, "case3_qualified": qualified}


def _checked_review(root, run_id):
    rev = optimization_review_run(root, run_id)
    if not isinstance(rev, dict) or rev.get("run_id") != run_id:
        return None
    if (
        rev.get("kind") != "diagnostic"
        or rev.get("status") not in {"support", "refute"}
    ):
        return None
    parent = _project(rev.get("parent"))
    child = _project(rev.get("child"))
    if parent is None or child is None:
        return None
    warnings = rev.get("warnings", [])
    blocked = isinstance(warnings, list) and "regression_status_blocked" in warnings
    return {
        "status": rev["status"],
        "parent": parent,
        "child": child,
        "regression_status_blocked": blocked,
    }


def _scan(root):
    directory = Path(root) / "logs" / "optimization"
    found, variables = set(), {}
    if not directory.is_dir():
        return found, variables, True
    try:
        paths = list(directory.iterdir())
    except OSError:
        return found, variables, True
    incomplete = False
    for path in paths:
        if not _PLAN.match(path.name) or not path.is_file():
            continue
        run_id = path.name[:32]
        found.add(run_id)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            variable = data["design"]["variable"]
            if not isinstance(variable, str):
                raise TypeError
        except (OSError, ValueError, KeyError, TypeError):
            incomplete = True
            continue
        variables[run_id] = variable
    return found, variables, incomplete


def view(node, selected, registry, root):
    if node.get("status") != "ready_for_design":
        return node
    found, variables, incomplete = _scan(root)
    incomplete = bool(node.get("scan_incomplete")) or incomplete

    experiments = node.get("experiments", [])
    same_case = set()
    if isinstance(experiments, list):
        for experiment in experiments:
            if isinstance(experiment, dict) and isinstance(
                experiment.get("run_id"), str
            ):
                same_case.add(experiment["run_id"])
    else:
        incomplete = True
    if same_case - found:
        incomplete = True

    selected_ids = list(dict.fromkeys(f for f in selected if isinstance(f, str)))
    unknown = sorted(feature for feature in selected_ids if feature not in registry)
    mapped = {}
    for feature in selected_ids:
        config = registry.get(feature)
        mode = config.get(_VARIABLE) if isinstance(config, dict) else None
        if mode in _MODES:
            mapped[feature] = mode
    ordered = sorted(mapped, key=lambda feature: (mapped[feature] != "direct", feature))
    features = {feature: mapped[feature] for feature in ordered}

    verified = []
    for run_id, variable in variables.items():
        if variable != _VARIABLE:
            continue
        is_same = run_id in same_case
        if not is_same and not features:
            continue
        try:
            info = _checked_review(root, run_id)
        except Exception:
            info = None
        if info is None:
            incomplete = True
            continue
        verified.append(
            {
                "run_id": run_id,
                "status": info["status"],
                "same_case": is_same,
                "features": dict(features),
                "parent": info["parent"],
                "child": info["child"],
                "regression_status_blocked": info["regression_status_blocked"],
            }
        )

    verified.sort(
        key=lambda item: ("direct" not in item["features"].values(), item["run_id"])
    )
    total = len(verified)
    result = dict(node)
    result["history"] = {
        "items": verified[:3],
        "total": total,
        "truncated": total > 3,
        "unknown_features": unknown,
        "incomplete": incomplete,
        "diagnosis_only": True,
    }
    return result

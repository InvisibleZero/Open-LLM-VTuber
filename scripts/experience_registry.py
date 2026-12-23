import json
import re
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[1] / "doc" / "experience-features.json"
_ID = re.compile(r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)+")

def _unique(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate key: {key}")
        out[key] = value
    return out

def load_registry(path):
    with open(path, encoding="utf-8") as file:
        data = json.load(file, object_pairs_hook=_unique)
    if not isinstance(data, dict):
        raise ValueError("registry must be an object")
    result = {}
    for feature, entry in data.items():
        if not isinstance(feature, str) or not _ID.fullmatch(feature):
            raise ValueError(f"invalid feature ID: {feature!r}")
        if not isinstance(entry, dict) or set(entry) != {"label", "mapping"}:
            raise ValueError(f"invalid fields: {feature}")
        label, mapping = entry["label"], entry["mapping"]
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"empty label: {feature}")
        if not isinstance(mapping, dict):
            raise ValueError(f"invalid mapping: {feature}")
        for variable, relation in mapping.items():
            if variable != "question_wording":
                raise ValueError(f"unknown variable: {variable!r}")
            if relation not in ("direct", "context"):
                raise ValueError(f"invalid relation: {relation!r}")
        result[feature] = dict(mapping)
    return result

def attach(node, selected, root, path=DEFAULT):
    if node.get("status") != "ready_for_design":
        return node
    if "history" in node:
        raise ValueError("history already exists")
    from scripts.experience_view import view
    return view(node, selected, load_registry(path), root)

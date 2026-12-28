import json

from scripts.optimization_history import collect_history

def project_source(entries, code):
    required = ("run_id", "intervention", "status", "conclusion_boundary")
    items = []
    skipped = False

    def single_line(value):
        return " ".join(str(value).splitlines()).strip()

    for entry in entries or []:
        if not isinstance(entry, dict):
            skipped = True
            continue

        if entry.get("status") == "blocked" or any(
            key not in entry or entry[key] is None for key in required
        ):
            skipped = True
            continue

        intervention = entry["intervention"]
        parts = [
            single_line(intervention),
            single_line(entry["status"]),
            single_line(entry["conclusion_boundary"]),
        ]

        warnings = entry.get("warnings") or []
        if "regression_status_blocked" in warnings:
            parts.append("回归阻塞")

        items.append(
            {
                "id": entry["run_id"],
                "features": ["question.wording"] if intervention == "原问改问" else [],
                "summary": " | ".join(parts),
            }
        )

    return {"items": items, "incomplete": bool(code) or skipped}

def main() -> int:
    result = project_source(*collect_history())
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 2 if result["incomplete"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

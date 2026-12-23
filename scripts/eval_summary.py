import json


def _compare(original, current, higher_is_better):
    if not isinstance(higher_is_better, bool):
        return "不可比较", None

    if original == current:
        return "持平", 0.0

    improved = current > original if higher_is_better else current < original
    percent = None
    if original != 0:
        percent = round(abs(current - original) / abs(original) * 100, 2)

    return ("改善" if improved else "退化"), percent


def summarize(result, baseline):
    directions = json.loads(baseline).get("metrics", {})
    metrics = {}

    for name, item in result["metrics"].items():
        if item.get("status") == "missing":
            metrics[name] = {"value": None, "change": "未评估", "percent": None}
            continue

        original, current = item["baseline"], item["value"]
        higher_is_better = directions.get(name, {}).get("higher_is_better")
        change, percent = _compare(original, current, higher_is_better)

        metrics[name] = {
            "value": current,
            "change": change,
            "percent": percent,
        }

    return {
        "status": result["status"],
        "gate": result["gate"],
        "metrics": metrics,
    }

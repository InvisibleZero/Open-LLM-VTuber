"""Project verified scores without external tools or change calculations."""


def summarize(result, baseline):
    metrics = {
        name: (
            {"status": "missing"}
            if item.get("status") == "missing"
            else {
                "value": item["value"],
                "baseline": item["baseline"],
                "ok": item["ok"],
            }
        )
        for name, item in result["metrics"].items()
    }
    return {
        "status": result["status"],
        "gate": result["gate"],
        "metrics": metrics,
        "summary_status": "unavailable",
    }

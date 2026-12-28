import json

from scripts.project_history import project_source


def test_supported_entry_projects_wording_with_blocked_regression():
    result = project_source(
        [
            dict(
                run_id="x",
                intervention="原问改问",
                status="support",
                conclusion_boundary="仅诊断",
                warnings=["regression_status_blocked"],
                prompt="SECRET",
            )
        ],
        0,
    )

    item = result["items"][0]
    assert item["features"] == ["question.wording"]
    assert "回归阻塞" in item["summary"]
    assert "SECRET" not in json.dumps(result, ensure_ascii=False)


def test_blocked_entry_is_omitted_and_marks_incomplete():
    result = project_source([dict(status="blocked", reason="SECRET")], 2)

    assert result["items"] == []
    assert result["incomplete"] is True
    assert "SECRET" not in json.dumps(result, ensure_ascii=False)

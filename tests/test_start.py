import json


def test_start_node0_contract(tmp_path, monkeypatch, capsys):
    import scripts.start as start

    def use_project(root):
        monkeypatch.setattr(start, "__file__", str(root / "scripts" / "start.py"))

    def invoke():
        try:
            result = start.main()
        except SystemExit as exc:
            result = exc.code
        captured = capsys.readouterr()
        return (0 if result is None else result), captured.out + captured.err

    def write_config(root, project, purpose, boundary, routes):
        doc_dir = root / "doc"
        doc_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "project": project,
            "purpose": purpose,
            "boundary": boundary,
            "routes": routes,
        }
        (doc_dir / "node0.json").write_text(
            json.dumps(payload, ensure_ascii=False),
            encoding="utf-8",
        )

    alpha = tmp_path / "project_alpha"
    (alpha / "docs").mkdir(parents=True)
    (alpha / "docs" / "guide.txt").write_text(
        "GUIDE_PRIVATE_BODY_1a2b",
        encoding="utf-8",
    )
    (tmp_path / "outside.txt").write_text(
        "OUTSIDE_PRIVATE_DATA_4f5e",
        encoding="utf-8",
    )

    write_config(
        alpha,
        "甲项目-7f31",
        "甲用途-8a42",
        "甲边界-9b53",
        [
            {
                "label": "甲可用路线",
                "path": "docs/guide.txt",
                "action": "ACTION_ALPHA_AVAILABLE_4c1d",
            },
            {
                "label": "甲缺失路线",
                "path": "docs/missing.txt",
                "action": "ACTION_ALPHA_MISSING_5e2f",
            },
            {
                "label": "甲越界路线",
                "path": "../outside.txt",
                "action": "ACTION_ALPHA_ESCAPE_6a3b",
            },
        ],
    )

    beta = tmp_path / "project_beta"
    (beta / "docs").mkdir(parents=True)
    (beta / "docs" / "guide.txt").write_text("guide", encoding="utf-8")
    write_config(
        beta,
        "乙项目-c164",
        "乙用途-d275",
        "乙边界-e386",
        [
            {
                "label": "乙可用路线",
                "path": "docs/guide.txt",
                "action": "ACTION_BETA_AVAILABLE_7b4c",
            }
        ],
    )

    use_project(alpha)
    code, output = invoke()
    assert code == 0
    for expected in (
        "甲项目-7f31",
        "甲用途-8a42",
        "甲边界-9b53",
        "甲可用路线",
        "ACTION_ALPHA_AVAILABLE_4c1d",
    ):
        assert expected in output
    assert "甲缺失路线" in output
    assert "甲越界路线" in output
    assert "ACTION_ALPHA_MISSING_5e2f" not in output
    assert "ACTION_ALPHA_ESCAPE_6a3b" not in output
    assert "GUIDE_PRIVATE_BODY_1a2b" not in output
    assert "OUTSIDE_PRIVATE_DATA_4f5e" not in output

    use_project(beta)
    code, output = invoke()
    assert code == 0
    for expected in (
        "乙项目-c164",
        "乙用途-d275",
        "乙边界-e386",
        "乙可用路线",
        "ACTION_BETA_AVAILABLE_7b4c",
    ):
        assert expected in output
    assert "甲项目-7f31" not in output
    assert "ACTION_ALPHA_AVAILABLE_4c1d" not in output

    missing = tmp_path / "project_missing"
    missing.mkdir()
    use_project(missing)
    code, output = invoke()
    assert code == 2
    assert "甲项目-7f31" not in output
    assert "乙项目-c164" not in output
    assert "ACTION_ALPHA_AVAILABLE_4c1d" not in output
    assert "ACTION_BETA_AVAILABLE_7b4c" not in output

    malformed = tmp_path / "project_malformed"
    doc_dir = malformed / "doc"
    doc_dir.mkdir(parents=True)
    secret = "MALFORMED_CONFIG_SECRET_8c6f"
    (doc_dir / "node0.json").write_text(
        json.dumps(
            {
                "project": secret,
                "purpose": "p",
                "boundary": "b",
                "routes": "not-a-list",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    use_project(malformed)
    code, output = invoke()
    assert code == 2
    assert secret not in output

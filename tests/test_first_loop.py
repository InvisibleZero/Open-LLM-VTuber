import hashlib
import io
import json
import sys
from pathlib import Path

from scripts import optimization_case as case
from scripts import optimization_link as link
from scripts import optimization_offline as runner
from scripts import optimization_plan as plan
from scripts import optimization_review as review


def _read_stdout_json(capsys):
    return json.loads(capsys.readouterr().out)


def _find_key(obj, key):
    return obj[key]


def _extract_case_id(obj):
    return obj["case_id"]


def _load_layers():
    from prompt_stack.prompt_layers import prompt_layer_spec

    return prompt_layer_spec(strict_sources=False)


def test_first_loop(tmp_path, monkeypatch, capsys):
    log_dir = tmp_path / "logs" / "optimization"
    monkeypatch.setattr(case, "LOG_DIR", log_dir)
    monkeypatch.setattr(case, "CASE_DIR", log_dir / "cases")
    monkeypatch.setattr(plan, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "ROOT", tmp_path)

    template_path = (
        Path(__file__).resolve().parents[1] / "doc" / "optimization-run.example.json"
    )
    run_template = json.loads(template_path.read_text(encoding="utf-8"))
    run_template.pop("source_run", None)

    design = run_template["design"]
    design["model"] = "fake-local"

    bundle_id = design["bundle_id"]
    fingerprint = design["fingerprint"]

    bundle = {
        "bundle_id": bundle_id,
        "fingerprint": fingerprint,
        "params": {
            "model": design["model"],
            "temperature": design["temperature"],
            "num_predict": design["num_predict"],
        },
        "static": {
            "persona": "回答简短的中文助手",
            "constraints": "只输出简短中文答案",
        },
        "layers": _load_layers(),
    }

    chat_calls = []

    def fake_chat(model, system, user, temperature, num_predict, seed=None, **kwargs):
        chat_calls.append(
            {
                "model": model,
                "temperature": temperature,
                "num_predict": num_predict,
                "seed": seed,
            }
        )
        return "蓝色书签。"

    monkeypatch.setattr(
        link, "_load_bundle", lambda *args, **kwargs: (bundle, bundle["fingerprint"])
    )
    monkeypatch.setattr(runner, "prompt_bundle_load", lambda *args, **kwargs: bundle)
    monkeypatch.setattr(runner, "_chat", fake_chat)

    turns_path = tmp_path / "logs" / "turns" / "a.jsonl"
    turns_path.parent.mkdir(parents=True, exist_ok=True)
    turns = []
    for trace_id, user_text in (("t1", "第一轮用户问题"), ("t2", "第二轮用户问题")):
        turns.append(
            {
                "trace_id": trace_id,
                "prompt": {
                    "bundle": {
                        "bundle_id": bundle_id,
                        "fingerprint": fingerprint,
                    },
                    "messages": [
                        {"role": "system", "content": "你是中文助手。"},
                        {"role": "user", "content": user_text},
                    ],
                },
                "output": {"text": "蓝色书签。"},
            }
        )
    turns_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in turns) + "\n",
        encoding="utf-8",
    )

    def define(case_id, payload):
        monkeypatch.setattr(
            sys,
            "stdin",
            io.StringIO(json.dumps(payload, ensure_ascii=False)),
        )
        case.main(["--define", case_id])
        return _read_stdout_json(capsys)

    case.main(["--new", "demo"])
    case_id = _extract_case_id(_read_stdout_json(capsys))

    case.main(["--link", case_id, "--bundle", bundle_id, "--trace", "t1"])
    capsys.readouterr()

    define_out = define(
        case_id,
        {
            "reviewer": "agent",
            "relevance": "insufficient",
            "rationale": "x",
        },
    )
    assert _find_key(define_out, "status") == "needs_evidence"

    case.main(["--supplement", case_id, "--bundle", bundle_id, "--trace", "t2"])
    child_case_id = _extract_case_id(_read_stdout_json(capsys))
    assert child_case_id and child_case_id != case_id

    define(
        child_case_id,
        {
            "reviewer": "agent",
            "relevance": "related",
            "rationale": "补充证据后充分",
            "observed": "实际输出蓝色书签",
            "expected": "预期输出蓝色书签",
            "positive": "正例为蓝色书签",
            "negative": "负例为红色书签",
            "metric": "exact_match",
        },
    )

    run_template["source_case"] = child_case_id
    plan_input = tmp_path / "plan-input.json"
    plan_input.write_text(
        json.dumps(run_template, ensure_ascii=False), encoding="utf-8"
    )

    plan.main(["--plan", str(plan_input)])
    plan_out = _read_stdout_json(capsys)
    assert plan_out["status"] == "ready_for_review"
    plan_sha256 = _find_key(plan_out, "plan_sha256")
    assert isinstance(plan_sha256, str) and len(plan_sha256) == 64

    runner.main(["--plan", str(plan_input), "--sha256", plan_sha256])
    run_out = _read_stdout_json(capsys)
    run_id = _find_key(run_out, "run_id")
    assert isinstance(run_id, str) and run_id
    assert _find_key(run_out, "status") == "awaiting_review"
    assert _find_key(run_out, "count") == 16

    plan_files = list(tmp_path.rglob(f"{run_id}.plan.json"))
    assert plan_files, f"missing real plan artifact {run_id}.plan.json"
    plan_artifact = json.loads(plan_files[0].read_text(encoding="utf-8"))
    assert _find_key(plan_artifact, "source_case") == child_case_id

    offline_path = tmp_path / "logs" / "turns" / f"offline_{run_id}.jsonl"
    assert offline_path.is_file(), f"missing offline turns {offline_path}"
    rows = [
        json.loads(line)
        for line in offline_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert rows
    labels = {row["trace_id"]: row["actual"]["case"] == 3 for row in rows}
    assert labels

    labels_path = case.LOG_DIR / f"{run_id}.labels.json"
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    turns_sha256 = hashlib.sha256(offline_path.read_bytes()).hexdigest()
    labels_path.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "plan_sha256": plan_sha256,
                "turns_sha256": turns_sha256,
                "labels": labels,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    review_result = review.optimization_review_run(tmp_path, run_id)
    assert review_result["status"] == "refute"
    capsys.readouterr()

    case.main(["--show", child_case_id])
    show_text = capsys.readouterr().out
    assert run_id in show_text, (
        f"show did not point back to run {run_id}: {show_text!r}"
    )
    assert "refute" in show_text, f"show did not contain refute: {show_text!r}"

    print(
        "STAGE_EVIDENCE "
        + json.dumps(
            {
                "case_id": case_id,
                "define_status": "needs_evidence",
                "child_case_id": child_case_id,
                "plan_sha256": plan_sha256,
                "run_id": run_id,
                "runner_status": "awaiting_review",
                "count": 16,
                "labels": labels,
                "chat_calls": len(chat_calls),
                "review_status": review_result["status"],
            },
            ensure_ascii=False,
        )
    )

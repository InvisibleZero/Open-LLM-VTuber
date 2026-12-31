"""One CA invocation, one collection, one external AI receipt."""

import json
import threading
import time
import pytest
from scripts import eval_handoff as handoff, eval_session
from tests.test_eval_measure import setup_run, fake_judge
from scripts import eval_ca_adapter


def setup(root, monkeypatch, wait=3):
    data = setup_run(root)
    control = root / ".change-acceptance/eval"
    control.mkdir(parents=True)
    config = dict(judge_identity="fixture-ai", short_persona="test", wait_seconds=wait)
    (control / "current_ai.json").write_text(json.dumps(config))
    calls = []
    monkeypatch.setattr(eval_session, "_sources", lambda p: {"fixture": "v1"})
    monkeypatch.setattr(
        eval_ca_adapter,
        "collect_latest_validated",
        lambda p: calls.append(1) or ("bundle-1", "fp-1", data),
    )
    return control, calls


def test_external_receipt_finishes_original_measure(tmp_path, monkeypatch):
    control, calls = setup(tmp_path, monkeypatch)
    replies = []

    def run():
        try:
            replies.append(handoff.measure(tmp_path))
        except Exception as e:
            replies.append(e)

    worker = threading.Thread(target=run)
    worker.start()
    try:
        until = time.monotonic() + 4
        while (
            not (control / "active_request.json").exists() and time.monotonic() < until
        ):
            time.sleep(0.02)
        active = json.loads((control / "active_request.json").read_bytes())
        request = tmp_path / active["request"]
        scoring = json.loads(request.with_name("scoring.json").read_bytes())
        receipt = dict(
            request_id=scoring["request_id"],
            judge_identity="fixture-ai",
            **fake_judge(scoring["plan"]),
        )
        eval_session._write(request.with_name("submitted.json"), receipt)
    finally:
        worker.join(5)
    assert (
        not worker.is_alive()
        and len(replies) == 1
        and not isinstance(replies[0], Exception)
    )
    assert len(replies[0]["checks"]) == 4 and calls == [1]
    assert (
        not (control / "current_ai.lock").exists()
        and not (control / "active_request.json").exists()
    )


def test_timeout_retains_evidence_and_blocks_recollection(tmp_path, monkeypatch):
    control, calls = setup(tmp_path, monkeypatch, wait=0.1)
    with pytest.raises(TimeoutError):
        handoff.measure(tmp_path)
    assert (control / "active_request.json").exists()
    with pytest.raises(ValueError, match="未重新采集"):
        handoff.measure(tmp_path)
    assert calls == [1]


def test_existing_lock_is_not_stolen(tmp_path, monkeypatch):
    control, calls = setup(tmp_path, monkeypatch)
    (control / "current_ai.lock").write_text("running")
    with pytest.raises(FileExistsError):
        handoff.measure(tmp_path)
    assert calls == [] and (control / "current_ai.lock").exists()

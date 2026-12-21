import json
import threading

import scripts.optimization_plan as optimization_plan
from scripts.optimization_events import optimization_events_entry


def test_loop_resilience(tmp_path, monkeypatch):
    monkeypatch.setattr(optimization_plan, "ROOT", tmp_path)

    thread_count = 8
    per_thread = 16
    expected_logs = thread_count * per_thread
    expected_checks = 1024

    runs = []
    handles = []
    errors = []
    lock = threading.Lock()

    def write_worker(worker_id):
        try:
            for index in range(per_thread):
                run_id, handle = optimization_plan.optimization_plan_open_log()
                optimization_plan.optimization_plan_write(
                    handle,
                    {
                        "event": "start",
                        "run_id": run_id,
                        "worker": worker_id,
                        "index": index,
                    },
                )
                optimization_plan.optimization_plan_write(
                    handle,
                    {
                        "event": "final",
                        "run_id": run_id,
                        "worker": worker_id,
                        "index": index,
                        "status": "ready_for_review",
                    },
                )
                with lock:
                    runs.append(run_id)
                    handles.append(handle)
        except Exception as exc:
            with lock:
                errors.append(exc)

    threads = [
        threading.Thread(target=write_worker, args=(worker_id,))
        for worker_id in range(thread_count)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    try:
        assert not errors, f"writer errors: {errors!r}"
        assert expected_logs == 128
        assert len(runs) == expected_logs
        assert len(set(runs)) == expected_logs

        run_id_set = set(runs)
        log_files = [path for path in tmp_path.rglob("*") if path.is_file()]
        assert len(log_files) == expected_logs

        seen_run_ids = set()
        for path in log_files:
            lines = [
                line
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            assert len(lines) == 2

            records = [json.loads(line) for line in lines]
            events = [record.get("event") for record in records]
            assert "start" in events
            assert "final" in events

            for record in records:
                assert record.get("run_id") in run_id_set
                seen_run_ids.add(record["run_id"])

            final_record = next(
                record for record in records if record.get("event") == "final"
            )
            assert final_record.get("status") == "ready_for_review"

        assert seen_run_ids == run_id_set

        checks = 0
        for _ in range(8):
            for run_id in runs:
                assert (
                    optimization_events_entry(tmp_path, run_id)["status"]
                    == "ready_for_review"
                )
                checks += 1
        assert checks == expected_checks
    finally:
        for handle in handles:
            close = getattr(handle, "close", None)
            if callable(close):
                close()

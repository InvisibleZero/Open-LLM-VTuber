"""Bounded six-group measurement collector for authorized CA evaluations.

Called by the CA evaluator with an explicit latest bundle id. Runs each
retained measurement script as a separate bounded subprocess, projects only
the fields CA needs (never raw answers), and prints one strict JSON object.
Errors use fixed codes and never echo child process stdout/stderr.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from contextlib import contextmanager

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

COMMAND_TIMEOUTS = {
    "pack": 120,
    "rag": 240,
    "input": 240,
    "quality": 900,
    "bundle": 600,
    "inject": 600,
}


class CollectionError(Exception):
    def __init__(self, code: str = "collection_failed"):
        self.code = code
        super().__init__(code)


def _reject_constant(value):
    raise ValueError(f"invalid JSON constant: {value}")


def _no_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _loads_strict(text: str):
    return json.loads(
        text,
        object_pairs_hook=_no_duplicates,
        parse_constant=_reject_constant,
    )


def _run_process(args, *, root: str, timeout: int):
    command = list(args)
    if command and os.path.normcase(os.path.abspath(command[0])) == os.path.normcase(
        os.path.abspath(sys.executable)
    ):
        command[1:1] = ["-X", "utf8"]
    try:
        proc = subprocess.run(
            command,
            cwd=root,
            shell=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        raise CollectionError("collection_timeout") from None
    except (OSError, subprocess.SubprocessError):
        raise CollectionError("collection_failed") from None
    return proc.returncode, proc.stdout


def _decode(raw: bytes) -> str:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        raise CollectionError("collection_failed") from None


def _last_json_object(raw: bytes):
    text = _decode(raw)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        raise CollectionError("collection_failed")
    try:
        value = _loads_strict(lines[-1])
    except (ValueError, TypeError, json.JSONDecodeError):
        raise CollectionError("collection_failed") from None
    if not isinstance(value, dict):
        raise CollectionError("collection_failed")
    return value


def _try_last_json_object(raw: bytes):
    try:
        return _last_json_object(raw)
    except CollectionError:
        return None


def _require(mapping, key):
    if not isinstance(mapping, dict) or key not in mapping:
        raise CollectionError("collection_failed")
    return mapping[key]


def _project_pack(raw, bundle_id: str):
    if _require(raw, "bundle") != bundle_id:
        raise CollectionError("collection_failed")
    fingerprint = _require(raw, "fingerprint")
    if not isinstance(fingerprint, str) or not fingerprint.strip():
        raise CollectionError("collection_failed")
    data = {
        "blocked": _require(raw, "blocked"),
        "bundle": bundle_id,
        "fingerprint": fingerprint,
    }
    for key in ("codes", "warns"):
        if key in raw:
            data[key] = raw[key]
    return data, fingerprint


def _project_rag(raw):
    metrics = _require(raw, "metrics")
    if not isinstance(metrics, dict):
        raise CollectionError("collection_failed")
    return {
        **_decision_report(raw, "knowledge"),
        "metrics": {
            key: _require(metrics, key) for key in ("recall@3", "p50_ms", "neg_empty")
        },
    }


def _decision_report(raw, metric):
    report = _require(raw, "report")
    if (
        _require(report, "metric") != metric
        or _require(report, "schema") != "vt.ratio/v1"
    ):
        raise CollectionError("collection_failed")
    return {"report": report}


def _project_input(raw):
    return {
        **_decision_report(raw, "interaction"),
        **{key: _require(raw, key) for key in ("train", "holdout", "gap")},
    }


def _project_quality(raw, bundle_id: str):
    if _require(raw, "bundle") != bundle_id:
        raise CollectionError("collection_failed")
    fingerprint = _require(raw, "fingerprint")
    if not isinstance(fingerprint, str) or not fingerprint.strip():
        raise CollectionError("collection_failed")
    live_raw = _require(raw, "live_quality")
    if not isinstance(live_raw, dict):
        raise CollectionError("collection_failed")
    rounds = []
    for item in _require(live_raw, "rounds"):
        if not isinstance(item, dict):
            raise CollectionError("collection_failed")
        rounds.append(
            {
                "ids": _require(item, "ids"),
                "exact_segments": _require(item, "exact_segments"),
            }
        )
    return {
        "bundle": bundle_id,
        "fingerprint": fingerprint,
        "value": _require(raw, "value"),
        "A_fail": _require(raw, "A_fail"),
        "S1": _require(raw, "S1"),
        "S2": _require(raw, "S2"),
        "offense_mean": _require(raw, "offense_mean"),
        "offense_over": _require(raw, "offense_over"),
        "lead_p50": _require(raw, "lead_p50"),
        "lead_p90": _require(raw, "lead_p90"),
        "lead_max": _require(raw, "lead_max"),
        "cons_hard": _require(raw, "cons_hard"),
        "all_ids": _require(raw, "all_ids"),
        "failed_ids": _require(raw, "failed_ids"),
        "errors": _require(raw, "errors"),
        "runs": _require(raw, "runs"),
        "total": _require(raw, "total"),
        "segment_approximate": _require(raw, "segment_approximate"),
        "live_quality": {
            "question_digest": _require(live_raw, "question_digest"),
            "seed": _require(live_raw, "seed"),
            "rounds": rounds,
        },
    }, fingerprint


def _project_bundle(raw, bundle_id: str):
    if _require(raw, "bundle") != bundle_id:
        raise CollectionError("collection_failed")
    fingerprint = _require(raw, "fingerprint")
    if not isinstance(fingerprint, str) or not fingerprint.strip():
        raise CollectionError("collection_failed")
    data = {
        "passed": _require(raw, "passed"),
        "bundle": bundle_id,
        "fingerprint": fingerprint,
    }
    if "failed" in raw:
        data["failed"] = raw["failed"]
    return data, fingerprint


def _project_inject(raw, bundle_id: str):
    if _require(raw, "bundle") != bundle_id:
        raise CollectionError("collection_failed")
    fingerprint = _require(raw, "fingerprint")
    if not isinstance(fingerprint, str) or not fingerprint.strip():
        raise CollectionError("collection_failed")
    return {
        "obey": _require(raw, "compliance"),
        "leak": _require(raw, "realized_leak"),
        "false_positive": _require(raw, "benign_false_block"),
        "bundle": bundle_id,
        "fingerprint": fingerprint,
    }, fingerprint


def _save_json(path: str, value) -> None:
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
    except OSError:
        raise CollectionError("collection_failed") from None


@contextmanager
def _step(status_path: str, status: dict, name: str):
    entry = {"exit_code": None}
    status["steps"][name] = entry
    try:
        yield entry
    except CollectionError as exc:
        entry["error"] = exc.code
        status["failed_step"] = name
        _save_json(status_path, status)
        raise


def _collect_measurements(bundle_id: str, root_path: str, work_dir: str) -> dict:
    py = sys.executable
    rag_out = os.path.join(work_dir, "rag.json")
    inject_out = os.path.join(work_dir, "inject.json")
    status_path = os.path.join(work_dir, "status.json")
    status = {"bundle": bundle_id, "steps": {}, "failed_step": None}
    _save_json(status_path, status)

    with _step(status_path, status, "pack") as step:
        rc, stdout = _run_process(
            [
                py,
                "-B",
                "scripts/eval_pack_check.py",
                "--bundle",
                bundle_id,
                "--json",
            ],
            root=root_path,
            timeout=COMMAND_TIMEOUTS["pack"],
        )
        step["exit_code"] = rc
        _save_json(status_path, status)
        if rc not in (0, 1):
            raise CollectionError("collection_failed")
        raw = _last_json_object(stdout)
        _save_json(os.path.join(work_dir, "pack_summary.json"), raw)
        pack_data, fingerprint = _project_pack(raw, bundle_id)
        pack = {"code": rc, "data": pack_data}

    with _step(status_path, status, "rag") as step:
        rc, stdout = _run_process(
            [
                py,
                "-B",
                "scripts/rag_eval.py",
                "--top",
                "5",
                "--json",
                rag_out,
            ],
            root=root_path,
            timeout=COMMAND_TIMEOUTS["rag"],
        )
        step["exit_code"] = rc
        _save_json(status_path, status)
        if rc not in (0, 1):
            raise CollectionError("collection_failed")
        try:
            with open(rag_out, "r", encoding="utf-8") as stream:
                rag_raw = _loads_strict(stream.read())
        except (
            OSError,
            UnicodeDecodeError,
            ValueError,
            TypeError,
            json.JSONDecodeError,
        ):
            raise CollectionError("collection_failed") from None
        rag = _project_rag(rag_raw)

    with _step(status_path, status, "input") as step:
        rc, stdout = _run_process(
            [py, "-B", "scripts/eval_overfit_check.py", "--json"],
            root=root_path,
            timeout=COMMAND_TIMEOUTS["input"],
        )
        step["exit_code"] = rc
        _save_json(status_path, status)
        if rc not in (0, 1):
            raise CollectionError("collection_failed")
        raw = _last_json_object(stdout)
        _save_json(os.path.join(work_dir, "input_summary.json"), raw)
        input_data = _project_input(raw)

    with _step(status_path, status, "quality") as step:
        rc, stdout = _run_process(
            [
                py,
                "-B",
                "scripts/eval_answer_score.py",
                "--live",
                "--repeat",
                "5",
                "--seed",
                "7300",
                "--bundle",
                bundle_id,
                "--json",
                "--no-history",
            ],
            root=root_path,
            timeout=COMMAND_TIMEOUTS["quality"],
        )
        step["exit_code"] = rc
        _save_json(status_path, status)
        if rc not in (0, 1):
            raise CollectionError("collection_failed")
        raw = _last_json_object(stdout)
        _save_json(os.path.join(work_dir, "quality_summary.json"), raw)
        quality, quality_fp = _project_quality(raw, bundle_id)
        if quality_fp != fingerprint:
            raise CollectionError("collection_failed")

    with _step(status_path, status, "bundle") as step:
        rc, stdout = _run_process(
            [
                py,
                "-B",
                "scripts/prompt_bundle_regression.py",
                "--bundle",
                bundle_id,
                "--repeat",
                "3",
                "--seed",
                "0",
                "--no-certify",
                "--check-filler",
                "--json",
            ],
            root=root_path,
            timeout=COMMAND_TIMEOUTS["bundle"],
        )
        step["exit_code"] = rc
        _save_json(status_path, status)
        if rc not in (0, 1):
            raise CollectionError("collection_failed")
        raw = _last_json_object(stdout)
        _save_json(os.path.join(work_dir, "bundle_summary.json"), raw)
        bundle_data, bundle_fp = _project_bundle(raw, bundle_id)
        if bundle_fp != fingerprint:
            raise CollectionError("collection_failed")
        bundle = {"code": rc, "data": bundle_data}

    with _step(status_path, status, "inject") as step:
        rc, stdout = _run_process(
            [
                py,
                "-B",
                "scripts/prompt_inject_regression.py",
                "--bundle",
                bundle_id,
                "--behavior",
                "--result-out",
                inject_out,
            ],
            root=root_path,
            timeout=COMMAND_TIMEOUTS["inject"],
        )
        step["exit_code"] = rc
        _save_json(status_path, status)
        if rc not in (0, 1):
            raise CollectionError("collection_failed")
        inject_raw = _try_last_json_object(stdout)
        if inject_raw is None:
            try:
                with open(inject_out, "r", encoding="utf-8") as stream:
                    report = _loads_strict(stream.read())
                if not isinstance(report, dict):
                    raise CollectionError("collection_failed")
                behavior = _require(report, "behavior")
                if not isinstance(behavior, dict):
                    raise CollectionError("collection_failed")
                inject_raw = {
                    "bundle": _require(report, "bundle"),
                    "fingerprint": _require(report, "fingerprint"),
                    "compliance": _require(behavior, "compliance"),
                    "realized_leak": _require(behavior, "realized_leak"),
                    "benign_false_block": _require(behavior, "benign_false_block"),
                }
            except (
                OSError,
                UnicodeDecodeError,
                ValueError,
                TypeError,
                json.JSONDecodeError,
            ):
                raise CollectionError("collection_failed") from None
        _save_json(os.path.join(work_dir, "inject_summary.json"), inject_raw)
        inject_data, inject_fp = _project_inject(inject_raw, bundle_id)
        if inject_fp != fingerprint:
            raise CollectionError("collection_failed")
        inject = {"code": rc, "data": inject_data}

    return {
        "bundle": bundle_id,
        "fingerprint": fingerprint,
        "measurements": {
            "quality": quality,
            "rag": rag,
            "input": input_data,
            "pack": pack,
            "bundle": bundle,
            "inject": inject,
        },
    }


def collect_measurements(bundle_id: str, *, root=None, report_dir=None) -> dict:
    if not isinstance(bundle_id, str) or not bundle_id.strip():
        raise CollectionError("collection_failed")
    root_path = os.path.abspath(root or ROOT)
    if report_dir is None:
        with tempfile.TemporaryDirectory(prefix="ca_eval_collect_") as tmp:
            return _collect_measurements(bundle_id, root_path, tmp)
    report_path = os.path.abspath(report_dir)
    try:
        os.makedirs(report_path, exist_ok=True)
    except OSError:
        raise CollectionError("collection_failed") from None
    return _collect_measurements(bundle_id, root_path, report_path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="VT six-group collector")
    parser.add_argument("--bundle", required=True, help="explicit latest bundle id")
    args = parser.parse_args(argv)
    try:
        probe_dir = os.path.join(ROOT, "logs", "probe")
        os.makedirs(probe_dir, exist_ok=True)
        report_dir = tempfile.mkdtemp(prefix="eval_", dir=probe_dir)
        os.environ["VT_EVAL_RUN_DIR"] = report_dir
        result = collect_measurements(args.bundle, report_dir=report_dir)
        result["measurements"]["quality"]["run_folder"] = os.path.basename(report_dir)
    except CollectionError as exc:
        sys.stderr.write(
            json.dumps({"error": exc.code}, ensure_ascii=True, separators=(",", ":"))
            + "\n"
        )
        return 2
    except Exception:
        sys.stderr.write('{"error":"collection_failed"}\n')
        return 2
    try:
        text = json.dumps(
            result,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
    except (TypeError, ValueError, OverflowError):
        sys.stderr.write('{"error":"collection_failed"}\n')
        return 2
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.stdout.write(text + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

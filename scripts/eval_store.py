"""Atomic persistence for simulated evaluation records."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Callable, Optional, Tuple

__all__ = ["record", "load"]

_RID = re.compile(r"[0-9a-f]{32}")


def _paths(root: Path, rid: str) -> Tuple[Path, Path]:
    if not isinstance(root, Path):
        raise TypeError("root must be a pathlib.Path")
    if not isinstance(rid, str) or _RID.fullmatch(rid) is None:
        raise ValueError("rid must be 32 lowercase hexadecimal characters")
    optimization = root / "logs" / "optimization"
    return optimization / f"{rid}.plan.json", optimization / "eval_records" / rid


def _write_exclusive(path: Path, data: bytes) -> None:
    with open(path, "xb") as stream:
        stream.write(data)


def record(
    root: Path,
    rid: str,
    baseline: bytes,
    evaluate: Callable[[bytes, bytes], bytes],
) -> None:
    plan_path, dest_dir = _paths(root, rid)
    if os.path.lexists(dest_dir):
        raise FileExistsError(f"evaluation record already exists: {rid}")
    if not isinstance(baseline, bytes):
        raise TypeError("baseline must be bytes")
    if not callable(evaluate):
        raise TypeError("evaluate must be callable")

    plan = plan_path.read_bytes()

    from .eval_receipt import capture

    reports = []

    def checked_evaluate(plan: bytes, baseline: bytes) -> bytes:
        if reports:
            raise RuntimeError("evaluate must be called exactly once")
        report = evaluate(plan, baseline)
        if not isinstance(report, bytes):
            raise TypeError("evaluate must return bytes")
        reports.append(report)
        return report

    records_dir = dest_dir.parent
    records_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=f".{rid}.", dir=str(records_dir)))
    try:
        capture(rid, plan, baseline, checked_evaluate, tmp_dir / "receipt.json")
        if len(reports) != 1:
            raise RuntimeError("capture must call evaluate exactly once")
        _write_exclusive(tmp_dir / "baseline.json", baseline)
        _write_exclusive(tmp_dir / "report.json", reports[0])
        receipt = json.loads((tmp_dir / "receipt.json").read_bytes())
        if not isinstance(receipt, dict):
            raise ValueError("receipt must be a JSON object")
        if os.path.lexists(dest_dir):
            raise FileExistsError(f"evaluation record already exists: {rid}")
        os.rename(tmp_dir, dest_dir)
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def load(root: Path, rid: str) -> Optional[Tuple[dict, bytes, bytes, bytes]]:
    plan_path, record_dir = _paths(root, rid)
    if not os.path.lexists(record_dir):
        return None
    if not record_dir.is_dir():
        raise NotADirectoryError(str(record_dir))
    receipt = json.loads((record_dir / "receipt.json").read_bytes())
    if not isinstance(receipt, dict):
        raise ValueError("receipt must be a JSON object")
    baseline = (record_dir / "baseline.json").read_bytes()
    report = (record_dir / "report.json").read_bytes()
    plan = plan_path.read_bytes()
    return receipt, plan, baseline, report

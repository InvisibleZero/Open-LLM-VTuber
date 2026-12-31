"""Project-owned two-phase evaluation for the current development AI.

No CA versions or decisions are managed here. Requests contain local private
scoring material. Hashes detect drift, not malicious editing by the owner.
"""

from __future__ import annotations
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

from scripts import eval_ca_adapter
from scripts.eval_measure import prepare_measurement, finish_measurement
from scripts.eval_reports import _report_folder

SOURCES = (
    "scripts/eval_session.py",
    "scripts/eval_handoff.py",
    "scripts/eval_ca_functions.py",
    "scripts/eval_measure.py",
    "scripts/eval_ca_adapter.py",
    "scripts/eval_collect.py",
    "scripts/eval_ai_rubric.py",
    "scripts/eval_checks.py",
    "scripts/eval_contract.py",
    "scripts/eval_decisions.py",
    "scripts/eval_pipeline.py",
    "scripts/eval_reports.py",
    "scripts/eval_answer_score.py",
    "scripts/rag_eval.py",
    "scripts/eval_overfit_check.py",
    "scripts/live_bridge.py",
    "scripts/prompt_bundle_regression.py",
    "scripts/prompt_inject_regression.py",
    "scripts/eval_pack_check.py",
)


def _hash(raw):
    return hashlib.sha256(raw).hexdigest()


def _json(obj):
    return json.dumps(
        obj, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("utf8")


def _unique(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError("JSON 字段重复")
        result[k] = v
    return result


def _read(path):
    return json.loads(
        Path(path).read_bytes().decode("utf8"),
        object_pairs_hook=_unique,
        parse_constant=lambda _: (_ for _ in ()).throw(ValueError("非有限数值")),
    )


def _safe(root, path):
    root = Path(root).absolute()
    path = Path(path).absolute()
    if ".." in path.parts or not path.is_relative_to(root):
        raise ValueError("路径越出项目")
    for p in (path, *path.parents):
        if p.is_symlink():
            raise ValueError("路径含符号链接")
        if p.exists() and os.name == "nt" and p.lstat().st_file_attributes & 1024:
            raise ValueError("路径含重解析点")
    return path


def _sources(root):
    paths = [root / name for name in SOURCES]
    config = root / ".change-acceptance/eval/current_ai.json"
    if config.exists():
        paths.append(config)
    for folder in ("evaluators", "tests"):
        # Test source includes the held-out examples and local lexicons, not logs.
        paths.extend(
            (root / folder).glob("*.py" if folder == "evaluators" else "*.json*")
        )
    return {
        p.relative_to(root).as_posix(): _hash(_safe(root, p).read_bytes())
        for p in sorted(set(paths))
    }


def _evidence(root, pending):
    folder = pending["data"]["quality"]["run_folder"]
    base = _safe(root, root / "logs/probe" / folder)
    return {
        p.relative_to(root).as_posix(): _hash(_safe(root, p).read_bytes())
        for p in sorted(base.glob("*.json"))
    }


def _write(path, obj):
    """Publish a complete JSON file. Callers serialize completion with a lock."""
    if path.exists():
        raise FileExistsError("不覆盖已有文件")
    fd, name = tempfile.mkstemp(prefix=".pending_", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(_json(obj))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def prepare(root, *, version, short_persona):
    """Explicit live collection. Do not call on a resume or scoring request."""
    root = _safe(Path(root).absolute(), Path(root).absolute())
    before = _sources(root)
    pending = prepare_measurement(root, version=version, short_persona=short_persona)
    if before != _sources(root):
        raise ValueError("采集期间规则已变更")
    bundle = root / "prompt_bundles" / (pending["identity"][0] + ".json")
    material = dict(
        schema="vt.scoring-session/v1",
        project=str(root),
        pending=pending,
        sources=before,
        evidence=_evidence(root, pending),
        bundle_hash=_hash(_safe(root, bundle).read_bytes()),
    )
    request_id = _hash(_json(material))
    material["request_id"] = request_id
    folder = _report_folder(root)
    _write(folder / "request.json", material)
    # This view excludes existing scores, model IDs, and safety lexicon matches.
    _write(
        folder / "scoring.json",
        dict(
            request_id=request_id,
            version=version,
            plan=pending["plan"],
            instructions="由当前研发 AI 判分，无本地初评；回执必须含 request_id、judge_identity、ratings、safety。安全分类见 scripts/eval_measure.py。",
        ),
    )
    return folder / "request.json"


def _finish(root, request_path, receipt_path):
    """Resume collected observations. No model or collector is invoked here."""
    root = _safe(Path(root).absolute(), Path(root).absolute())
    path = _safe(root, request_path)
    if not path.is_relative_to(root / "logs/probe/ca") or path.name != "request.json":
        raise ValueError("不是本项目评分请求")
    req = _read(path)
    identity = req["request_id"]
    if (
        req["schema"] != "vt.scoring-session/v1"
        or req["project"] != str(root)
        or _hash(_json({k: v for k, v in req.items() if k != "request_id"})) != identity
    ):
        raise ValueError("请求身份无效")
    if req["sources"] != _sources(root):
        raise ValueError("评分期间规则已变化，不重复采集")
    pending = req["pending"]
    try:
        current = list(eval_ca_adapter.latest_candidate(root))
    except eval_ca_adapter.EvalCAAdapterError as exc:
        raise ValueError("冻结对象不可核实") from exc
    if current != pending["identity"]:
        raise ValueError("冻结对象已变化")
    bundle = root / "prompt_bundles" / (pending["identity"][0] + ".json")
    if (
        _hash(_safe(root, bundle).read_bytes()) != req["bundle_hash"]
        or _evidence(root, pending) != req["evidence"]
    ):
        raise ValueError("评分材料已变化")
    receipt = _read(_safe(root, receipt_path))
    if (
        set(receipt) != {"request_id", "judge_identity", "ratings", "safety"}
        or receipt["request_id"] != identity
        or not isinstance(receipt["judge_identity"], str)
        or not receipt["judge_identity"].strip()
    ):
        raise ValueError("评分回执缺项或不属于本轮")
    if pending["version"] != receipt["judge_identity"]:
        raise ValueError("判分模型身份不匹配")
    # Existing result is idempotent only for exactly the same receipt.
    result_path = path.parent / "result.json"
    receipt_digest = _hash(_json(receipt))
    if result_path.exists():
        saved = _read(result_path)
        if saved["request_id"] != identity or saved["receipt_hash"] != receipt_digest:
            raise ValueError("本轮已有不同评分，不覆盖")
        for report in saved["value"]["measurement"]["reports"]:
            p = _safe(root, root / report["path"])
            if _hash(p.read_bytes()) != saved["report_hashes"][report["id"]]:
                raise ValueError("已完成报告变化")
        return saved["value"]
    accepted = path.parent / "receipt.json"
    if accepted.exists() and _read(accepted) != receipt:
        raise ValueError("已有不同回执，先核对未完成写入")
    value = finish_measurement(
        root, pending, {k: receipt[k] for k in ("ratings", "safety")}
    )
    value["custom"]["scoring_request"] = identity
    value["custom"]["judge_identity"] = receipt["judge_identity"]
    hashes = {
        r["id"]: _hash(_safe(root, root / r["path"]).read_bytes())
        for r in value["measurement"]["reports"]
    }
    if not accepted.exists():
        _write(accepted, receipt)
    _write(
        result_path,
        dict(
            request_id=identity,
            receipt_hash=receipt_digest,
            value=value,
            report_hashes=hashes,
        ),
    )
    return value


def finish(root, request_path, receipt_path):
    """Serialize local completion. A stale lock needs inspection, never auto-replay."""
    request_path = _safe(Path(root).absolute(), request_path)
    lock = request_path.with_name(".finishing")
    try:
        with lock.open("xb") as stream:
            stream.write(b"finish in progress")
    except FileExistsError as exc:
        raise ValueError("该轮正在整理或上次中断，先核对现场") from exc
    try:
        return _finish(root, request_path, receipt_path)
    finally:
        lock.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description="当前研发 AI 的分段测量与评分")
    commands = parser.add_subparsers(dest="operation", required=True)
    p = commands.add_parser("prepare", help="需授权：真实采集一次并创建待评分包")
    p.add_argument("--judge-identity", required=True)
    p.add_argument(
        "--short-persona", required=True, help="沿用已选评分上下文，不修改角色设定"
    )
    p = commands.add_parser("finish", help="校验 AI 回执并整理原测量，不重新采集")
    p.add_argument("--request", required=True)
    p.add_argument("--receipt", required=True)
    a = parser.parse_args(argv)
    if a.operation == "prepare":
        print(
            prepare(Path.cwd(), version=a.judge_identity, short_persona=a.short_persona)
        )
    else:
        value = finish(Path.cwd(), a.request, a.receipt)
        print(
            json.dumps(
                {
                    "metrics": value["metrics"],
                    "checks": value["checks"],
                    "reports": len(value["measurement"]["reports"]),
                },
                ensure_ascii=False,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

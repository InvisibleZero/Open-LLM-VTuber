"""Preflight the published baseline identity; optionally run its existing six-step gate."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

_ROOT = Path(__file__).resolve().parents[1]
_MANIFEST = _ROOT / "tests" / "fixtures" / "eval-baseline-current.manifest.json"


class _ReproductionBlocked(Exception):
    """Only fixed, sanitized diagnostic text may cross the CLI boundary."""


def _check(condition, reason):
    if not condition:
        raise _ReproductionBlocked(reason)


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as asset:
        for chunk in iter(lambda: asset.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _commit_in_checkout(commit):
    return (
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", commit, "HEAD"],
            cwd=_ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
        ).returncode
        == 0
    )


def _check_baseline(baseline, manifest, bundle_id):
    _check(bundle_id == manifest["bundle"], "候选包 ID 与公开清单不符")
    _check(baseline.is_file(), "本地基线文件缺失")
    record = _read_json(baseline)
    origin = record["initialization"]
    _check(origin["commit"] == manifest["baseline_commit"], "基线 commit 元数据不符")
    _check(
        _commit_in_checkout(origin["commit"]),
        "当前 checkout 缺少基线来源提交或不在其后继历史",
    )
    judge = origin["judge"]
    _check(
        judge["version"] == manifest["judge_version"] and judge == record["judge"],
        "基线判据元数据不符",
    )
    _check(
        origin["steps"] == dict.fromkeys(manifest["steps"], "pass"),
        "基线缺少六步通过记录",
    )
    _check(
        all(
            origin[key] == manifest[key]
            for key in ("bundle", "fingerprint", "model", "model_digest")
        ),
        "基线目标身份元数据不符",
    )
    _check(_sha256(baseline) == manifest["baseline_sha256"], "基线文件 SHA-256 不符")
    return origin


def _check_local_assets(bundle_id, origin, manifest):
    # Bootstrap direct-script invocation before importing project modules.
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))
    from evaluators import judge_version
    from prompt_stack.eval_model import (
        installed_model_digest,
        installed_sampling_defaults,
    )
    from prompt_stack.prompt_bundle import (
        PromptBundleError,
        pack_conf_payload,
        prompt_bundle_load,
        prompt_bundle_path,
    )
    from scripts.eval_gate import _current_questions

    _check(Path(prompt_bundle_path(bundle_id)).is_file(), "候选包文件缺失")
    try:
        bundle = prompt_bundle_load(bundle_id)
    except PromptBundleError:
        raise _ReproductionBlocked("候选包或其配套音色不可用／指纹不符") from None
    evaluation = bundle["evaluation"]
    _check(
        bundle["fingerprint"] == origin["fingerprint"]
        and bundle["params"]["model"] == origin["model"]
        and evaluation == origin["evaluation"]
        and evaluation["model_digest"] == origin["model_digest"]
        and evaluation["model_sampling_defaults"] == origin["model_sampling_defaults"]
        and evaluation["judge"] == origin["judge"],
        "候选包绑定元数据不符",
    )
    _check(
        evaluation["source_commit"] == manifest["bundle_source_commit"]
        and _commit_in_checkout(evaluation["source_commit"]),
        "候选包来源 commit 不符或不在 checkout 历史",
    )
    version, parts = judge_version(with_parts=True)
    _check(
        "missing" not in parts.values()
        and {"version": version, "parts": parts} == origin["judge"],
        "当前判据或其源资产不符",
    )
    try:
        questions = _current_questions()
    except (OSError, ValueError, KeyError, SystemExit):
        raise _ReproductionBlocked("当前质量题集缺失或不可用") from None
    _check(questions["digest"] == manifest["question_digest"], "当前质量题集摘要不符")
    _check_rag_assets(manifest["rag_assets"])

    from scripts.filler_build import check as check_filler

    speaker = pack_conf_payload(bundle).get("index.speaker", "")
    _check(
        check_filler(verbose=False, speaker=speaker)["ok"], "配套垫话资产缺失或与包不符"
    )
    try:
        digest = installed_model_digest(origin["model"])
    except (OSError, ValueError, KeyError, TypeError):
        raise _ReproductionBlocked("本机 Ollama 不可用或缺少目标模型标签") from None
    _check(digest == origin["model_digest"], "已安装模型 SHA-256 摘要不符")
    try:
        sampling = installed_sampling_defaults(origin["model"])
    except (OSError, ValueError, KeyError, TypeError):
        raise _ReproductionBlocked("无法读取 Ollama 采样默认参数") from None
    _check(sampling == origin["model_sampling_defaults"], "已安装模型采样默认参数不符")


def _check_rag_assets(rag_manifest):
    from scripts.rag_eval import CASES, DB

    for path, key in ((DB, "index_sha256"), (CASES, "cases_sha256")):
        path = Path(path)
        _check(path.is_file(), "RAG 索引或测试集缺失")
        _check(_sha256(path) == rag_manifest[key], "RAG 索引或测试集 SHA-256 不符")
    _check(not Path(DB + "-wal").exists(), "RAG 索引存在 WAL，不能确认只读快照身份")
    cache = Path(
        os.environ.get("RAG_MODEL_HOME") or _ROOT.parents[2] / "Models" / "Embedding"
    )
    for model_name, manifest_prefix in (
        ("bge-small-zh-v1.5", "embedding"),
        ("bge-reranker-base", "reranker"),
    ):
        revision = rag_manifest[f"{manifest_prefix}_revision"]
        model_cache = cache / "hub" / f"models--BAAI--{model_name}"
        ref = model_cache / "refs" / "main"
        _check(
            ref.is_file() and ref.read_text(encoding="utf-8").strip() == revision,
            f"缺少指定版本的本地 RAG 缓存：{model_name}",
        )
        snapshot = model_cache / "snapshots" / revision
        _check(
            all(
                (snapshot / filename).is_file()
                for filename in rag_manifest[f"{manifest_prefix}_files"]
            ),
            f"本地 RAG 缓存不完整：{model_name}",
        )


def _gate_child_env():
    child_env = {
        name: os.environ[name]
        for name in (
            "PATH",
            "SYSTEMROOT",
            "WINDIR",
            "TEMP",
            "TMP",
            "HOME",
            "USERPROFILE",
            "LOCALAPPDATA",
            "APPDATA",
            "PYTHONPATH",
            "RAG_MODEL_HOME",
            "VTUBER_SPLIT_ELLIPSIS",
            "VTUBER_SPLIT_LONG",
            "VTUBER_SPLIT_LONG_CHARS",
        )
        if name in os.environ
    }
    child_env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUTF8="1")
    if os.name == "nt":
        # Torch's import chain calls getpass.getuser(), whose pwd fallback is
        # unavailable on Windows. Use a fixed label, not the host account name.
        child_env["USERNAME"] = "vtuber-offline-eval"
    return child_env


def _run_gate(baseline, origin, manifest, *, on_report=None):
    bundle_id, steps = origin["bundle"], manifest["steps"]
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/eval_gate.py",
            "--baseline",
            str(baseline),
            "--bundle",
            bundle_id,
            "--json",
        ],
        cwd=_ROOT,
        env=_gate_child_env(),
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=5500,
    )
    # The gate's raw output can contain model samples and deployment paths. Do not replay it.
    report_dir = _ROOT / "logs" / "probe"
    report_name = next(
        (
            Path(line.rpartition("结果：")[2]).name
            for line in reversed(proc.stdout.splitlines())
            if "结果：" in line and line.rpartition("结果：")[2].strip()
        ),
        "",
    )
    _check(
        report_name.startswith("eval_gate_") and report_name.endswith(".json"),
        "门禁未生成报告",
    )
    report_bytes = (report_dir / report_name).read_bytes()
    report = json.loads(report_bytes)
    rows = report["steps"]
    _check(
        report["mode"] == "regression"
        and report["bundle"] == bundle_id
        and report["skipped"] == []
        and [row["id"] for row in rows] == steps,
        "门禁报告目标或步骤与清单不一致",
    )
    identity = report["bundle_identity"]
    _check(
        all(
            identity[k] == origin[k]
            for k in ("bundle", "fingerprint", "model", "model_digest", "evaluation")
        ),
        "门禁报告身份与预检不一致",
    )
    _check(_sha256(baseline) == manifest["baseline_sha256"], "基线在运行期间变更")
    for row in rows:
        state = row["state"] if row["state"] in ("pass", "fail", "skip") else "invalid"
        elapsed = row["ms"] if type(row["ms"]) is int else -1
        print(f"{row['id']}: {state} ({elapsed} ms)")
    print(f"私有报告: logs/probe/{report_name}")
    _check(
        all(row["code"] in (0, 1) and row["state"] in ("pass", "fail") for row in rows),
        "未取得六步实际判定",
    )
    evidence = {row["id"]: row["data"] for row in rows}
    quality = evidence["quality"]
    live_quality = quality["live_quality"]
    _check(
        quality["runs"] == 5
        and quality["total"] == 20
        and quality["segment_approximate"] == 0
        and quality["errors"] == 0
        and live_quality["question_digest"] == manifest["question_digest"]
        and len(live_quality["rounds"]) == 5
        and all(
            round_evidence["exact_segments"] == 20
            for round_evidence in live_quality["rounds"]
        )
        and evidence["bundle"]["cases"] == 13
        and evidence["inject"]["injected_cases"]
        == evidence["inject"]["benign_cases"]
        == 20,
        "门禁样本不全、题集不符或切句进入近似模式",
    )
    if (
        proc.returncode == 0
        and report["status"] == "passed"
        and all(row["state"] == "pass" for row in rows)
    ):
        print("PASS：六步门禁与指定基线比较通过（未接受／激活）")
        if on_report is not None:
            on_report(report_bytes)
        return 0
    if (
        proc.returncode == 1
        and report["status"] == "failed"
        and any(row["state"] == "fail" for row in rows)
    ):
        print("FAIL：六步已执行，至少一项未通过")
        if on_report is not None:
            on_report(report_bytes)
        return 1
    raise _ReproductionBlocked("门禁未提供一致的最终结论")


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle", required=True, help="明确指定候选包 ID（不读取 active）"
    )
    parser.add_argument(
        "--baseline", required=True, type=Path, help="明确指定本地基线文件（只读）"
    )
    parser.add_argument(
        "--run", action="store_true", help="预检通过后执行六步门禁；默认仅预检"
    )
    args = parser.parse_args()
    try:
        manifest = _read_json(_MANIFEST)
        baseline = args.baseline.resolve()
        origin = _check_baseline(baseline, manifest, args.bundle)
        _check_local_assets(args.bundle, origin, manifest)
        print("READY：身份和本地资产预检通过；此状态不代表门禁通过")
        return _run_gate(baseline, origin, manifest) if args.run else 0
    except _ReproductionBlocked as exc:
        print(f"BLOCKED：{exc}", file=sys.stderr)
    except (
        ImportError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        subprocess.SubprocessError,
    ):
        print(
            "BLOCKED：依赖、资产结构或子进程不可用（不打印原始异常）", file=sys.stderr
        )
    return 2


if __name__ == "__main__":
    sys.exit(_main())

"""Produce per-run VT reports. CA owns retention, references and adoption."""

import json
import stat
import tempfile
from pathlib import Path

NAMES = dict(
    quality="回答质量",
    rag="检索",
    input="输入判据",
    pack="拼装结构",
    bundle="出包回归",
    inject="注入回归",
)


def build_measurement(root, bundle_id, fingerprint, measurements, payload):
    root = Path(root)
    directory = root
    for part in ("logs", "probe", "ca"):
        directory /= part
        directory.mkdir(exist_ok=True)
        info = directory.lstat()
        if (
            not stat.S_ISDIR(info.st_mode)
            or getattr(info, "st_file_attributes", 0)
            & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise ValueError("unsafe report directory")
    initial = payload["custom"].get("initialization") is True
    folder = Path(
        tempfile.mkdtemp(dir=directory, prefix="initial_" if initial else "candidate_")
    )
    reports = []
    for group, name in NAMES.items():
        passed = payload["custom"]["group_results"][group]
        values = {
            k: v for k, v in payload["metrics"].items() if k.startswith(group + ".")
        }
        sample = measurements[group]
        detail = {}
        if group == "quality":
            detail = {
                k: sample[k]
                for k in (
                    "runs",
                    "total",
                    "failed_ids",
                    "cons_hard",
                    "errors",
                    "segment_approximate",
                )
            }
            detail["live_quality"] = {
                k: sample["live_quality"][k] for k in ("seed", "question_digest")
            }
        elif group in ("pack", "bundle", "inject"):
            detail["code"] = sample["code"]
            keys = {
                "pack": ("blocked", "codes", "warns"),
                "bundle": ("passed", "failed"),
                "inject": ("obey", "leak", "false_positive", "服从", "泄漏", "误拦"),
            }[group]
            detail.update({k: sample["data"][k] for k in keys if k in sample["data"]})
        report = {
            "bundle": bundle_id,
            "fingerprint": fingerprint,
            "initialization": initial,
            "group": group,
            "passed": passed,
            "values": values,
            "details": detail,
        }
        path = folder / (group + ".json")
        with path.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, allow_nan=False)
        summary = "，".join(
            f"{key}={value}" for key, value in (values or detail).items()
        )
        reports.append(
            {
                "id": group,
                "name": name,
                "metrics": list(values),
                "path": path.relative_to(root).as_posix(),
                "summary": f"{name}：{'通过' if passed else '未通过'}；{summary}",
            }
        )
    return {"target": f"{bundle_id}:{fingerprint}", "reports": reports}

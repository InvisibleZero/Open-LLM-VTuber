"""Current development AI scores while the original CA invocation waits.

No API calls or model selection. The host must configure the scorer identity
and context before explicitly authorizing the CA evaluation.
"""

import math
import time
from pathlib import Path
from scripts import eval_session as session


def measure(root):
    root = Path(root).absolute()
    config = session._read(
        session._safe(root, root / ".change-acceptance/eval/current_ai.json")
    )
    if set(config) != {"judge_identity", "short_persona", "wait_seconds"}:
        raise ValueError("当前 AI 评分配置缺项")
    for key in ("judge_identity", "short_persona"):
        if not isinstance(config[key], str) or not config[key].strip():
            raise ValueError("评分身份与上下文必填")
    seconds = config["wait_seconds"]
    if (
        type(seconds) not in (int, float)
        or not math.isfinite(seconds)
        or not 0 < seconds <= 1200
    ):
        raise ValueError("评分等待预算无效")
    deadline = time.monotonic() + seconds
    control = session._safe(root, root / ".change-acceptance/eval")
    lock = control / "current_ai.lock"
    # Never steal locks left by a killed outer CA process.
    with lock.open("xb") as stream:
        stream.write(b"CA current-AI evaluation is active")
    active = control / "active_request.json"
    request = None
    try:
        if active.exists():
            raise ValueError("存在未核对的评分请求，未重新采集")
        request = session.prepare(
            root,
            version=config["judge_identity"],
            short_persona=config["short_persona"],
        )
        session._write(
            active,
            dict(
                request=str(request.relative_to(root)),
                status="waiting",
                judge_identity=config["judge_identity"],
            ),
        )
        receipt = request.with_name("submitted.json")
        while True:
            if time.monotonic() >= deadline:
                raise TimeoutError("等待当前研发 AI 评分超时；保留原测量，不自动重采")
            if receipt.exists():
                return session.finish(root, request, receipt)
            time.sleep(min(0.25, max(0, deadline - time.monotonic())))
    finally:
        # Active request intentionally persists on failure for inspection.
        if request is not None and request.with_name("result.json").exists():
            active.unlink(missing_ok=True)
        lock.unlink()

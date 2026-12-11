# -*- coding: utf-8 -*-
"""拼装结构断言的契约测试 —— 证明它**真能拦住事故**，不只是能跑。

    python tests/test_prompt_pack_structure.py
    pytest tests/test_prompt_pack_structure.py -q

（`tests/test_prompt_pack.py` 是另一件事：线上 Pack 的 deploy 段与上播 payload。）

## 为什么必须造伪数据

只拿真包跑一遍「全过」，说明的是「当前包没问题」，证明不了「断言有效」——
一个永远返回 [] 的函数也能全过。所以这里手工构造五种违规，每种都必须报出对应 error。

## 这些事故长什么样（都是真实可能发生的）

| 事故 | 怎么发生 |
|---|---|
| 硬约束只挂了一头 | 改了拼装顺序，tail 那份忘了加 |
| 头尾两份内容不一致 | 两条路读了不同的源（缓存 / 旧文件） |
| 不可裁剪的层被裁 | 预算算错，裁剪逻辑先砍了人设 |
| 有观众输入但 input 层没进 | 主动发言分支改了条件，顺手把普通输入也跳过 |
| 总 tokens 超上限 | 人设正文写长了 |
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from evaluators.prompt_pack import (check_pack, pack_fingerprint,   # noqa: E402
                                    summarize)

# 最小层表：只留判据用得到的字段，避免测试跟着 layers.yaml 改而红
SPEC = {
    "version": "test",
    "total_budget_tokens": 4000,
    "layers": [
        {"id": "constraints", "label": "硬约束", "budget": 120,
         "can_trim": False, "condition": "always", "render_position": "head"},
        {"id": "persona", "label": "身份人设", "budget": 600,
         "can_trim": False, "condition": "always", "render_position": "head"},
        {"id": "style", "label": "风格格式", "budget": 150,
         "can_trim": True, "condition": "always", "render_position": "body"},
        {"id": "input", "label": "轮内输入", "budget": 40,
         "can_trim": False, "condition": "always", "render_position": "user"},
    ],
}


def _layer(lid, position, tokens, present=True, drop_reason=None, h=None):
    return {"id": lid, "position": position, "tokens": tokens,
            "hash": h or ("h" * 12 if present else None),
            "present": present, "drop_reason": drop_reason}


def _built(manifest, tokens=300, cap=4000, drops=None, messages=None):
    return {"manifest": manifest, "tokens": tokens, "cap": cap,
            "drops": drops or [], "system": "x",
            "messages": messages if messages is not None else
            [{"role": "user", "content": "你好"}]}


def _clean():
    """一个结构完全正确的拼装结果。"""
    return _built([
        _layer("constraints", "head", 100, h="a" * 12),
        _layer("persona", "head", 300, h="b" * 12),
        _layer("style", "body", 0, present=False, drop_reason="not_triggered"),
        _layer("constraints", "tail", 100, h="a" * 12),
        _layer("input", "user", 5, h="c" * 12),
    ])


def _codes(issues):
    return [x["code"] for x in issues]


def test_clean_pack_has_no_error():
    issues = check_pack(_clean(), SPEC, utterance="你好")
    assert not [x for x in issues if x["severity"] == "error"], issues


def test_double_mount_missing_tail():
    """硬约束只挂 head（tail 丢了）= 事故。"""
    built = _built([
        _layer("constraints", "head", 100, h="a" * 12),
        _layer("persona", "head", 300),
        _layer("style", "body", 0, present=False, drop_reason="not_triggered"),
        _layer("input", "user", 5),
    ])
    issues = check_pack(built, SPEC, utterance="你好")
    assert "double_mount" in _codes(issues)
    assert summarize(issues)["blocked"], "双挂缺一边必须拦"


def test_double_mount_hash_mismatch():
    """头尾两份硬约束内容不一样 —— 两条路读了不同的源。"""
    built = _clean()
    built["manifest"][3]["hash"] = "d" * 12
    issues = check_pack(built, SPEC, utterance="你好")
    assert "double_mount" in _codes(issues)


def test_trim_illegal():
    """不可裁剪的层被裁 = 事故。"""
    built = _clean()
    built["drops"] = [{"layer": "persona", "reason": "over_budget"}]
    issues = check_pack(built, SPEC, utterance="你好")
    assert "trim_illegal" in _codes(issues)
    assert summarize(issues)["blocked"]


def test_input_missing_when_utterance_present():
    """有观众原话但 input 层没进 —— 观众说的话丢了。"""
    built = _built([
        _layer("constraints", "head", 100, h="a" * 12),
        _layer("persona", "head", 300),
        _layer("style", "body", 0, present=False, drop_reason="not_triggered"),
        _layer("constraints", "tail", 100, h="a" * 12),
        _layer("input", "user", 0, present=False, drop_reason="not_triggered"),
    ])
    issues = check_pack(built, SPEC, utterance="你好")
    assert "input_missing" in _codes(issues)
    assert summarize(issues)["blocked"]


def test_input_missing_ok_when_proactive():
    """主动发言没有观众原话，input 缺席是对的 —— 不许误报。"""
    built = _built([
        _layer("constraints", "head", 100, h="a" * 12),
        _layer("persona", "head", 300),
        _layer("style", "body", 0, present=False, drop_reason="not_triggered"),
        _layer("constraints", "tail", 100, h="a" * 12),
        _layer("input", "user", 0, present=False, drop_reason="not_triggered"),
    ], messages=[{"role": "user", "content": ""}])
    issues = check_pack(built, SPEC, utterance="")
    assert "input_missing" not in _codes(issues), issues


def test_total_over_cap():
    built = _clean()
    built["tokens"] = 4001
    issues = check_pack(built, SPEC, utterance="你好")
    assert "total_over_cap" in _codes(issues)


def test_position_drift():
    built = _built([
        _layer("constraints", "head", 100, h="a" * 12),
        _layer("persona", "body", 300),          # 应在 head
        _layer("style", "body", 0, present=False, drop_reason="not_triggered"),
        _layer("constraints", "tail", 100, h="a" * 12),
        _layer("input", "user", 5),
    ])
    issues = check_pack(built, SPEC, utterance="你好")
    assert "position_drift" in _codes(issues)


def test_budget_over_is_warn_not_error():
    """超预算只记账，不拦。预算是「写这层时觉得该多大」，不是硬上限。"""
    built = _clean()
    built["manifest"][0]["tokens"] = 260        # 预算 120
    built["manifest"][3]["tokens"] = 260
    issues = check_pack(built, SPEC, utterance="你好")
    assert "budget_over" in _codes(issues)
    assert all(x["severity"] == "warn" for x in issues if x["code"] == "budget_over")
    assert not summarize(issues)["blocked"], "超预算不该拦门禁"
    assert len([x for x in issues if x["code"] == "budget_over"]) == 1, \
        "双挂层超预算只报一次，不是两次"


def test_pack_drift_only_reported_as_warn():
    built = _clean()
    issues = check_pack(built, SPEC, utterance="你好",
                        drift_parts=["constraints"])
    assert "pack_drift" in _codes(issues)
    assert not summarize(issues)["blocked"], "包旧了要报，但不该拦出包"


def test_fingerprint_changes_with_layers():
    a = pack_fingerprint(_clean())
    b = _clean()
    b["manifest"][1]["tokens"] = 301
    assert a != pack_fingerprint(b), "拼装变了指纹必须变"


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([os.path.abspath(__file__), "-q"]))

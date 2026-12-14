"""数据层测试：层表能读能验。

（企划库测试已独立到 `tests/test_live_program.py`——企划是唯一不进包、可拆卸的
内容，要能脱离 prompt_stack 单独回归。）

跟项目里其他测试一样，直接跑：`python tests/test_prompt_stack_data.py`
不装 pytest。所有临时文件都在临时目录里，**不碰**正在直播用的那份层表与状态。
"""

import contextlib
import importlib
import os
import sys
import tempfile
import traceback

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# 模块要按路径取，不能用 `from prompt_stack import x` ——
# 包里的同名函数会把子模块盖掉（`prompt_layer_spec` 既是模块名也是函数名）。
spec_mod = importlib.import_module("prompt_stack.prompt_layers")
from prompt_stack.prompt_layers import (
    PromptLayerSpecError,
    prompt_layer_budget_total,
    prompt_layer_by_id,
    prompt_layer_source_check,
    prompt_layer_spec,
)

BASE_LAYER = {
    "label": "测试层",
    "source_kind": "conf",
    "source_ref": "x",
    "condition": "always",
    "budget": 10,
    "budget_unit": "token",
    "conflict_rank": 5,
    "trim_order": None,
    "can_trim": False,
    "render_position": "body",
    "render_order": 5,
    "render_again_at_tail": False,
}


@contextlib.contextmanager
def _swap(module, **attrs):
    """临时替换模块属性（替代 pytest 的 monkeypatch）。"""
    old = {k: getattr(module, k) for k in attrs}
    for k, v in attrs.items():
        setattr(module, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(module, k, v)


def _tmpdir():
    """临时目录放在工作区内：系统临时目录在这个环境里不可写。"""
    base = os.path.join(ROOT, "tests", ".tmp")
    os.makedirs(base, exist_ok=True)
    return tempfile.mkdtemp(prefix="prompt_stack_", dir=base)


def _layer(lid, **kw):
    d = dict(BASE_LAYER)
    d.update({"id": lid})
    d.update(kw)
    return d


def _write_layers(tmp_dir, layers, cap=4000):
    p = os.path.join(tmp_dir, "layers.yaml")
    with open(p, "w", encoding="utf-8") as f:
        yaml.safe_dump(
            {"version": 1, "total_budget_tokens": cap, "layers": layers},
            f,
            allow_unicode=True,
        )
    return p


def _spec_error(tmp_dir, layers, cap=4000, strict=False):
    """跑一次配错的层表，返回报错文本；没报错就让测试失败。"""
    p = _write_layers(tmp_dir, layers, cap=cap)
    with _swap(spec_mod, LAYERS_PATH=p):
        try:
            prompt_layer_spec(strict_sources=strict)
        except PromptLayerSpecError as e:
            return str(e)
    raise AssertionError(f"层表配错了却没报错：{[x.get('id') for x in layers]}")


# ---------------------------------------------------------------- 真实层表


def test_real_layer_table_loads():
    spec = prompt_layer_spec()
    # 2026-12-07 加了 topic（分支主题），插在 program 之后、style 之前。
    # 顺序即 yaml 里的声明顺序，body 段内的实际渲染顺序看 render_order。
    assert [x["id"] for x in spec["layers"]] == [
        "constraints",
        "persona",
        "program",
        "style",
        "topic",
        "memory",
        "world",
        "history",
        "input",
    ]


def test_real_budget_total_counts_tail_repeat():
    spec = prompt_layer_spec()
    # 硬约束头尾双挂 → 120 记 240；history 按轮数计，不进 token 之和。
    # program 400（2026-12-04 从 200 上调：企划层要装 task_text/style/subject/task_hint 四段）
    # topic 200（2026-12-07 新增：分支主题，主动发言时给「已说过什么 + 下一步聊什么」）
    assert prompt_layer_budget_total(spec) == (
        240 + 600 + 400 + 150 + 200 + 120 + 200 + 40
    )
    assert prompt_layer_budget_total(spec) <= spec["total_budget_tokens"]


def test_real_constraints_layer_position():
    spec = prompt_layer_spec()
    hard = prompt_layer_by_id(spec, "constraints")
    assert hard["render_position"] == "head"
    assert hard["render_order"] == 0
    assert hard["can_trim"] is False
    assert hard["render_again_at_tail"] is True
    ranks = [x["conflict_rank"] for x in spec["layers"]]
    assert hard["conflict_rank"] == min(ranks)


def test_real_facts_outrank_persona_and_sit_after():
    spec = prompt_layer_spec()
    persona = prompt_layer_by_id(spec, "persona")
    for lid in ("memory", "world"):
        fact = prompt_layer_by_id(spec, lid)
        assert fact["conflict_rank"] < persona["conflict_rank"]
        assert fact["render_position"] == "body"
        assert persona["render_position"] == "head"


def test_real_trim_order_is_continuous():
    spec = prompt_layer_spec()
    orders = sorted(x["trim_order"] for x in spec["layers"] if x["can_trim"])
    assert orders == list(range(1, len(orders) + 1))


def test_source_check_reports_missing_world_file():
    spec = prompt_layer_spec()
    issues = prompt_layer_source_check(spec, world_dir=_tmpdir())
    assert any("constraints.md" in x for x in issues)


# ---------------------------------------------------------------- 守卫断言


def test_missing_constraints_layer_rejected():
    msg = _spec_error(_tmpdir(), [_layer("persona", conflict_rank=2)])
    assert "constraints" in msg


def test_constraints_not_first_rejected():
    layers = [
        _layer("persona", conflict_rank=2, render_order=1),
        _layer(
            "constraints",
            conflict_rank=0,
            render_position="body",
            render_order=2,
            render_again_at_tail=True,
        ),
    ]
    msg = _spec_error(_tmpdir(), layers)
    assert "最前" in msg


def test_constraints_lowest_rank_enforced():
    # world 的冲突优先级排到硬约束前面 → 必须拒绝
    layers = [
        _layer(
            "constraints", conflict_rank=1, render_order=0, render_again_at_tail=True
        ),
        _layer("persona", conflict_rank=2, render_order=1),
        _layer(
            "world",
            source_kind="sqlite_world",
            conflict_rank=0,
            render_position="body",
            render_order=2,
            can_trim=True,
            trim_order=1,
        ),
    ]
    msg = _spec_error(_tmpdir(), layers)
    assert "冲突优先级" in msg


def test_no_trimmable_layer_rejected():
    layers = [
        _layer(
            "constraints", conflict_rank=0, render_order=0, render_again_at_tail=True
        ),
        _layer("persona", conflict_rank=2, render_order=1),
    ]
    msg = _spec_error(_tmpdir(), layers)
    assert "可裁" in msg


def test_trim_order_gap_rejected():
    layers = [
        _layer(
            "constraints", conflict_rank=0, render_order=0, render_again_at_tail=True
        ),
        _layer("persona", conflict_rank=2, render_order=1),
        _layer(
            "world",
            source_kind="sqlite_world",
            conflict_rank=1,
            render_position="body",
            render_order=2,
            can_trim=True,
            trim_order=2,
        ),
    ]
    msg = _spec_error(_tmpdir(), layers)
    assert "trim_order" in msg


def test_facts_must_outrank_persona():
    layers = [
        _layer(
            "constraints", conflict_rank=0, render_order=0, render_again_at_tail=True
        ),
        _layer("persona", conflict_rank=1, render_order=1),
        _layer(
            "world",
            source_kind="sqlite_world",
            conflict_rank=3,
            render_position="body",
            render_order=2,
            can_trim=True,
            trim_order=1,
        ),
    ]
    msg = _spec_error(_tmpdir(), layers)
    assert "事实层" in msg


def test_duplicate_render_slot_rejected():
    layers = [
        _layer(
            "constraints", conflict_rank=0, render_order=0, render_again_at_tail=True
        ),
        _layer("persona", conflict_rank=2, render_order=1),
        _layer(
            "world",
            source_kind="sqlite_world",
            conflict_rank=1,
            render_position="body",
            render_order=1,
            can_trim=True,
            trim_order=1,
        ),
    ]
    msg = _spec_error(_tmpdir(), layers)
    assert "同一个位置" in msg


def test_budget_over_cap_rejected():
    layers = [
        _layer(
            "constraints", conflict_rank=0, render_order=0, render_again_at_tail=True
        ),
        _layer("persona", conflict_rank=2, render_order=1),
        _layer(
            "world",
            source_kind="sqlite_world",
            conflict_rank=1,
            render_position="body",
            render_order=2,
            can_trim=True,
            trim_order=1,
        ),
    ]
    msg = _spec_error(_tmpdir(), layers, cap=30)
    assert "总帽" in msg


def test_tail_repeat_must_be_constraints():
    layers = [
        _layer("constraints", conflict_rank=0, render_order=0),
        _layer("persona", conflict_rank=2, render_order=1, render_again_at_tail=True),
        _layer(
            "world",
            source_kind="sqlite_world",
            conflict_rank=1,
            render_position="body",
            render_order=2,
            can_trim=True,
            trim_order=1,
        ),
    ]
    msg = _spec_error(_tmpdir(), layers)
    assert "double" not in msg.lower() and (
        "恰好有一层" in msg or "硬约束" in msg or "双挂" in msg
    )


def test_strict_sources_rejects_missing_file():
    layers = [
        _layer(
            "constraints",
            source_kind="world_file",
            source_ref="nope.md",
            conflict_rank=0,
            render_order=0,
            render_again_at_tail=True,
        ),
        _layer("persona", conflict_rank=2, render_order=1),
        _layer(
            "world",
            source_kind="sqlite_world",
            conflict_rank=1,
            render_position="body",
            render_order=2,
            can_trim=True,
            trim_order=1,
        ),
    ]
    msg = _spec_error(_tmpdir(), layers, strict=True)
    assert "nope.md" in msg


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = []
    for fn in fns:
        try:
            fn()
            print("PASS", fn.__name__)
        except Exception:
            failed.append(fn.__name__)
            print("FAIL", fn.__name__)
            traceback.print_exc()
    print(f"\n{len(fns) - len(failed)}/{len(fns)} tests passed")
    sys.exit(1 if failed else 0)

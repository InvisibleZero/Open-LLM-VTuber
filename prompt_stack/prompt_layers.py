"""层表的读取与守卫：把 `layers.yaml` 读进来，并在**每次加载时**检查它没被配坏。

为什么守卫要写在这里而不是只写在文档里：
层表是数据，配错了不会编译失败、也不会报错，只会在直播里表现成「约束突然没了」。
所以顺序、预算、优先级这些「不许配错」的规矩，全部变成加载时就会抛的断言。

对外只暴露三样：
    prompt_layer_spec()           读层表并校验，返回结构化 dict
    prompt_layer_budget_total()   预算总和（双挂按渲染次数计）
    prompt_layer_by_id()          按 id 取一层

其余都是模块内部实现。
"""

import os

import yaml

_HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(_HERE, ".."))

LAYERS_PATH = os.path.join(_HERE, "layers.yaml")

# 语料工作区：与 rag 那条链路用同一份（项目往上三层到 _AI）
WORLD_DIR = os.environ.get("VTUBER_WORLD_DIR") or os.path.normpath(
    os.path.join(PROJECT_ROOT, "..", "..", "..", "Workspaces", "World", "shenqinghan")
)

_ID_RE_STR = "^[a-z][a-z0-9_]*$"

_RENDER_POSITIONS = ("head", "body", "tail", "messages", "user")
_BUDGET_UNITS = ("token", "turn")
# 「事实」类来源：与人设冲突时必须赢，且只能摆在 body
_FACT_SOURCE_KINDS = ("sqlite_memory", "sqlite_world")

_LAYER_FIELDS = (
    "id",
    "label",
    "source_kind",
    "source_ref",
    "condition",
    "budget",
    "budget_unit",
    "conflict_rank",
    "trim_order",
    "can_trim",
    "render_position",
    "render_order",
    "render_again_at_tail",
)


class PromptLayerSpecError(ValueError):
    """层表配错。消息要能直接指出是哪一层、哪一条规矩没过。"""


def _layer_error(errors, layer_id, msg):
    errors.append(f"[{layer_id or '?'}] {msg}")


def _check_field_types(layer, errors):
    lid = layer.get("id")
    for f in _LAYER_FIELDS:
        if f not in layer:
            _layer_error(errors, lid, f"缺字段 {f}")
    if not isinstance(layer.get("label"), str) or not layer.get("label"):
        _layer_error(errors, lid, "label 必须是非空字符串")
    for f in ("source_kind", "source_ref", "condition"):
        if not isinstance(layer.get(f), str) or not layer.get(f):
            _layer_error(errors, lid, f"{f} 必须是非空字符串")
    if not isinstance(layer.get("budget"), int) or layer.get("budget", 0) <= 0:
        _layer_error(errors, lid, "budget 必须是正整数")
    if layer.get("budget_unit") not in _BUDGET_UNITS:
        _layer_error(errors, lid, f"budget_unit 只能是 {_BUDGET_UNITS}")
    if (
        not isinstance(layer.get("conflict_rank"), int)
        or layer.get("conflict_rank", -1) < 0
    ):
        _layer_error(errors, lid, "conflict_rank 必须是非负整数")
    if (
        not isinstance(layer.get("render_order"), int)
        or layer.get("render_order", -1) < 0
    ):
        _layer_error(errors, lid, "render_order 必须是非负整数")
    if layer.get("render_position") not in _RENDER_POSITIONS:
        _layer_error(errors, lid, f"render_position 只能是 {_RENDER_POSITIONS}")
    if not isinstance(layer.get("can_trim"), bool):
        _layer_error(errors, lid, "can_trim 必须是 true/false")
    if not isinstance(layer.get("render_again_at_tail"), bool):
        _layer_error(errors, lid, "render_again_at_tail 必须是 true/false")


def _check_ids(layers, errors):
    import re

    seen = set()
    for layer in layers:
        lid = layer.get("id")
        if not isinstance(lid, str) or not re.match(_ID_RE_STR, lid):
            _layer_error(errors, lid, "id 必须是 snake_case 小写（字母开头）")
            continue
        if lid in seen:
            _layer_error(errors, lid, "id 重复")
        seen.add(lid)


def _check_constraints_layer(by_id, errors):
    """硬约束必须存在、必须在最前、必须赢所有冲突、必须不参与裁剪。"""
    hard = by_id.get("constraints")
    if hard is None:
        errors.append("缺少 constraints 层 —— 没有硬约束的分层等于没分层")
        return

    if hard.get("render_position") != "head":
        _layer_error(
            errors, "constraints", "硬约束必须放在 system 最前（render_position: head）"
        )
    if hard.get("render_order") != 0:
        _layer_error(errors, "constraints", "硬约束的 render_order 必须是 0")
    if hard.get("can_trim") or hard.get("trim_order") is not None:
        _layer_error(errors, "constraints", "硬约束不许参与裁剪")

    ranks = [
        x.get("conflict_rank")
        for x in by_id.values()
        if isinstance(x.get("conflict_rank"), int)
    ]
    if ranks and hard.get("conflict_rank") != min(ranks):
        _layer_error(errors, "constraints", "硬约束的冲突优先级必须最高（数字最小）")


def _check_tail_repeat(by_id, errors):
    """头尾双挂只许挂在 head 层；且必须恰好有一层这么做。"""
    repeats = [x for x in by_id.values() if x.get("render_again_at_tail")]
    if len(repeats) != 1:
        errors.append(f"头尾双挂必须恰好有一层，现在有 {len(repeats)} 层")
        return
    only = repeats[0]
    if only.get("render_position") != "head":
        _layer_error(errors, only.get("id"), "双挂只能挂在 head 层（头尾各一次）")
    if only.get("id") != "constraints":
        _layer_error(errors, only.get("id"), "双挂目前只给硬约束用，别的层先别开")


def _check_trim_order(layers, errors):
    """可裁层的先砍次序必须从 1 开始连续；不可裁层不许有次序。"""
    trimmable = [x for x in layers if x.get("can_trim")]
    if not trimmable:
        errors.append("没有任何可裁层 —— 全部不可裁说明预算表配错了")
        return

    orders = []
    for layer in layers:
        order = layer.get("trim_order")
        if layer.get("can_trim"):
            if not isinstance(order, int) or order <= 0:
                _layer_error(
                    errors,
                    layer.get("id"),
                    "可裁层必须给正的 trim_order（1 = 最先被砍）",
                )
            else:
                orders.append(order)
        elif order is not None:
            _layer_error(errors, layer.get("id"), "不可裁层不许写 trim_order")

    if sorted(orders) != list(range(1, len(orders) + 1)):
        errors.append(f"trim_order 必须从 1 连续且不重复，现在是 {sorted(orders)}")


def _check_conflict_and_position(by_id, errors):
    """事实类与人设的规矩：冲突时事实赢，摆放时事实在人设之后。"""
    persona = by_id.get("persona")
    if persona is None:
        errors.append("缺少 persona 层")
        return

    for layer in by_id.values():
        if layer.get("source_kind") not in _FACT_SOURCE_KINDS:
            continue
        if layer.get("conflict_rank", 99) >= persona.get("conflict_rank", 0):
            _layer_error(
                errors, layer.get("id"), "事实层冲突优先级必须高于人设（数字更小）"
            )
        if layer.get("render_position") != "body":
            _layer_error(errors, layer.get("id"), "事实层必须摆在 body 段")

    if persona.get("render_position") != "head":
        _layer_error(errors, "persona", "人设必须摆在 head 段（事实层要在它之后）")


def _check_render_order(layers, errors):
    """同一段内次序不许重复，否则「谁先谁后」就成了随机。"""
    used = {}
    for layer in layers:
        pos = layer.get("render_position")
        order = layer.get("render_order")
        if pos is None or not isinstance(order, int):
            continue
        key = (pos, order)
        if key in used:
            _layer_error(
                errors,
                layer.get("id"),
                f"与 {used[key]} 抢同一个位置（{pos} #{order}）",
            )
        used[key] = layer.get("id")


def prompt_layer_budget_total(spec):
    """预算总和，双挂按渲染次数计（硬约束 120 → 记 240）。"""
    total = 0
    for layer in spec["layers"]:
        if layer.get("budget_unit") != "token":
            continue  # 历史按轮数计，不进 token 之和
        total += layer["budget"] * (2 if layer.get("render_again_at_tail") else 1)
    return total


def _check_budget_total(spec, errors):
    total = prompt_layer_budget_total(spec)
    cap = spec.get("total_budget_tokens")
    if not isinstance(cap, int) or cap <= 0:
        errors.append("total_budget_tokens 必须是正整数")
        return
    if total > cap:
        errors.append(f"各层预算之和 {total} 超过总帽 {cap}（双挂按渲染次数计）")


def prompt_layer_source_check(spec, world_dir=None):
    """检查每层的权威来源在不在。返回问题列表（空 = 都找得到）。

    「来源不存在」不能让整张层表加载失败（那会让开发环境起不来），
    但线上必须当作硬错误 —— 缺文件等于这一层静默消失。
    """
    world_dir = world_dir or WORLD_DIR
    issues = []
    for layer in spec["layers"]:
        if layer.get("source_kind") != "world_file":
            continue
        path = os.path.join(world_dir, layer["source_ref"])
        if not os.path.isfile(path):
            issues.append(f"[{layer['id']}] 找不到来源文件 {path}")
        elif os.path.getsize(path) == 0:
            issues.append(f"[{layer['id']}] 来源文件是空的 {path}")
    return issues


def prompt_layer_spec(world_dir=None, strict_sources=True):
    """读层表 → 校验 → 返回 dict。配错就抛 PromptLayerSpecError，不许带着错表跑。

    `strict_sources=True` 时来源文件缺失也算配错（线上路径应当用它）。
    """
    if not os.path.isfile(LAYERS_PATH):
        raise PromptLayerSpecError(f"层表不存在：{LAYERS_PATH}")

    with open(LAYERS_PATH, "r", encoding="utf-8") as f:
        spec = yaml.safe_load(f) or {}

    errors = []
    if not isinstance(spec.get("version"), int):
        errors.append("version 必须是整数")
    layers = spec.get("layers")
    if not isinstance(layers, list) or not layers:
        raise PromptLayerSpecError("层表里没有任何层")

    for layer in layers:
        if not isinstance(layer, dict):
            errors.append("layers 里有一项不是映射（缩进写错了？）")
            continue
        _check_field_types(layer, errors)

    _check_ids(layers, errors)
    by_id = {x.get("id"): x for x in layers if isinstance(x.get("id"), str)}

    if not errors:
        _check_constraints_layer(by_id, errors)
        _check_tail_repeat(by_id, errors)
        _check_trim_order(layers, errors)
        _check_conflict_and_position(by_id, errors)
        _check_render_order(layers, errors)
        _check_budget_total(spec, errors)

    if strict_sources:
        errors.extend(prompt_layer_source_check(spec, world_dir))

    if errors:
        raise PromptLayerSpecError("层表配错：\n  - " + "\n  - ".join(errors))

    spec["by_id"] = by_id
    return spec


def prompt_layer_by_id(spec, layer_id):
    """按 id 取一层；没有就返回 None（调用方自己决定是报错还是降级）。"""
    return (spec.get("by_id") or {}).get(layer_id)

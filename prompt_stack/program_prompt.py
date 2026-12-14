"""提示词管理：**层枚举** + 按企划大类选层 + 按层找渲染器。

## 框架（谁负责什么）

    提示词管理（本模块）
      ├─ 层枚举 LAYERS：constraints / persona / program / style / memory /
      │                  world / history / input / topic / **game**
      ├─ 大类 → 用哪些层：KIND_LAYERS
      └─ 层 → 谁来渲染：RENDERERS（对话栈自己有渲染器；`game` 层由游戏管理类注册）

    游戏管理类（scripts/game_runner.py + games/<游戏>/adapter.py）
      └─ 注册 `game` 层的渲染器：层内部怎么拼（机制/场景策略/状态/知识/选项/输出）
         由它自己决定 —— 提示词管理不碰「手牌/能量/牌名」这些词。

**为什么 `game` 是一个层，而不是另起一套栈**：
对提示词管理来说，「游戏」就是一层内容 —— 它不需要知道这层里面是「出牌机制」
还是「地图策略」。这样以后加「音乐层」「做题层」都是同一个动作：登记一个层名
+ 注册一个渲染器，不动上层结构。

## 边界

    ProgramKind.GAME   → 层栈 = [game]                    （游戏层内部自拼）
    ProgramKind.CHAT   → 层栈 = 对话那 9 层               （由 prompt_turn 渲染）
    ProgramKind.VIDEO  → 层栈 = 对话 8 层（无 topic）

当前只接了 `game` 层；CHAT/VIDEO 明确抛错并指向 `prompt_turn_build`，
避免有人以为已经支持。
"""

from enum import Enum

from loguru import logger


# ---------------------------------------------------------------- 大类枚举
class ProgramKind(str, Enum):
    """企划大类。对外只暴露这个枚举。"""

    GAME = "game"
    CHAT = "chat"
    VIDEO = "video"


# ---------------------------------------------------------------- 层枚举
LAYER_CONSTRAINTS = "constraints"
LAYER_PERSONA = "persona"
LAYER_PROGRAM = "program"
LAYER_STYLE = "style"
LAYER_MEMORY = "memory"
LAYER_WORLD = "world"
LAYER_HISTORY = "history"
LAYER_INPUT = "input"
LAYER_TOPIC = "topic"
LAYER_GAME = "game"  # ← 游戏层：内容由游戏管理类提供

CONVERSATION_LAYERS = (
    LAYER_CONSTRAINTS,
    LAYER_PERSONA,
    LAYER_PROGRAM,
    LAYER_STYLE,
    LAYER_MEMORY,
    LAYER_WORLD,
    LAYER_HISTORY,
    LAYER_INPUT,
    LAYER_TOPIC,
)
LAYERS = frozenset(CONVERSATION_LAYERS + (LAYER_GAME,))

KIND_LAYERS = {
    ProgramKind.GAME: (LAYER_GAME,),
    ProgramKind.CHAT: CONVERSATION_LAYERS,
    ProgramKind.VIDEO: tuple(x for x in CONVERSATION_LAYERS if x != LAYER_TOPIC),
}

# 层名 → 渲染器。对话栈的渲染器在 prompt_turn 里（不在本模块，避免循环依赖）；
# `game` 层的渲染器由游戏管理类在加载适配器时注册。
RENDERERS = {}


def register_layer(layer, renderer):
    """登记某个层的渲染器。

    `renderer(**kw) -> (system, user)`，kw 由调用方原样透传。
    重复登记会覆盖（方便热重载/换游戏），但会先告警——同一个层有两个实现
    通常是「忘了先注销」，宁可吵一声。
    """
    if layer not in LAYERS:
        raise ValueError(f"未知的层 {layer!r}；已知 = {sorted(LAYERS)}")
    if layer in RENDERERS:
        logger.warning(f"层 {layer!r} 的渲染器被覆盖（原来的是 {RENDERERS[layer]!r}）")
    RENDERERS[layer] = renderer


def registered_layers():
    return sorted(RENDERERS)


def program_prompt_build(kind, **kw):
    """按企划大类拼提示词。返回 (system, user)。

    规则：
      · 大类决定**用哪些层**（KIND_LAYERS）
      · 每一层交给它的渲染器（RENDERERS）
      · 某个层没有渲染器 → **直接抛错**，不静默跳过
        （跳过会得到一份「少了一层」的提示词，模型照样能说话，但说的是错的；
         这种错在真机里极难定位，宁可炸掉。）
    """
    if isinstance(kind, str) and not isinstance(kind, ProgramKind):
        try:
            kind = ProgramKind(kind)
        except ValueError:
            raise ValueError(
                f"未知企划大类 {kind!r}；已知 = {[k.value for k in ProgramKind]}"
            )

    stack = KIND_LAYERS[kind]
    if kind is not ProgramKind.GAME:
        raise NotImplementedError(
            f"企划大类 {kind.value!r} 的层栈还没接（{len(stack)} 层：{stack}）："
            "杂谈/视频仍走 prompt_stack.prompt_turn.prompt_turn_build。"
            "这里先抛错，避免以为已经支持。"
        )

    missing = [x for x in stack if x not in RENDERERS]
    if missing:
        raise RuntimeError(
            f"企划大类 {kind.value!r} 需要这些层 {missing}，但没有渲染器。"
            f"已注册 = {registered_layers()}。"
            + (
                "（游戏层要由游戏管理类注册：见 games/__init__.py 的 load_adapter）"
                if LAYER_GAME in missing
                else ""
            )
        )

    system_parts, user_parts = [], []
    for layer in stack:
        out = RENDERERS[layer](**kw) or ("", "")
        sys_txt, user_txt = out if isinstance(out, tuple) else (out, "")
        if sys_txt:
            system_parts.append(sys_txt)
        if user_txt:
            user_parts.append(user_txt)
    logger.debug(f"{kind.value} 提示词层栈 {stack}")
    return "\n\n".join(system_parts), "\n\n".join(user_parts)

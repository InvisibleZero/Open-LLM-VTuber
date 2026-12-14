"""杀戮尖塔2 的适配器：**所有换游戏就废的逻辑都在这一个文件里**。

通用层（`scripts/game_agent.py`）只剩骨架：截图、切窗口、调模型、主循环、写日志。
它通过下面这几个钩子跟本文件打交道，完全不知道「手牌」「敌人」「battle」是什么：

    observe(host, prof, im, b64)     读屏 → 结构化状态
    sane(prof, state)                这个状态物理上可能吗（不可能就重读）
    decide(host, prof, state)        状态 → 一个动作名
    action_keys(prof, action)        动作名 → 按键序列
    before_input(host, prof, hwnd)   按键前要做的准备（本游戏：进纯键盘模式）
    run_state_text(host, prof, kb)   当局账本摘要（选牌/删牌时用）

`host` 是通用层借出来的能力：host.chat(...) / host.json_from(...) / host.log。

**本文件里出现的以下概念，全部是杀戮尖塔2专属，别往通用层挪**：
    手牌 / 敌人 / 意图 / 格挡 / 能量 / 回合 / 诅咒 / 词缀
    battle / map / deck / reward / shop
    play_card_N / select_card_N / end_turn / pending_card / selection
    「方向键进纯键盘模式」「Space 是确认、Enter 是聊天」
    normal / elite / boss
"""

import json
import os
import re
import time

from loguru import logger

from game_kb import kb_load
from games.slay_the_spire import kb as sts_kb
from prompt_stack.program_prompt import (
    LAYER_GAME,
    ProgramKind,
    program_prompt_build,
    register_layer,
)

_NO_PLAY_KW = ("无法打出", "不能被打出")

# 上轮读到的血量。模型会间歇性漏读顶栏那颗红心（实测 14 轮漏 6 次），
# 而一条漏读就把整帧作废、白掉一轮。血量只用于决策参考，沿用上轮足够。
_LAST_HP = {"v": None}


# ---------------------------------------------------------------- 枚举（唯一真源）
# 界面名和提示词层名**只在这里定义一次**，别处一律引用常量。
# 配置（game_profiles/*.yaml）里的 `scenes:` 键和 `layers:` 项必须是这里的成员，
# 写错会在 `validate()` 里直接报错，而不是悄悄退化成一个「没策略的界面」。
# （踩过的坑：分层越加越多之后，靠字符串散落各处，改一个忘一个。）

SCENE_BATTLE = "battle"
SCENE_MAP = "map"
SCENE_DECK = "deck"
SCENE_REWARD = "reward"
SCENE_TREASURE = "treasure"
SCENE_BOSS_RELIC = "boss_relic"
SCENE_SHOP = "shop"
SCENE_REST = "rest"
SCENE_EVENT = "event"
SCENE_GAMEOVER = "gameover"
SCENE_CHAR_SELECT = "char_select"
SCENE_CARD_REWARD = "card_reward"
SCENE_OTHER = "other"

SCENE_NAMES = frozenset(
    (
        SCENE_BATTLE,
        SCENE_MAP,
        SCENE_DECK,
        SCENE_REWARD,
        SCENE_TREASURE,
        SCENE_BOSS_RELIC,
        SCENE_SHOP,
        SCENE_REST,
        SCENE_EVENT,
        SCENE_GAMEOVER,
        SCENE_CHAR_SELECT,
        SCENE_CARD_REWARD,
        SCENE_OTHER,
    )
)

# game 层内部的子层名定义在文件后面（SUB_* 常量）—— 这里是提示词管理层
# 的层（LAYER_GAME），两边不要混：上层只有「游戏层」这一层，游戏层内部才有
# 状态/手牌/账本这些子层。


def validate(prof):
    """配置自检：界面名、层名、动作名必须都是已知的。**错了就抛，不静默放过。**

    为什么要在启动时抛：分层写错的表现是「这个界面突然不动了」，
    在真机里排查要翻十几轮日志才定位到是一个拼错的层名。
    """
    scenes = prof.get("scenes") or {}
    bad_scene = [s for s in scenes if s not in SCENE_NAMES]
    if bad_scene:
        raise ValueError(
            f"配置里有未知界面 {bad_scene}；已知界面 = {sorted(SCENE_NAMES)}"
        )
    for sname, cfg in scenes.items():
        layers = (cfg or {}).get("layers")
        if layers is None:
            continue
        bad_layer = [x for x in layers if x not in SUB_DYNAMIC_LAYERS]
        if bad_layer:
            raise ValueError(
                f"scenes.{sname}.layers 里有未知子层 {bad_layer}；"
                f"game 层内部已知子层 = {sorted(SUB_DYNAMIC_LAYERS)}"
            )
    missing = [s for s in (SCENE_BATTLE, SCENE_MAP) if s not in scenes]
    if missing:
        logger.warning(f"配置缺少这些界面的分层声明：{missing}（会用默认层）")


# ---------------------------------------------------------------- 模型名


def _vision(prof):
    return (prof.get("models") or {}).get("vision") or "qwen2.5vl:7b"


def _decide_model(prof):
    return (prof.get("models") or {}).get("decide") or "qwen2.5:14b"


def _kb(prof):
    return kb_load(prof["kb"]) if prof.get("kb") else None


# 决策和执行之间的一个便条：决策时知道「在哪个界面选了哪一项」，
# 执行完（after_input）才能据此记账（拿牌要加进牌组）。
# 单线程跑，不需要锁；dry_run 下没执行，下次决策会覆盖它。
_LAST_PICK = {}

# 地图的选择是二维的，只能用方向键摸。这里记「上次试过哪个方向」，
# 避免每一步都往同一个方向撞。
_MAP_STATE = {"dir": 0, "tries": 0}

# 卡死自愈：同一动作 + 同一状态连续重复，就换一招。
# 无人值守跑的时候，「动作没生效 → 下一步读到同样的状态 → 又选同一个动作」
# 是主要的空转形态（实测能量 0 还反复出牌，卡了十几轮）。
_STALL = {"sig": None, "act": None, "n": 0}

# 本局是否已经归档过（一局结束只归档一次）
_ARCHIVED = False


def _remember_pick(scene, option):
    _LAST_PICK.clear()
    _LAST_PICK.update({"scene": scene, "option": dict(option or {})})


def _desired_character(prof):
    """配置里这个游戏要的角色**显示名**（starter_decks.json 里的 label）。"""
    import game_kb as gk

    rs = prof.get("run_state") or {}
    fn = os.path.join(
        gk.KB_DIR, str(rs.get("starter") or prof.get("kb") or ""), "starter_decks.json"
    )
    if not os.path.isfile(fn):
        return ""
    try:
        with open(fn, "r", encoding="utf-8") as f:
            entry = json.load(f).get(str(rs.get("character") or "")) or {}
        return str(entry.get("label") or "")
    except Exception:  # noqa: BLE001
        return ""


def _archive_once():
    """一局结束：把账本归档到 runs/history/，并清掉 current（下一局重新立账）。"""
    global _ARCHIVED
    if _ARCHIVED:
        return
    import run_state as rsm

    fn = rsm.run_state_archive()
    _ARCHIVED = True
    if fn:
        logger.info(f"一局结束，账本已归档：{fn}")
        try:
            os.remove(rsm.CURRENT)  # 下一局从干净起点立账
        except OSError:
            pass
    else:
        logger.info("一局结束，但没有账本可归档")


def after_input(host, prof, action, state):
    """执行完一个动作后的记账。**账本的增量全靠这里**（通用层不碰账本）。

    两件事：
      ① 金币按屏幕上读到的值同步 —— 金币在所有界面顶栏都可见，比推算可靠
      ② 选项类界面里「拿了什么」写进账本（拿牌 / 拿药水 / 拿遗物）
    只记**确定的事**：认不出的东西不猜，宁可漏记也不写错（账本的价值全在准）。
    """
    import run_state as rsm

    st = _ensure_state(prof)
    if not st:
        return
    changed = False

    gold = state.get("gold")
    try:
        gold = int(gold)
    except (TypeError, ValueError):
        gold = None
    if gold is not None and (st.get("scalars") or {}).get("gold") != gold:
        rsm.run_state_set_scalar(st, "gold", gold, source="screen")
        changed = True

    info = dict(_LAST_PICK or {})
    if info.get("option"):
        if action and str(action).startswith("pick_"):
            if _apply_pick(st, prof, info["scene"], info["option"]):
                changed = True
    _LAST_PICK.clear()

    if changed:
        rsm.run_state_save(st)


def _apply_pick(st, prof, scene, option):
    """把「在某个界面选了某一项」翻译成账本变化。返回是否改了东西。

    **只认三种确定的东西**：牌名（能在知识库查到）、药水、遗物。
    认不出就只记一条日志 —— 猜错比漏记贵得多（下一局选牌会照着错的账本选）。
    """
    import run_state as rsm

    label = str((option or {}).get("label") or "").strip()
    detail = str((option or {}).get("detail") or "")
    if not label:
        return False
    kb = _kb(prof)
    cards = (kb or {}).get("cards") or {}

    if label in cards:
        rsm.run_state_add(st, "deck", label, 1, source=scene)
        logger.info(f"账本：{scene} 拿了牌「{label}」")
        return True
    if "药水" in label or "药水" in detail:
        rsm.run_state_set_toggle(st, "potions", label, True, source=scene)
        logger.info(f"账本：{scene} 拿了药水「{label}」")
        return True
    if "遗物" in label or "遗物" in detail:
        rsm.run_state_set_toggle(st, "relics", label, True, source=scene)
        logger.info(f"账本：{scene} 拿了遗物「{label}」")
        return True
    logger.info(f"账本：{scene} 选了「{label}」，认不出是什么，不记账")
    return False


# ---------------------------------------------------------------- 读屏


def _read_hand(host, prof, im, kb=None, timeout=180):
    """裁剪手牌区放大读牌名**和能量**。返回 (hand列表, energy, ms, raw)。

    **为什么要单独裁剪读**（2026-12-08 实测）：
      整图 960 宽读手牌，7 张只读到 1 张（`['剑']`）。手牌是**扇形重叠**的，
      后面的牌被前面的遮住，整图上牌名只有十几像素高。
      裁底部 36% 放大 3 倍后：张数（读牌上黄色热键编号的最大值）5/5 全对。
      能量顺手一起读 —— 整图读能量实测同回合内 0/3 ↔ 3/3 乱跳。
    """
    hc = prof.get("observe", {}).get("hand_crop") or {}
    if not hc or im is None:
        return None, None, 0, ""
    from PIL import Image

    w, h = im.size
    top = int(h * float(hc.get("top_ratio", 0.64)))
    scale = int(hc.get("scale", 3))
    crop = im.crop((0, top, w, h))
    crop = crop.resize(
        (crop.width * scale, crop.height * scale), Image.Resampling.LANCZOS
    )
    import io

    buf = io.BytesIO()
    crop.save(buf, format="JPEG", quality=92)
    import base64

    b64 = base64.b64encode(buf.getvalue()).decode()

    raw, ms = host.chat(
        _vision(prof),
        hc["prompt"],
        "按上面的要求输出 JSON。",
        images=[b64],
        num_predict=500,
        timeout=timeout,
    )
    data = host.json_from(raw) or {}
    energy = data.get("energy")
    if energy is not None and not re.search(r"\d+\s*/\s*\d+", str(energy)):
        energy = None
    cards = data.get("cards") or []
    count = data.get("count")
    try:
        count = int(count) if count is not None else None
    except (TypeError, ValueError):
        count = None

    names = []
    card_table = ((kb or {}).get("cards")) or {}
    for c in cards:
        if not isinstance(c, dict):
            continue
        nm = str(c.get("name") or "").strip()
        art = str(c.get("art") or "").strip()
        bad = ("", "unknown", "未知", "无", "看不清", "?")
        if nm in bad:
            # 实测模型会把**牌名写进 art 字段**（name=unknown, art=防御）
            nm = art if (art and art in card_table) else "unknown"
        names.append(nm)

    if count and count > 0:
        if len(names) < count:
            names += ["unknown"] * (count - len(names))
        elif len(names) > count:
            names = names[:count]
    return (names or None), energy, ms, raw


def observe(host, prof, im, b64, timeout=180):
    """读屏：图 → 结构化状态（含界面分类）。读不出来返回 (None, ms, raw)。"""
    oc = prof["observe"]
    raw, ms = host.chat(
        _vision(prof),
        oc["prompt"],
        "按上面的要求输出 JSON。",
        images=[b64],
        num_predict=800,
        timeout=timeout,
    )
    state = host.json_from(raw)
    if not state:
        host.log.warning(f"读屏没吐出 JSON（{ms:.0f}ms）：{raw[:80]!r}")
        return None, ms, raw

    scene = str(state.get("scene") or "").strip().lower()
    if not scene and state.get("battle") is True:
        scene = "battle"  # 模型有时吐 "battle": true 代替 scene
    # 地图/奖励界面不可能有敌人血条 —— 读到了就说明在战斗里。
    # 实测敌人回合（手牌为 0）会被判成 map，然后「非战斗不动手」把战斗卡死。
    if scene != "battle" and (state.get("enemies") or []):
        host.log.info(f"判成 {scene!r} 但读到敌人血量，按 battle 处理")
        scene = "battle"

    # 判成 map 却有「结束第X回合」按钮 —— 这就是战斗，只是背景画得像地图。
    # 地图上不可能有这个按钮，属于结构性事实，比模型的场景分类可靠。
    # （实测：一场背景偏暗的战斗被判成 map，15 轮全在按方向键，一步没动）
    if scene == SCENE_MAP and state.get("end_turn_button") is True:
        host.log.info("判成 map 但有「结束第X回合」按钮 → 按 battle 处理")
        scene = SCENE_BATTLE

    kb = _kb(prof)

    # 「选择1张牌来丢弃/升级/消耗」= 战斗内的子界面。
    # 实测模型会判成 scene=other（「不像正常战斗界面」），然后整局卡死。
    pt0 = str(state.get("prompt_text") or "")
    if "选择" in pt0 and "牌" in pt0:
        # **只在模型没认出来（other/空）且画面确实有战斗特征时才掰成 battle。**
        # 它判 card_reward 本来就是对的（战斗胜利后选牌），硬掰会把正确答案改错，
        # 接着又因为缺 enemies 整帧作废 —— 卡牌奖励界面就这样连废 11 轮（实测）。
        if scene in ("", "other", "none") and (
            state.get("enemies") or state.get("energy")
        ):
            host.log.info(
                f"提示文字是选牌子界面（{pt0!r}），按 battle 处理（原判 {scene!r}）"
            )
            scene = "battle"
        if not (state.get("hand") or []) and im is not None and scene == SCENE_BATTLE:
            hand, energy, hms, hraw = _read_hand(host, prof, im, kb, timeout)
            ms += hms
            if hand:
                state["hand"] = hand
                if energy:
                    state["energy"] = energy

    if scene == "battle" and im is not None and not (state.get("hand") or []):
        hand, energy, hms, hraw = _read_hand(host, prof, im, kb, timeout)
        ms += hms
        if hand:
            state["hand"] = hand
            raw = (raw or "") + " | hand:" + (hraw or "")
        else:
            host.log.warning(f"手牌精读失败（{hms:.0f}ms），退回整图结果")
        if energy:
            state["energy"] = energy

    state = _clean_state(state, kb, prof)

    # 选牌子子界面要在字段校验**之前**判出来（这界面本来不显示血条/能量）
    # 选牌子界面必须**多道闸一起过**才认 —— 实测模型会把牌的效果说明
    # （「丢弃1张牌」「获得5点格挡」）当成提示行，于是每轮都去按方向键选牌，
    # 正常战斗被它拖了十几轮。所以除了关键词，还要排除三种明显不是的情况。
    pt = str(state.get("prompt_text") or "").strip()
    # 判据按可靠度排序：**按钮在不在**（结构性事实）> 文字关键词。
    # 模型抄文字会编（把「丢弃1张牌」当提示），但「右下角有没有那个按钮」很难编错。
    eb = state.get("end_turn_button")
    _explicit = bool(re.search(r"选择\s*\d+\s*张", pt))  # 「选择N张牌」= 明确指令
    is_selection = (
        # 「选择N张牌」是明确的指令句：**即使右下角还留着「结束第X回合」按钮、
        # 即使中间有牌被放大（pending_card 有值）**，也照样是选牌子界面。
        # 这两个条件都各自吃掉过一次判定，于是流程掉进普通战斗分支卡住（2026-12-08 实测）。
        (eb is not True or _explicit)
        and "选择" in pt
        and "牌" in pt
        and "结束" not in pt
        and (_explicit or not state.get("pending_card"))
        and len(pt) <= 16  # 提示行很短；牌的效果说明更长
    )
    if is_selection:
        for kw, code in (
            ("丢弃", "discard"),
            ("升级", "upgrade"),
            ("消耗", "exhaust"),
            ("移除", "remove"),
        ):
            if kw in pt:
                state["selection"] = code
                state["selection_hint"] = pt
                host.log.info(f"进入选牌子界面：{code}（提示原文 {pt!r}）")
                break

    # 判成 battle 却没有敌人也没有能量 —— 这不是战斗，是战斗胜利后的「选择一张牌」。
    # 模型会被「选择一张牌」那行字带进 battle 分支，然后缺 enemies 整帧作废；
    # 卡牌奖励界面就这样连废 11 轮（2026-12-08 实测）。
    if (
        scene == SCENE_BATTLE
        and not state.get("selection")
        and not (state.get("enemies") or [])
        and not state.get("energy")
    ):
        host.log.info("判成 battle 但既没敌人也没能量 → 按 card_reward 处理")
        scene = SCENE_CARD_REWARD

    # 血量漏读就用上轮值补上，别为它作废整帧（见文件顶部 _LAST_HP 注释）
    if not state.get("hp") and _LAST_HP["v"]:
        host.log.info(f"血量没读到，沿用上一轮的 {_LAST_HP['v']}")
        state["hp"] = _LAST_HP["v"]
    elif state.get("hp"):
        _LAST_HP["v"] = state["hp"]

    missing = [k for k in oc.get("required", []) if state.get(k) in (None, "", [])]
    if scene == "battle" and not state.get("selection"):
        missing += [
            k for k in oc.get("battle_required", []) if state.get(k) in (None, "", [])
        ]
    if missing:
        host.log.warning(
            f"读屏缺字段 {missing}（scene={scene!r}, {ms:.0f}ms），本帧作废"
        )
        return None, ms, raw
    state["scene"] = scene
    return state, ms, raw


def _clean_state(state, kb=None, prof=None):
    """把读屏结果洗一遍。**不靠 prompt 全靠模型自觉** —— 实测它会多吐。

    实测（2026-12-08）：
      ① 2 个敌人吐 3 个（第一个是空占位）
      ② 手牌只有 1 张诅咒牌，却吐出 `['进阶之灾','虚无','永恒']`（词缀文字混进来）
      ③ 敌人名字混进意图数字（`3x3 敌人 25/25`）
      ④ 把**手牌名当成敌人名**（进阶之灾 9/21）
      ⑤ intents 比 enemies 多一个
    """
    if not isinstance(state, dict):
        return None

    kw_names = set()
    if kb:
        kw_names = {
            k for k in ((kb.get("keywords") or {}).keys()) if not str(k).startswith("_")
        }
    card_names = set((kb.get("cards") or {}).keys()) if kb else set()

    enemies = state.get("enemies")
    if isinstance(enemies, list):
        cleaned = []
        for e in enemies:
            s = str(e).strip()
            m = re.search(r"(\d+)\s*/\s*(\d+)", s)
            if not m:
                continue
            name = s[: m.start()].strip()
            # 先去掉「敌人/名称」这类汉字，再去掉残留数字序号 ——
            # 「敌人2」先去掉数字是去不掉的（开头是汉字）
            name = re.sub(r"(敌人|intent|名称|怪物)", "", name)
            name = re.sub(r"^[\d\sXx×]+", "", name).strip()
            # 名字撞上手牌名 = 模型把牌名当敌人名了，宁可不要名字
            if card_names and name in card_names:
                name = ""
            cleaned.append(
                f"{name} {m.group(1)}/{m.group(2)}".strip()
                if name
                else f"{m.group(1)}/{m.group(2)}"
            )
        state["enemies"] = cleaned
        # intents 必须与 enemies 等长，多了会张冠李戴
        ints = state.get("intents")
        if isinstance(ints, list) and len(ints) != len(cleaned):
            state["intents"] = (ints + ["unknown"] * len(cleaned))[: len(cleaned)]

    # 手牌：去掉词缀名和占位词。**不能去重** —— 同名牌是正常的
    # （初始牌组就有 5 张打击，去重会把 10 张压成 2 张）
    hand = state.get("hand")
    if isinstance(hand, list):
        out = []
        for x in hand:
            s = str(x).strip()
            if not s or s in ("unknown", "未知", "无"):
                continue
            if s in kw_names:
                continue
            out.append(s)
        state["hand"] = out

    for k in ("hp", "energy"):
        v = state.get(k)
        if v is not None and not re.search(r"\d+\s*/\s*\d+", str(v)):
            state[k] = None

    # 选项列表：非战斗界面靠它决策。统一成 [{"label","detail"}]，
    # 去掉空项和占位 —— 实测模型会把「图例」条目也塞进 options。
    opts = state.get("options")
    if isinstance(opts, list):
        out = []
        for o in opts:
            if isinstance(o, dict):
                label = str(o.get("label") or "").strip()
                detail = str(o.get("detail") or "").strip()
            else:
                label, detail = str(o).strip(), ""
            if not label or label in ("unknown", "未知", "无", "null"):
                continue
            out.append({"label": label, "detail": detail or None})
        state["options"] = out

    cur = state.get("cursor")
    try:
        cur = int(cur) if cur is not None else None
    except (TypeError, ValueError):
        cur = None
    if cur is not None and not (1 <= cur <= max(1, len(state.get("options") or []))):
        cur = None  # 越界=读错，当没有
    state["cursor"] = cur

    node = state.get("selected_node")
    if node is not None and str(node).strip().lower() in ("", "null", "none", "无"):
        state["selected_node"] = None

    # 地图的 options **几乎每次都被模型填成右侧图例**（反复交代也没用，实测 3 次全错）。
    # 图例是固定的那几项，代码能认出来 —— 凡是被 `legend` 覆盖的选项一律丢掉。
    # 这类「模型不听指令」的事用代码兜底，别指望 prompt。
    if str(state.get("scene") or "").lower() == "map":
        legend = [
            str(x).strip()
            for x in (
                (state.get("legend") or [])
                + ((prof or {}).get("observe") or {}).get("map_legend")
                or []
            )
            if str(x).strip()
        ]
        if legend and state.get("options"):
            keep = [o for o in state["options"] if o["label"] not in legend]
            if len(keep) != len(state["options"]):
                state["options"] = keep
    return state


def sane(prof, state):
    """读屏结果是否**物理上可能**。不可能就重读，别拿假状态去决策。

    实测抓到的假状态：
      · 「手牌 0 张 + 能量 3/3 + 场上还有敌人」—— 回合开始必抽牌
      · 血量/能量超过上限
    注意：**敌人回合手牌为空是合法的**（回合结束会丢弃整手牌），
    一度把它当读错，反复重读白卡好几轮。
    """

    def pair(v):
        m = re.match(r"(\d+)\s*/\s*(\d+)", str(v or ""))
        return (int(m.group(1)), int(m.group(2))) if m else None

    hp = pair(state.get("hp"))
    if hp and hp[0] > hp[1]:
        return False, f"血量 {hp[0]} 超过上限 {hp[1]}"
    en = pair(state.get("energy"))
    if en and en[0] > en[1]:
        return False, f"能量 {en[0]} 超过上限 {en[1]}"
    if state.get("scene") == "battle":
        if (
            not (state.get("hand") or [])
            and state.get("turn") is not False
            and not state.get("pending_card")
        ):
            return False, "玩家回合但读成 0 张手牌"
        if not (state.get("enemies") or []):
            return False, "战斗界面读成没有敌人"
    return True, ""


# ---------------------------------------------------------------- 账本摘要


def _ensure_state(prof):
    """确保有账本。没有就从 starter_decks.json 按初始配置建一份。

    这是「游戏专属的初始值加载」：通用 run_state 容器不认识 starter_decks.json
    这个文件、也不认识「character / ascension」这些 key，所以放这边。
    """
    import run_state as rsm

    import game_kb as gk

    rs = prof.get("run_state") or {}
    st = rsm.run_state_load()
    if st and st.get("game") == prof.get("id"):
        return st
    starter_fn = os.path.join(
        gk.KB_DIR, str(rs.get("starter") or prof.get("kb") or ""), "starter_decks.json"
    )
    entry = {}
    if os.path.isfile(starter_fn):
        with open(starter_fn, "r", encoding="utf-8") as f:
            entry = json.load(f).get(str(rs.get("character") or "")) or {}
    if not entry:
        logger.warning(f"账本：找不到 {rs.get('character')!r} 的初始配置，跳过")
        return None
    st = rsm.run_state_start(
        entry,
        rs,
        prof.get("id"),
        character_id=str(rs.get("character") or ""),
        ascension=rs.get("ascension"),
    )
    rsm.run_state_save(st)
    logger.info("账本就是新立的（按初始配置推算，未对账）")
    return st


def run_state_text(host, prof, kb=None):
    """当局账本摘要。**选牌/删牌时注入**，战斗时不注入（只用手牌）。

    账本容器是通用的（scripts/run_state.py），但「按什么字段分组」用本游戏的
    知识库类型 —— 所以这个函数在这边。
    """
    import run_state as rsm

    rs = prof.get("run_state") or {}
    if not rs.get("enabled"):
        return ""
    kb = kb or _kb(prof)
    st = _ensure_state(prof)
    if not st:
        return ""
    type_of = (lambda n: sts_kb.type_of(n, kb)) if kb else None
    body = rsm.run_state_summary(st, rs, type_of=type_of)
    if not body:
        return ""
    warns = rsm.run_state_self_check(st, rs)
    if warns:
        body += "\n（注意：" + "；".join(warns) + "）"
    return body


# ---------------------------------------------------------------- 决策


def _normalize_action(text, prof):
    """从模型输出里抠出**一个**合法动作名。返回 (动作, 说明)。

    实测模型经常不守「只输出一个」，会一口气列出
        `play_card_2\\nplay_card_3\\nplay_card_4\\nend_turn`
    旧逻辑看到 "end" 就映射成 end_turn —— 白扔一个回合。按**推荐顺序取第一个**。
    """
    actions = prof["actions"]
    targets = prof.get("target_keys") or {}

    def ok(a):
        base, _, tgt = a.partition(">")
        return base in actions and (not tgt or tgt in targets)

    s = (text or "").strip()
    if ok(s):
        return s, ""
    for m in re.finditer(r"(play_card|select_card)_(\d+)(?:\s*>\s*(enemy_\d+))?", s):
        kind, n, t = m.group(1), m.group(2), m.group(3)
        if f"{kind}_{n}" in actions:
            return f"{kind}_{n}" + (
                f">{t}" if t and t in targets else ""
            ), "从多个候选里取第一个"
    if (
        re.search(r"end_turn", s, re.IGNORECASE)
        or "结束回合" in s
        or "结束这一回合" in s
    ):
        return "end_turn", "识别到结束回合"
    m = re.search(r"第\s*([1-9]|10)\s*张", s)
    if m and f"play_card_{m.group(1)}" in actions:
        return f"play_card_{m.group(1)}", "中文数字映射"
    return s, "无法识别"


def _pick_target(prof, state, base):
    """给一张牌挑目标。返回 (target名, 理由)；(None, 理由) 表示不需要目标。

    只有「攻击」牌需要选敌人；技能/能力牌目标是自己。
    攻击牌打**血量最低**的敌人（先解决能先死的，少挨一轮）。
    """
    m = re.match(r"play_card_(\d+)$", base)
    if not m:
        return None, "不是出牌动作"
    idx = int(m.group(1))
    hand = state.get("hand") or []
    name = hand[idx - 1] if 0 < idx <= len(hand) else ""
    ctype = ""
    if name and prof.get("kb"):
        try:
            ctype = sts_kb.type_of(name, _kb(prof))
        except Exception:  # noqa: BLE001
            ctype = ""
    if ctype and ctype != "攻击":
        return None, f"{name} 是{ctype}牌，目标是自己"
    enemies = state.get("enemies") or []
    if not enemies:
        return None, "没有敌人"
    best_i, best_hp = None, None
    for i, e in enumerate(enemies, 1):
        mm = re.search(r"(\d+)\s*/\s*\d+", str(e))
        if not mm:
            continue
        hp = int(mm.group(1))
        if best_hp is None or hp < best_hp:
            best_i, best_hp = i, hp
    if best_i is None:
        return None, "敌人血量读不出"
    key = f"enemy_{best_i}"
    if key not in (prof.get("target_keys") or {}):
        return None, f"没有 {key} 这个目标"
    return key, f"{name or '未知牌'} 是攻击牌，打血量最低的（{best_hp} 血）"


def _decide_selection(host, prof, state, sel, kb, timeout=120):
    """「再选一张牌」的子界面：决定选哪张。"""
    hand_text = sts_kb.hand_prompt(state.get("hand") or [], kb) if kb else ""
    deck_text = run_state_text(host, prof, kb)

    tasks = {
        "discard": "游戏要你**丢弃**一张牌。选最该丢的：优先诅咒/状态牌"
        "（标了「打不出去」的），其次这张局面最用不上的。",
        "upgrade": "游戏要你**升级**一张牌。选你用得最多的（攻击/防御优先）。",
        "exhaust": "游戏要你**消耗**一张牌。选这场战斗里最没用的。",
        "remove": "游戏要你**永久移除**一张牌。选牌组里最差的（诅咒优先）。",
    }
    task = tasks.get(sel, "游戏要你再选一张牌。")
    hand_n = len(state.get("hand") or []) or len(state.get("options") or [])
    choices = [
        f"select_card_{i}"
        for i in range(1, max(hand_n, 1) + 1)
        if f"select_card_{i}" in prof["actions"]
    ]
    user = (
        f"当前状态：\n{json.dumps(state, ensure_ascii=False, indent=1)}\n\n"
        + (f"{deck_text}\n\n" if deck_text else "")
        + f"{hand_text}\n\n{task}\n"
        f"从这些动作里选一个：{' / '.join(choices)}\n"
        f"只输出一个动作名，不要解释、不要换行。"
    )
    raw, ms = host.chat(
        _decide_model(prof), "你在玩杀戮尖塔。", user, num_predict=24, timeout=timeout
    )
    act, note = _normalize_action(raw.strip().strip("「」\"'。，"), prof)
    if act not in prof["actions"]:
        host.log.warning(f"选牌决策没给出合法动作（{raw.strip()[:40]!r}），按规则兜底")
        pick = 1
        if kb:
            for i, nm in enumerate(state.get("hand") or [], 1):
                c = sts_kb.card(nm, kb) or {}
                if any(kd["name"] in _NO_PLAY_KW for kd in c.get("keyword_defs") or []):
                    pick = i
                    break
        act = f"select_card_{pick}"
        note = "兜底按规则选"
    host.log.info(f"选牌界面（{sel}）→ {act}（{note}）")
    return act, ms, raw


def decide(host, prof, state, timeout=120):
    """状态 → 一个动作名。**按界面分流**（每个界面的策略完全不同）。

    分流的必要性（比"能玩"更要紧）：奖励界面沿用战斗策略会去按数字键选牌，
    那是**不可撤销**的（选了就拿走，或者误触直接跳过）。界面没认出来时
    宁可不动，也不要拿别的界面的策略硬套。
    """
    scene = str(state.get("scene") or "").strip().lower()

    # **选牌子子界面优先于场景**：涅奥「变化1张牌」这类界面模型会判成 card_reward，
    # 于是掉进「跳过」分支直接按 Esc 跳过，牌就白变了（2026-12-08 实测）。
    # 只要 observe 判出了 selection，就先按选牌处理，不管 scene 是什么。
    if state.get("selection") and any(
        a.startswith("select_card_") for a in prof.get("actions", {})
    ):
        return _break_stall(
            host,
            prof,
            SCENE_BATTLE,
            state,
            *_decide_selection(
                host, prof, state, state["selection"], _kb(prof), timeout=timeout
            ),
        )

    handler = _DECIDERS.get(scene)
    if handler is None:
        host.log.warning(f"界面 {scene!r} 还没有策略，本帧不动（不拿别的策略硬套）")
        return None, 0, ""
    act, ms, raw = handler(host, prof, state, timeout=timeout)
    return _break_stall(host, prof, scene, state, act, ms, raw)


def _state_sig(scene, state):
    """粗粒度的局面指纹：只留「会变的东西」，用来判断「状态是不是没动」。"""
    # 只放**游戏真相**：血/能量/金币/手牌/敌人/界面。
    # 不能放 options/cursor/prompt_text —— 这些是模型读出来的，每次都在抖，
    # 拿它们算「有没有变」会永远显示「变了」，卡死检测直接失效。
    return json.dumps(
        [
            scene,
            state.get("hp"),
            state.get("energy"),
            state.get("gold"),
            state.get("hand"),
            state.get("enemies"),
            state.get("selected_node"),
        ],
        ensure_ascii=False,
        sort_keys=True,
    )


def _break_stall(host, prof, scene, state, act, ms, raw):
    """同一动作在同一个局面上连着出现 3 次 → 换一招。

    为什么需要：无人值守时最常见的空转是「动作执行了但游戏不接受」，
    下一轮读到完全相同的情况，又选出同一个动作，一直转。
    这里只做**通用脱困**，不追求最优：
      battle → 结束回合（再不行就按确认）
      选项界面 → 换下一项（回头循环）
      地图 → 直接确认
    """
    sig = _state_sig(scene, state)
    if sig == _STALL["sig"] and act == _STALL["act"]:
        _STALL["n"] += 1
    else:
        _STALL.update({"sig": sig, "act": act, "n": 1})
    if _STALL["n"] < 3:
        return act, ms, raw

    _STALL.update({"sig": None, "act": None, "n": 0})
    if scene == SCENE_BATTLE:
        # 先怀疑「有覆盖层」：覆盖层存在时 end_turn/数字键全部无效，
        # 这时候改按 end_turn 只会继续原地打转。
        chain = ["close_map", "end_turn", "confirm_card"]
        alt = next((k for k in chain if k != act and k in prof.get("actions", {})), act)
        if alt in prof.get("actions", {}):
            host.log.warning(f"卡死自愈：{act!r} 连着 3 次状态没变 → 改按 {alt}")
            return alt, ms, raw
    elif scene == SCENE_MAP:
        host.log.warning("卡死自愈：地图连续 3 次没动 → 直接确认")
        return "map_enter", ms, raw
    else:
        opts = state.get("options") or []
        cur = int(state.get("cursor") or 1)
        nxt = (cur % max(1, len(opts))) + 1 if opts else 1
        host.log.warning(f"卡死自愈：{scene} 连续 3 次没动 → 换第 {nxt} 项")
        return _pick_action(nxt, cur), ms, raw
    return act, ms, raw


def _has_free_card(state, kb):
    """手牌里有没有 0 费牌（有就不能「能量为 0 就结束回合」）。

    实测踩过：能量 0 时模型仍去选牌，牌打不出来 → 状态原地不动 → 同一动作
    反复执行，卡了十几轮。所以这条走规则，不问模型。
    """
    for nm in state.get("hand") or []:
        c = sts_kb.card(nm, kb) if kb else None
        if c and int(c.get("cost") or 0) <= 0:
            return True
    return False


def _decide_battle(host, prof, state, timeout=120):
    """战斗界面：出牌 / 选目标 / 结束回合 / 处理"已选中待确认"。"""
    kb = _kb(prof)

    # ⓪ **选牌子子界面要最先判**：它同时满足「有箭头」「能量可能为 0」，
    # 排在后面就会被 confirm_card（Space）/ end_turn 抢走 —— 而这两个键
    # 在这个界面**完全无效**（只有 Enter 有效）。本局卡死的根因就在这。
    sel = state.get("selection")
    if sel and any(a.startswith("select_card_") for a in prof["actions"]):
        return _decide_selection(host, prof, state, sel, kb, timeout=timeout)

    # ⓪4 读屏漏了 selection，但画面标题写着「选择N张牌…」—— 照样按选牌界面走。
    #     实测这个漏读会让流程掉进下面的「已选中牌 → 按 space」分支，
    #     而 space 在选牌界面是「使用」、对这个界面无效，
    #     于是整局卡死在「选择1张牌来丢弃」出不来（2026-12-08 实测）。
    _pt = str(state.get("prompt_text") or "")
    if (
        not sel
        and "选择" in _pt
        and "牌" in _pt
        and any(a.startswith("select_card_") for a in prof["actions"])
    ):
        _kind = "discard"
        for _kw, _s in (
            ("丢弃", "discard"),
            ("消耗", "exhaust"),
            ("升级", "upgrade"),
            ("移除", "remove"),
        ):
            if _kw in _pt:
                _kind = _s
                break
        host.log.info(
            f"读屏没给 selection，但提示词是「{_pt[:20]}」→ 按 {_kind} 选牌处理"
        )
        return _decide_selection(host, prof, state, _kind, kb, timeout=timeout)

    # ⓪5 **地图覆盖层**：它盖住战场并吃掉所有战斗按键（数字键、结束回合都失效）。
    #     实测就这样「看起来在战斗、按什么都没反应」，卡了十几轮都没定位到。
    if state.get("map_overlay") is True and "close_map" in prof.get("actions", {}):
        return "close_map", 0, "(地图覆盖层盖住战场，先按 Tab 关掉)"

    # ⓪ 能量为 0 且手里没有 0 费牌 → 结束回合。走规则，不问模型。
    if re.match(r"0\s*/\s*\d+", str(state.get("energy") or "")) and not _has_free_card(
        state, kb
    ):
        # 有牌处于「已选中、箭头指向目标」时，单按 e **不生效**（实测 changed 时真时假），
        # 得先 Space 把选中态释放掉。判据只认 target_arrow —— pending_card 在普通回合
        # 也会因为焦点放大而出现，用它会把正常结束回合也带偏。
        if state.get("target_arrow") is True and "release_and_end" in prof.get(
            "actions", {}
        ):
            return (
                "release_and_end",
                0,
                "(能量0且还有牌处于选中态：Space 释放 → e 结束回合)",
            )
        return "end_turn", 0, "(能量为 0 且没有 0 费牌，结束回合)"

    # ① 「已选中一张牌、等着确认」：这时底部手牌区被放大牌挡住，读屏报 0 张，
    #    走去按 e（结束回合）完全无效 —— 只能按确认。实测卡了十几轮。
    #    **但加一道闸**：普通回合中间那张牌也会被放大（那只是键盘焦点），
    #    如果手牌还读得到好几张，就不可能是「被挡住」，当没选中处理。
    #    判据用 **target_arrow（有箭头）**，不用「手牌读不出来」：
    #    实测手牌读得出来也照样可能是选中态（放大牌只挡住一部分），
    #    而「按了数字键再按确认」在选中态下无效 —— 这是本局卡死的直接原因。
    arrow = state.get("target_arrow")
    if (
        state.get("pending_card")
        and "confirm_card" in prof.get("actions", {})
        and (arrow is True or len(state.get("hand") or []) <= 1)
    ):
        return (
            "confirm_card",
            0,
            f"(已选中 {state['pending_card']}，有指向目标的箭头 → 按确认)",
        )

    # ② 手牌为空 = 没牌可出，直接结束回合。**不调模型**
    if not (state.get("hand") or []) and "end_turn" in prof["actions"]:
        return "end_turn", 0, "(手牌为空，直接结束回合)"

    system, user = _compose(host, prof, state, "battle", kb)
    raw, ms = host.chat(
        _decide_model(prof), system, user, num_predict=24, timeout=timeout
    )
    act, note = _normalize_action(raw.strip().strip("「」\"'。，"), prof)
    if note:
        host.log.info(f"决策输出 {raw.strip()[:60]!r} → {act}（{note}）")

    base, _, target = act.partition(">")
    if base not in prof["actions"]:
        host.log.warning(f"决策给出了非法动作 {act!r}（{ms:.0f}ms），本帧不动")
        return None, ms, raw
    if target and target not in (prof.get("target_keys") or {}):
        host.log.warning(f"决策给了未知目标 {target!r}，当自己处理")
        act, target = base, ""
    # 攻击牌漏了目标 —— 执行时会卡在「等待选敌」，这一轮白费。补一个。
    if not target and prof.get("target_keys"):
        t, why = _pick_target(prof, state, base)
        if t:
            host.log.info(f"决策没带目标，补成 {base}>{t}（{why}）")
            act = f"{base}>{t}"
        elif why:
            host.log.info(f"动作 {base} 不需要目标（{why}）")
    return act, ms, raw


def _pick_action(n, cursor):
    """把「选第 n 项」编码成动作名 `pick_<n>_c<当前高亮>`。

    为什么把 cursor 编进动作名：执行层不知道屏幕现在高亮在第几项，只能靠
    决策层告诉它「从第几项移到第几项」。写进动作名而不是藏进全局变量，
    是为了日志里能直接看出「它当时以为光标在哪」——猜错好定位。
    `c0` = 没读到高亮，按「从第 1 项开始」处理。
    """
    try:
        n = max(1, int(n))
    except (TypeError, ValueError):
        n = 1
    try:
        cur = max(1, int(cursor)) if cursor else 0
    except (TypeError, ValueError):
        cur = 0
    return f"pick_{n}_c{cur}"


def _hp_ratio(state):
    """血量比例；读不出来返回 None（别拿 0 当真，会让策略误判成残血）。"""
    m = re.match(r"(\d+)\s*/\s*(\d+)", str(state.get("hp") or ""))
    if not m:
        return None
    cur, mx = int(m.group(1)), int(m.group(2))
    return (cur / mx) if mx else None


# ---------------------------------------------------------------- 提示词分层
# 「每轮把所有东西都塞给模型」是错的：战斗时塞整副牌组白占预算，
# 选牌时塞出牌机制纯干扰，地图时塞手牌知识更是噪音（还会把「1/2/3」当选项）。
# 所以按界面**只注入这一界面真正要用的层**，层清单写在 profile 的
# `scenes.<场景>.layers` 里 —— 调口味改配置，不动代码。
#
# 层分两类：
#   静态层（进 system）  机制规则 rules.prompt / 场景策略 scenes.<scene>.prompt
#   动态层（进 user）    state / hp / hand / enemies / deck / options / actions / pick


def _layer_state(prof, state, kb):
    """局面：只放当前局面读到的字段，滤掉别的界面的噪声。"""
    keep = (
        "scene",
        "hp",
        "energy",
        "gold",
        "turn",
        "enemies",
        "intents",
        "hand",
        "pending_card",
        "end_turn_button",
        "map_overlay",
    )
    ctx = {k: state.get(k) for k in keep if state.get(k) not in (None, "", [], {})}
    return "当前状态：\n" + json.dumps(ctx, ensure_ascii=False, indent=1)


def _layer_hp(prof, state, kb):
    hp = state.get("hp")
    return f"你的血量：{hp}" if hp else ""


def _layer_hand(prof, state, kb):
    return sts_kb.hand_prompt(state.get("hand") or [], kb) if kb else ""


def _layer_enemies(prof, state, kb):
    return sts_kb.enemies_prompt(state.get("enemies") or [], kb) if kb else ""


def _layer_deck(prof, state, kb):
    """当局账本。**只在选牌/删牌/买东西时注入** —— 战斗时用不上（只看手牌）。"""
    return run_state_text(_HOST_TMP.get("host"), prof, kb)


def _layer_options(prof, state, kb):
    opts = state.get("options") or []
    if not opts:
        return ""
    cur = state.get("cursor")
    lines = []
    for i, o in enumerate(opts, 1):
        mark = " ← 当前高亮" if cur == i else ""
        lines.append(
            f"{i}. {o['label']}"
            + (f" —— {o['detail']}" if o.get("detail") else "")
            + mark
        )
    return "可选（按画面顺序）：\n" + "\n".join(lines)


def _layer_actions(prof, state, kb):
    choices = (prof.get("rules") or {}).get("choices") or list(
        prof.get("actions", {}).keys()
    )
    return (
        f"只能从这些动作里选一个：{' / '.join(choices)}\n"
        "只输出一个动作名：不要列多个选项、不要换行、不要解释。"
    )


def _layer_pick(prof, state, kb):
    return '只输出 JSON：{"pick": 序号数字, "why": "一句话理由"}'


# game 层内部的子层（只在这个层里面有效，不是提示词管理层的层名）
SUB_STATE = "state"
SUB_HP = "hp"
SUB_HAND = "hand"
SUB_ENEMIES = "enemies"
SUB_DECK = "deck"
SUB_OPTIONS = "options"
SUB_ACTIONS = "actions"
SUB_PICK = "pick"
SUB_MECHANICS = "mechanics"
SUB_POLICY = "policy"

SUB_DYNAMIC_LAYERS = frozenset(
    (
        SUB_STATE,
        SUB_HP,
        SUB_HAND,
        SUB_ENEMIES,
        SUB_DECK,
        SUB_OPTIONS,
        SUB_ACTIONS,
        SUB_PICK,
    )
)

SUB_LAYER_TEXT = {
    SUB_STATE: _layer_state,
    SUB_HP: _layer_hp,
    SUB_HAND: _layer_hand,
    SUB_ENEMIES: _layer_enemies,
    SUB_DECK: _layer_deck,
    SUB_OPTIONS: _layer_options,
    SUB_ACTIONS: _layer_actions,
    SUB_PICK: _layer_pick,
}

# `_layer_deck` 需要 host（它要调 run_state 的 IO）。adapter 的钩子都带 host，
# 这里用一个只在本进程内有效的便条传进去 —— 单线程跑，不需要锁。
_HOST_TMP = {}

# 本轮提示词的构成（层名、system 字数、user 字数、被截断的层）。
# 给「提示词进没进」这一问用：卡住时先看这几项，能排除「少拼了一层 / 拼太长被截」。
_LAST_PROMPT = {}


def _game_layer(host, prof, state, scene, kb=None):
    """**游戏层的内容**：这一层内部怎么拼，由游戏管理类自己决定。

    对提示词管理来说，它只是一层文字；这层里放机制、放场景策略、放牌名效果、
    放账本，都是游戏自己的事 —— 上层不需要知道。

    本游戏内部的子层清单写在 profile 的 `scenes.<scene>.layers`：
      · 战斗：机制(system) + 状态 + 敌人级别 + 手牌效果 + 动作白名单
      · 奖励/商店/篝火：场景策略(system) + 账本 + 选项 + 选第 N 项的 JSON 约束
      · 地图：不放任何文字（走规则决策，不调模型）
    """
    _HOST_TMP["host"] = host
    cfg = (prof.get("scenes") or {}).get(scene) or {}
    layers = cfg.get("layers")
    layers = [SUB_STATE] if layers is None else list(layers)

    def _static(name):
        if name == SUB_MECHANICS:
            # 机制只属于战斗：地图/商店给「能量 1/3 才能出牌」纯干扰
            return (
                (prof.get("rules") or {}).get("prompt", "")
                if scene == SCENE_BATTLE
                else ""
            )
        if name == SUB_POLICY:
            return cfg.get("prompt") or ""
        return ""

    sys_parts = [x for x in (_static(SUB_MECHANICS), _static(SUB_POLICY)) if x]
    user_parts = []
    for name in layers:
        fn = SUB_LAYER_TEXT.get(name)
        if not fn:
            raise ValueError(
                f"scenes.{scene}.layers 里有未实现的子层 {name!r}；"
                f"已知 = {sorted(SUB_DYNAMIC_LAYERS)}"
            )
        txt = fn(prof, state, kb)
        if txt:
            user_parts.append(txt)
    sys_text, user_text = "\n\n".join(sys_parts), "\n\n".join(user_parts)
    _LAST_PROMPT.clear()
    _LAST_PROMPT.update(
        {
            "scene": scene,
            "sub_layers": list(layers),
            "static_layers": [x for x in (SUB_MECHANICS if sys_parts else None,) if x],
            "system_len": len(sys_text),
            "user_len": len(user_text),
        }
    )
    if not sys_parts and layers:
        logger.debug(f"game 层（{scene}）：没有静态层，只有 {layers}")
    return sys_text, user_text


def last_prompt_info():
    """给通用层的埋点钩子：本轮提示词构成。没有就当空。"""
    return dict(_LAST_PROMPT)


# 把游戏层注册给提示词管理。**加载本适配器就等于「这个项目支持游戏类企划」**。
register_layer(LAYER_GAME, _game_layer)


def _compose(host, prof, state, scene, kb=None):
    """组装提示词：**只通过提示词管理的枚举入口**，不自己拼上层。"""
    return program_prompt_build(
        ProgramKind.GAME, host=host, prof=prof, state=state, scene=scene, kb=kb
    )


def _decide_options(host, prof, state, timeout=120):
    """通用「选项界面」：事件 / 奖励 / 篝火 / 商店 / 角色选择 / 结算。

    这些界面的机制完全一样（一列选项 + 方向键移 + 确认），**只有「该选哪个」
    不同**。所以机制写在这里一次，判断标准写进 profile 的 `scenes.<scene>.prompt`，
    加界面不用改代码。
    """
    scene = state.get("scene")
    opts = state.get("options") or []
    if not opts:
        host.log.warning(f"界面 {scene!r} 没读到可选项，本帧不动")
        return None, 0, ""

    # 「前进 / 离开 / 继续」= 离开当前界面。**它绑的是 Enter，不是战斗的 space**
    # （商店右下角就印着 Enter；用 space 会原地不动，卡住整个流程）。
    # 优先级最高：宁可少买一件，也别卡在商店里出不来。
    if "confirm_enter" in prof.get("actions", {}):
        for o in opts:
            lab = str(o.get("label") or "")
            if any(k in lab for k in ("前进", "离开", "继续")):
                return "confirm_enter", 0, f"(「{lab}」→ 按 Enter 离开)"

    if len(opts) == 1:
        label = str(opts[0].get("label") or "")
        # 「跳过」在不同面板是**不同的键**：战斗胜利的选牌界面是 Esc，
        # 战利品面板是 Enter（截图上 Enter 就印在「跳过」旁边）。
        # 一律按确认键(space)会原地不动，然后被下一次 Esc 推回上一个面板，
        # 两个面板来回打架（2026-12-08 实测死循环）。
        if "跳过" in label and "skip_loot" in prof.get("actions", {}):
            return "skip_loot", 0, "(只剩「跳过」，按 Enter)"
        return _pick_action(1, state.get("cursor")), 0, "(只有一项，直接确认)"

    # 层清单来自 profile：选牌/买东西要「账本 + 选项」，事件要「选项」就够。
    system, user = _compose(host, prof, state, scene, _kb(prof))
    raw, ms = host.chat(
        _decide_model(prof), system, user, num_predict=80, timeout=timeout
    )
    data = host.json_from(raw) or {}
    pick = data.get("pick")
    try:
        pick = int(pick)
    except (TypeError, ValueError):
        pick = None
    why = str(data.get("why") or "").strip()
    if not pick or not (1 <= pick <= len(opts)):
        host.log.warning(
            f"{scene} 决策没给出合法序号（{raw.strip()[:40]!r}），取第 1 项"
        )
        pick = 1
    act = _pick_action(pick, state.get("cursor"))
    host.log.info(
        f"{scene} 选第 {pick} 项（{opts[pick - 1]['label']}）"
        + (f"：{why}" if why else "")
    )
    _remember_pick(scene, opts[pick - 1])
    return act, ms, raw


def _decide_map(host, prof, state, timeout=120):
    """地图：在**当前可达的节点**里挑一个，然后确认进入。

    机制和选项列表不同 —— 节点散在二维画面上，没法用「第 n 项」按下标移动，
    只能用方向键摸。所以策略定得很保守：
      · 默认 **确认当前高亮的节点**（它本来就是可达的，先往前走）
      · 只有「自己是精英且血量低」这种明显该绕的情况，才试一次左右换目标
    先保证「能往前走」比「走最优路线」重要得多。
    """
    opts = state.get("options") or []
    if not opts and not state.get("selected_node"):
        # 刚进地图时可能还没有选中任何节点，按上键让选择出现。
        # **有上限**：地图最上沿按上键是空操作，不封顶就会一直按。
        n = _MAP_STATE.get("up", 0)
        if n < 4:
            _MAP_STATE["up"] = n + 1
            # **左右键才是在可达节点之间切换；上下键只是滚动整张地图，选不中节点**
            # （用户实测 2026-12-08）。原来按 up 只是把地图滚到底，节点一直没选中，
            # 于是在地图上原地转了 20 多轮。
            return (
                ("map_right" if n % 2 == 0 else "map_left"),
                0,
                "(地图没有选中节点：左右键切换可达节点)",
            )
        _MAP_STATE["up"] = 0
        # 然后按 Enter 确认，**不要按 Esc**：真地图上「按上键」其实已经把节点选中了
        # （底部会冒出「前进」），只是读屏读不到括号。实测按 up → Enter 就能进节点；
        # 换成 Esc 会把地图关掉再重开，于是 up×3 → Esc → 重回地图 → 无限循环。
        return "map_enter", 0, "(3 次上键后直接确认往前走)"
    _MAP_STATE["up"] = 0

    node = str(state.get("selected_node") or "")
    ratio = _hp_ratio(state)
    cur = _MAP_STATE.get("dir", 0)
    if (
        "精英" in node
        and ratio is not None
        and ratio < 0.6
        and _MAP_STATE.get("tries", 0) < 2
    ):
        # 残血遇精英：试一次换个方向（左右交替），连试两次还不行就走
        _MAP_STATE["tries"] = _MAP_STATE.get("tries", 0) + 1
        direction = "map_left" if cur == 0 else "map_right"
        _MAP_STATE["dir"] = 1 - cur
        host.log.info(f"地图：残血({ratio:.0%})遇精英，试换目标 {direction}")
        return direction, 0, "(试着绕开精英)"

    _MAP_STATE["tries"] = 0
    return "map_enter", 0, f"(进入 {node or '选中的节点'})"


def _decide_char_select(host, prof, state, timeout=120):
    """角色选择：确认开始一局。**先核对角色对不对**。

    核对的意义：账本的初始牌组是按某个角色写死的（见 starter_decks.json），
    角色不对的话整局的资源推断全错。宁可不开，也不要用错的初始值开。
    """
    want = _desired_character(prof)
    got = str(state.get("character") or "").strip()
    if want and got and want != got:
        host.log.warning(f"角色不对：当前 {got!r}，配置要的是 {want!r}，本帧不动")
        return None, 0, ""
    return "start_run", 0, f"(开始一局：{got or want or '当前角色'})"


def _decide_gameover(host, prof, state, timeout=120):
    """一局结束（死亡或胜利）：归档账本，然后按界面上的按钮返回。"""
    _archive_once()
    return _decide_options(host, prof, state, timeout=timeout)


def _decide_overlay(host, prof, state, timeout=120):
    """只读的查看界面（卡组/抽牌堆/弃牌堆）：关掉它，回到原来的界面。

    这些是玩家主动按 Q/A/D 打开的，AI 正常不会进去；万一是误按进去的，
    得能自己退出来 —— 否则会一直对着一个「没有可选项」的界面空转。
    关它的键就是打开它的键（同一个键开/关）。
    """
    return "close_overlay", 0, "(关掉只读查看界面)"


def _decide_card_reward(host, prof, state, timeout=120):
    """战斗胜利后的「选择一张牌」子界面。

    先只做**跳过**（Esc）：这个界面的确认键还没实测过（横幅下三张牌 + 底部提示
    Esc=跳过），盲按方向键+确认可能误拿或误跳，先保证流程不断、不卡死。
    拿牌要等这个界面的按键实测之后再补。
    """
    if "skip_reward" in prof.get("actions", {}):
        return "skip_reward", 0, "(卡牌奖励：跳过，先保证流程不断)"
    return None, 0, ""


_OTHER_N = {"n": 0}


def _decide_other(host, prof, state, timeout=120):
    """认不出的界面：**前两帧不动，第 3 帧按 Esc 退出去**。

    为什么不一认出就按 Esc：实测会在战斗中把暂停菜单打开，下一帧又把暂停菜单
    判成 other、再按 Esc，越按越乱。
    为什么最终还是要按：设置页 / 只读面板这类没有被识别的界面，不动就永久卡住
    （实测卡在设置页空转了 6 轮）。
    """
    _OTHER_N["n"] += 1
    if _OTHER_N["n"] >= 3 and "cancel" in prof.get("actions", {}):
        _OTHER_N["n"] = 0
        return "cancel", 0, "(连续 3 帧认不出 → Esc 退出)"
    return None, 0, ""


# 界面 → 策略。**没登记 = 这个界面还没做策略 = 本帧不动**。
# 注册表而不是 if/elif 链：加界面只加一个函数 + 一行登记，不动已有分支。
_DECIDERS = {
    SCENE_BATTLE: _decide_battle,
    SCENE_MAP: _decide_map,
    SCENE_EVENT: _decide_options,
    SCENE_REWARD: _decide_options,
    SCENE_TREASURE: _decide_options,
    SCENE_BOSS_RELIC: _decide_options,
    SCENE_CARD_REWARD: _decide_card_reward,
    SCENE_OTHER: _decide_other,
    SCENE_REST: _decide_options,
    SCENE_SHOP: _decide_options,
    SCENE_CHAR_SELECT: _decide_char_select,
    SCENE_GAMEOVER: _decide_gameover,
    SCENE_DECK: _decide_overlay,
}


# ---------------------------------------------------------------- 执行


def action_keys(prof, action):
    """动作名 → 按键序列。返回 (keys, 说明) 或 (None, 原因)。

    出牌是三段式（2026-12-08 真机实测）：
        数字键「选」牌（不是打出）→ 方向键选目标 → Space 确认
    动作名格式：
        play_card_3             技能/能力牌，目标自己 → ["3", "space"]
        play_card_3>enemy_1     攻击牌，目标左侧敌人 → ["3", "left", "space"]
        end_turn                → ["e"]
        confirm_card            已选中待确认 → ["space"]
        select_card_3           「再选一张牌」子界面 → 方向键移到第3张 + 确认
    """
    name, _, target = (action or "").partition(">")
    name, target = name.strip(), target.strip()

    # 「选第 n 项」：pick_<n>_c<当前高亮>。按差值走最短方向键，再确认。
    m = re.match(r"pick_(\d+)(?:_c(\d+))?$", name)
    if m:
        n = max(1, int(m.group(1)))
        cur = int(m.group(2) or 0)
        cur = max(cur, 1)  # 没读到高亮 → 当成从第 1 项开始
        delta = n - cur
        nav = (
            [prof["actions"]["down"]["key"]] * delta
            if delta > 0
            else [prof["actions"]["up"]["key"]] * (-delta)
        )
        return nav + [
            prof["actions"]["confirm"]["key"]
        ], f"从第 {cur} 项移到第 {n} 项 → 确认"

    # 选牌子子界面：**数字键无效**，是方向键移高亮 + 确认。
    # 实测进入时第一张已是绿色高亮，按数字键毫无反应，卡了 6 轮。
    if name.startswith("select_card_"):
        try:
            n = int(name.rsplit("_", 1)[1])
        except ValueError:
            return None, f"动作名 {name!r} 解析不出序号"
        spec = prof.get("actions", {}).get(name) or {}
        nav = spec.get("nav", "right")
        ck = spec.get("confirm_key") or prof["actions"]["confirm"]["key"]
        sk = spec.get("select_key")
        # 实测（2026-12-08）：战斗内「选择1张牌来丢弃」要**三段**——
        # 方向键移到那张 → Space 选中（右侧才冒出绿色对勾 + Enter）→ Enter 提交。
        # 少了中间的 Space，方向键只是挪高亮，Enter 没反应，整局卡在选牌界面。
        keys = [nav] * (n - 1) + ([sk] if sk else []) + [ck]
        return keys, f"方向键移到第 {n} 张" + ("→ 选中 → 确认" if sk else " → 确认")

    spec = prof["actions"].get(name)
    if not spec:
        return None, f"动作 {name!r} 不在配置里"
    if "keys" in spec:  # 复合动作：一次发一串键
        return list(spec["keys"]), "多键"
    if "key" in spec:
        return [spec["key"]], "单键"

    card = spec.get("card")
    if card is None:
        return None, f"动作 {name!r} 既没有 key 也没有 card"
    digits = {
        1: "1",
        2: "2",
        3: "3",
        4: "4",
        5: "5",
        6: "6",
        7: "7",
        8: "8",
        9: "9",
        10: "0",
    }
    keys = [digits.get(int(card), str(card))]
    if target:
        tkey = (prof.get("target_keys") or {}).get(target)
        if not tkey:
            return None, f"目标 {target!r} 没有配置方向键"
        keys.append(tkey)
    if spec.get("confirm", True):
        keys.append(spec.get("confirm_key") or prof["actions"]["confirm"]["key"])
    return keys, f"选第 {card} 张" + (f" → {target}" if target else " → 自己")


def before_input(host, prof, hwnd=None, action=None, state=None):
    """按键前必做：确保游戏在**纯键盘模式**。

    **这是整个执行链最容易漏的一步**（用户指出）：
    鼠标点击会切到「鼠标+键盘」模式，那时这批键含义全变 ——
        Enter → 聊天输入框（不是确认）
        Tab   → 悬停提示（不是地图）
        数字键 → 无效

    **为什么按左不按右**：选牌/出牌界面打开时高亮默认停在最左边那张，
    按左在边界上不移动（安全）；按右会把高亮挪走一格，后面的按键全错位。

    **但菜单界面不能按**：地图上的左键会把选中节点挪到另一个可达节点上，
    于是「确认当前节点」变成了「确认它隔壁那个」。所以菜单动作直接跳过 ——
    菜单的方向键/空格在两种模式下含义相同，不需要这份保险。
    """
    if str(action or "").startswith(("pick_", "map_")):
        return
    # **已选中一张牌等确认时绝对不能按方向键**：方向键是「换目标」，
    # 会把箭头从敌人挪走，接下来的确认就无效了（实测就这样卡了十几轮）。
    if (state or {}).get("target_arrow") is True:
        return
    if not prof.get("ensure_keyboard_mode", True):
        return
    try:
        import pyautogui
    except ImportError:
        return
    pyautogui.keyDown("left")
    time.sleep(0.05)
    pyautogui.keyUp("left")
    time.sleep(0.18)

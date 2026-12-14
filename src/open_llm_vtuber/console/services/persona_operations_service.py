"""角色存档 / 训练档案的业务层：列表、保存、读取、删除与同步。

从 panel.py 的人设域抽出，刻意不依赖 panel / panel_events：
- 两套库的读写、conf 快照、在线档案判定、参数规范化、日志全部按调用时注入；
- persona_path 只用于「库文件是否已存在」这一处判断，其余读写走注入函数；
- 本模块不启动服务、不读真实 conf、不碰真实存档。

关键行为（与旧 panel 逐字一致，勿改）：
- persona_ensure 先读库；库文件已存在就原样返回，只有文件不存在时才用当前
  conf 生成「初始人设」并写角色库（训练库不初始化）。
- persona_save 只收运行层：覆盖时没带的字段保留原值，params 只有传 dict 才整体替换；
  旧前端的 style_system 仍并进提示词；conf_uid 非法直接拒绝。
- train_save 只收训练层：覆盖是整条重建，没带的 train_prompt / style_system 写成空串。
- persona_delete 只在 active 且未 force 时拒绝；train_delete 没有 active 概念。
- train_sync 只写实际变化的字段，字段没变时不落盘。
"""

import os
import re
import time

PERSONA_MAX = 60

# 存档名同时是模型名的一段，而 Ollama 只收 A-Za-z0-9 . _ - /，
# 所以名字从源头就卡成 ASCII：英文写不进去的，训出来的模型名也拼不出来。
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$")


def lib_name_clean(name):
    """把名字里的连续空白压成一个空格（两侧去干净）。"""
    return re.sub(r"\s+", " ", str(name or "")).strip()


def name_norm(name, *, clean=lib_name_clean):
    """把名字收拾成能进模型名的形状：空格换连字符、砍掉首尾杂符。"""
    s = re.sub(r"\s+", "-", clean(name))
    s = re.sub(r"-{2,}", "-", s)
    return s.strip("-._")


def name_check(name, what="档案名", *, name_re=NAME_RE):
    if name_re.match(name or ""):
        return None
    return (
        f"{what}只能用 字母 / 数字 / . _ -，32 字以内，且不能以符号开头。"
        f"模型名会原样用它，Ollama 不接受中文；中文说明请写「备注」。"
    )


def num_params(params):
    """Modelfile 里的参数是字符串，库里可能存的是数字，比较前统一成 float。"""
    out = {}
    for k, v in (params or {}).items():
        try:
            out[k] = round(float(v), 6)
        except (TypeError, ValueError):
            out[k] = str(v)
    return out


def chara_snapshot(conf, *, get_path, conf_fields, split_persona, merge_prompt):
    """角色存档的快照：只看 conf.yaml 的运行层字段。

    v8 起「输出约束」并进了「提示词」，所以这里只给合并后的一整段：
    旧 conf 里如果还带着哨兵块，split 之后照样并回来。
    模型不在里面：那是线上组合，存档不记（v7 起）。"""
    raw = get_path(conf, conf_fields["character.persona_prompt"], "") or ""
    persona, style = split_persona(raw)
    return {
        "system_prompt": merge_prompt(persona, style),
        "character_name": get_path(conf, conf_fields["character.character_name"], "")
        or "",
        "human_name": get_path(conf, conf_fields["character.human_name"], "") or "",
        "live2d": get_path(conf, conf_fields["character.live2d_model_name"], "") or "",
    }


def persona_ensure(
    *, lib, persona_path, load_conf, snapshot, parse_modelfile, num_params, write, log
):
    """第一次打开时，把现在这套配置备份成角色存档的「初始人设」。

    **只碰角色存档**：训练档案库是另一套库，它的初始内容由用户自己写/自己存，
    这里不代劳（2026-10-22 起）。"""
    data = lib()
    if os.path.exists(persona_path):
        return data
    snap = snapshot(load_conf())
    if not snap["system_prompt"]:
        return data
    entry = {
        "name": "初始人设",
        "saved_at": time.strftime("%Y-%m-%d %H:%M"),
        "ts": round(time.time(), 3),
        "note": "首次打开时从 conf.yaml 自动备份",
    }
    entry.update(snap)
    entry["params"] = num_params(parse_modelfile().get("params") or {})
    data["items"].append(entry)
    write(data)

    log(
        "存档已初始化：当前配置存成「初始人设」（只写角色存档，训练档案库不碰）",
        "persona",
    )
    return data


def persona_list(
    conf=None, *, ensure, load_conf, snapshot, online_persona, num_params, lib_name_key
):
    data = ensure()
    if conf is None:
        conf = load_conf()
    cur = snapshot(conf)
    onp = online_persona()
    out = []
    for it in data["items"]:
        system = it.get("system_prompt") or ""
        # v8 起只有一个「提示词」：active 只比它 + Live2D 两样。
        # 模型不参与（v7 起存档不记模型名）：它由直播间页「上播」决定。
        active = (
            system.strip() == cur["system_prompt"].strip()
            and (it.get("live2d") or "") == cur["live2d"]
        )
        out.append(
            {
                "name": it.get("name") or "",
                "system_chars": len(system.strip()),
                "style_chars": 0,  # v8 前是「输出约束」字数，已并进 system_chars
                "params": num_params(it.get("params") or {}),
                "saved_at": it.get("saved_at") or "",
                "ts": it.get("ts") or 0,
                "note": it.get("note") or "",
                "character_name": it.get("character_name") or "",
                "human_name": it.get("human_name") or "",
                "live2d": it.get("live2d") or "",
                "conf_uid": it.get("conf_uid") or "",
                "active": bool(cur["system_prompt"]) and active,
                # 线上模型名里的档案段说了算：两份存档 system 只差一个换行时，上面那套比对会指错
                "online": bool(onp)
                and lib_name_key(it.get("name")) == lib_name_key(onp),
            }
        )
    out.sort(key=lambda x: (x["ts"], x["saved_at"]), reverse=True)
    # 运行层完全相同的条目可能不止一条，只认最新的那条
    seen = False
    for it in out:
        if it["active"]:
            if seen:
                it["active"] = False
            seen = True
    return out


def train_list(*, lib, online_persona, lib_name_key):
    data = lib()
    onp = online_persona()
    out = []
    for it in data["items"]:
        style = (it.get("style_system") or "").strip()
        out.append(
            {
                "name": it.get("name") or "",
                "train_chars": len((it.get("train_prompt") or "").strip()),
                "style_chars": len(style),
                "saved_at": it.get("saved_at") or "",
                "ts": it.get("ts") or 0,
                "note": it.get("note") or "",
                # 「哪份训练档案正在用」只看模型名的档案段（online）。训练档案不参与线上配置，
                # 所以没有 active 这个字段。
                "online": bool(onp)
                and lib_name_key(it.get("name")) == lib_name_key(onp),
            }
        )
    out.sort(key=lambda x: (x["ts"], x["saved_at"]), reverse=True)
    return out


def persona_save(
    body,
    *,
    ensure,
    name_norm,
    name_check,
    persona_max,
    lib_name_key,
    merge_prompt,
    write,
    log,
    list_fn,
):
    """存「角色存档」：只收运行层，训练字段一律忽略。

    前端就算还在 body 里带「模型」，这里也不收 —— v7 起存档不记模型（归线上组合）。"""
    name = name_norm(body.get("name"))
    sp = body.get("system_prompt")
    if sp is None:
        sp = body.get("prompt")  # 旧前端兼容
    sp = (sp or "").strip()
    if not name:
        return {"ok": False, "msg": "先给这个存档起个名字，方便以后回溯"}
    err = name_check(name, "角色存档名")
    if err:
        return {"ok": False, "msg": err}
    if len(name) > persona_max:
        return {"ok": False, "msg": f"名字太长（{len(name)} 字），{persona_max} 字以内"}
    if not sp:
        return {"ok": False, "msg": "系统提示词是空的，没什么可存的"}

    data = ensure()
    key = lib_name_key(name)
    same = next(
        (it for it in data["items"] if lib_name_key(it.get("name")) == key), None
    )
    if same and not body.get("overwrite"):
        return {
            "ok": False,
            "exists": True,
            "name": same.get("name"),
            "msg": f"角色存档里已经有个叫「{same.get('name')}」的（{same.get('saved_at')}），"
            f"换个名字，或者确认覆盖",
        }

    # 覆盖时没带的字段保留原值，避免只改提示词却把角色名 / Live2D 清空
    def _field(k):
        v = body[k] if k in body else (same or {}).get(k)
        return (v or "").strip()

    # 采样参数不跟着上面那套「没带就留原值」：它是整组一起改的，
    # 传了空 dict 说明前端清空了，不该再找回旧值。
    ps = body.get("params")
    if isinstance(ps, dict):
        params = ps
    else:
        params = (same or {}).get("params") or {}

    # v8 起只剩一个「提示词」框。刷新前的旧页面还会带 style_system，
    # 有内容就并到末尾 —— 不然那段约束会随着这次保存凭空消失。
    sp = merge_prompt(sp, body.get("style_system"))

    # 会话标识（conf_uid）：决定聊天历史/记忆域，跟角色存档走。可留空（出包时会拦），
    # 但填了就得合格式；覆盖时没带就留原值，避免只改提示词却把记忆域清掉。
    conf_uid = body.get("conf_uid")
    if conf_uid is None:
        conf_uid = (same or {}).get("conf_uid") or ""
    conf_uid = (conf_uid or "").strip()
    if conf_uid and not re.match(r"^[a-z][a-z0-9_-]{2,23}$", conf_uid):
        return {
            "ok": False,
            "msg": "会话标识（conf_uid）只能是 3~24 位小写字母/数字/连字符（它同时是聊天历史目录名）",
        }

    entry = {
        "name": same.get("name") if same else name,
        "system_prompt": sp + "\n",
        # style_system 不再写入：这个字段只剩「读旧数据」一个用途（见 _persona_v8）
        "params": params,
        "character_name": _field("character_name"),
        "human_name": _field("human_name"),
        "live2d": _field("live2d"),
        "conf_uid": conf_uid,
        "saved_at": time.strftime("%Y-%m-%d %H:%M"),
        "ts": round(time.time(), 3),
    }
    if same:
        same.update(entry)
        msg = f"已覆盖角色存档「{entry['name']}」"
    else:
        data["items"].append(entry)
        msg = f"已保存角色存档「{name}」，库里共 {len(data['items'])} 条"
    write(data)
    log(msg, "persona")
    return {"ok": True, "msg": msg, "name": entry["name"], "items": list_fn()}


def train_save(
    body, *, name_norm, name_check, persona_max, lib_name_key, lib, write, log, list_fn
):
    """存「训练档案」：只收训练层（人设 + teacher输出约束），不碰 conf.yaml、不碰角色存档。"""
    name = name_norm(body.get("name"))
    tp = (body.get("train_prompt") or "").strip()
    style = (body.get("style_system") or "").strip()
    if not name:
        return {"ok": False, "msg": "先给这份训练档案起个名字（建议和角色存档同名）"}
    err = name_check(name, "训练档案名")
    if err:
        return {"ok": False, "msg": err}
    if len(name) > persona_max:
        return {"ok": False, "msg": f"名字太长（{len(name)} 字），{persona_max} 字以内"}
    if not tp and not style:
        return {"ok": False, "msg": "人设和 teacher输出约束都是空的，没什么可存的"}

    data = lib()
    key = lib_name_key(name)
    same = next(
        (it for it in data["items"] if lib_name_key(it.get("name")) == key), None
    )
    if same and not body.get("overwrite"):
        return {
            "ok": False,
            "exists": True,
            "name": same.get("name"),
            "msg": f"训练档案里已经有个叫「{same.get('name')}」的（{same.get('saved_at')}），"
            f"换个名字，或者确认覆盖",
        }
    entry = {
        "name": same.get("name") if same else name,
        "train_prompt": tp + ("\n" if tp else ""),
        "style_system": style + ("\n" if style else ""),
        "saved_at": time.strftime("%Y-%m-%d %H:%M"),
        "ts": round(time.time(), 3),
    }
    if same:
        same.update(entry)
        msg = f"已覆盖训练档案「{entry['name']}」"
    else:
        data["items"].append(entry)
        msg = f"已保存训练档案「{name}」，库里共 {len(data['items'])} 份"
    write(data)
    log(msg, "persona")
    return {"ok": True, "msg": msg, "name": entry["name"], "items": list_fn()}


def persona_find(name, *, ensure, lib_name_key):
    key = lib_name_key(name)
    if not key:
        return None, None
    data = ensure()
    return data, next(
        (x for x in data["items"] if lib_name_key(x.get("name")) == key), None
    )


def train_find(name, *, lib, lib_name_key):
    key = lib_name_key(name)
    if not key:
        return None, None
    data = lib()
    return data, next(
        (x for x in data["items"] if lib_name_key(x.get("name")) == key), None
    )


def train_touch(data, it, changed, label, *, write, log):
    if not changed:
        return {
            "sync": True,
            "changed": False,
            "sync_name": it.get("name"),
            "sync_msg": f"训练档案「{it.get('name')}」没变",
        }
    it["saved_at"] = time.strftime("%Y-%m-%d %H:%M")
    it["ts"] = round(time.time(), 3)
    write(data)
    log(
        f"已把{label}同步回训练档案「{it.get('name')}」（{', '.join(changed)}）",
        "persona",
    )
    return {
        "sync": True,
        "changed": True,
        "sync_name": it.get("name"),
        "sync_msg": f"已更新训练档案「{it.get('name')}」",
    }


def train_sync(name, body, *, find, touch):
    """保存训练档案后，只把训练层写回**训练档案库**。conf.yaml 一个字不碰。"""
    data, it = find(name)
    if not it:
        return {
            "sync": False,
            "sync_msg": f"训练档案里没有「{name}」，这次改动没有落库" if name else "",
        }
    changed = []
    for field in ("train_prompt", "style_system"):
        if field not in body:
            continue
        v = (body.get(field) or "").strip()
        if (it.get(field) or "").strip() != v:
            it[field] = v + ("\n" if v else "")
            changed.append(field)
    return touch(data, it, changed, "训练档案")


def active_chara(*, list_fn, find):
    """与当前 conf 一致的那条角色存档。

    直接复用 persona_list() 的判定，保证训练页默认档案和角色页那个「当前生效」是同一个名字
    （内容完全相同的两条存档，手写遍历会取到最早那条，对不上）。"""
    for p in list_fn():
        if p.get("active"):
            _d, it = find(p["name"])
            return it
    return None


def train_default(*, lib, online_persona, lib_name_key):
    """训练页那两个框的初始值 —— **只从训练档案里取**。

    ① 模型名反推出的那份训练档案（"线上模型是它训的"这个信息本来就属于训练侧）；
    ② 没有就取最近保存的一份；
    ③ 库里空着就返回空 —— 不拿线上的文字来凑，要写就自己写。
    """
    items = lib()["items"]
    hit = None
    onp = online_persona()
    if onp and items:
        hit = next(
            (x for x in items if lib_name_key(x.get("name")) == lib_name_key(onp)), None
        )
    if hit is None and items:
        # 兜底：取最近保存的那份。用户刚点完「保存训练档案」，那就是他现在的意图。
        hit = max(items, key=lambda x: (x.get("ts") or 0))
    hit = hit or {}
    return {
        "name": hit.get("name") or "",
        "train_prompt": (hit.get("train_prompt") or "").strip(),
        "style_system": (hit.get("style_system") or "").strip(),
    }


def persona_load(name, *, ensure, lib_name_key):
    key = lib_name_key(name)
    for it in ensure()["items"]:
        if lib_name_key(it.get("name")) == key:
            return {"ok": True, "item": it}
    return {"ok": False, "msg": f"角色存档里没有「{name}」"}


def train_load(name, *, lib, lib_name_key):
    key = lib_name_key(name)
    for it in lib()["items"]:
        if lib_name_key(it.get("name")) == key:
            return {"ok": True, "item": it}
    return {"ok": False, "msg": f"训练档案里没有「{name}」"}


def persona_delete(name, force=False, *, ensure, list_fn, lib_name_key, write, log):
    """删一份角色存档。

    只拦一种：**这份的内容就是 conf 里正在用的那段提示词**（active）。删除后线上照跑，
    但以后没法再用这份存档把配置切回来。走「先拒一次 → 前端二次确认 → force」。

    `online`（模型名里那段档案名）**不拦**：它只说明「这个权重是哪份训出来的」，
    删掉存档不影响线上任何一个字节。"""
    key = lib_name_key(name)
    data = ensure()
    me = next((r for r in list_fn() if lib_name_key(r.get("name")) == key), None)
    if me and me.get("active") and not force:
        return {
            "ok": False,
            "need_force": True,
            "msg": f"「{me.get('name')}」的内容就是线上现在用的那段提示词。"
            f"删掉它线上照跑（文本还在 conf 里），但以后没法再用这份存档切回来了，"
            f"存档里的采样参数也会跟着没。",
        }
    keep = [it for it in data["items"] if lib_name_key(it.get("name")) != key]
    if len(keep) == len(data["items"]):
        return {"ok": False, "msg": f"角色存档里没有「{name}」"}
    data["items"] = keep
    write(data)
    log(f"已删除角色存档「{name}」（配置和训练档案都没动）", "persona")
    return {"ok": True, "msg": f"已删除角色存档「{name}」", "items": list_fn()}


def train_delete(name, *, lib, lib_name_key, write, log, list_fn):
    key = lib_name_key(name)
    data = lib()
    keep = [it for it in data["items"] if lib_name_key(it.get("name")) != key]
    if len(keep) == len(data["items"]):
        return {"ok": False, "msg": f"训练档案里没有「{name}」"}
    data["items"] = keep
    write(data)
    log(f"已删除训练档案「{name}」（配置和角色存档都没动）", "persona")
    return {"ok": True, "msg": f"已删除训练档案「{name}」", "items": list_fn()}

"""直播档案库与上播状态的存储层。

从 panel.py 的直播档案段抽出，刻意不依赖 panel / panel_events：
- 库路径、JSON 读写、id 正则、聊天历史目录全部由调用方注入；
- 本模块只做读写、状态合并与列表投影，不启动服务、不写真实 conf、
  不触发上播 / 下线，也不 import prompt_stack。

关键行为（与旧 panel 逐字一致，勿改）：
- 库缺失时返回 {"version": 1, "items": []}，且不落盘；
- 状态文件缺失 / 解析失败 / 结构不是 dict 时一律按空状态处理，不写日志；
- ever 只增不减：set_state 未给 ever 时与现有集合取并集，给了就整组替换；
- list 的 on_air / retired / draft 判定含旧的 has_been_on_air 兼容位，
  prompt_bundle 缺省为 None，按 (created_at, id) 倒序；
- check_id 依次判格式、重名、聊天历史目录，返回空串表示可用。
"""

import json
import os


def live_profile_lib(path, *, read_json):
    """读档案库；缺失或结构不合规由 read_json 退回默认库。"""
    return read_json(path, {"version": 1, "items": []})


def live_profile_write(path, lib, *, write_json):
    write_json(path, lib)


def live_profile_state(path):
    """上播状态：{"on_air": 档案 id, "ever": [上播过的 id...]}。

    状态是运行时的事，不进档案记录 —— 档案内容冻结，连一个状态位都不该动。
    任何读取异常都按空状态处理，与旧实现一致。
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f) or {}
    except Exception:  # noqa: BLE001
        d = {}
    ever = [str(x) for x in (d.get("ever") or []) if x]
    return {"on_air": str(d.get("on_air") or "").strip(), "ever": ever}


def live_profile_set_state(path, onair, ever=None, *, read_state, write_json):
    """记一次上播状态。ever 只增不减：草稿与「播过」的区别全靠它。"""
    cur = read_state()
    ids = set(cur["ever"] if ever is None else ever)
    if onair:
        ids.add(onair)
    write_json(path, {"on_air": onair or "", "ever": sorted(ids)})


def live_profile_onair(read_state):
    """当前上播的档案 id；没有就是空串。"""
    return read_state()["on_air"]


def live_profile_list(*, read_state, read_lib):
    """档案列表投影：状态、绑定包与展示字段，按建档时间倒序。"""
    st = read_state()
    onair = st["on_air"]
    ever = set(st["ever"])
    out = []
    for it in read_lib()["items"]:
        pid = it.get("id") or ""
        if pid == onair:
            status = "on_air"
        # has_been_on_air 是 2026-11-02 上午那一版的字段，已迁到状态文件；留着兼容读到旧库
        elif pid in ever or it.get("has_been_on_air"):
            status = "retired"
        else:
            status = "draft"
        out.append(
            {
                "id": pid,
                "label": it.get("label") or pid,
                "note": it.get("note") or "",
                "created_at": it.get("created_at") or "",
                "forked_from": it.get("forked_from") or "",
                "persona": it.get("persona") or {},
                "voice": it.get("voice") or {},
                "model": it.get("model") or {},
                # 这份档案上线时用哪个提示词包。旧档案没有这一栏（建包之前建的），
                # 界面上要能看出「它没绑包，不能上播」，而不是等到点按钮才报错。
                "prompt_bundle": it.get("prompt_bundle") or None,
                "status": status,
                "on_air": pid == onair,
            }
        )
    out.sort(key=lambda x: (x["created_at"], x["id"]), reverse=True)
    return out


def live_profile_check_id(pid, lib, *, id_re, chat_history):
    """id 能不能用。返回空串 = 通过，否则是给用户看的原因。"""
    if not id_re.match(pid or ""):
        return "id 只能用 3~24 位小写字母 / 数字 / 连字符，并且以字母或数字开头"
    if any((x.get("id") or "") == pid for x in lib["items"]):
        return f"已经有叫「{pid}」的档案了，换一个 id"
    if os.path.isdir(os.path.join(chat_history, pid)):
        return (
            f"聊天历史里已经有个 {pid} 目录（可能是别的角色留下的），"
            f"换个 id，别把两份历史混到一块"
        )
    return ""

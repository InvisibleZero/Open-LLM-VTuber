"""角色存档 / 训练档案两套 JSON 库的读写与版本迁移。

从 panel.py 的人设域抽出，刻意不依赖 panel / panel_events：
- 库路径、日志回调、旧库迁移所需的 conf 快照、训练库读写都由调用方注入；
- 本模块只做纯文本处理与 JSON 库读写，不启动服务、不读真实日志、不碰真实存档。

关键行为（与旧 panel 逐字一致，勿改）：
- 角色库缺省按 v7 读入，随即走 v8 迁移（空库也会落盘）；训练库缺省 v1，不落盘。
- 迁移只对 version < 8 的老数据生效；v5/v6 的跨库搬迁是**故意保留**的旧行为。
- 写库是 tmp + os.replace，**不做 .bak 备份**（与 panel.atomic_write 不同）。
"""

import json
import os
import re
import time

STYLE_BEGIN = "### >>> ONLINE-STYLE >>>"
STYLE_END = "### <<< ONLINE-STYLE <<<"
STYLE_RE = re.compile(
    r"\n*^### (?:>>>|<<<)[ \t]*(?:ONLINE|MILI)-STYLE[ \t]*(?:>>>|<<<)[ \t]*\n(.*?)^### (?:>>>|<<<)[ \t]*(?:ONLINE|MILI)-STYLE[ \t]*(?:>>>|<<<)[ \t]*\n?",
    re.DOTALL | re.MULTILINE,
)


def split_persona(text):
    """拆成 (纯人设, 线上输出约束)。没找到哨兵块时后者返回 None，表示「还没配过线上约束」。"""
    t = text or ""
    m = STYLE_RE.search(t)
    if not m:
        return t.strip("\n"), None
    persona = (t[: m.start()] + t[m.end() :]).strip("\n")
    return persona, m.group(1).strip("\n")


def join_persona(persona, style):
    """把线上输出约束拼回人设末尾。幂等：约束为空就返回原样的人设。"""
    p = split_persona(persona)[0]  # 万一传进来的已经带块，先剥掉再拼，避免嵌套
    s = (style or "").strip("\n")
    if not s:
        return p
    return f"{p}\n\n{STYLE_BEGIN}\n{s}\n{STYLE_END}\n"


def merge_prompt(persona, style):
    """把两段拼成一整段提示词（v8 起界面上只有一个框）。

    和 join_persona 的区别：这个**不加哨兵块**，纯粹两段文字接起来。
    空段直接跳过，所以两段都空时返回空串。"""
    parts = [(persona or "").strip("\n"), (style or "").strip("\n")]
    return "\n\n".join(p for p in parts if p).strip("\n")


def lib_name_key(name):
    """判重键：不管大小写、也不管空格落在哪 —— "Mili v2" / "mili  V2" / "miliV2" 算同一个。"""
    return re.sub(r"\s+", "", str(name or "")).casefold()


def _log(log, text, tag):
    if log is not None:
        log(text, tag)


def _load_lib(path, fallback, log=None):
    """读库：文件缺失/解析失败/结构不对都退回 fallback；失败原因照旧写日志。"""
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and isinstance(data.get("items"), list):
                return data
        except Exception as e:
            _log(log, f"{os.path.basename(path)} 读取失败，按空库处理：{e}", "error")
    return fallback


def _save_lib(path, data):
    """写库：tmp + os.replace，不留 .bak（存档库与 backup() 的备份策略无关）。"""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def _v6_upgrade(data, *, persona_path, read_train, write_train, log=None):
    """v5 → v6：输出约束与采样参数回到角色存档。

    初值从同名训练档案复制（那正是 v5 时它们在的地方），之后两边各管各的：
    训练档案只管 teacher 和样本，角色存档只管线上。
    """
    tdata = read_train()
    tmap = {lib_name_key(x.get("name")): x for x in tdata["items"]}
    for it in data["items"]:
        src = tmap.get(lib_name_key(it.get("name"))) or {}
        if "style_system" not in it:
            it["style_system"] = (src.get("style_system") or "").strip()
        if "params" not in it:
            it["params"] = dict(src.get("params") or {})
    dropped = 0
    for x in tdata["items"]:
        if "params" in x:
            x.pop("params")
            dropped += 1
    if dropped:
        write_train(tdata)
    data["version"] = 6
    _save_lib(persona_path, data)
    _log(
        log,
        f"存档升到 v6：输出约束和采样参数归角色存档（{len(data['items'])} 条）",
        "persona",
    )
    return data


def _persona_v7(data, *, persona_path, log=None):
    """v6 → v7：角色存档去掉「模型」字段。

    模型是**线上组合**的一部分（conf 里正在跑哪个权重），不是「这个人是谁」的一部分。
    存档里留一份模型名，等于同一个事实存两份：概览切一次模型就得反写一遍所有存档，
    而且「与当前配置一致」这种标记会因为模型名对不上而永远判错。
    现在要换模型只有一条路：直播间页「上播」。"""
    dropped = 0
    for it in data.get("items", []):
        if "llm_model" in it:
            it.pop("llm_model")
            dropped += 1
    data["version"] = 7
    _save_lib(persona_path, data)
    if dropped:
        _log(
            log,
            f"角色存档升到 v7：去掉 {dropped} 条里的「模型」字段（模型归线上组合，不归存档）",
            "persona",
        )
    return data


def _persona_v8(data, *, persona_path, log=None):
    """v7 → v8：线上「系统提示词」和「输出约束」合并成一个「提示词」。

    界面上本来就是两段拼成一整段发出去的（哨兵块只是给程序留的切分口），
    分成两个框只会让人以为它们是两件事。这里把 style_system 的内容并到
    system_prompt 末尾，字段删掉；哨兵块解析保留，用来兼容 conf 里的旧配置。
    """
    merged = 0
    for it in data.get("items", []):
        style = (it.pop("style_system", None) or "").strip()
        if not style:
            continue
        base = (it.get("system_prompt") or "").rstrip()
        it["system_prompt"] = (base + "\n\n" + style).strip() + "\n"
        merged += 1
    data["version"] = 8
    _save_lib(persona_path, data)
    if merged:
        _log(
            log, f"角色存档升到 v8：{merged} 条的「输出约束」并进「提示词」", "persona"
        )
    return data


def _persona_migrate(
    data, *, persona_path, snapshot, read_train, write_train, log=None
):
    """v1 只存提示词和名字/称呼；v2 补 Live2D、输出约束、采样参数；v3 曾补 LLM 模型；
    v4 拆成 system/train 两份；v5 把训练层整个搬去 train_lib.json；
    v6 把输出约束和采样参数搬回角色存档（训练档案只留人设 + teacher输出约束）；
    v7 把「模型」拿掉 —— 存档只描述这个人是谁，跑到哪个权重上是线上组合的事；
    **v8 把线上「系统提示词」和「输出约束」合成一个「提示词」**（界面上两个框合并）。

    ⚠ 唯一一处**故意保留的跨库写**：v5/v6 的搬迁必须动 train_lib（当年两套数据混在一起）。
    只对 version < 8 的老数据生效，当前库已是 v8，这条路走不到；
    新代码请一律不要在这里碰训练档案。
    """
    ver = data.get("version", 1)
    if ver >= 8:
        return data
    if ver >= 7:
        return _persona_v8(data, persona_path=persona_path, log=log)
    if ver >= 6:
        return _persona_v8(
            _persona_v7(data, persona_path=persona_path, log=log),
            persona_path=persona_path,
            log=log,
        )
    if ver == 5:
        return _persona_v7(
            _v6_upgrade(
                data,
                persona_path=persona_path,
                read_train=read_train,
                write_train=write_train,
                log=log,
            ),
            persona_path=persona_path,
            log=log,
        )
    if snapshot is None:
        raise ValueError("旧版角色库迁移需要 conf 快照（snapshot）")
    snap = snapshot()
    movers = []
    for it in data["items"]:
        if ver < 2:
            it.setdefault("live2d", snap["live2d"])
        p = it.get("prompt") or it.get("system_prompt") or ""
        it.setdefault("system_prompt", p)
        movers.append(
            {
                "name": it.get("name") or "",
                "train_prompt": it.pop("train_prompt", None) or p,
                "style_system": it.pop("style_system", None) or "",
                "params": it.pop("params", None) or {},
                "saved_at": it.get("saved_at") or "",
                "ts": it.get("ts") or 0,
            }
        )
        it.pop("prompt", None)  # v4 的兼容别名，v5 起彻底不要了
    data["version"] = 5
    _save_lib(persona_path, data)

    # 训练档案库：同名的已存在就不动，免得覆盖用户后来改过的那份
    tdata = read_train()
    have = {lib_name_key(x.get("name")) for x in tdata["items"]}
    added = 0
    for m in movers:
        if not m["train_prompt"].strip() and not m["style_system"].strip():
            continue
        if lib_name_key(m["name"]) in have:
            continue
        tdata["items"].append(
            {
                "name": m["name"],
                "train_prompt": m["train_prompt"],
                "style_system": m["style_system"],
                "params": m["params"],
                "saved_at": m["saved_at"] or time.strftime("%Y-%m-%d %H:%M"),
                "ts": m["ts"] or round(time.time(), 3),
                "note": f"从人设库 v{ver} 拆出来的训练层",
            }
        )
        have.add(lib_name_key(m["name"]))
        added += 1
    if added:
        write_train(tdata)
    _log(
        log,
        f"存档拆成两套：角色 {len(data['items'])} 条（persona_lib.json）、"
        f"训练 {added} 条搬进 train_lib.json",
        "persona",
    )
    return _persona_v8(
        _persona_v7(
            _v6_upgrade(
                data,
                persona_path=persona_path,
                read_train=read_train,
                write_train=write_train,
                log=log,
            ),
            persona_path=persona_path,
            log=log,
        ),
        persona_path=persona_path,
        log=log,
    )


def persona_lib(
    path, *, train_path, snapshot=None, log=None, read_train=None, write_train=None
):
    """读角色存档并按版本迁移。

    path / train_path 是两套库的位置；snapshot 只在 v1~v4 的拆分迁移里用到，
    由调用方按当前 conf 生成；read_train / write_train 可注入，便于外部替换。
    默认实现直接按 train_path 读写训练库。
    """
    if read_train is None:

        def read_train():
            return train_lib(train_path, log=log)

    if write_train is None:

        def write_train(data):
            train_write(train_path, data)

    return _persona_migrate(
        _load_lib(path, {"version": 7, "items": []}, log=log),
        persona_path=path,
        snapshot=snapshot,
        read_train=read_train,
        write_train=write_train,
        log=log,
    )


def persona_write(path, data):
    _save_lib(path, data)


def train_lib(path, *, log=None):
    return _load_lib(path, {"version": 1, "items": []}, log=log)


def train_write(path, data):
    _save_lib(path, data)

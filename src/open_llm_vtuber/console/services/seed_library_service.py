"""训练库（训练素材）的列表、新建与删除。

从 panel.py 的「训练库」段抽出，刻意不依赖 panel / panel_events：

- 库根目录、问题文件名、开关文件、训练工程目录、uv 可执行文件全部由调用方注入；
- 目录遍历 / 文件判定 / 建删 / JSON 读写 / 时间 / 日志 / 任务忙闲回调也全部注入；
- 本模块只拼路径和校验库名，不读真实训练库、不启动训练。

关键行为（与旧 panel 逐字一致，勿改）：

- lib_question_path 只认 questions.jsonl，缺文件返回空串（不再回落 pairs.jsonl）；
- seeds_list 缺库根目录返回空；缺 meta.json 的目录跳过；新格式现场数问题与
  答案，没有问题本的半成品库才回落到 meta 的 count/single/multi/seeds；
- seeds_create 库名先转小写并把非法字符换成短横，仍不合法 / 有任务在跑 / 重名
  都返回 ok=False 且不落盘；成功时写 meta.json + 空的 questions.jsonl，并把开关
  文件的 seeds.lib 指到新库（只改 lib、不碰 on）；
- seeds_delete 库名不合法 / 有任务在跑 / 库不存在都拒绝；删的正好是当前库时，
  换到剩下第一本（没剩下就清空），同样只改 lib。
"""

import re

MB = 1048576


def train_py(*, train_dir, uv_exe, join, isfile):
    """训练侧用 LLM-Train 自己的虚拟环境，别和控制台共用。"""
    exe = join(train_dir, r".venv\Scripts\python.exe")
    return [exe] if isfile(exe) else [uv_exe, "run", "python"]


def lib_question_path(lib_dir, *, qfile, join, isfile):
    """库里存「问题」的那份文件；没有 questions.jsonl 就当它还没有问题本。"""
    p = join(lib_dir, qfile)
    return p if isfile(p) else ""


def seeds_list(
    *,
    seed_dir,
    qfile,
    join,
    isdir,
    listdir,
    isfile,
    getsize,
    read_json_loose,
    question_path,
    source_questions,
    source_answer_map,
    source_best_book,
):
    """seeds 下每个子目录一本库；meta.json 提供出生信息，条数按实际文件算。

    条数**不能只信 meta.json**：那是「打包那天」的快照，而问题本会被增删改、
    答案本会整个清空。有问题本（新格式）就现场数，还没有问题本的半成品库才
    回落到 meta。
    """
    out = []
    if not isdir(seed_dir):
        return out
    for slug in sorted(listdir(seed_dir)):
        d = join(seed_dir, slug)
        mp = join(d, "meta.json")
        if not isfile(mp):
            continue
        m = read_json_loose(mp)
        pp = question_path(d)
        size = getsize(pp) if pp else 0
        new_fmt = isfile(join(d, qfile))
        if new_fmt:
            questions_n = len(source_questions("seeds", slug))
            answers_n = sum(
                len(v)
                for v in (
                    source_answer_map("seeds", slug, source_best_book("seeds", slug))
                    or {}
                ).values()
            )
        else:
            questions_n = int(m.get("count") or 0)
            answers_n = 0
        out.append(
            {
                "slug": slug,
                "display": m.get("display") or slug,
                "persona": m.get("persona") or "",
                "count": questions_n,
                "single": int(m.get("single") or 0),
                "multi": int(m.get("multi") or 0),
                "seeds": int(m.get("seeds") or 0),
                "len_avg": m.get("len_avg") or 0,
                "len_max": m.get("len_max") or 0,
                "created_at": m.get("created_at") or "",
                "sources": m.get("sources") or {},
                "size_mb": round(size / MB, 2),
                "new_fmt": new_fmt,
                "questions": questions_n,
                "answers": answers_n,
            }
        )
    return out


def seeds_create(
    body,
    *,
    seed_dir,
    source_cfg,
    qfile,
    slug_re,
    task_busy,
    task_name,
    join,
    exists,
    makedirs,
    dirname,
    write_json,
    read_json_loose,
    open_file,
    strftime,
    tag,
    log,
    source_summary,
    seeds_list,
):
    """新建一本空的问题本（一个训练库目录）。"""
    raw = (body.get("slug") or "").strip()
    display = (body.get("display") or "").strip()
    # 库名要进目录名、也要进模型名（lora_<档案>_<库>_<基座>），只能 ASCII 小写
    slug = re.sub(r"[^a-z0-9._-]+", "-", raw.lower()).strip("-._")
    if not slug_re.match(slug):
        return {
            "ok": False,
            "msg": "库名只能用 小写字母 / 数字 / . _ -，开头得是字母或数字（例如 question-v2）",
        }
    if task_busy():
        return {"ok": False, "msg": f"有任务在跑（{task_name()}），等它跑完再建库"}
    d = join(seed_dir, slug)
    if exists(d):
        return {"ok": False, "msg": f"已经有一本「{slug}」了，下拉里选它就行"}
    makedirs(d)
    write_json(
        join(d, "meta.json"),
        {
            "slug": slug,
            "display": display or slug,
            "persona": "",
            "created_at": strftime("%Y-%m-%d %H:%M"),
            "source": "panel",
        },
    )
    with open_file(join(d, qfile), "w", encoding="utf-8", newline="\n"):
        pass
    # 建完直接切过去：不切的话界面还指着旧库，看着像「点了没反应」。
    # 只改 lib，**不动 on** —— 空本一打开，训练会在入口报「一条问题都没有」。
    raw_cfg = read_json_loose(source_cfg) or {}
    raw_cfg["seeds"] = dict(raw_cfg.get("seeds") or {}, lib=slug)
    makedirs(dirname(source_cfg), exist_ok=True)
    write_json(source_cfg, raw_cfg)
    log(f"新建空问题本 {slug}（{display or slug}）", tag)
    return {
        "ok": True,
        "msg": f"已新建问题本「{display or slug}」，现在用的就是它 —— 点「新增一条」开始写",
        "slug": slug,
        "sources": source_summary(),
        "seeds": seeds_list(),
    }


def seeds_delete(
    slug,
    *,
    seed_dir,
    source_cfg,
    slug_re,
    task_busy,
    join,
    isdir,
    rmtree,
    sources_cfg,
    seeds_list,
    read_json_loose,
    makedirs,
    dirname,
    write_json,
    log,
    source_summary,
):
    """删掉一本训练库；删的是当前库时把当前库挪到剩下的一本上。"""
    if not slug_re.match(slug or ""):
        return {"ok": False, "msg": "库名不合法"}
    if task_busy():
        return {"ok": False, "msg": "有任务在跑，等它结束再删"}
    d = join(seed_dir, slug)
    if not isdir(d):
        return {"ok": False, "msg": f"没有这个库：{slug}"}
    rmtree(d)
    # 不挪的话 sources_cfg 会一直指着一个已经没了的目录，界面看着像「删了没生效」。
    moved = ""
    if sources_cfg()["seeds"]["lib"] == slug:
        rest = seeds_list()
        moved = rest[0]["slug"] if rest else ""
        # 只改 lib，不碰 on：走 sources_cfg_save 会被「头一回有库就默认开」的兜底带偏
        raw_cfg = read_json_loose(source_cfg) or {}
        raw_cfg["seeds"] = dict(raw_cfg.get("seeds") or {}, lib=moved)
        makedirs(dirname(source_cfg), exist_ok=True)
        write_json(source_cfg, raw_cfg)
    log(f"已删除训练库 {slug}" + (f"，当前库换成 {moved}" if moved else ""), "train")
    return {
        "ok": True,
        "msg": f"已删除训练库 {slug}" + (f"，当前库已换成 {moved}" if moved else ""),
        "sources": source_summary(),
        "seeds": seeds_list(),
    }

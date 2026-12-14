"""训练流水线的运行态：顺序跑命令、卸载显存模型、装配整条 LoRA 训练。

从 panel.py 的训练流水线抽出，刻意不依赖 panel / panel_events：
- TASK 容器、忙闲判定、spawn、log、线程工厂、HTTP 打开、时钟全部由调用方注入；
- 素材挑选、基座体检、答案本、训练脚本、产物目录、模型出处登记也全部注入；
- 本模块只做编排与校验，不自行启动训练 / Ollama / 语音服务，也不 import 面板代码。

关键行为（与旧 panel 逐字一致，勿改）：
- run_pipeline 在忙时拒绝并报当前任务名；先把 TASK 置为「准备」，工作线程里逐步
  改 step / proc，任一命令 rc!=0 立即停止后续步骤；只有全部成功才跑 cleanup，
  完成后才跑 on_success，两者异常都只记日志；最后 TASK 复位；
- unload_ollama_models 读 /api/ps 超时 3 秒，读失败记「读不到显存里的模型」并静默
  返回；逐个模型发 keep_alive=0（10 秒），单个失败只记日志、不影响后面的模型；
- train_lora_go 的校验顺序：素材开关 → 每源目录与可训练条数 → 基座在 hf 且下完 →
  量化档位 → 忙闲 → 训练档案 prompt → 答案缺口与 teacher → Ollama 端口 → 两个
  命令行工具 → 档案名合法 → slug 长度；全部通过才停语音、卸显存、写 persona /
  style / Modelfile，再交 run_pipeline 顺序执行装配→合并→清洗→训练→合并→GGUF→
  量化→注册；cleanup 只删合并体与 fp16 中转，record 只在成功后登记出处。
"""

import os
import shutil

OLLAMA_BASE = "http://127.0.0.1:11434"


def run_pipeline(
    name,
    steps,
    cleanup=None,
    on_success=None,
    *,
    task,
    task_busy,
    spawn,
    log,
    thread_factory,
):
    """顺序跑多条命令，任一步失败就停。steps: [(标签, cmd, cwd), ...]"""
    if task_busy():
        return {"ok": False, "msg": f"已有任务在跑：{task['name'] or '（未命名任务）'}"}
    task.update({"name": name, "proc": None, "running": True, "step": "准备"})
    log(f"===== 开始：{name} =====", "train")

    def work():
        done = False
        try:
            for label, cmd, cwd in steps:
                task["step"] = label
                log(f"--- [{label}]", "train")
                p = spawn(cmd, cwd, "train")
                task["proc"] = p
                rc = p.wait()
                if rc != 0:
                    log(f"[{label}] 失败（rc={rc}），后续步骤不执行", "train")
                    return
            done = True
            log("===== 全部完成 =====", "train")
        except Exception as e:
            log(f"[异常] {e}", "train")
        finally:
            if done and cleanup:
                try:
                    cleanup()
                except Exception as e:
                    log(f"[清理失败] {e}", "train")
            elif not done:
                log(
                    "流水线中断：中间产物保留在 Datasets/build 下，排查完可手动删掉",
                    "train",
                )
            if done and on_success:
                try:
                    on_success()
                except Exception as e:
                    log(f"[登记模型出处失败] {e}", "train")
            task.update({"running": False, "proc": None, "step": ""})

    thread_factory(target=work, daemon=True).start()
    return {"ok": True, "msg": f"已开始 {name}"}


def unload_ollama_models(*, urlopen, request_cls, dumps, loads, log):
    """训练要吃 12G 显存，先把显存里的模型卸干净。"""
    try:
        with urlopen(OLLAMA_BASE + "/api/ps", timeout=3) as r:
            models = loads(r.read()).get("models") or []
    except Exception as e:
        # 别静默：读不到说明 Ollama 不在或刚退出，显存可能没腾，训练会 OOM
        log(f"读不到显存里的模型（Ollama 可能没启动）：{e}", "train")
        return
    for m in models:
        name = m.get("name") or m.get("model")
        if not name:
            continue
        try:
            body = dumps({"model": name, "keep_alive": 0}).encode()
            req = request_cls(
                OLLAMA_BASE + "/api/generate",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            urlopen(req, timeout=10).read()
            log(f"已卸载显存中的模型 {name}", "train")
        except Exception as e:
            log(f"卸载 {name} 失败：{e}", "train")


def train_lora_go(
    cfg,
    *,
    task,
    task_busy,
    log,
    sources_cfg,
    source_kinds,
    source_dir,
    source_label,
    source_questions,
    hf_base,
    train_base_list,
    base_tag,
    quant_tags,
    train_find,
    answer_fingerprint,
    answer_teacher_slug,
    source_best_book,
    source_coverage,
    source_answer_map,
    answer_book_ensure,
    port_open,
    index_port,
    stop_index,
    ollama_exe,
    quantize_exe,
    exe_ok,
    name_norm,
    name_check,
    build_dir,
    adapter_dir,
    merged_dir,
    gguf_dir,
    train_dir,
    llamacpp_dir,
    train_py,
    unload_models,
    model_meta_write,
    modelfile_tpl,
    default_mf_params,
    mf_lines,
    run_pipeline,
    strftime,
):
    """装配 → 清洗 → 训练 → 合并 → 转 GGUF → 量化 → ollama create，一条流水线跑完。

    训练素材按「三个源」挑：训练库 / 我说的话 / 直播历史，勾了谁就只吃谁。
    只勾训练库、答案又都躺在答案本里时，**teacher 可以不选** ——
    它只在「有条目缺答案」时才上场，以前却无条件必填，等于让人随便选个占位。
    """
    lib = (cfg.get("lib") or "").strip()
    teacher = (cfg.get("teacher") or "").strip()
    quant = (cfg.get("quant") or "Q4_K_M").strip()
    persona_name = (cfg.get("persona") or "").strip()
    base = cfg.get("base") or hf_base
    # 勾了「按新人设重答」= 丢掉这本答案重来，而不是只补缺
    reanswer = bool(cfg.get("reanswer"))

    # 勾了哪些源：页面传什么就用什么，没传就读存盘的那份（训练页的开关）
    want = cfg.get("sources")
    if not isinstance(want, dict):
        want = {k: sources_cfg()[k]["on"] for k in source_kinds}
    picked = [k for k in source_kinds if want.get(k)]
    if not picked:
        return {
            "ok": False,
            "msg": "一个训练素材都没勾 —— 训练库 / 我说的话 / 直播历史至少勾一个",
        }

    # 勾了但没东西的源在这里就拦住：拖到装配那步才报错，前面的准备全白做
    plans = []
    for kind in picked:
        slib = lib if kind == "seeds" else ""
        d = source_dir(kind, slib)
        if not d:
            return {
                "ok": False,
                "msg": f"勾了「{source_label[kind]}」但没指明是哪一本库",
            }
        rows = source_questions(kind, slib)
        train_rows = [r for r in rows if r.get("role") != "regression"]
        if not train_rows:
            return {
                "ok": False,
                "msg": f"「{source_label[kind]}」里没有可训练的问题 —— "
                "一条问题都没有，或者全是回归题（回归题只存不训）。"
                "先去训练页那张卡里导入或整理，或者把它取消勾选",
            }
        plans.append({"kind": kind, "lib": slib, "dir": d, "count": len(train_rows)})

    # 基座只能是 hf 目录下、下载完整的那几份。半份权重训到一半才炸，
    # 而那时候 teacher 补答案可能已经跑了几十分钟，所以在这里就拦住。
    base_key = os.path.normcase(os.path.abspath(base))
    known = {os.path.normcase(os.path.abspath(b["path"])): b for b in train_base_list()}
    hit_base = known.get(base_key)
    if not hit_base:
        return {"ok": False, "msg": f"基座不在 hf 目录里：{base}"}
    if not hit_base.get("ready"):
        return {
            "ok": False,
            "msg": f"基座「{hit_base.get('name')}」还不能训：{hit_base.get('reason') or '权重不完整'}",
        }
    if quant not in quant_tags:
        return {"ok": False, "msg": f"量化档位只能是 {', '.join(quant_tags)}"}
    if task_busy():
        return {"ok": False, "msg": f"已有任务在跑：{task['name'] or '（未命名任务）'}"}

    # 训练数据的 system 取「训练档案」里那份 train_prompt（不是线上 system）。
    # 提前读：后面算「答案是不是照这版人设写的」要用它的指纹。
    persona_prompt = ""
    style_system = ""
    hit = None
    if persona_name:
        _d, hit = train_find(persona_name)
        if hit:
            persona_prompt = (hit.get("train_prompt") or "").strip()
            style_system = (hit.get("style_system") or "").strip()
    if not persona_prompt:
        return {
            "ok": False,
            "msg": "必须先选一份训练档案（每条样本的 system 就是里面的人设）",
        }

    # 每个源用自己的答案本：选了 teacher 就用它那本（缺的现答写回去），
    # 没选 teacher 就各源挑「覆盖最多的那本」。teacher 从「必填」改成「按需」——
    # 答案都齐的时候它一次都不会被调用，选它纯粹是走个仪式。
    ph, sh = answer_fingerprint(persona_prompt, style_system)
    total = todo_total = stale_total = 0
    lack_total = 0
    for p in plans:
        p["book"] = (
            (answer_teacher_slug(teacher) + ".jsonl")
            if teacher
            else source_best_book(p["kind"], p["lib"])
        )
        cov = source_coverage(p["kind"], p["lib"], p["book"])
        p["hit"] = 0 if reanswer else cov["hit"]
        p["todo"] = cov["total"] if reanswer else cov["todo"]
        # 要现答的**条数**（不是「有几个问题缺答案」）：
        # 一个问题想要 3 个答案、现在只有 1 个，那要补的是 2 条。
        p["lack"] = cov["total"] if reanswer else cov.get("lack", p["todo"])
        total += cov["total"]
        todo_total += p["todo"]
        lack_total += p["lack"]
        am = source_answer_map(p["kind"], p["lib"], p["book"])
        for it in source_questions(p["kind"], p["lib"]):
            if it.get("role") == "regression":
                continue
            for row in am.get(it["id"]) or []:
                if row.get("ph") != ph or row.get("sh") != sh:
                    stale_total += 1
                    break

    if lack_total and not teacher:
        return {
            "ok": False,
            "msg": f"还差 {lack_total} 条答案（{todo_total} 个问题没答够「答几次」），"
            f"但没选 teacher。三条路选一条："
            "选个 teacher 现答 / 去编辑器里自己补 / 把没答够的那个源取消勾选",
        }

    for p in plans:
        log(
            f"素材「{source_label[p['kind']]}」{p['count']} 条"
            + (
                f"，答案本 {p['book']} 里有 {p['hit']} 个问题已答够"
                if p["book"]
                else "，还没有答案本"
            ),
            "train",
        )
    if reanswer:
        log(
            f"重答模式：{total} 个问题全部交给 teacher（{teacher}）重写，"
            f"按 2 秒/条约 {max(1, lack_total * 2 // 60)} 分钟",
            "train",
        )
    elif lack_total:
        log(
            f"本次要补 {lack_total} 条答案（{todo_total} 个问题没答够），"
            f"按 2 秒/条约 {max(1, lack_total * 2 // 60)} 分钟",
            "train",
        )
    else:
        log(f"勾选的源答案都答够了（共 {total} 个问题），teacher 不用上场", "train")
    if stale_total:
        log(
            f"[注意] 有 {stale_total} 个问题的答案还是照旧人设写的，本次没重答 —— "
            "想让答案跟上新人设，勾上「按新人设重答」再训一次",
            "train",
        )

    # 最后一步 `ollama create` 无论前面补不补答案都要 Ollama 在跑，所以这里**无条件**检查。
    # 以前只在「要 teacher 补/重写答案」时查：库答案齐全又不勾重写时能一路跑到第 7 步才失败，
    # 而失败路径不清理中间产物 —— 白耗十几分钟，还留下合并体 + 未量化 GGUF 约 29G。
    if not port_open(11434):
        return {
            "ok": False,
            "msg": "Ollama 没在跑：训练最后一步要用它注册模型。先去「概览」把它启动起来，再点训练",
        }
    lacking = [
        label
        for label, p in (("ollama", ollama_exe), ("llama-quantize", quantize_exe))
        if not exe_ok(p)
    ]
    if lacking:
        return {
            "ok": False,
            "msg": f"找不到命令行工具：{'、'.join(lacking)}（注册模型要 ollama.exe，量化要 llama-quantize.exe）",
        }

    # 模型名的第三段 = 训练档案名（已经强制 ASCII），第四段 = 素材来源。
    # 名字就是出处，不用再手填一个和谁都不搭的「模块名」。
    pslug = name_norm(hit.get("name") if hit else persona_name)
    err = name_check(pslug, "训练档案名")
    if err:
        return {"ok": False, "msg": err}

    # 训练前的提醒通道。当前没有检查项，保留是因为「库里的答案还是旧人设写的」这类
    # 提醒将来还会加回来 —— 它的出口（返回值 warn → 前端 toast）已经铺好了。
    # 曾经有一条「训练用的人设 ≠ 线上系统提示词就告警」，已删：这两个提示词分工不同，
    # 一份是 teacher 代笔时的身份卡（短、硬、会被复制进每条样本），
    # 一份是训好的模型上线时戴的面具（长、细、不占样本）。不一致是常态，不是错误。
    warn = []
    for w in warn:
        log("[注意] " + w, "train")

    tag = base_tag(base)
    pslug = pslug.lower()
    # 四段用 `_` 分隔、段内保留 `-`：lora_init_base-v2_qwen2.5-7b
    # 顺序是「档案 → 素材 → 基座」：档案决定是谁，素材决定喂了什么，基座是最后才关心的细节。
    # 素材段：勾了训练库就用库名（沿用老名字，历史模型能对上）；没勾就把勾的源串起来。
    lib_tag = lib if any(p["kind"] == "seeds" for p in plans) else "-".join(picked)
    slug = f"lora_{pslug}_{lib_tag}_{tag}"
    if len(slug) > 64:
        return {
            "ok": False,
            "msg": f"模型名拼出来 {len(slug)} 字太长（{slug}），档案名或库名缩短一点",
        }

    # 答案本跟着 teacher 建：选了 teacher，本名就是 <teacher>.jsonl，缺了现在补一个空本。
    # 这样素材卡上的「答案本」下拉在开训那一刻就指着它，不用等 teacher 答出第一条才冒出来；
    # 装配那一步也会自己建，但那是十几分钟后的事，中途看着像「本子没了」。
    if teacher:
        for p in plans:
            answer_book_ensure(p["kind"], p["lib"], p["book"], teacher)

    work = os.path.join(build_dir, slug)
    clean_dir = os.path.join(work, "clean")
    adir = os.path.join(adapter_dir, slug)
    mdir = os.path.join(merged_dir, slug + "-fp16")
    f16 = os.path.join(gguf_dir, slug + "-f16.gguf")
    qpath = os.path.join(gguf_dir, f"{slug}-{quant.lower()}.gguf")
    mfile = os.path.join(work, "Modelfile")

    os.makedirs(work, exist_ok=True)
    os.makedirs(gguf_dir, exist_ok=True)

    # 人设落成文件交给 clean_data 覆盖每行 system。
    # 库里的 system 是打包那天的快照，不覆盖的话改人设对训练毫无影响。
    persona_file = os.path.join(work, "persona.txt")
    with open(persona_file, "w", encoding="utf-8", newline="\n") as f:
        f.write(persona_prompt)

    # teacher输出约束只给 teacher 补答案时看，不进样本 system：
    # 它是「无条件内化」的（教成「就这么说话」），写进 system 会变成「看到这段才这么说」，性质就变了。
    style_file = os.path.join(work, "style.txt")
    with open(style_file, "w", encoding="utf-8", newline="\n") as f:
        f.write(style_system)

    # 新模型的默认 SYSTEM = 人设 + teacher输出约束：裸跑时既有身份也有语气。
    # 线上每条请求都会自带 system，这个值只对 ollama run 生效。
    # 采样参数同理：线上用什么参数归「角色基本信息」页，这里只写一份出厂默认值。
    modelfile_system = persona_prompt
    if style_system:
        modelfile_system += "\n\n" + style_system
    params_for_model = dict(default_mf_params)

    def write_modelfile():
        with open(mfile, "w", encoding="utf-8", newline="\n") as f:
            f.write(
                modelfile_tpl.format(
                    gguf=qpath.replace("\\", "/"),
                    system=modelfile_system,
                    params=mf_lines(params_for_model),
                )
            )
        log(f"Modelfile 已写入 {mfile}", "train")
        log(
            "模型默认参数："
            + ", ".join(f"{k}={v}" for k, v in params_for_model.items()),
            "train",
        )

    def cleanup():
        """只留量化后的 gguf；fp16 合并体和中转 gguf 用完就删，一套省 29G。"""
        for p in (mdir, f16):
            try:
                if os.path.isdir(p):
                    shutil.rmtree(p)
                elif os.path.isfile(p):
                    os.remove(p)
                log(f"已清理 {os.path.basename(p)}", "train")
            except OSError as e:
                log(f"清理 {p} 失败：{e}", "train")

    py = train_py()
    r = int(cfg.get("lora_r") or 32)
    filled_dir = os.path.join(work, "filled")
    # 每个勾选的源各跑一次装配：答案写回**各自的**答案本，同一份素材换老师能反复跑。
    # 分源跑而不是先合并问题，是为了让「谁答的、哪本」始终对得上 —— 合并去重放在下一步。
    fill_steps = []
    for p in plans:
        book_slug = p["book"].removesuffix(".jsonl")
        args = [
            "answer_assemble.py",
            "--src",
            p["dir"],
            "--out",
            os.path.join(filled_dir, p["kind"]),
            "--model",
            teacher,
            "--book",
            book_slug,
            "--system",
            persona_file,
            "--style",
            style_file,
        ]
        if reanswer:
            args.append("--reanswer")
        fill_steps.append(
            (
                ("清空重答「" if reanswer else "装配「")
                + source_label[p["kind"]]
                + "」",
                py + args,
                train_dir,
            )
        )
    cmd_steps = fill_steps + [
        # 三个源会重叠（「我说的话」本来就是从直播历史抽的），按问句去重后只留一份
        (
            "合并去重",
            py + ["merge_sources.py", "--src", filled_dir, "--out", filled_dir],
            train_dir,
        ),
        (
            "清洗数据",
            py
            + [
                "clean_data.py",
                "--raw",
                filled_dir,
                "--clean",
                clean_dir,
                "--system",
                persona_file,
            ],
            train_dir,
        ),
        (
            "训练 LoRA",
            py
            + [
                "train_lora.py",
                "--model",
                base,
                "--data",
                os.path.join(clean_dir, "train.jsonl"),
                "--out",
                adir,
                "--epochs",
                str(cfg.get("epochs") or 2),
                "--lora-r",
                str(r),
                "--lora-alpha",
                str(cfg.get("lora_alpha") or r * 2),
                "--lr",
                str(cfg.get("lr") or 1e-4),
                "--qlora",
            ],
            train_dir,
        ),
        (
            "合并权重",
            py + ["merge_lora.py", "--base", base, "--adapter", adir, "--out", mdir],
            train_dir,
        ),
        (
            "转 GGUF",
            py + ["convert_hf_to_gguf.py", mdir, "--outtype", "f16", "--outfile", f16],
            llamacpp_dir,
        ),
        ("量化", [quantize_exe, f16, qpath, quant], gguf_dir),
        ("注册模型", [ollama_exe, "create", slug, "-f", mfile], work),
    ]

    # teacher 要 17~20G 显存，而语音服务常驻吃 13G。不先停掉，teacher 会被挤到 CPU 上跑，
    # 慢十倍还以为是模型坏了。停不下来就直接拦住 —— 静默继续等于让人白等几十分钟。
    tts_stopped = ""
    if port_open(index_port):
        r = stop_index()
        if port_open(index_port):
            return {
                "ok": False,
                "msg": f"语音服务占着 {index_port} 停不下来（{r.get('msg')}）。"
                "它常驻吃 13G 显存，teacher 会被挤到 CPU 上跑 —— "
                "先去「语音」页把它停掉，再点训练",
            }
        tts_stopped = "已停语音服务，把显存让给 teacher；训完要用请去语音页手动启动"
        log(tts_stopped, "train")

    # 显存先腾干净，Modelfile 先写好，剩下全是顺序执行的命令
    unload_models()
    write_modelfile()

    def record():
        """跑完才登记：中途失败不该留下一条假的出处。"""
        used = {source_label[p["kind"]]: p["count"] for p in plans}
        model_meta_write(
            f"{slug}:latest",
            {
                "model": slug,
                "persona": (hit.get("name") if hit else persona_name),
                "lib": lib,
                "lib_display": lib_tag,
                "sources": used,  # 这次到底吃了哪几种素材、各多少条
                "teacher": teacher,
                "teachers": [teacher] if teacher else [],
                "count": total,
                "base": os.path.basename(str(base).rstrip("\\/")),
                "quant": quant,
                "at": strftime("%Y-%m-%d %H:%M"),
            },
        )
        log(
            f"已登记出处：{slug} ← 档案 {pslug} / 素材 "
            + " + ".join(f"{k} {v} 条" for k, v in used.items()),
            "train",
        )

    out = run_pipeline(f"训练 {slug}", cmd_steps, cleanup, record)
    if out.get("ok"):
        out["model"] = slug
        out["msg"] = f"已开始训练，完成后模型名 {slug}"
        if warn:
            out["warn"] = warn
            out["msg"] += f"（有 {len(warn)} 条提醒，见下方）"
        log(f"目标模型：{slug}（量化 {quant}）", "train")
    # 语音服务是这条路停的，就得在这条路交代一句 —— 不然人会以为它自己崩了
    if tts_stopped:
        out["msg"] = (out.get("msg") or "") + f"；{tts_stopped}"
    return out

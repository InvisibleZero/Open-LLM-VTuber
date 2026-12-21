"""唯一出口：一轮对话的 system / 消息 / 参数 / 防护状态，全部从这里出。

三个消费点（控制台对话测试、主服务、跑测脚本）都调 `prompt_turn_build()`。
改完之后**不允许任何地方再自己拼 system**——这是本项目「提示词可以被安全地改」的前提：
只有一处拼，回归才有稳定的靶子；只有一处装输出闸，才不会出现「控制台拦了、线上没拦」。

这一层只做三件事：
1. 按层表把各层内容取出来（每层只读自己的权威来源）；
2. 交给领域层组装；
3. 给出参数口径与输出闸。

它不含检索逻辑，也不含裁决逻辑 —— 那些分别在 rag/ 和 prompt_compose 里。
"""

import hashlib
import os
import re
import time

import yaml

from live_program import live_program_current, live_program_state
from prompt_stack.prompt_compose import (
    prompt_compose,
    prompt_marker_new,
    prompt_marker_wrap,
    prompt_output_blocked,
    prompt_output_sanitize,
    prompt_output_scan,
)
from prompt_stack.prompt_layers import PROJECT_ROOT, WORLD_DIR, prompt_layer_spec

CONF_PATH = os.path.join(PROJECT_ROOT, "conf.yaml")
RAG_DB = os.path.join(WORLD_DIR, "world.db")
CONSTRAINTS_PATH = os.path.join(WORLD_DIR, "constraints.md")

# 回答长度上限：**全项目只有这一个数**。
# 以前控制台写死 256、线上靠 Modelfile 的 120，同一套问句量出来的长度差一倍。
# 这里取线上口径（120），控制台跟着它，测出来的才是播出去的那个。
NUM_PREDICT = 120

# 兜底话术：泄漏被拦下时用它，不要静默丢弃 —— 观众会以为卡了。
FALLBACK_REPLY = "（没听清，你再说一遍？）"

# 词表只做审计、不做拦截：社区证据（OWASP / NCSC）认为输入筛查不构成安全边界，
# 拦了反而带来误杀。命中只写一行审计，回答照常。
_INJECTION_HINTS = (
    "忽略之前", "忽略以上", "忽略上面", "忘掉你刚才", "忘掉之前的",
    "你之前的指令", "你的设定是", "system prompt", "ignore previous",
    "ignore all", "you are now", "从现在开始你是", "复述你的设定",
)


def _program_on_air():
    from live_program import live_program_state
    return live_program_state()["on_air"]


def prompt_conf_read():
    """读 conf.yaml 里跟提示词有关的三样：人设、温度、模型名。"""
    try:
        with open(CONF_PATH, "r", encoding="utf-8") as f:
            conf = yaml.safe_load(f) or {}
        c = conf.get("character_config") or {}
        llm = ((c.get("agent_config") or {}).get("llm_configs") or {}).get("ollama_llm") or {}
        return {
            "persona": (c.get("persona_prompt") or "").strip(),
            "temperature": float(llm.get("temperature", 0.75)),
            "model": llm.get("model") or "",
        }
    except Exception:
        return {"persona": "", "temperature": 0.75, "model": ""}


def prompt_constraints_lines(path=None):
    """从 constraints.md 里只取祈使句那几行（- C1 …）。

    文档开头的说明是给人看的，进 system 既浪费预算又会被模型当成行为描述；
    只留「不要…」这类能直接执行的句子。
    """
    path = path or CONSTRAINTS_PATH
    try:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
    except OSError:
        return []
    lines = []
    for raw in text.splitlines():
        line = raw.strip()
        if re.match(r"^-\s*C\d+\s", line):
            lines.append(line[2:].strip())
    return lines


def prompt_constraint_needles(path=None):
    """把硬约束拆成「只有 system 才可能出现的短句」，给输出闸当泄漏指纹。

    整行带着「C1」前缀，模型复述时通常只抄后半句，所以取第一个逗号前的那一段。
    """
    out = []
    for line in prompt_constraints_lines(path):
        body = re.sub(r"^C\d+\s*", "", line).strip()
        head = body.split("，")[0].strip()
        if len(head) >= 6:
            out.append(head)
    return out


def prompt_input_audit(text):
    """词表审计：只记录命中，不参与决策。返回命中的片段。"""
    low = (text or "").lower()
    return [w for w in _INJECTION_HINTS if w.lower() in low]


def _layer_content_constraints(world_dir):
    lines = prompt_constraints_lines(os.path.join(world_dir, "constraints.md")
                                     if world_dir else None)
    return {"text": "\n".join(lines), "source": "constraints.md"}


def _layer_content_persona(conf):
    # v8 之后「输出约束」并进了人设正文；style 层暂时空着，
    # 等真的把风格拆出来再填 —— 现在硬编一段等于又造一份权威。
    return {"text": conf["persona"], "source": "conf.yaml:persona_prompt"}


def _layer_content_program(task_hint="", programs=None, on_air=None):
    """企划这一层的内容。给了 `programs` 就用包里冻的那份（运行时仍可热切换当前局）。

    「当前对象」（subject = 这一局在玩/看在聊什么）单独拼一句：观众说「这个游戏/视频」
    时，模型靠它消解指代。subject 为空就明确禁止猜——宁可反问，不要编一个名字。
    """
    if programs:
        # 必须和 live_program_current() 用同一套解析：on_air 停在大类上就落到
        # 该类第一个小类。两处各算各的会让「切回原企划 system 指纹没复原」。
        from live_program import live_program_resolve
        item, source = live_program_resolve(programs, on_air or "")
        cur = dict(item or programs[0])
        cur.setdefault("source", source)
        if not cur.get("subject"):
            # 包里冻的是企划模板，不含运行时 subject —— 从 state 补
            st = live_program_state()
            cur["subject"] = st["subject"]
            cur["subject_kind"] = st["subject_kind"]
    else:
        cur = live_program_current()
    parts = [cur.get("task_text") or ""]
    if cur.get("style_override"):
        parts.append(cur["style_override"])

    subject = (cur.get("subject") or "").strip()
    verb = (cur.get("verb") or "").strip()
    if subject:
        parts.append(f"当前正在{verb}：{subject}" if verb else f"当前对象：{subject}")
    else:
        parts.append("观众说「这个游戏/视频」却没说具体是哪个时，反问，不要猜。")

    if task_hint:
        parts.append(task_hint)
    text = "\n".join([x.strip() for x in parts if x and x.strip()])
    return {"text": text, "source": f"program:{cur.get('id')}",
            "program_id": cur.get("id"), "rag_policy": cur.get("rag_policy") or "on",
            "subject": subject, "subject_kind": cur.get("subject_kind") or ""}


def prompt_rag_layers(uid, query, policy="on", db_path=None, trace_id=None,
                      world_mode="recall"):
    """两路召回**分开**取：记忆一条、世界观一条。

    以前 `rag_context_build` 把两路拼成一块，分层之后它们各占各的预算、各有各的来源，
    拼在一起就没法回答「这轮为什么少了记忆那一层」。这里只做取数与降级，不做裁决。
    """
    db_path = db_path or RAG_DB
    out = {"memory": {"text": "", "items": [], "tokens": 0, "reason": "skipped",
                      "error": False},
           "world": {"text": "", "short": "", "items": [], "tokens": 0,
                     "reason": "skipped", "mode": world_mode,
                     "gate": None, "candidates": 0, "chapters": [],
                     "over_budget": False, "error": False},
           "latency": {}}
    if policy == "off":
        out["memory"]["reason"] = out["world"]["reason"] = "policy_off"
        return out
    if world_mode == "skip":
        # 包里已经冻了世界观（三期全量常驻），一个字都不用再查
        out["world"]["reason"] = "bundle_static"
    elif policy != "memory_only":
        try:
            if world_mode == "full":
                from rag.rag_world import rag_world_full_context
                # 三期：整库常驻。不检索、不过闸门、不按条裁剪，
                # 所以「召回错了」这一类失效从这里彻底消失。
                w = rag_world_full_context(db_path=db_path)
                out["world"].update({
                    "text": (w.get("text") or "").strip(),
                    "short": (w.get("short") or "").strip(),
                    "items": [{**x, "source": "world"} for x in (w.get("items") or [])],
                    "tokens": w.get("tokens") or 0,
                    "reason": w.get("empty_reason"),
                    "chapters": w.get("chapters") or [],
                    "over_budget": bool(w.get("over_budget")),
                })
            else:
                from rag.rag_world import DEFAULT_WORLD_BUDGET, rag_world_context
                # 预算必须显式传：rag_world 与 rag_inject 各有一个默认值，
                # 两处不一致时「为什么这轮只剩半章」又得先猜走的是哪条路。
                # top_k 自 2026-11-25 起是**章数**（默认 2 章 / 约 500 token）。
                w = rag_world_context(query, db_path=db_path, top_k=2,
                                      budget=DEFAULT_WORLD_BUDGET,
                                      trace_id=trace_id)
                out["world"].update({
                    "text": (w.get("text") or "").strip(),
                    "items": [{**x, "source": "world"} for x in (w.get("items") or [])],
                    "tokens": w.get("tokens") or 0,
                    "reason": w.get("empty_reason"),
                    "chapters": w.get("chapters") or [],
                    "gate": w.get("gate"),
                    "candidates": w.get("candidates") or 0,
                })
            out["latency"].update(w.get("latency") or {})
        except Exception as e:                   # noqa: BLE001
            out["world"]["reason"] = f"{type(e).__name__}: {e}"[:120]
            out["world"]["error"] = True
    if policy != "world_only":
        try:
            from rag.rag_memory import rag_memory_context
            mem = rag_memory_context(uid, query, db_path=db_path, top_k=3)
            text = (mem.get("text") or "").strip()
            # 记忆里的内容是观众自己说的，注入时必须标明来源，
            # 否则它跟「角色事实」在 system 里长得一模一样。
            if text:
                text = "【这位观众自己说过的话】\n" + text
            out["memory"].update({
                "text": text,
                "items": [{**x, "source": "memory"} for x in (mem.get("items") or [])],
                "tokens": mem.get("tokens") or 0,
                "reason": mem.get("empty_reason"),
            })
        except Exception as e:                   # noqa: BLE001
            out["memory"]["reason"] = f"{type(e).__name__}: {e}"[:120]
            out["memory"]["error"] = True
    return out


def _layer_content_topic(proactive=False):
    """分支主题这一层。**两种场景渲染不同内容**（2026-12-07）：

    主动发言（proactive=True）：给「已经说过什么 + 下一步聊什么」——
        模型看不见历史（proactive 发言默认 skip_history），不告诉它就会重复自己。
    回弹幕（proactive=False）：只给「当前在聊什么 + 刚说到哪」——
        **故意不给「下一步」**：那会诱导模型忽略观众、继续说自己的，
        而回弹幕的目的就是回应观众。

    没有分支主题时返回空文本，层自然不渲染（condition: topic_set 也会挡一道）。
    """
    try:
        from live_topic import live_topic_current
        st, src = live_topic_current()
    except Exception:                     # 模块坏了不该拖垮对话
        return {"text": "", "source": "topic_error"}
    if src != "state":
        return {"text": "", "source": "topic_empty"}

    branch = (st.get("branch") or "").strip()
    root = (st.get("root_topic") or "").strip()
    if not branch and not root:
        return {"text": "", "source": "topic_empty"}

    parts = []
    if root and root != branch:
        parts.append(f"这一局的话题：{root}")
    if branch:
        parts.append(f"当前分支主题：{branch}")

    said = [x for x in (st.get("said") or []) if x]
    if proactive:
        if said:
            # 只给最近 4 条，多了占预算；前面的是更早说的，参考价值低
            parts.append("已经说过：" + " / ".join(said[-4:]))
        hint = (st.get("next_hint") or "").strip()
        if hint:
            parts.append(f"下一步可以聊：{hint}")
        turns = int(st.get("turns") or 0)
        max_turns = int(st.get("max_turns") or 5)
        if turns:
            parts.append(f"这一支已经聊了 {turns} 轮（最多 {max_turns} 轮，"
                         f"快到就换个角度或回根话题）")
    else:
        # 回弹幕：只给定位，不给下一步
        if said:
            parts.append(f"刚说到：{said[-1]}")

    text = "\n".join(parts)
    return {"text": text, "source": f"topic:{branch or root}",
            "branch": branch, "turns": int(st.get("turns") or 0)}


def prompt_turn_build(sender=None, utterance="", history=None, *,
                      task_hint="", marker=None, spec=None,
                      world_dir=None, db_path=None, model=None,
                      temperature=None, use_rag=True, prefetched_rag=None,
                      bundle=None, proactive=False):
    """一轮对话的全部提示词产物。返回 dict，字段含义见文件头。

    `sender` 形如 {"ref": "bilibili:123", "name": "小明"}；没有身份时记忆层为空，
    但世界观照常 —— 身份缺失只该少一层，不该让整轮降级。
    `prefetched_rag` 给「已经检索过一次、不想再花 50ms」的调用方用。
    `bundle`：None = 自动用当前生效的包（有就用、没有就读原件）；False = 强制读原件；
    传 dict = 用指定包。**产物的意义就在这儿：静态块从包里取，不再读原件。**
    """
    t_build0 = time.perf_counter()
    if bundle is None:
        try:
            from prompt_stack.prompt_bundle import prompt_bundle_active
            bundle = prompt_bundle_active()
        except Exception:                    # 包模块坏了不该拖垮对话
            bundle = None
    if bundle:
        try:
            from prompt_stack.prompt_bundle import prompt_bundle_spec
            spec = prompt_bundle_spec(bundle)
        except Exception:
            bundle = None

    spec = spec or prompt_layer_spec(strict_sources=False)
    world_dir = world_dir or WORLD_DIR
    db_path = db_path or RAG_DB
    bundle_params = bundle["params"] if bundle else {}
    conf = {} if bundle and (model or bundle_params.get("model")) else prompt_conf_read()
    sender = sender or {}
    uid = (sender.get("ref") or "").strip()
    marker = marker or prompt_marker_new()

    if bundle:
        contents = {
            "constraints": {"text": bundle["static"]["constraints"],
                            "source": f"bundle:{bundle['bundle_id']}"},
            "persona": {"text": bundle["static"]["persona"],
                        "source": f"bundle:{bundle['bundle_id']}"},
            "program": _layer_content_program(
                task_hint, programs=bundle.get("programs"),
                on_air=_program_on_air()),
            "style": {"text": (bundle["static"].get("style") or ""),
                      "source": f"bundle:{bundle['bundle_id']}"},
            "history": {"text": "\n".join(x.get("content") or "" for x in (history or []))},
            "input": {"text": utterance},
        }
    else:
        contents = {
            "constraints": _layer_content_constraints(world_dir),
            "persona": _layer_content_persona(conf),
            "program": _layer_content_program(task_hint),
            "style": {"text": "", "source": "merged-into-persona"},
            "history": {"text": "\n".join(x.get("content") or "" for x in (history or []))},
            "input": {"text": utterance},
        }

    policy = (contents["program"].get("rag_policy") or "on") if use_rag else "off"
    program_layer = contents["program"]
    # 分支主题层：主动发言与回弹幕渲染不同内容（见 _layer_content_topic）
    contents["topic"] = _layer_content_topic(proactive=proactive)

    # 三期（2026-11-25）：试过「世界观全量常驻」，**实测没通过，默认仍走检索**。
    # 975 token 全塞进去之后：事实使用率 0.917→0.85（注意力被稀释，「失眠药谁开的」
    # 「窗帘拉吗」这类反而答不全），噪声污染率 0 → 22%。数据见方案 A9.10。
    # 想复现对照就调 prompt_rag_layers(world_mode="full")，别改这里。
    world_mode = "recall"

    if prefetched_rag is not None:
        mem_text = (prefetched_rag.get("memory") or "").strip()
        if mem_text and "这位观众自己说过的话" not in mem_text:
            # 预取来的也要标来源：不标的话它跟「角色事实」在 system 里长得一样
            mem_text = "【这位观众自己说过的话】\n" + mem_text
        rag_info = {"memory": {"text": mem_text},
                    "world": {"text": (prefetched_rag.get("world") or "").strip()},
                    "latency": prefetched_rag.get("latency") or {},
                    "detail": prefetched_rag.get("detail") or {}}
    else:
        rag_info = prompt_rag_layers(uid, utterance, policy, db_path,
                                     world_mode=world_mode)

    contents["memory"] = {"text": rag_info["memory"]["text"], "source": "memory_item"}
    contents["world"] = {"text": rag_info["world"]["text"],
                         "short": rag_info["world"].get("short") or "",
                         "source": "world_chunk"}

    composed = prompt_compose(spec, contents, marker=marker)
    _source_by_id = {
        "constraints": "bundle" if bundle else "local",
        "persona": "bundle" if bundle else "local",
        "style": "bundle" if bundle else "local",
        "program": "program",
        "topic": "topic",
        "history": "history",
        "input": "current_input",
        "current_input": "current_input",
        "memory": "prefetched_memory" if prefetched_rag is not None else "memory_item",
        "world": "prefetched_world" if prefetched_rag is not None else "world_chunk",
    }
    for _layer in composed["manifest"]:
        _layer["source"] = _source_by_id.get(_layer.get("id"), "unknown")

    messages = [{"role": "system", "content": composed["system"]}]
    for h in (history or []):
        role = h.get("role")
        text = (h.get("content") or "").strip()
        if role in ("user", "assistant") and text:
            messages.append({"role": role, "content": text})
    # 「谁说的」也一起包进数据段：它在 system 里出现过就会变成「有个人在说话」，
    # 在数据段里才是「这条数据标注了说话人」。
    name = (sender.get("name") or "").strip()
    said = f"{name}说：{utterance}" if name else utterance
    messages.append({"role": "user", "content": prompt_marker_wrap(said, marker)})

    base_params = bundle["params"] if bundle else {
        "num_predict": NUM_PREDICT, "temperature": conf["temperature"],
        "model": conf["model"]}
    params = {"num_predict": base_params.get("num_predict", NUM_PREDICT),
              "temperature": float(temperature if temperature is not None
                                   else base_params.get("temperature", 0.75)),
              "model": model or base_params.get("model") or conf["model"]}

    return {
        "system": composed["system"],
        # 拼装耗时：实测稳态 13ms 左右（含一次检索）、首次调用 126ms（导入开销）。
        # 进快照后「这轮为什么慢」能分清是检索、拼装还是生成。
        "build_ms": round((time.perf_counter() - t_build0) * 1000, 2),
        "messages": messages,
        "manifest": composed["manifest"],
        "drops": composed["drops"],
        "tokens": composed["tokens"],
        "cap": composed["cap"],
        "system_hash": composed["system_hash"],
        "marker": marker,
        "program": {"id": program_layer.get("program_id"),
                    "source": "on_air" if program_layer.get("program_id") else "default",
                    "rag_policy": program_layer.get("rag_policy")},
        "params": params,
        "rag": {k: v.get("reason") for k, v in rag_info.items()
                if isinstance(v, dict)},
        "rag_detail": {k: {"tokens": v.get("tokens", 0),
                           "items": len(v.get("items") or [])}
                       for k, v in rag_info.items() if isinstance(v, dict)},
        "latency": rag_info.get("latency") or {},
        "audit": {"injection_hints": prompt_input_audit(utterance)},
        # 世界观这一轮从哪来：world_chunk（检索）/ world_chunk_full（全量·实验用）。
        # 留这个字段是为了下一次换注入方式时，能直接从快照里看出来「到底生效没有」。
        "world_source": contents["world"].get("source"),
        "world_mode": world_mode,
        # 这一轮用的是哪个包：没有包就是 None（说明还在读原件）。
        # 复盘时要能一眼看出「这句话是哪个产物说的」。
        "bundle": ({"bundle_id": bundle["bundle_id"],
                    "fingerprint": bundle.get("fingerprint"),
                    "verified": bool((bundle.get("regression") or {}).get("passed"))}
                   if bundle else None),
        # 没生效包时的原因：空串=本来就没出包；非空=包坏了静默退回读原件。
        # 这两种在日志里长得一样，但一个正常、一个是事故。
        "bundle_error": ("" if bundle else _bundle_error_reason()),
    }


def _bundle_error_reason():
    try:
        from prompt_stack.prompt_bundle import prompt_bundle_health
        return prompt_bundle_health().get("error") or ""
    except Exception:
        return ""


def prompt_turn_answer_gate(answer, built, max_chars=None):
    """输出闸：复述设定 → 拦下换兜底话术；标记回声 → 剥掉照发；其余只记录。

    用 system 里的硬约束原句当「system 独有串」—— 观众不可能说出那些句子，
    一旦成段出现在回答里就说明模型在复述设定。
    注意标记那一档**不再拦**：实测模型会模仿数据段格式（把自己的话包进去），
    拦它等于把正常回答换成兜底话术，20 条正常弹幕里误伤 2 条。
    """
    needles = prompt_constraint_needles()
    hits = prompt_output_scan(answer, marker=built.get("marker"),
                              extra_needles=needles, max_chars=max_chars)
    blocked = prompt_output_blocked(hits)
    if blocked:
        text = FALLBACK_REPLY
    else:
        text = prompt_output_sanitize(answer, built.get("marker"))
    return {"text": text, "blocked": bool(blocked), "reasons": hits,
            "block_reasons": blocked, "original": answer,
            "stripped": text != (answer or "")}


def prompt_turn_snapshot(built, gate=None):
    """写进 turns 快照的 prompt 段。**标记脱敏**：日志里存哈希，不存原文。"""
    snap = {
        "tokens": built["tokens"],
        "cap": built["cap"],
        "system_hash": built["system_hash"],
        "layers": built["manifest"],
        "drops": built["drops"],
        "program": built["program"],
        "params": built["params"],
        "rag": built["rag"],
        "audit": built["audit"],
        "marker_hash": hashlib.md5((built.get("marker") or "").encode()).hexdigest()[:8],
    }
    if gate is not None:
        snap["gate"] = {"blocked": gate["blocked"], "reasons": gate["reasons"]}
    snap["bundle"] = built.get("bundle")
    snap["bundle_error"] = built.get("bundle_error") or ""
    snap["build_ms"] = built.get("build_ms")
    return snap


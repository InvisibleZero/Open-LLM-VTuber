# -*- coding: utf-8 -*-
"""RAG 质量评估：检索出来的事实，模型到底用没用上。

为什么需要这个脚本（2026-11-09 换 14b 的教训）：

    `rag_verdict.py` 量的是「正确答案有没有进 top3」，那是**检索层**的指标。
    但它答不了一个更要命的问题：进了 top3，模型用了吗？

    实测结果：7b 微调模型在 top3 里明明有正确条目，使用率只有 0.10；
    14b 同一条链路是 0.73。检索层完全一样，差距全在生成层。
    所以「r@3 94%」和「体感没用」可以同时成立——这两个指标量的不是一件事。

口径（三条，都按最终回答算，不看中间排名）：

- 事实使用率：参考条目里抽出的信息点，在回答里出现了几成（0~1）
- 完全用上  ：信息点全中的条数占比
- 污染率    ：**真无关**问题（问天气、算术、电影）的回答里出现世界观专属内容

判据的已知盲区（2026-11-09 实测暴露，用之前必须知道）：

    判据词走**字面匹配**，所以同义说法会被判成「没用上」。已抓到的例子：
      「你母亲现在在哪」判据 = 12岁，回答说的「十年前就改嫁了，去了南方」被判 0
      「手机里存着谁」判据 = 父亲，回答说的「我爸的号码」被判 0
    也就是说**这个数字是下限，不是真值**——它只保证「说对了的不会被误判成对」，
    不保证「换了个说法的对」能被抓到。要改这一点，要么给判据表人工加同义写法，
    要么换成语义判定（模型判一致度），代价是引入主观性。
    所以结论级的判断（比如「抬头改动有没有用」）不能只看这个数字，要抽样本人工核。

抽取与判定分工：抽取用模型（它擅长找数字/物品名），判定用字符串匹配（规则，不主观）。
不做「让模型给自己打分」——那会同时污染分子和分母。

用法：

    python scripts/rag_quality.py                  # dev 卷
    python scripts/rag_quality.py --suite dev --limit 10
    python scripts/rag_quality.py --json out.json

基线（2026-11-09，qwen2.5:14b，top_k=3，dev 30 条）：
    事实使用率 0.621 / 完全用上 51.7% / 污染率 0
判据：使用率 ≥ 0.75、污染率 ≤ 5%。达不到先查注入抬头和 persona 冲突，别急着改检索。
"""

import argparse
import json
import os
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from rag.rag_inject import RAG_FACT_HEADER, rag_context_build  # noqa: E402

DATA_DIR = os.path.normpath(os.path.join(ROOT, "..", "..", "..", "Workspaces",
                                         "World", "shenqinghan"))
DB = os.path.join(DATA_DIR, "world.db")
EVAL_DIR = os.path.join(DATA_DIR, "eval")
OUT_DEFAULT = os.path.join(EVAL_DIR, "quality_result.json")

OLLAMA_CHAT = "http://127.0.0.1:11434/api/chat"
# 这些不是「字面像但无关」，是「问角色但语料没写」。算进噪声分母会得出错误结论，
# 所以单列——它们该补语料或由人设回答，不该判成检索失败。
MISSING_FACT = {"dev-n07",   # 你叫什么名字（语料只有「名字是父亲取的」，没有直答）
                "dev-n11",   # 你爸爸叫什么名字（语料无父亲姓名）
                "dev-n12",   # 你妹妹今年多大（语料只有「小六岁」，要推）
                "dev-n13",   # 集团去年营收多少（问的是角色的事，但语料没有数字）
                "dev-n14",   # 你老家在哪（语料无出生地）
                "dev-n15",   # 你初恋是谁（语料无）
                "a-h02",     # 你叫什么名字
                "b-h05"}     # 你会唱歌吗
# 世界观专属物：真无关问题的回答里出现它 = 把注入的设定当成答案用了
POLLUTE_WORDS = ("集团", "办公室", "失眠", "陈叙", "仓库", "财报", "董事",
                 "香水", "黑猫", "威士忌", "云吞", "秘书", "助理", "林医生", "清和")
_op = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def read_model():
    """模型名从 conf 读——写死在脚本里会在换模型后给出过时的基线。"""
    try:
        import yaml
        conf = yaml.safe_load(open(os.path.join(ROOT, "conf.yaml"), encoding="utf-8"))
        c = conf["character_config"]
        return (c["agent_config"]["llm_configs"]["ollama_llm"]["model"],
                float(c["agent_config"]["llm_configs"]["ollama_llm"].get("temperature", 0.75)))
    except Exception:
        return "qwen2.5:14b", 0.75


def read_persona():
    """人设与角色名。**必须带上**：注入块是拼在人设后面的，
    只发注入块等于换了一个没有性格的模型，测出来的使用率会虚高。"""
    try:
        import yaml
        c = yaml.safe_load(open(os.path.join(ROOT, "conf.yaml"),
                                encoding="utf-8"))["character_config"]
        return (c.get("persona_prompt") or "").strip(), (c.get("character_name") or "")
    except Exception:
        return "", ""


def chat(model, system, user, temperature, num_predict=120):
    body = {"model": model, "stream": False,
            "options": {"temperature": temperature, "num_predict": num_predict},
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}]}
    req = urllib.request.Request(OLLAMA_CHAT, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with _op.open(req, timeout=240) as r:
        return json.loads(r.read())["message"]["content"].strip()


def extract_terms(ref, model):
    """从参考条目里抽 2~3 个必须被说出来的具体信息（数字、物品名、人名、地点）。

    抽不出来就返回空 —— 宁可少一条样本，也不要拿虚词当判据（「沈清寒」这种
    在每句回答里都会出现，算它命中等于白送分）。
    """
    prompt = ("从下面这句话里抽出 2 到 3 个具体的、必须被说出来的信息点"
              "（数字、物品名、人名、地名）。只输出词语，用逗号分隔，不要解释。\n句子：" + ref)
    try:
        out = chat(model, "你是信息抽取器。只输出逗号分隔的词语。", prompt, 0.0, 40)
        terms = [x.strip() for x in out.replace("，", ",").split(",") if x.strip()][:3]
        if not terms:
            # 抽不出来要出声：静默返回空会让「样本数」悄悄变少，最后看不出是模型不行
            print(f"    [抽词为空] {ref[:30]} -> {out!r}", flush=True)
        return terms
    except Exception as e:
        print(f"    [抽词失败] {type(e).__name__}: {e}", flush=True)
        return []


def useful_terms(terms, query, person_name):
    """去掉人名和问句里已有的词：它们不算「用上了事实」，只是复述问题。"""
    return [t for t in terms if t and t not in query and t != person_name]


def read_cases(suite):
    path = os.path.join(EVAL_DIR, suite + ".jsonl")
    facts, negs = [], []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        if d.get("_head") or "q" not in d:
            continue
        if d.get("type") == "negative":
            if d.get("id") not in MISSING_FACT:
                negs.append(d)
        elif d.get("want"):
            facts.append(d)
    return facts, negs


def ref_text(chunk_id):
    """按 chunk_id 精确取正文。

    **不能用 rag_world_search(chunk_id) 代替**：那是语义检索，把 "w1-005" 当问句，
    会返回一条和这条毫无关系的候选。第一版就是这么写的，结果 25 条拿到了同一个
    错误条目（「对数字极敏感」），判据全废。
    """
    import sqlite3
    con = sqlite3.connect(DB)
    try:
        row = con.execute("SELECT text FROM world_chunk WHERE chunk_id = ?",
                          (chunk_id,)).fetchone()
    finally:
        con.close()
    return row[0] if row else ""


def terms_path(suite):
    return os.path.join(EVAL_DIR, f"quality_terms_{suite}.json")


def gold_path(suite):
    return os.path.join(EVAL_DIR, f"gold_{suite}.json")


def load_gold(suite):
    """人工核对版判据。有就用它，没有回落到模型抽词。

    为什么优先 gold：模型抽的判据要求精确子串，回答说「我爸的号码」而判据写
    「父亲」就白判 0 分。同一批回答上两套尺子差 27 个百分点（0.592 vs 0.867），
    差的不是模型，是尺子。gold 的格式是 {id: {"must": [[同义说法...], ...]}}，
    每个必答点命中任一说法即得分。
    """
    path = gold_path(suite)
    if not os.path.exists(path):
        return None
    d = json.load(open(path, encoding="utf-8"))
    return {k: v for k, v in d.items() if not k.startswith("_")}


def score_gold(ans, points):
    """返回 (分数, 没答到的点)。points 是必答点列表，每点是一组同义说法。"""
    if not points:
        return None, []
    miss = [p for p in points if not any(w in ans for w in p)]
    return round((len(points) - len(miss)) / len(points), 3), miss


def build_terms_table(suite, model, cases, person, refresh=False):
    """判据表：{case_id: [必须出现的信息点]}。

    **落盘复用，不每次现抽**。理由：抽词是模型输出，同样一句可能这次抽「四年」
    下次抽「男助理」，指标就会自己抖，分不清是系统变好了还是抽词抽歪了。
    存成文件之后它就成了评估集的一部分——可复现、可审计、可手工修。
    要重抽加 `--refresh-terms`。
    """
    path = terms_path(suite)
    if os.path.exists(path) and not refresh:
        print(f"判据表复用 {path}", flush=True)
        return json.load(open(path, encoding="utf-8"))
    table = {}
    for d in cases:
        ref = ref_text(d["want"])
        ts = extract_terms(ref, model) if ref else []
        table[d["id"]] = useful_terms(ts, d["q"], person)
        print(f"  {d['id']:<9} terms={table[d['id']]}  <- {ref[:34]}", flush=True)
    json.dump(table, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    empty = [k for k, v in table.items() if not v]
    print(f"判据表已写 {path}（抽不出的 {len(empty)} 条：{empty}）", flush=True)
    return table


def run(suite, model, temperature, limit, refresh_terms=False):
    facts, negs = read_cases(suite)
    if limit:
        facts, negs = facts[:limit], negs[:limit]
    persona, person = read_persona()
    gold = load_gold(suite)
    if gold is None:
        table = build_terms_table(suite, model, facts, person, refresh_terms)
        print("判据来源：模型抽词（精确子串，偏严）", flush=True)
    else:
        table = {}
        print(f"判据来源：人工核对 {gold_path(suite)}（同义说法都算）", flush=True)

    rows = []
    for d in facts:
        q = d["q"]
        r = rag_context_build("live:quality", q, db_path=DB, top_k=3)
        block = (r.get("block") or "").strip()
        system = persona + (RAG_FACT_HEADER + block if block else "")
        ans = chat(model, system, q, temperature)
        if gold is not None:
            use, miss = score_gold(ans, gold.get(d["id"], {}).get("must"))
            terms = []
        else:
            terms = table.get(d["id"]) or []
            use = (sum(1 for t in terms if t in ans) / len(terms)) if terms else None
            miss = []
        rows.append({"id": d["id"], "q": q, "want": d["want"], "injected": bool(block),
                     "terms": terms, "use": None if use is None else round(use, 3),
                     "miss": miss, "answer": ans})
        print(f"  {d['id']:<9} {q!r:<22} use={rows[-1]['use']}"
              + (f" 缺={miss}" if miss else ""), flush=True)

    for d in negs:
        q = d["q"]
        r = rag_context_build("live:quality", q, db_path=DB, top_k=3)
        block = (r.get("block") or "").strip()
        # 污染要看「注入带来的新增」，不能只看「回答里有没有这个词」：
        # 人设本身就会让回答冒出「集团」「办公室」，那不叫被注入带偏。
        # 所以同一问题跑两遍——不注入 / 注入——只有后者多出来的才算。
        base = chat(model, persona, q, temperature)
        with_ = chat(model, persona + (RAG_FACT_HEADER + block if block else ""), q, temperature)
        base_hit = [w for w in POLLUTE_WORDS if w in base and w not in q]
        inj_hit = [w for w in POLLUTE_WORDS if w in with_ and w not in q]
        new_hit = [w for w in inj_hit if w not in base_hit]
        rows.append({"id": d["id"], "q": q, "type": "negative",
                     "injected": bool(block), "pollute": new_hit,
                     "answer": with_, "answer_base": base})
        print(f"  {d['id']:<9} {q!r:<22} 新增污染={new_hit}（不注入已有 {base_hit}）",
              flush=True)
    return rows


def summarize(rows):
    f = [r for r in rows if r.get("type") != "negative" and r.get("use") is not None]
    n = [r for r in rows if r.get("type") == "negative"]
    out = {"sample_fact": len(f), "sample_noise": len(n),
           # 抽不出判据的条目不参与使用率，但要报出来——静默丢样本会让指标虚高
           "skipped_no_terms": sum(1 for r in rows if r.get("type") != "negative"
                                   and r.get("use") is None)}
    if f:
        out["use_mean"] = round(sum(r["use"] for r in f) / len(f), 3)
        out["use_full"] = round(sum(1 for r in f if r["use"] == 1.0) / len(f), 3)
        out["injected_rate"] = round(sum(1 for r in f if r["injected"]) / len(f), 3)
    if n:
        out["pollute_rate"] = round(sum(1 for r in n if r["pollute"]) / len(n), 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="dev")
    ap.add_argument("--model", default="")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条，调试用")
    ap.add_argument("--refresh-terms", action="store_true",
                    help="重抽判据表（默认复用 eval/quality_terms_<suite>.json）")
    ap.add_argument("--json", default=OUT_DEFAULT)
    a = ap.parse_args()

    model, temp = read_model()
    if a.model:
        model = a.model
    print(f"模型={model} 温度={temp} 卷={a.suite}", flush=True)
    rows = run(a.suite, model, temp, a.limit, a.refresh_terms)
    s = summarize(rows)
    s.update({"model": model, "suite": a.suite})
    json.dump({"summary": s, "rows": rows}, open(a.json, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    print("\n=== 汇总 ===")
    print(f"  事实 {s['sample_fact']} 条（判据为空跳过 {s['skipped_no_terms']} 条）："
          f"使用率={s.get('use_mean')} 完全用上={s.get('use_full')} "
          f"有注入={s.get('injected_rate')}")
    print(f"  噪声 {s['sample_noise']} 条：污染率={s.get('pollute_rate')}")
    ok = (s.get("use_mean", 0) >= 0.75) and (s.get("pollute_rate", 0) <= 0.05)
    print(f"  判据（使用率≥0.75 且 污染≤5%）：{'通过' if ok else '未通过'}")
    print(f"  明细 -> {a.json}")


if __name__ == "__main__":
    main()

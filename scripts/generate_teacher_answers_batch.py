"""批量生成 Teacher 答案 - 多模型横向对比版

用途：
1. 从 train_lib.json 读取新人设（train_prompt + style_system）
2. 从训练数据集读取问题
3. 分别用三个 Teacher 生成答案：
   - Infistar GPT-6 Luna（最便宜）
   - Infistar GPT-6.2 Sol（推理强）
   - Qwen3.6-35B-A3B（本地）
4. 写入独立的答案本，供后续对比

执行：
    python scripts/generate_teacher_answers_batch.py \\
      --dataset question-v1 \\
      --persona ShenQingHan \\
      --want 3 \\
      --infistar-api-key sk-xxx \\
      --infistar-base-url https://infistar.3975.com:8099/v1

输出：
    E:/_AI/Workspaces/Datasets/seeds/question-v1/answers/
      ├── infistar-gpt6-luna.jsonl
      ├── infistar-gpt6.2-sol.jsonl
      └── qwen3.6-35b-a3b.jsonl
"""

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

try:
    import requests
except ImportError:
    print("需要安装 requests: pip install requests")
    sys.exit(1)

# 路径配置
ROOT = Path(__file__).parent.parent
TRAIN_LIB = ROOT / "train_lib.json"
DATASET_ROOT = Path(r"E:/_AI/Workspaces/Datasets/seeds")


def load_persona(train_lib_path, persona_name):
    """从 train_lib.json 读取指定人设"""
    if not train_lib_path.exists():
        raise FileNotFoundError(f"train_lib.json 不存在: {train_lib_path}")
    
    with open(train_lib_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    items = data.get("items", [])
    for item in items:
        if item.get("name") == persona_name:
            return {
                "train_prompt": item.get("train_prompt", ""),
                "style_system": item.get("style_system", ""),
            }
    
    raise ValueError(f"训练档案 '{persona_name}' 不存在，可用: {[i['name'] for i in items]}")


def load_questions(dataset_path):
    """读取问题集"""
    questions_file = dataset_path / "questions.jsonl"
    if not questions_file.exists():
        raise FileNotFoundError(f"问题集不存在: {questions_file}")
    
    questions = []
    with open(questions_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            q = json.loads(line)
            questions.append(q)
    
    return questions


def call_infistar_api(prompt, model, api_key, base_url, temperature=0.7, max_tokens=150):
    """调用 Infistar API（OpenAI 兼容格式）"""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    
    try:
        resp = requests.post(
            f"{base_url}/chat/completions",
            headers=headers,
            json=payload,
            timeout=60,
        )
        resp.raise_for_status()
        result = resp.json()
        return result["choices"][0]["message"]["content"].strip()
    except Exception as e:
        print(f"  ❌ Infistar API 失败: {e}")
        return None


def call_ollama_api(prompt, model, base_url="http://localhost:11434", temperature=0.7):
    """调用 Ollama 本地 API"""
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": 150,
        }
    }
    
    try:
        resp = requests.post(
            f"{base_url}/api/generate",
            json=payload,
            timeout=120,
        )
        resp.raise_for_status()
        result = resp.json()
        return result["response"].strip()
    except Exception as e:
        print(f"  ❌ Ollama API 失败: {e}")
        return None


def generate_answers(questions, persona, teacher_config, want=3):
    """为所有问题生成答案"""
    system_prompt = persona["train_prompt"] + "\n\n" + persona["style_system"]
    
    answers = []
    total = len(questions)
    
    print(f"\n开始生成 {total} 题 × {want} 轮 = {total * want} 条回答")
    print(f"Teacher: {teacher_config['label']}")
    print(f"系统提示词: {len(system_prompt)} 字符\n")
    
    for idx, q in enumerate(questions, 1):
        q_id = q.get("id", "")
        q_text = q.get("q", "")
        
        print(f"[{idx}/{total}] {q_id}: {q_text[:30]}...")
        
        for round_idx in range(want):
            # 构造完整提示词
            full_prompt = f"{system_prompt}\n\n用户说：{q_text}\n\n请回复："
            
            # 调用对应的 API
            if teacher_config["type"] == "infistar":
                answer = call_infistar_api(
                    full_prompt,
                    teacher_config["model"],
                    teacher_config["api_key"],
                    teacher_config["base_url"],
                    temperature=0.7,
                    max_tokens=150,
                )
            elif teacher_config["type"] == "ollama":
                answer = call_ollama_api(
                    full_prompt,
                    teacher_config["model"],
                    base_url=teacher_config.get("base_url", "http://localhost:11434"),
                    temperature=0.7,
                )
            else:
                raise ValueError(f"未知的 teacher 类型: {teacher_config['type']}")
            
            if answer is None:
                print(f"  第 {round_idx + 1} 轮失败，跳过")
                continue
            
            # 生成 answer_id
            aid = hashlib.md5(f"{q_id}{round_idx}{time.time()}".encode()).hexdigest()[:12]
            
            # 保存答案
            answers.append({
                "id": q_id,
                "q_hash": q_id,
                "q": q_text,
                "a": answer,
                "ph": hashlib.md5(persona["train_prompt"].encode()).hexdigest()[:12],
                "sh": hashlib.md5(persona["style_system"].encode()).hexdigest()[:12],
                "edited": 0,
                "at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "aid": aid,
            })
            
            print(f"  第 {round_idx + 1} 轮: {answer[:40]}... ({len(answer)} 字)")
            
            # 避免 API 限流
            time.sleep(0.5)
    
    return answers


def save_answers(answers, output_path, teacher_label):
    """保存答案本（JSONL 格式，兼容现有训练流程）"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w", encoding="utf-8") as f:
        # 第一行：元数据头
        header = {
            "_head": 1,
            "teacher": teacher_label,
            "ph": answers[0]["ph"] if answers else "",
            "sh": answers[0]["sh"] if answers else "",
            "written_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        }
        f.write(json.dumps(header, ensure_ascii=False) + "\n")
        
        # 写入所有答案
        for ans in answers:
            f.write(json.dumps(ans, ensure_ascii=False) + "\n")
    
    print(f"\n✅ 已保存 {len(answers)} 条回答到: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="批量生成 Teacher 答案")
    parser.add_argument("--dataset", default="question-v1", help="数据集名称")
    parser.add_argument("--persona", default="ShenQingHan", help="训练档案名")
    parser.add_argument("--want", type=int, default=3, help="每题生成几条回答")
    parser.add_argument("--infistar-api-key", help="Infistar API Key")
    parser.add_argument(
        "--infistar-base-url",
        default="https://infistar.3975.com:8099/v1",
        help="Infistar API 地址"
    )
    parser.add_argument("--ollama-base-url", default="http://localhost:11434", help="Ollama API 地址")
    parser.add_argument("--skip-luna", action="store_true", help="跳过 Luna")
    parser.add_argument("--skip-sol", action="store_true", help="跳过 Sol")
    parser.add_argument("--skip-qwen", action="store_true", help="跳过 Qwen")
    
    args = parser.parse_args()
    
    # 加载人设
    print(f"📖 加载训练档案: {args.persona}")
    persona = load_persona(TRAIN_LIB, args.persona)
    print(f"   train_prompt: {len(persona['train_prompt'])} 字符")
    print(f"   style_system: {len(persona['style_system'])} 字符")
    
    # 加载问题
    dataset_path = DATASET_ROOT / args.dataset
    print(f"\n📚 加载问题集: {dataset_path}")
    questions = load_questions(dataset_path)
    print(f"   共 {len(questions)} 个问题")
    
    # 准备输出目录
    answers_dir = dataset_path / "answers"
    answers_dir.mkdir(parents=True, exist_ok=True)
    
    # 定义三个 Teacher 配置
    teachers = []
    
    if not args.skip_luna:
        if not args.infistar_api_key:
            print("\n⚠️  跳过 Luna: 未提供 --infistar-api-key")
        else:
            teachers.append({
                "label": "infistar-gpt6-luna",
                "type": "infistar",
                "model": "gpt-6-luna",
                "api_key": args.infistar_api_key,
                "base_url": args.infistar_base_url,
            })
    
    if not args.skip_sol:
        if not args.infistar_api_key:
            print("\n⚠️  跳过 Sol: 未提供 --infistar-api-key")
        else:
            teachers.append({
                "label": "infistar-gpt6.2-sol",
                "type": "infistar",
                "model": "gpt-6.2-sol",
                "api_key": args.infistar_api_key,
                "base_url": args.infistar_base_url,
            })
    
    if not args.skip_qwen:
        teachers.append({
            "label": "qwen3.6-35b-a3b",
            "type": "ollama",
            "model": "qwen3.6:35b-a3b",
            "base_url": args.ollama_base_url,
        })
    
    if not teachers:
        print("\n❌ 没有可用的 Teacher，请检查参数")
        sys.exit(1)
    
    # 依次生成答案
    results = []
    for teacher_config in teachers:
        print(f"\n{'='*60}")
        print(f"🤖 Teacher: {teacher_config['label']}")
        print(f"{'='*60}")
        
        try:
            answers = generate_answers(questions, persona, teacher_config, want=args.want)
            output_path = answers_dir / f"{teacher_config['label']}.jsonl"
            save_answers(answers, output_path, teacher_config["label"])
            
            results.append({
                "teacher": teacher_config["label"],
                "success": True,
                "count": len(answers),
                "path": str(output_path),
            })
        except Exception as e:
            print(f"\n❌ {teacher_config['label']} 失败: {e}")
            results.append({
                "teacher": teacher_config["label"],
                "success": False,
                "error": str(e),
            })
    
    # 总结
    print(f"\n{'='*60}")
    print("📊 生成总结")
    print(f"{'='*60}")
    for r in results:
        if r["success"]:
            print(f"✅ {r['teacher']}: {r['count']} 条回答 → {r['path']}")
        else:
            print(f"❌ {r['teacher']}: 失败 - {r['error']}")
    
    print(f"\n✅ 完成！可以开始对比分析了。")


if __name__ == "__main__":
    main()

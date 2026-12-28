"""小样本 Teacher 答案生成 - 三模型横向对比

用途：快速对比三个 Teacher 的风格和质量

使用：
    # 设置 API Key（PowerShell）
    $env:INFISTAR_API_KEY="sk-your-key-here"
    
    # 执行生成
    python scripts/generate_teacher_answers_small.py

输出：
    E:/_AI/Workspaces/Datasets/seeds/question-v1/answers-compare/
      ├── luna-sample.jsonl
      ├── sol-sample.jsonl
      └── qwen35b-sample.jsonl
"""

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
    print("Error: requests not installed. Run: pip install requests")
    sys.exit(1)

# 配置
ROOT = Path(__file__).parent.parent
TRAIN_LIB = ROOT / "train_lib.json"
SAMPLE_FILE = Path(r"E:/_AI/Workspaces/Datasets/seeds/question-v1/questions-sample-25.jsonl")
OUTPUT_DIR = Path(r"E:/_AI/Workspaces/Datasets/seeds/question-v1/answers-compare")

# API 配置
INFISTAR_API_KEY = os.getenv("INFISTAR_API_KEY", "")
INFISTAR_BASE_URL = "https://infistar.3975.com:8099/v1"
OLLAMA_BASE_URL = "http://localhost:11434"


def load_persona():
    """加载 proud 人设"""
    if not TRAIN_LIB.exists():
        raise FileNotFoundError(f"train_lib.json not found: {TRAIN_LIB}")
    
    with open(TRAIN_LIB, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    for item in data.get("items", []):
        if item.get("name") == "proud":
            return {
                "train_prompt": item.get("train_prompt", ""),
                "style_system": item.get("style_system", ""),
            }
    
    raise ValueError("proud persona not found in train_lib.json")


def load_sample_questions():
    """加载小样本问题"""
    if not SAMPLE_FILE.exists():
        raise FileNotFoundError(f"Sample file not found: {SAMPLE_FILE}")
    
    questions = []
    with open(SAMPLE_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    
    return questions


def call_infistar(prompt, model, temperature=0.7, max_tokens=150):
    """调用 Infistar API"""
    if not INFISTAR_API_KEY:
        return None, "INFISTAR_API_KEY not set"
    
    headers = {
        "Authorization": f"Bearer {INFISTAR_API_KEY}",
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
            f"{INFISTAR_BASE_URL}/chat/completions",
            headers=headers,
            json=payload,
            timeout=60,
        )
        resp.raise_for_status()
        result = resp.json()
        return result["choices"][0]["message"]["content"].strip(), None
    except Exception as e:
        return None, str(e)


def call_ollama(prompt, model, temperature=0.7):
    """调用 Ollama API"""
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "think": False,  # 禁用思考模式，直接生成回复
        "options": {
            "temperature": temperature,
            "num_predict": 150,
        }
    }
    
    try:
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json=payload,
            timeout=120,
        )
        resp.raise_for_status()
        result = resp.json()
        return result["response"].strip(), None
    except Exception as e:
        return None, str(e)


def generate_answers(questions, persona, teacher_config):
    """生成答案"""
    system_prompt = persona["train_prompt"] + "\n\n" + persona["style_system"]
    
    answers = []
    total = len(questions)
    success = 0
    failed = 0
    
    print(f"\nGenerating answers with {teacher_config['label']}...")
    print(f"Total questions: {total}")
    
    for idx, q in enumerate(questions, 1):
        q_id = q.get("id", "")
        q_text = q.get("q", "")
        
        # 构造提示词
        full_prompt = f"{system_prompt}\n\n用户说：{q_text}\n\n请回复："
        
        # 调用对应 API
        if teacher_config["type"] == "infistar":
            answer, error = call_infistar(full_prompt, teacher_config["model"])
        elif teacher_config["type"] == "ollama":
            answer, error = call_ollama(full_prompt, teacher_config["model"])
        else:
            answer, error = None, "Unknown teacher type"
        
        if error or not answer:
            print(f"  [{idx}/{total}] FAIL: {q_text[:30]}... - {error}")
            failed += 1
            continue
        
        success += 1
        
        # 保存答案
        answers.append({
            "id": q_id,
            "q": q_text,
            "a": answer,
            "ph": hashlib.md5(persona["train_prompt"].encode()).hexdigest()[:12],
            "sh": hashlib.md5(persona["style_system"].encode()).hexdigest()[:12],
            "at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "teacher": teacher_config["label"],
        })
        
        # 显示进度（每 5 题输出一次）
        if idx % 5 == 0 or idx == total:
            print(f"  Progress: {success}/{total} success, {failed} failed")
        
        # 避免 API 限流
        time.sleep(0.3)
    
    return answers, success, failed


def save_answers(answers, output_path, teacher_label):
    """保存答案"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w", encoding="utf-8") as f:
        # 头行
        header = {
            "_head": 1,
            "teacher": teacher_label,
            "ph": answers[0]["ph"] if answers else "",
            "sh": answers[0]["sh"] if answers else "",
            "written_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "sample": True,
        }
        f.write(json.dumps(header, ensure_ascii=False) + "\n")
        
        # 答案
        for ans in answers:
            f.write(json.dumps(ans, ensure_ascii=False) + "\n")
    
    print(f"Saved to: {output_path}")


def main():
    print("="*60)
    print("Teacher Comparison - Small Sample Generation")
    print("="*60)
    
    # 加载人设
    print("\n[1/4] Loading persona...")
    persona = load_persona()
    print(f"  train_prompt: {len(persona['train_prompt'])} chars")
    print(f"  style_system: {len(persona['style_system'])} chars")
    
    # 加载问题
    print("\n[2/4] Loading sample questions...")
    questions = load_sample_questions()
    print(f"  Loaded {len(questions)} questions")
    
    # 检查 API 配置
    print("\n[3/4] Checking API config...")
    if INFISTAR_API_KEY:
        print(f"  Infistar API Key: {INFISTAR_API_KEY[:8]}...{INFISTAR_API_KEY[-4:]}")
    else:
        print("  WARNING: INFISTAR_API_KEY not set, Infistar models will be skipped")
    
    # 定义三个 Teacher
    teachers = []
    
    if INFISTAR_API_KEY:
        teachers.append({
            "label": "luna-sample",
            "type": "infistar",
            "model": "gpt-6-luna",
        })
        teachers.append({
            "label": "sol-sample",
            "type": "infistar",
            "model": "gpt-6.2-sol",
        })
    
    teachers.append({
        "label": "qwen35b-sample",
        "type": "ollama",
        "model": "qwen3.6:35b-a3b",
    })
    
    if not teachers:
        print("\nERROR: No teachers available")
        sys.exit(1)
    
    print(f"  Teachers: {', '.join(t['label'] for t in teachers)}")
    
    # 生成答案
    print("\n[4/4] Generating answers...")
    results = []
    
    for teacher_config in teachers:
        print(f"\n{'='*60}")
        print(f"Teacher: {teacher_config['label']}")
        print(f"{'='*60}")
        
        answers, success, failed = generate_answers(questions, persona, teacher_config)
        
        if answers:
            output_path = OUTPUT_DIR / f"{teacher_config['label']}.jsonl"
            save_answers(answers, output_path, teacher_config["label"])
            
            results.append({
                "teacher": teacher_config["label"],
                "success": success,
                "failed": failed,
                "total": len(questions),
                "path": str(output_path),
            })
        else:
            results.append({
                "teacher": teacher_config["label"],
                "success": 0,
                "failed": len(questions),
                "error": "All failed",
            })
    
    # 总结
    print(f"\n{'='*60}")
    print("Summary")
    print(f"{'='*60}")
    for r in results:
        if "error" not in r:
            print(f"{r['teacher']}: {r['success']}/{r['total']} success")
            print(f"  -> {r['path']}")
        else:
            print(f"{r['teacher']}: FAILED - {r['error']}")
    
    print("\nDone! Ready for comparison analysis.")


if __name__ == "__main__":
    main()

"""完整训练数据生成 - Sol Teacher

用途：生成 120 题 × 3 轮 = 360 条训练答案

执行：
    python scripts/generate_full_training_data.py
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
    print("Error: requests not installed")
    sys.exit(1)

# 配置
ROOT = Path(__file__).parent.parent
TRAIN_LIB = ROOT / "train_lib.json"
QUESTIONS_FILE = Path(r"E:/_AI/Workspaces/Datasets/seeds/question-v1/questions.jsonl")
OUTPUT_FILE = Path(r"E:/_AI/Workspaces/Datasets/seeds/question-v1/answers/infistar-gpt6.2-sol.jsonl")

INFISTAR_API_KEY = os.getenv("INFISTAR_API_KEY", "")
INFISTAR_BASE_URL = "https://infistar.3975.com:8099/v1"
SOL_MODEL = "gpt-6.2-sol"
WANT_PER_QUESTION = 3


def load_persona():
    """加载 proud 人设"""
    with open(TRAIN_LIB, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    for item in data.get("items", []):
        if item.get("name") == "proud":
            return {
                "train_prompt": item.get("train_prompt", ""),
                "style_system": item.get("style_system", ""),
            }
    
    raise ValueError("proud persona not found")


def load_questions():
    """加载完整问题集"""
    questions = []
    with open(QUESTIONS_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    return questions


def call_infistar(prompt, temperature=0.7, max_tokens=150):
    """调用 Infistar Sol API"""
    if not INFISTAR_API_KEY:
        return None, "INFISTAR_API_KEY not set"
    
    headers = {
        "Authorization": f"Bearer {INFISTAR_API_KEY}",
        "Content-Type": "application/json",
    }
    
    payload = {
        "model": SOL_MODEL,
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


def generate_answers(questions, persona):
    """生成所有答案"""
    system_prompt = persona["train_prompt"] + "\n\n" + persona["style_system"]
    
    answers = []
    total = len(questions) * WANT_PER_QUESTION
    success = 0
    failed = 0
    
    print(f"Generating {len(questions)} questions × {WANT_PER_QUESTION} rounds = {total} answers")
    print(f"Teacher: Sol (gpt-6.2-sol)")
    print(f"System prompt: {len(system_prompt)} chars\n")
    
    start_time = time.time()
    
    for q_idx, q in enumerate(questions, 1):
        q_id = q.get("id", "")
        q_text = q.get("q", "")
        
        print(f"[{q_idx}/{len(questions)}] {q_text[:40]}...")
        
        for round_idx in range(WANT_PER_QUESTION):
            full_prompt = f"{system_prompt}\n\n用户说：{q_text}\n\n请回复："
            
            answer, error = call_infistar(full_prompt, temperature=0.7, max_tokens=150)
            
            if error or not answer:
                print(f"  Round {round_idx+1}: FAIL - {error}")
                failed += 1
                continue
            
            success += 1
            
            # 生成答案记录
            answers.append({
                "id": q_id,
                "q": q_text,
                "a": answer,
                "ph": hashlib.md5(persona["train_prompt"].encode()).hexdigest()[:12],
                "sh": hashlib.md5(persona["style_system"].encode()).hexdigest()[:12],
                "at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "teacher": "infistar-gpt6.2-sol",
            })
            
            if round_idx == WANT_PER_QUESTION - 1:
                print(f"  {success - (q_idx - 1) * WANT_PER_QUESTION}/{WANT_PER_QUESTION} success for this question")
        
        # 避免 API 限流
        time.sleep(0.3)
        
        # 进度报告（每 10 题）
        if q_idx % 10 == 0:
            elapsed = time.time() - start_time
            rate = success / elapsed if elapsed > 0 else 0
            remaining = (total - success) / rate if rate > 0 else 0
            print(f"\nProgress: {success}/{total} success, {failed} failed")
            print(f"Elapsed: {int(elapsed)}s, Rate: {rate:.1f} answers/s, Est remaining: {int(remaining)}s\n")
    
    return answers, success, failed


def save_answers(answers, persona):
    """保存答案本"""
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        # 头行
        header = {
            "_head": 1,
            "teacher": "infistar-gpt6.2-sol",
            "ph": answers[0]["ph"] if answers else "",
            "sh": answers[0]["sh"] if answers else "",
            "written_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "full": True,
        }
        f.write(json.dumps(header, ensure_ascii=False) + "\n")
        
        # 答案
        for ans in answers:
            f.write(json.dumps(ans, ensure_ascii=False) + "\n")
    
    print(f"\nSaved {len(answers)} answers to: {OUTPUT_FILE}")


def main():
    print("="*60)
    print("Full Training Data Generation - Sol Teacher")
    print("="*60)
    
    # 检查 API Key
    if not INFISTAR_API_KEY:
        print("\nERROR: INFISTAR_API_KEY not set")
        print("Set it with: $env:INFISTAR_API_KEY='your-key'")
        sys.exit(1)
    
    print(f"\nAPI Key: {INFISTAR_API_KEY[:8]}...{INFISTAR_API_KEY[-4:]}")
    
    # 加载人设
    print("\n[1/3] Loading persona...")
    persona = load_persona()
    print(f"  train_prompt: {len(persona['train_prompt'])} chars")
    print(f"  style_system: {len(persona['style_system'])} chars")
    
    # 加载问题
    print("\n[2/3] Loading questions...")
    questions = load_questions()
    print(f"  Loaded {len(questions)} questions")
    
    # 生成答案
    print("\n[3/3] Generating answers...")
    answers, success, failed = generate_answers(questions, persona)
    
    if answers:
        save_answers(answers, persona)
        
        print("\n" + "="*60)
        print("Summary")
        print("="*60)
        print(f"Total: {len(questions) * WANT_PER_QUESTION} expected")
        print(f"Success: {success}")
        print(f"Failed: {failed}")
        print(f"Success rate: {success/(len(questions)*WANT_PER_QUESTION)*100:.1f}%")
        print(f"\nOutput: {OUTPUT_FILE}")
        print("\nReady for training!")
    else:
        print("\nERROR: No answers generated")
        sys.exit(1)


if __name__ == "__main__":
    main()

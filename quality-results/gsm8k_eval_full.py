"""
GSM8K accuracy 직접 측정 — vLLM endpoint 직접 호출.
reasoning_content + content 모두 검사해서 답 추출.
"""
import json
import re
import time
import asyncio
import aiohttp
from datasets import load_dataset

VLLM_URL = "http://localhost:8000/v1/chat/completions"
MODEL = "Qwen/Qwen3.6-35B-A3B"
N_SAMPLES = 1319
CONCURRENCY = 4

GSM8K_FEWSHOT = """Question: Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market?
Answer: Janet sells 16 - 3 - 4 = 9 duck eggs a day. She makes 9 * 2 = $18 every day at the farmer's market. The answer is 18.

Question: A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total does it take?
Answer: It takes 2/2=1 bolt of white fiber. So the total amount of fabric is 2+1=3 bolts of fabric. The answer is 3.

"""

def extract_answer(text):
    """모델 응답에서 최종 숫자 답 추출."""
    if not text:
        return None
    # "The answer is N" 패턴
    m = re.search(r'[Tt]he answer is[:\s]+\$?(-?\d+(?:\.\d+)?)', text)
    if m:
        return m.group(1).rstrip('.')
    # "#### N" 패턴 (GSM8K 표준)
    m = re.search(r'####\s*\$?(-?\d+(?:\.\d+)?)', text)
    if m:
        return m.group(1).rstrip('.')
    # 마지막 숫자
    nums = re.findall(r'-?\d+(?:\.\d+)?', text)
    return nums[-1] if nums else None

def extract_gold(answer):
    """GSM8K 정답에서 #### 뒤 숫자 추출."""
    m = re.search(r'####\s*(-?\d+(?:\.\d+)?)', answer)
    return m.group(1) if m else None

async def query(session, sem, idx, question):
    async with sem:
        prompt = GSM8K_FEWSHOT + f"Question: {question}\nAnswer:"
        payload = {
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 8192,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": True}
        }
        try:
            async with session.post(VLLM_URL, json=payload, timeout=300) as resp:
                data = await resp.json()
                msg = data['choices'][0]['message']
                # content 또는 reasoning_content에서 답 추출
                full_text = (msg.get('content') or '') + ' ' + (msg.get('reasoning_content') or '')
                return idx, full_text, data.get('usage', {})
        except Exception as e:
            return idx, f"ERROR: {e}", {}

async def main():
    # GSM8K 로드
    print("Loading GSM8K test set...")
    ds = load_dataset("openai/gsm8k", "main", split="test")
    samples = list(ds)[:N_SAMPLES]
    print(f"Total samples: {len(samples)}")

    sem = asyncio.Semaphore(CONCURRENCY)
    timeout = aiohttp.ClientTimeout(total=600)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        tasks = [query(session, sem, i, s['question']) for i, s in enumerate(samples)]
        start = time.time()
        results = []
        for fut in asyncio.as_completed(tasks):
            idx, response, usage = await fut
            results.append((idx, response, usage))
            print(f"  [{len(results)}/{len(samples)}] done")
        elapsed = time.time() - start

    # 채점
    correct = 0
    total_tokens = 0
    details = []
    for idx, response, usage in sorted(results, key=lambda x: x[0]):
        gold = extract_gold(samples[idx]['answer'])
        pred = extract_answer(response)
        is_correct = (gold == pred) if (gold and pred) else False
        if is_correct:
            correct += 1
        total_tokens += usage.get('completion_tokens', 0)
        details.append({
            'idx': idx,
            'question': samples[idx]['question'][:100],
            'gold': gold,
            'pred': pred,
            'correct': is_correct,
            'completion_tokens': usage.get('completion_tokens', 0)
        })

    accuracy = correct / len(samples)
    avg_tokens = total_tokens / len(samples) if samples else 0

    print()
    print("=" * 60)
    print(f"GSM8K Accuracy: {correct}/{len(samples)} = {accuracy:.1%}")
    print(f"Total time: {elapsed:.1f}s ({elapsed/len(samples):.1f}s/sample)")
    print(f"Avg completion tokens: {avg_tokens:.0f}")
    print("=" * 60)

    # 상세 결과 저장
    with open('gsm8k_results.json', 'w') as f:
        json.dump({
            'accuracy': accuracy,
            'correct': correct,
            'total': len(samples),
            'avg_completion_tokens': avg_tokens,
            'elapsed_seconds': elapsed,
            'details': details
        }, f, indent=2)
    print(f"Details saved to: gsm8k_results.json")

if __name__ == '__main__':
    asyncio.run(main())

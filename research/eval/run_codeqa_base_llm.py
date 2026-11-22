#!/usr/bin/env python3
"""Run direct Base LLM evaluation on LongBench-v2 CodeQA (Zero-shot without REPL).

Fills the Base LLM CodeQA cell in Table 2 of the Informed Recursion paper.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from openai import OpenAI

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.eval.codeqa import load_tasks, score_answer

MODEL_NAME = "gpt-5.6-luna"
BASE_URL = os.getenv("OPENAI_BASE_URL")
API_KEY = os.getenv("OPENAI_API_KEY")
def main():
    out_dir = REPO_ROOT / "results" / "luna_eval" / "codeqa_base_llm"
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "task_results.jsonl"

    completed = set()
    if res_path.exists():
        for line in open(res_path, "r", encoding="utf-8"):
            if line.strip():
                try:
                    completed.add(json.loads(line).get("task_id"))
                except Exception:
                    pass

    tasks = load_tasks(num_examples=50)
    print("=" * 80)
    print(f"RUNNING CODEQA BASE LLM (LUNA, N={len(tasks)})")
    print("=" * 80)

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    scores = []
    costs = []

    for idx, t in enumerate(tasks, 1):
        if t.task_id in completed:
            print(f"[{idx}/{len(tasks)}] Task {t.task_id} already evaluated. Skipping.")
            continue

        print(f"[{idx}/{len(tasks)}] Evaluating Task {t.task_id} with Base LLM ...", flush=True)
        t0 = time.time()

        # Prompt format matching paper standard: context + query
        prompt = f"Context:\n{t.context}\n\n{t.prompt}"

        raw = ""
        tin, tout, cost = 0, 0, 0.0
        max_retries = 5
        for attempt in range(1, max_retries + 1):
            try:
                resp = client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=[{"role": "user", "content": prompt}],
                    max_completion_tokens=2048,
                    timeout=180.0,
                )
                raw = resp.choices[0].message.content or ""
                tin = resp.usage.prompt_tokens if resp.usage else 0
                tout = resp.usage.completion_tokens if resp.usage else 0
                cost = (tin * 0.20 + tout * 1.20) / 1e6
                break
            except Exception as e:
                err_str = str(e)
                if "string too long" in err_str or "maximum context length" in err_str or "context_length_exceeded" in err_str:
                    raw = f"ContextOverflowError: {err_str}"
                    break
                elif "429" in err_str or "rate_limit" in err_str:
                    wait_time = 15 * attempt
                    print(f"  [Attempt {attempt}/{max_retries}] Rate limit hit. Waiting {wait_time}s...")
                    time.sleep(wait_time)
                    if attempt == max_retries:
                        raw = f"RateLimitError: {err_str}"
                else:
                    time.sleep(5)
                    if attempt == max_retries:
                        raw = f"Error: {err_str}"

        # Do not score errors as matches
        if raw.startswith("Error:") or raw.startswith("ContextOverflowError:") or raw.startswith("RateLimitError:"):
            score = 0.0
        else:
            score = score_answer(t, raw)

        scores.append(score)
        costs.append(cost)

        record = {
            "task_id": t.task_id,
            "score": score,
            "gold_letter": t.gold_letter,
            "gold_index": t.gold_index,
            "latency_s": time.time() - t0,
            "input_tokens": tin,
            "output_tokens": tout,
            "cost_usd": cost,
            "raw_response": raw[:200],
        }
        with open(res_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        print(f"  Task {t.task_id} -> Score={score:.2f} | Cost=${cost:.4f} | Time={time.time()-t0:.1f}s")

    print("=" * 80)
    print(f"CODEQA BASE LLM COMPLETE: Accuracy={sum(scores)/len(scores)*100:.2f}% | Avg Cost=${sum(costs)/len(costs):.4f}")
    print("=" * 80)


if __name__ == "__main__":
    main()

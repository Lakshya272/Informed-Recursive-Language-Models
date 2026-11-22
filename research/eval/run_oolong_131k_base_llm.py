#!/usr/bin/env python3
"""Run direct Base LLM evaluation on OOLONG 131K (Zero-shot context stuffing, N=50).

Fills the Base LLM OOLONG 131K cell in Table 2 of the Informed Recursion paper.
No REPL, no RLM, no recursion — direct OpenAI chat completion.
"""

from __future__ import annotations

import os

import json
import sys
import time
from pathlib import Path

from openai import OpenAI

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.eval.oolong import load_tasks, score_answer

MODEL_NAME = "gpt-5.6-luna"
BASE_URL = os.getenv("OPENAI_BASE_URL")
API_KEY = os.getenv("OPENAI_API_KEY")
def main():
    out_dir = REPO_ROOT / "results" / "luna_eval" / "oolong_131k_base_llm"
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

    tasks = load_tasks(dataset_name="trec_coarse", context_len=131072, num_examples=50, seed=42)

    print("=" * 80)
    print(f"RUNNING OOLONG 131K BASE LLM (LUNA, N={len(tasks)})")
    print("=" * 80)

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    scores = []
    costs = []

    for idx, t in enumerate(tasks, 1):
        tid = getattr(t, "source_id", getattr(t, "id", str(idx)))
        if tid in completed:
            print(f"[{idx}/{len(tasks)}] Task {tid} already evaluated. Skipping.")
            continue

        print(f"[{idx}/{len(tasks)}] Evaluating Task {tid} with Base LLM ...", flush=True)
        t0 = time.time()

        # Direct context-stuffing: question + context, answer directly
        prompt = f"{t.root_prompt}\n\nContext:\n{t.context}\n\nAnswer directly and concisely."

        raw = ""
        tin, tout, cost = 0, 0, 0.0
        max_retries = 5
        for attempt in range(1, max_retries + 1):
            try:
                resp = client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=[{"role": "user", "content": prompt}],
                    max_completion_tokens=2048,
                    timeout=300.0,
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

        # Zero-score on errors to prevent false positives
        if raw.startswith("Error:") or raw.startswith("ContextOverflowError:") or raw.startswith("RateLimitError:"):
            score = 0.0
        else:
            score = score_answer(t, raw)

        scores.append(score)
        costs.append(cost)

        record = {
            "task_id": tid,
            "score": score,
            "latency_s": time.time() - t0,
            "input_tokens": tin,
            "output_tokens": tout,
            "cost_usd": cost,
            "raw_response": raw[:200],
        }
        with open(res_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        print(f"  Task {tid} -> Score={score:.2f} | Cost=${cost:.4f} | Time={time.time()-t0:.1f}s")

    if scores:
        mean_acc = sum(scores) / len(scores) * 100
        mean_cost = sum(costs) / len(costs)
        import statistics
        std_cost = statistics.stdev(costs) if len(costs) > 1 else 0.0
        print("=" * 80)
        print(f"OOLONG 131K BASE LLM COMPLETE: Accuracy={mean_acc:.2f}% | Avg Cost=${mean_cost:.4f} ± ${std_cost:.4f}")
        print("=" * 80)


if __name__ == "__main__":
    main()

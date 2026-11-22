#!/usr/bin/env python3
"""Direct Base LLM Evaluation (Zero-Shot CoT without REPL or subcalls).

Evaluates the primary frontier model directly with (context + query) on:
1. OOLONG-Pairs 64K (20 tasks, evaluated 1-by-1 in strict isolation)
2. LongBench-v2 CodeQA (50 tasks)

Populates the 'Base LLM (Direct API)' column in Table 3 of the paper.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from openai import OpenAI

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.eval.codeqa import CodeQATask, load_tasks as load_codeqa_tasks, score_answer as score_codeqa_answer
from research.eval.oolong_pairs import (
    OolongPairsTask,
    load_pairs_tasks,
    parse_predicted_pairs,
    score_pairs,
)

# Azure Pricing for gpt-5.6-luna
RATES = {
    "short_input": 0.20 / 1e6,
    "short_output": 1.20 / 1e6,
}


def build_direct_prompt(benchmark: str, task: Any) -> str:
    """Builds a pure direct evaluation prompt combining context and question."""
    if benchmark == "oolong_pairs":
        prompt = (
            f"Below is a long context dataset followed by an aggregation query.\n\n"
            f"--- BEGIN CONTEXT ---\n{task.context}\n--- END CONTEXT ---\n\n"
            f"Query:\n{task.root_prompt}\n\n"
            f"Instructions:\n"
            f"Perform the analysis and list all matching pairs of user IDs directly.\n"
            f"Output only the final answer formatted as pairs of user IDs (lower ID first), one pair per line."
        )
    else:  # codeqa
        prompt = (
            f"Below is a code repository context followed by a multiple-choice question.\n\n"
            f"--- BEGIN REPOSITORY CONTEXT ---\n{task.context}\n--- END REPOSITORY CONTEXT ---\n\n"
            f"{task.prompt}\n\n"
            f"Instructions:\n"
            f"Based on the code above, answer the question directly. Conclude your response with your final choice in the format: FINAL(X) where X is the index of the correct option (e.g. 0, 1, 2, or 3)."
        )
    return prompt


def main():
    parser = argparse.ArgumentParser(description="Direct Base LLM Evaluator for Informed Recursion Paper")
    parser.add_argument("--benchmark", choices=["oolong_pairs", "codeqa"], required=True)
    parser.add_argument("--model", default="gpt-5.6-luna")
    parser.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL", ""))
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", ""))
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--task-indices", type=str, default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    default_out = f"results/luna_eval/{args.benchmark}_base_llm"
    out_dir = Path(args.output_dir or default_out)
    out_dir.mkdir(parents=True, exist_ok=True)

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)

    # Load tasks
    if args.benchmark == "oolong_pairs":
        data_file = REPO_ROOT / "oolong_64k_context_0.json"
        tasks = load_pairs_tasks(data_file)
        if args.task_indices:
            t_ids = {int(x.strip()) for x in args.task_indices.split(",") if x.strip()}
            tasks = [t for t in tasks if t.task_id in t_ids]
    else:
        tasks = load_codeqa_tasks(seed=42)
        if args.task_indices:
            t_ids = {x.strip() for x in args.task_indices.split(",") if x.strip()}
            tasks = [t for idx, t in enumerate(tasks, 1) if str(idx) in t_ids or t.task_id in t_ids]

    if args.max_tasks:
        tasks = tasks[:args.max_tasks]

    print("=" * 80)
    print(f"DIRECT BASE LLM EVALUATION (Zero-Shot CoT, NO REPL, NO SUBCALLS)")
    print(f"Benchmark: {args.benchmark.upper()} | Model: {args.model} | Tasks: {len(tasks)}")
    print(f"Output: {out_dir}")
    print("=" * 80)

    summary_file = out_dir / "task_results.jsonl"
    completed_task_ids = set()
    if summary_file.exists():
        with open(summary_file, "r", encoding="utf-8") as f:
            for l in f:
                if l.strip():
                    try:
                        completed_task_ids.add(str(json.loads(l).get("task_id")))
                    except Exception:
                        pass

    results = []
    max_retries = 5

    for t_idx, task in enumerate(tasks, 1):
        tid = str(getattr(task, "task_id", getattr(task, "id", f"task_{t_idx}")))
        if tid in completed_task_ids:
            print(f"[{t_idx}/{len(tasks)}] Task {tid} already evaluated. Skipping.")
            continue

        print(f"[{t_idx}/{len(tasks)}] Running Task {tid} directly (1-by-1)...")
        prompt = build_direct_prompt(args.benchmark, task)

        response_text = ""
        in_tok = 0
        out_tok = 0
        start_t = time.perf_counter()

        for attempt in range(1, max_retries + 1):
            try:
                resp = client.chat.completions.create(
                    model=args.model,
                    messages=[
                        {"role": "system", "content": "You are a precise, logical reasoning assistant. Answer the user prompt directly."},
                        {"role": "user", "content": prompt},
                    ],
                )
                response_text = resp.choices[0].message.content or ""
                if resp.usage:
                    in_tok = resp.usage.prompt_tokens
                    out_tok = resp.usage.completion_tokens
                else:
                    in_tok = int(len(prompt) / 3.8)
                    out_tok = int(len(response_text) / 3.8)
                if response_text.strip():
                    break
                else:
                    print(f"  [Attempt {attempt}] Empty response received. Retrying...")
                    time.sleep(3 * attempt)
            except Exception as e:
                print(f"  [Attempt {attempt}] Socket/API error: {e}. Retrying in {5 * attempt}s...")
                time.sleep(5 * attempt)

        duration = time.perf_counter() - start_t
        cost = in_tok * RATES["short_input"] + out_tok * RATES["short_output"]

        # Score answer
        if args.benchmark == "oolong_pairs":
            pred_pairs = parse_predicted_pairs(response_text)
            scores = score_pairs(pred_pairs, task.gold_pairs)
            bench_score = scores["f1"]
            print(f"  Task {tid} | F1: {bench_score:.4f} (P: {scores['precision']:.4f}, R: {scores['recall']:.4f}) | Cost: ${cost:.4f} | Time: {duration:.1f}s")
        else:
            bench_score = score_codeqa_answer(task, response_text)
            is_correct = bool(bench_score > 0.0)
            print(f"  Task {tid} | Correct: {is_correct} | Score: {bench_score:.4f} | Cost: ${cost:.4f} | Time: {duration:.1f}s")

        rec = {
            "task_id": tid,
            "benchmark": args.benchmark,
            "model": args.model,
            "score": float(bench_score),
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": in_tok + out_tok,
            "cost_usd": float(cost),
            "execution_time_s": duration,
            "raw_response": response_text[:500],
        }
        results.append(rec)

        with open(summary_file, "a", encoding="utf-8") as fp:
            fp.write(json.dumps(rec) + "\n")

    # Final summary
    if summary_file.exists():
        all_recs = []
        with open(summary_file, "r", encoding="utf-8") as fp:
            for l in fp:
                if l.strip():
                    all_recs.append(json.loads(l))

        scores = [r["score"] for r in all_recs]
        costs = [r["cost_usd"] for r in all_recs]
        import numpy as np
        print("\n" + "=" * 80)
        print(f"DIRECT BASE LLM EVALUATION COMPLETED ({len(all_recs)} tasks)")
        print(f"Mean Score: {np.mean(scores)*100:.2f}%")
        print(f"Total Cost: ${sum(costs):.4f} USD (Rs {sum(costs)*83.5:.2f} INR)")
        print(f"Mean Cost:  ${np.mean(costs):.4f} +/- ${np.std(costs):.4f} USD")
        print("=" * 80)

        with open(out_dir / "summary.json", "w", encoding="utf-8") as fp:
            json.dump({
                "benchmark": args.benchmark,
                "model": args.model,
                "total_tasks": len(all_recs),
                "mean_score": float(np.mean(scores)),
                "total_cost_usd": float(sum(costs)),
                "mean_cost_usd": float(np.mean(costs)),
                "std_cost_usd": float(np.std(costs)),
            }, fp, indent=2)


if __name__ == "__main__":
    main()

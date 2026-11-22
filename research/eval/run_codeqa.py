#!/usr/bin/env python3
"""Run evaluation on LongBench-v2 CodeQA across Depth-0, Depth-1, and Depth-2.

Paper-aligned evaluation reproducing the RLM benchmark on CodeQA
with depth-wise prompting, and tool gating.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.eval.codeqa import CodeQATask, load_tasks, score_answer
from rlm.core.rlm import RLM
from rlm.logger.rlm_logger import RLMLogger
from rlm.utils.prompts import (
    PAPER_RLM_DEPTH0_PROMPT,
    PAPER_RLM_DEPTH1_PROMPT,
    PAPER_RLM_DEPTH2_PROMPT,
)

DEFAULT_VERTEX_MODEL = "google/gemini-3.8-flash"
DEFAULT_VERTEX_PROJECT_ID = os.getenv("VERTEX_PROJECT_ID", "YOUR_GCP_PROJECT_ID")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate RLM on LongBench-v2 CodeQA.")
    parser.add_argument("--max-depth", type=int, default=1, choices=(0, 1, 2), help="Recursion depth.")
    parser.add_argument("--max-iterations", type=int, default=40, help="Maximum REPL iterations (default: 40).")
    parser.add_argument("--num-examples", type=int, default=None, help="Number of examples (default: all).")
    parser.add_argument("--model", default=DEFAULT_VERTEX_MODEL, help="Model name.")
    parser.add_argument("--project-id", default=DEFAULT_VERTEX_PROJECT_ID, help="GCP project ID.")
    parser.add_argument("--thinking-level", default="medium", choices=("low", "medium", "high"), help="Thinking level.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--start-idx", type=int, default=1, help="1-based start task index.")
    parser.add_argument("--end-idx", type=int, default=None, help="1-based end task index (inclusive).")
    parser.add_argument("--worker-id", default=None, help="Optional worker ID for disjoint parallel sharding.")
    parser.add_argument("--output-dir", default=None, help="Output directory.")
    parser.add_argument("--verbose", action="store_true", help="Verbose RLM output.")
    return parser.parse_args()


def select_system_prompt(max_depth: int) -> str:
    if max_depth == 0:
        return PAPER_RLM_DEPTH0_PROMPT
    elif max_depth == 1:
        return PAPER_RLM_DEPTH1_PROMPT
    else:
        return PAPER_RLM_DEPTH2_PROMPT


def calculate_cost(input_tokens: int, output_tokens: int, thought_tokens: int = 0) -> float:
    inp_price = 0.15 / 1_000_000 if input_tokens > 128_000 else 0.075 / 1_000_000
    out_price = 0.60 / 1_000_000
    return (input_tokens * inp_price) + ((output_tokens + thought_tokens) * out_price)


def main() -> None:
    args = parse_args()
    timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    
    if args.output_dir:
        run_dir = Path(args.output_dir)
    else:
        run_dir = REPO_ROOT / "results" / "codeqa" / f"depth-{args.max_depth}"
        
    run_dir.mkdir(parents=True, exist_ok=True)
    trajectories_dir = run_dir / "trajectories"
    trajectories_dir.mkdir(parents=True, exist_ok=True)
    
    all_tasks = load_tasks(num_examples=args.num_examples, seed=args.seed)
    if args.start_idx or args.end_idx:
        s = (args.start_idx - 1) if args.start_idx else 0
        e = args.end_idx if args.end_idx else len(all_tasks)
        tasks = all_tasks[s:e]
    else:
        tasks = all_tasks

    print("=" * 90)
    print(f"STARTING LONGBENCH-V2 CODEQA RUN: Depth-{args.max_depth} (Worker: {args.worker_id or 'single'})")
    print(f"Tasks Assigned: {len(tasks)} (range {args.start_idx}..{args.end_idx or len(all_tasks)}) | Model: {args.model}")
    print(f"Project ID: {args.project_id}")
    print(f"Output Directory: {run_dir}")
    print("=" * 90)

    system_prompt = select_system_prompt(args.max_depth)
    if args.worker_id:
        results_path = run_dir / f"task_results_w{args.worker_id}.jsonl"
    else:
        results_path = run_dir / "task_results.jsonl"
    
    # Check already completed tasks for resumption across all task_results files
    completed_ids = set()
    for rf in run_dir.glob("task_results*.jsonl"):
        with open(rf, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        rec = json.loads(line)
                        completed_ids.add(str(rec.get("task_id")))
                    except Exception:
                        pass

    scores = []
    costs = []
    times = []
    start_all = time.time()

    for idx, task in enumerate(tasks, 1):
        if str(task.task_id) in completed_ids:
            print(f"[{idx}/{len(tasks)}] Task {task.task_id} already completed, skipping.")
            continue

        print(f"\n[{idx}/{len(tasks)}] Task ID: {task.task_id} (Context: {len(task.context):,} chars)", flush=True)
        t0 = time.time()
        
        backend_kwargs = {
            "model_name": args.model,
            "project_id": args.project_id,
            "location": "global",
            "thinking_level": args.thinking_level,
            "malformed_retries": 2,
            "malformed_retry_delay": 0.5,
        }
        
        sub_backend_kwargs = {
            "model_name": args.model,
            "project_id": args.project_id,
            "location": "global",
            "thinking_level": "low" if args.thinking_level == "medium" else args.thinking_level,
            "malformed_retries": 2,
            "malformed_retry_delay": 0.5,
        }

        task_logger = RLMLogger(log_dir=trajectories_dir)

        rlm = RLM(
            backend="vertex",
            backend_kwargs=backend_kwargs,
            other_backends=["vertex"],
            other_backend_kwargs=[sub_backend_kwargs],
            max_depth=args.max_depth,
            max_iterations=args.max_iterations,
            custom_system_prompt=system_prompt,
            orchestrator=False,
            paper_mode=True,
            logger=task_logger,
            verbose=args.verbose,
        )

        pred_answer = ""
        score = 0.0
        cost = 0.0
        tokens_info = {}

        for attempt in range(3):
            try:
                completion = rlm.completion(
                    task.context,
                    root_prompt=task.prompt,
                )
                pred_answer = str(completion.response or "")
                score = score_answer(task, pred_answer)
                
                # Compute token usage and cost
                if completion.usage_summary:
                    u = completion.usage_summary
                    inp = getattr(u, "total_input_tokens", 0)
                    out = getattr(u, "total_output_tokens", 0)
                    th = getattr(u, "total_thought_tokens", 0)
                    cost = getattr(u, "total_cost", calculate_cost(inp, out, th))
                    tokens_info = {
                        "input_tokens": inp,
                        "output_tokens": out,
                        "thought_tokens": th,
                    }
                break
            except Exception as exc:
                err_msg = str(exc)
                if ("429" in err_msg or "Resource exhausted" in err_msg or "Connection" in err_msg) and attempt < 2:
                    wait_s = 35 * (attempt + 1)
                    print(f"  [Attempt {attempt+1}/3 failed: {err_msg[:80]}...] Backing off {wait_s}s before retry...", flush=True)
                    time.sleep(wait_s)
                    continue
                print(f"  Execution error on task {task.task_id}: {exc}", flush=True)
                break

        elapsed = time.time() - t0
        scores.append(score)
        costs.append(cost)
        times.append(elapsed)

        res_tag = "CORRECT [PASS]" if score == 1.0 else "INCORRECT [FAIL]"
        print(f"   -> Result: {res_tag} | Pred: '{pred_answer[:50]}' | Gold: '{task.gold_index}' ({task.gold_letter})", flush=True)
        print(f"   -> Time: {elapsed:.1f}s | Cost: ${cost:.4f}", flush=True)

        record = {
            "task_id": task.task_id,
            "score": score,
            "is_correct": score == 1.0,
            "pred_answer": pred_answer,
            "gold_index": task.gold_index,
            "gold_letter": task.gold_letter,
            "question": task.question,
            "choices": task.choices,
            "total_cost_usd": cost,
            "execution_time_s": elapsed,
            "tokens": tokens_info,
            "context_length_chars": len(task.context),
        }

        with open(results_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    total_time = time.time() - start_all
    avg_score = sum(scores) / len(scores) if scores else 0.0
    tot_cost = sum(costs)

    summary = {
        "run_id": f"codeqa_d{args.max_depth}",
        "max_depth": args.max_depth,
        "total_tasks": len(scores),
        "mean_score": avg_score,
        "total_cost_usd": tot_cost,
        "total_time_seconds": total_time,
    }
    with open(run_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 90)
    print(f"CODEQA RUN COMPLETED: Depth-{args.max_depth}")
    print(f"Accuracy: {avg_score:.2%} ({sum(scores):.0f}/{len(scores)}) | Cost: ${tot_cost:.2f} | Time: {total_time:.1f}s")
    print("=" * 90)


if __name__ == "__main__":
    main()

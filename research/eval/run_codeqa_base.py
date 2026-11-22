#!/usr/bin/env python3
"""Run direct Base Model evaluation on LongBench-v2 CodeQA (Zero-Shot CoT without RLM/REPL)."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from openai import OpenAI
import google.auth
import google.auth.transport.requests

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.eval.codeqa import CodeQATask, load_tasks, score_answer

DEFAULT_VERTEX_MODEL = "google/gemini-3.8-flash"
DEFAULT_VERTEX_PROJECT_ID = "YOUR_GCP_PROJECT_ID"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate direct Base Model on LongBench-v2 CodeQA.")
    parser.add_argument("--num-examples", type=int, default=None, help="Number of examples.")
    parser.add_argument("--model", default=DEFAULT_VERTEX_MODEL, help="Model name.")
    parser.add_argument("--project-id", default=DEFAULT_VERTEX_PROJECT_ID, help="GCP project ID.")
    parser.add_argument("--thinking-level", default="medium", choices=("low", "medium", "high"), help="Thinking level.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def calculate_cost(input_tokens: int, output_tokens: int) -> float:
    inp_price = 0.15 / 1_000_000 if input_tokens > 128_000 else 0.075 / 1_000_000
    out_price = 0.60 / 1_000_000
    return (input_tokens * inp_price) + (output_tokens * out_price)


def main() -> None:
    args = parse_args()
    run_dir = REPO_ROOT / "results" / "codeqa" / "baseline"
    run_dir.mkdir(parents=True, exist_ok=True)
    
    tasks = load_tasks(num_examples=args.num_examples, seed=args.seed)
    print("=" * 90)
    print("STARTING DIRECT BASE MODEL RUN ON LONGBENCH-V2 CODEQA")
    print(f"Tasks: {len(tasks)} | Model: {args.model}")
    print(f"Output Directory: {run_dir}")
    print("=" * 90)

    credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    req = google.auth.transport.requests.Request()
    credentials.refresh(req)

    client = OpenAI(
        base_url=f"https://aiplatform.googleapis.com/v1/projects/{args.project_id}/locations/global/endpoints/openapi",
        api_key=credentials.token,
    )

    results_path = run_dir / "task_results.jsonl"
    completed_ids = set()
    if results_path.exists():
        with open(results_path, "r", encoding="utf-8") as f:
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

        if credentials.expired or (credentials.expiry and credentials.expiry.timestamp() - time.time() < 300):
            credentials.refresh(req)
            client.api_key = credentials.token

        pred_text = ""
        cost = 0.0
        score = 0.0
        try:
            full_user_content = f"{task.context}\n\n{task.prompt}"
            resp = client.chat.completions.create(
                model=args.model,
                messages=[
                    {"role": "user", "content": full_user_content},
                ],
                temperature=0.0,
                extra_body={"thinking": {"type": "enabled" if args.thinking_level != "low" else "disabled"}},
            )
            pred_text = resp.choices[0].message.content or ""
            usage = resp.usage
            inp = usage.prompt_tokens if usage else 0
            out = usage.completion_tokens if usage else 0
            cost = calculate_cost(inp, out)
            score = score_answer(task, pred_text)
        except Exception as exc:
            print(f"  Error on task {task.task_id}: {exc}", flush=True)

        elapsed = time.time() - t0
        scores.append(score)
        costs.append(cost)
        times.append(elapsed)

        res_tag = "CORRECT [PASS]" if score == 1.0 else "INCORRECT [FAIL]"
        print(f"   -> Result: {res_tag} | Pred: '{pred_text[:50]}' | Gold: '{task.gold_index}' ({task.gold_letter})", flush=True)
        print(f"   -> Time: {elapsed:.1f}s | Cost: ${cost:.4f}", flush=True)

        rec = {
            "task_id": task.task_id,
            "score": score,
            "is_correct": score == 1.0,
            "pred_answer": pred_text,
            "gold_index": task.gold_index,
            "gold_letter": task.gold_letter,
            "question": task.question,
            "choices": task.choices,
            "total_cost_usd": cost,
            "execution_time_s": elapsed,
            "context_length_chars": len(task.context),
        }
        with open(results_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    total_time = time.time() - start_all
    avg_score = sum(scores) / len(scores) if scores else 0.0
    tot_cost = sum(costs)

    summary = {
        "run_id": "codeqa_base_model",
        "type": "base_model",
        "total_tasks": len(scores),
        "mean_score": avg_score,
        "total_cost_usd": tot_cost,
        "total_time_seconds": total_time,
    }
    with open(run_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 90)
    print(f"BASE MODEL CODEQA COMPLETED | Accuracy: {avg_score:.2%} ({sum(scores):.0f}/{len(scores)})")
    print("=" * 90)


if __name__ == "__main__":
    main()

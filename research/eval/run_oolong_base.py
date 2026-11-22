#!/usr/bin/env python3
"""Run direct Base Model evaluation on OOLONG trec_coarse at 131k (Zero-Shot CoT without RLM/REPL).

Evaluates the vanilla LLM baseline directly on the 50 OOLONG tasks at 131,072 context length.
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

from openai import OpenAI
import google.auth
import google.auth.transport.requests

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.eval.oolong import PAPER_CONTEXT_LEN, PAPER_DATASET_NAME, load_tasks, score_answer

DEFAULT_VERTEX_MODEL = "google/gemini-3.8-flash"
DEFAULT_VERTEX_PROJECT_ID = "YOUR_GCP_PROJECT_ID"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate direct Base Model on OOLONG trec_coarse.")
    parser.add_argument("--dataset-name", default="trec_coarse", help="Dataset name.")
    parser.add_argument("--context-len", type=int, default=131072, help="Context length.")
    parser.add_argument("--num-examples", type=int, default=50, help="Number of examples.")
    parser.add_argument("--model", default=DEFAULT_VERTEX_MODEL, help="Model name.")
    parser.add_argument("--project-id", default=DEFAULT_VERTEX_PROJECT_ID, help="GCP project ID.")
    parser.add_argument("--thinking-level", default="medium", choices=("low", "medium", "high"), help="Thinking level.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = REPO_ROOT / "results" / "oolong" / "baseline"
    run_dir.mkdir(parents=True, exist_ok=True)
    
    tasks = load_tasks(
        dataset_name=args.dataset_name,
        context_len=args.context_len,
        num_examples=args.num_examples,
        seed=args.seed,
    )
    print("=" * 90)
    print(f"STARTING DIRECT BASE MODEL RUN ON OOLONG ({args.dataset_name} @ {args.context_len})")
    print(f"Run ID: {run_id}")
    print(f"Tasks: {len(tasks)} | Model: {args.model}")
    print("=" * 90)
    
    credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    req = google.auth.transport.requests.Request()
    credentials.refresh(req)
    
    client = OpenAI(
        base_url=f"https://aiplatform.googleapis.com/v1/projects/{args.project_id}/locations/global/endpoints/openapi",
        api_key=credentials.token,
    )
    
    results_path = run_dir / "task_results.jsonl"
    scores = []
    start_all = time.time()
    
    for idx, task in enumerate(tasks, 1):
        print(f"\n[{idx}/{len(tasks)}] Task: {task.source_id}")
        t0 = time.time()
        
        # Refresh token if needed
        if credentials.expired or (credentials.expiry and credentials.expiry.timestamp() - time.time() < 300):
            credentials.refresh(req)
            client.api_key = credentials.token
            
        pred_text = ""
        cost = 0.0
        score = 0.0
        try:
            prompt = f"{task.context}\n\n{task.question}"
            resp = client.chat.completions.create(
                model=args.model,
                messages=[
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                extra_body={"thinking": {"type": "enabled" if args.thinking_level != "low" else "disabled"}},
            )
            pred_text = resp.choices[0].message.content or ""
            
            usage = resp.usage
            inp = usage.prompt_tokens if usage else 0
            out = usage.completion_tokens if usage else 0
            cost = (inp * (0.15 / 1e6 if inp > 128000 else 0.075 / 1e6)) + (out * 0.60 / 1e6)
            
            score = score_answer(task, pred_text)
        except Exception as exc:
            print(f"  Error: {exc}")
            
        elapsed = time.time() - t0
        scores.append(score)
        print(f"   -> Score: {score:.2f} | Time: {elapsed:.1f}s | Cost: ${cost:.4f}")
        
        rec = {
            "task_id": task.source_id,
            "score": score,
            "answer": pred_text[:1000],
            "gold": task.answer,
            "total_cost_usd": cost,
            "execution_time_s": elapsed,
        }
        with open(results_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            
    total_time = time.time() - start_all
    avg_score = sum(scores) / len(scores) if scores else 0.0
    
    summary = {
        "run_id": run_id,
        "type": "base_model",
        "dataset_name": args.dataset_name,
        "context_len": args.context_len,
        "total_tasks": len(tasks),
        "mean_score": avg_score,
        "total_time_seconds": total_time,
    }
    with open(run_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        
    print("\n" + "=" * 90)
    print(f"BASE MODEL OOLONG COMPLETED | Mean Score: {avg_score:.2%}")
    print("=" * 90)


if __name__ == "__main__":
    main()

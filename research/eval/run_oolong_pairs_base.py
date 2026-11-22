#!/usr/bin/env python3
"""Run direct Base Model evaluation on OOLONG-Pairs (Zero-Shot CoT without RLM/REPL).

Evaluates the vanilla frontier LLM baseline directly on the 20 OOLONG-Pairs quadratic aggregation tasks
at 64K context (oolong_64k_context_0.json).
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

from research.eval.oolong_pairs import (
    OolongPairsTask,
    load_pairs_tasks,
    parse_predicted_pairs,
    score_pairs,
)

DEFAULT_VERTEX_MODEL = "google/gemini-3.8-flash"
DEFAULT_VERTEX_PROJECT_ID = "YOUR_GCP_PROJECT_ID"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate direct Base Model on OOLONG-Pairs.")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=Path("oolong_64k_context_0.json"),
        help="Path to OOLONG-Pairs dataset JSON.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "results" / "oolong" / "pairs" / "base_pairs_64k",
        help="Directory to save evaluation results.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_VERTEX_MODEL,
        help="Vertex model name.",
    )
    parser.add_argument(
        "--project-id",
        default=DEFAULT_VERTEX_PROJECT_ID,
        help="GCP project ID.",
    )
    parser.add_argument(
        "--task-indices",
        type=int,
        nargs="+",
        default=None,
        help="Specific task IDs to run (1-20).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=8192,
        help="Max generation tokens.",
    )
    return parser.parse_args()


def calculate_cost(input_tokens: int, output_tokens: int, thought_tokens: int = 0) -> float:
    inp_price = 0.15 / 1_000_000 if input_tokens > 128_000 else 0.075 / 1_000_000
    out_price = 0.60 / 1_000_000
    return (input_tokens * inp_price) + ((output_tokens + thought_tokens) * out_price)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tasks = load_pairs_tasks(data_path=args.data_path, task_indices=args.task_indices)
    print("=" * 90)
    print(f"STARTING DIRECT BASE MODEL RUN ON OOLONG-PAIRS (64K)")
    print(f"Data Path: {args.data_path}")
    print(f"Tasks: {len(tasks)} | Model: {args.model} | Project: {args.project_id}")
    print(f"Output Directory: {args.output_dir}")
    print("=" * 90, flush=True)

    credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    req = google.auth.transport.requests.Request()
    credentials.refresh(req)

    client = OpenAI(
        base_url=f"https://aiplatform.googleapis.com/v1/projects/{args.project_id}/locations/global/endpoints/openapi",
        api_key=credentials.token,
    )

    results_path = args.output_dir / "task_results.jsonl"
    completed_ids = set()
    existing_results = []
    if results_path.exists():
        with open(results_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        rec = json.loads(line)
                        completed_ids.add(rec.get("task_id"))
                        existing_results.append(rec)
                    except Exception:
                        pass

    all_results = list(existing_results)
    start_all = time.time()

    for idx, task in enumerate(tasks, 1):
        if task.task_id in completed_ids:
            print(f"[{idx}/{len(tasks)}] Task {task.task_id} ({task.title}) already completed, skipping.", flush=True)
            continue

        print(f"\n[{idx}/{len(tasks)}] Task {task.task_id}: {task.title}", flush=True)
        print(f"   Context Length: {len(task.context):,} chars | Gold Pairs: {len(task.gold_pairs):,}", flush=True)

        # Refresh token periodically
        if credentials.expired or (credentials.expiry and credentials.expiry.timestamp() - time.time() < 300):
            credentials.refresh(req)
            client.api_key = credentials.token

        t0 = time.time()
        pred_text = ""
        prompt = f"{task.context}\n\n{task.root_prompt}"
        cost = 0.0
        inp_tokens = 0
        out_tokens = 0
        thought_tokens = 0
        pred_pairs: set[tuple[str, str]] = set()
        scores = {"precision": 0.0, "recall": 0.0, "f1": 0.0, "true_positives": 0.0, "pred_count": 0.0, "gold_count": float(len(task.gold_pairs))}
        error_msg = None

        try:
            resp = client.chat.completions.create(
                model=args.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=args.max_tokens,
            )
            pred_text = resp.choices[0].message.content or ""
            usage = resp.usage
            if usage:
                inp_tokens = usage.prompt_tokens or 0
                out_tokens = usage.completion_tokens or 0
                details = getattr(usage, "completion_tokens_details", None)
                if details:
                    thought_tokens = getattr(details, "reasoning_tokens", 0) or 0
            cost = calculate_cost(inp_tokens, out_tokens, thought_tokens)
            pred_pairs = parse_predicted_pairs(pred_text)
            scores = score_pairs(pred_pairs, task.gold_pairs)
        except Exception as exc:
            error_msg = str(exc)
            print(f"   Error on Task {task.task_id}: {exc}", flush=True)

        tp_count = float(scores.get("true_positives", len(pred_pairs.intersection(task.gold_pairs))))
        f1_score = float(scores.get("f1", 0.0))
        precision_score = float(scores.get("precision", 0.0))
        recall_score = float(scores.get("recall", 0.0))
        pred_cnt = float(scores.get("pred_count", len(pred_pairs)))
        gold_cnt = float(scores.get("gold_count", len(task.gold_pairs)))

        elapsed = time.time() - t0
        print(f"   -> Elapsed: {elapsed:.1f}s | Pred Pairs: {len(pred_pairs)} | TP: {tp_count:.0f} | Gold: {len(task.gold_pairs)}")
        print(f"   -> Precision: {precision_score:.4f} | Recall: {recall_score:.4f} | F1: {f1_score:.4f} ({f1_score*100:.2f}%)")
        print(f"   -> Tokens: {inp_tokens:,} in / {out_tokens:,} out / {thought_tokens:,} thoughts | Cost: ${cost:.4f}", flush=True)

        rec = {
            "task_id": task.task_id,
            "title": task.title,
            "status": "completed" if error_msg is None else "error",
            "error": error_msg,
            "f1": f1_score,
            "precision": precision_score,
            "recall": recall_score,
            "true_positives": tp_count,
            "pred_count": pred_cnt,
            "gold_count": gold_cnt,
            "execution_time_s": elapsed,
            "input_tokens": inp_tokens,
            "output_tokens": out_tokens,
            "thought_tokens": thought_tokens,
            "cost_usd": cost,
            "raw_answer_preview": pred_text[:500],
            "raw_answer": pred_text,
        }

        with open(results_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        all_results.append(rec)

    # Compute overall summary
    total_time = time.time() - start_all
    valid_results = [r for r in all_results if r.get("status") == "completed"]
    mean_f1 = sum(r.get("f1", 0.0) for r in valid_results) / len(valid_results) if valid_results else 0.0
    mean_precision = sum(r.get("precision", 0.0) for r in valid_results) / len(valid_results) if valid_results else 0.0
    mean_recall = sum(r.get("recall", 0.0) for r in valid_results) / len(valid_results) if valid_results else 0.0
    total_cost = sum(r.get("cost_usd", 0.0) for r in all_results)
    mean_latency = sum(r.get("execution_time_s", 0.0) for r in valid_results) / len(valid_results) if valid_results else 0.0

    summary = {
        "benchmark": "OOLONG-Pairs",
        "condition": "Direct Base Model (Zero-Shot CoT)",
        "context_window": 65536,
        "model": args.model,
        "total_tasks": len(all_results),
        "completed_tasks": len(valid_results),
        "mean_f1": mean_f1,
        "mean_f1_pct": round(mean_f1 * 100, 4),
        "mean_precision": mean_precision,
        "mean_recall": mean_recall,
        "total_cost_usd": total_cost,
        "mean_latency_s": mean_latency,
        "total_wall_time_s": total_time,
        "tasks": [
            {
                "task_id": r["task_id"],
                "f1": r.get("f1", 0.0),
                "precision": r.get("precision", 0.0),
                "recall": r.get("recall", 0.0),
                "cost_usd": r.get("cost_usd", 0.0),
                "execution_time_s": r.get("execution_time_s", 0.0),
            }
            for r in all_results
        ],
    }

    summary_file = args.output_dir / "summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 90)
    print(f"OOLONG-PAIRS 64K BASE MODEL RUN COMPLETED")
    print(f"Tasks: {len(valid_results)}/{len(tasks)} | Mean F1: {mean_f1:.4f} ({mean_f1*100:.2f}%)")
    print(f"Total Cost: ${total_cost:.4f} USD | Total Time: {total_time:.1f}s")
    print(f"Summary saved to: {summary_file}")
    print("=" * 90, flush=True)


if __name__ == "__main__":
    main()

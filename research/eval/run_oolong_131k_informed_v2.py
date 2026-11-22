#!/usr/bin/env python3
"""Run OOLONG 131K Informed Recursion (M1 Routing Depth-1 Boosted + M2 Verification).

M1: Enabled (none routed to Depth-1 instead of Depth-0)
M2: Enabled (targeted verification)
Supports --task-range for parallel execution across 3 shards.
"""

from __future__ import annotations

import os

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rlm import RLM
from rlm.logger import RLMLogger
from rlm.guardrails.m1_classifier import classify_task_rules
from rlm.utils.prompts import get_contract_prompt
from research.eval.oolong import load_tasks, score_answer

MODEL_NAME = "gpt-5.6-luna"
BASE_URL = os.getenv("OPENAI_BASE_URL")
API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_HARDENED_SUFFIX = """
Output-format constraint:
Respond with plain text only. In your responses, you may include executable Python code blocks wrapped in ```repl and ```.
Do not emit JSON or structured tool-call objects. The functions llm_query and rlm_query are available in the REPL.

Execution constraint:
The context dataset is already pre-loaded into the Python variable `context` in the REPL environment. Always run code in ```repl``` to inspect, search, and manipulate it.
""".strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-range", default=None, help="1-indexed task range, e.g. 1:17")
    parser.add_argument("--tag", default="informed_recursion_v2")
    args = parser.parse_args()

    out_dir = REPO_ROOT / "results" / "luna_eval" / f"oolong_131k_{args.tag}"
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

    all_tasks = load_tasks(dataset_name="trec_coarse", context_len=131072, num_examples=50, seed=42)
    if args.task_range:
        parts = [int(p.strip()) for p in args.task_range.split(":")]
        tasks = all_tasks[parts[0]-1:parts[1]]
        start_offset = parts[0]
    else:
        tasks = all_tasks
        start_offset = 1

    print("=" * 80)
    print(f"RUNNING OOLONG 131K INFORMED RECURSION (M1 Depth-1 Boosted + M2) (N={len(tasks)}/{len(all_tasks)})")
    print("M1 Enabled: True | M2 Enabled: True")
    print("=" * 80)

    scores = []
    costs = []

    for idx, t in enumerate(tasks, start_offset):
        tid = getattr(t, "source_id", getattr(t, "id", str(idx)))
        task_id = f"task_{idx:03d}_{tid}"

        if task_id in completed:
            print(f"[{idx}/{len(all_tasks)}] Task {task_id} already evaluated. Skipping.")
            continue

        print(f"[{idx}/{len(all_tasks)}] Evaluating Task {task_id} with Informed Recursion ...", flush=True)
        t0 = time.time()

        ctx_meta = {"context_type": "oolong_single_doc", "answer_type": t.answer_type}
        m1_cls = classify_task_rules(t.question, ctx_meta)
        depth = m1_cls.suggested_depth

        sys_prompt = get_contract_prompt(depth) + "\n\n" + OPENAI_HARDENED_SUFFIX

        task_log_dir = out_dir / f"task_{idx:03d}"
        task_log_dir.mkdir(parents=True, exist_ok=True)
        logger = RLMLogger(log_dir=str(task_log_dir), file_name=f"task_{idx:03d}.jsonl")

        b_kwargs = {
            "model_name": MODEL_NAME,
            "api_key": API_KEY,
            "base_url": BASE_URL,
            "sampling_args": {"reasoning_effort": "medium"},
            "timeout": 180.0,
            "max_retries": 5,
        }
        sub_kwargs = {
            "model_name": MODEL_NAME,
            "api_key": API_KEY,
            "base_url": BASE_URL,
            "sampling_args": {"reasoning_effort": "low"},
            "timeout": 180.0,
            "max_retries": 5,
        }

        rlm = RLM(
            backend="openai",
            backend_kwargs=b_kwargs,
            other_backends=["openai"],
            other_backend_kwargs=[sub_kwargs],
            environment="local",
            max_depth=depth,
            max_iterations=30,
            enable_m1=True,
            enable_m2=True,  # Informed Recursion: both M1 and M2 active
            m1_mode="rules",
            m1_m2_context_metadata=ctx_meta,
            paper_mode=True,
            custom_system_prompt=sys_prompt,
            logger=logger,
            verbose=False,
        )

        try:
            comp = rlm.completion(t.context, root_prompt=t.root_prompt)
            raw = comp.response or ""
            usage = getattr(comp, "usage_summary", None)
            tin = getattr(usage, "total_input_tokens", 0) if usage else 0
            tout = getattr(usage, "total_output_tokens", 0) if usage else 0
            cost = (tin * 0.20 + tout * 1.20) / 1e6
            m1_m2_meta = comp.metadata.get("m1_m2", {}) if comp.metadata else {}
        except Exception as e:
            raw = f"Error: {e}"
            tin, tout, cost = 0, 0, 0.0
            m1_m2_meta = {}

        score = score_answer(t, raw)
        scores.append(score)
        costs.append(cost)

        record = {
            "task_id": task_id,
            "source_id": tid,
            "score": score,
            "dynamic_depth": depth,
            "m1_category": m1_cls.category,
            "m2_fired": bool(m1_m2_meta.get("m2_fired", False)),
            "m2_changed_answer": bool(m1_m2_meta.get("m2_changed_answer", False)),
            "latency_s": time.time() - t0,
            "input_tokens": tin,
            "output_tokens": tout,
            "cost_usd": cost,
            "raw_response": raw[:200],
        }
        with open(res_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        print(f"  Task {task_id} -> Score={score:.2f} | Depth={depth} | M2-fired={record['m2_fired']} | Cost=${cost:.4f} | Time={time.time()-t0:.1f}s")

    if scores:
        import statistics
        mean_acc = sum(scores) / len(scores) * 100
        mean_cost = sum(costs) / len(costs)
        std_cost = statistics.stdev(costs) if len(costs) > 1 else 0.0
        print("=" * 80)
        print(f"SHARD COMPLETE: Accuracy={mean_acc:.2f}% | Avg Cost=${mean_cost:.4f} ± ${std_cost:.4f}")
        print("=" * 80)


if __name__ == "__main__":
    main()

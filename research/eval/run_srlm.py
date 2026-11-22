#!/usr/bin/env python3
"""Official SRLM Runner for Informed Recursion Paper (ICLR 2027).

Evaluates the Self-Reflective Language Model (SRLM; Alizadeh et al., 2026) baseline
using a cost-controlled K=5 candidate trajectory budget.

Variants:
  Variant A: SRLM (K=5, Recursive; Depth-1, REPL + llm_query + rlm_query)
  Variant B: SRLM (K=5, No Sub-call; Depth-0, REPL + llm_query, rlm_query disabled)

Target Suites:
  1. OOLONG-Pairs 64K (N=20 tasks: T01-T10 Existential, T11-T20 Hybrid)
  2. LongBench-v2 CodeQA (N=50 repository comprehension tasks)

Selection Mechanism:
  1. Self-consistency plurality filtering over candidate answers
  2. Step-level verbalized confidence aggregation in log-space: VC(p) = sum(log(nu_t / 100)) <= 0
  3. Reasoning trace length: Len(p) = sum(output_tokens_t)
  4. Joint selection score: s(p) = VC(p) * Len(p) <= 0
  5. Winning trajectory: p* = argmax_{p in S} s(p) (closest to 0)

Accounting:
  Total cost across ALL 5 candidate rollouts is billed to the task.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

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
from rlm.core.rlm import RLM
from rlm.logger.rlm_logger import RLMLogger
from rlm.utils.prompts import get_contract_prompt

# Azure Pricing for gpt-5.6-luna:
# Short context (<= 128k): $0.20 / 1M input, $1.20 / 1M output
# Long context (> 128k): $0.40 / 1M input, $1.80 / 1M output
RATES = {
    "short_input": 0.20 / 1e6,
    "short_output": 1.20 / 1e6,
    "long_input": 0.40 / 1e6,
    "long_output": 1.80 / 1e6,
}

SRLM_CONFIDENCE_PROMPT_INSTRUCTION = """
IMPORTANT: At the end of your response, you MUST include
your confidence in your answer using this exact JSON format
on a new line:
```json
{{"confidence": <number between 0.000 and 100.000
with up to 3 decimal points>}}
```
Be precise and nuanced in your confidence assessment.
""".strip()

OPENAI_HARDENED_SUFFIX = """
Output-format constraint:
Each turn, emit your analysis and code in exactly one fenced ```repl``` Python block. Then, immediately after the code block on a new line, you MUST append your confidence assessment in the required ```json``` format.

Execution constraint:
The context dataset is already pre-loaded into the Python variable `context` in the REPL environment. It is not passed directly in chat text. Always run code in ```repl``` to inspect and manipulate it; do not claim the data is missing or inaccessible.
""".strip()


def extract_step_confidence(text: str) -> Optional[float]:
    """Extract verbalized confidence score from a generation step."""
    if not text:
        return None
    # Pattern 1: fenced json ```json ... {"confidence": 95.5} ... ```
    m = re.search(r'```(?:json)?\s*\{[^}]*"confidence"\s*:\s*([0-9.]+)[^}]*\}\s*```', text, re.IGNORECASE | re.DOTALL)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass
    # Pattern 2: bare json {"confidence": 95.5}
    m = re.search(r'\{\s*"confidence"\s*:\s*([0-9.]+)\s*\}', text, re.IGNORECASE)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass
    return None


def calculate_verbalized_confidence(confidences: List[float]) -> float:
    """Calculate aggregated verbalized confidence: VC(p) = sum(log(nu_t / 100)) <= 0."""
    if not confidences:
        return -0.01  # Near-zero small log penalty
    total_log = 0.0
    for c in confidences:
        # Clip to (0, 100]
        val = max(0.001, min(100.0, c))
        total_log += math.log(val / 100.0)
    return total_log


def calculate_srlm_selection_score(vc_score: float, trace_length: int) -> float:
    """Joint SRLM selection score: s(p) = VC(p) * Len(p) <= 0.
    
    Higher score (closer to 0) indicates a better trajectory.
    """
    length = max(1, trace_length)
    return vc_score * length


def evaluate_candidate_trajectory(
    task: Any,
    benchmark: str,
    trajectory_idx: int,
    variant: str,
    k: int,
    task_dir: Path,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    """Runs a single candidate rollout and records all per-trajectory metadata."""
    depth = 1 if variant == "recursive" else 0
    sys_prompt = get_contract_prompt(depth)
    sys_prompt += "\n\n" + OPENAI_HARDENED_SUFFIX + "\n\n" + SRLM_CONFIDENCE_PROMPT_INSTRUCTION

    traj_log_file = task_dir / f"traj_{trajectory_idx:02d}.jsonl"
    logger = RLMLogger(log_dir=str(task_dir), file_name=traj_log_file.name)

    b_kwargs = {
        "model_name": args.model,
        "api_key": args.api_key,
        "base_url": args.base_url,
        "sampling_args": {"reasoning_effort": "medium"},
    }
    sub_kwargs = {
        "model_name": args.model,
        "api_key": args.api_key,
        "base_url": args.base_url,
        "sampling_args": {"reasoning_effort": "low"},
    }

    rlm = RLM(
        backend="openai",
        backend_kwargs=b_kwargs,
        other_backends=["openai"],
        other_backend_kwargs=[sub_kwargs],
        environment="local",
        max_depth=depth,
        max_iterations=args.max_iterations,
        enable_m1=False,
        enable_m2=False,
        enable_m1_m2=False,
        paper_mode=True,
        custom_system_prompt=sys_prompt,
        logger=logger,
        verbose=False,
    )

    context = task.context
    root_prompt = getattr(task, "root_prompt", getattr(task, "prompt", getattr(task, "question", "")))

    max_retries = 5
    raw_response = ""
    start_t = time.perf_counter()

    for attempt in range(1, max_retries + 1):
        if attempt > 1:
            print(f"    [Traj {trajectory_idx} Attempt {attempt}/{max_retries}] Re-attempting rollout due to prior failure...")
            traj_log_file = task_dir / f"traj_{trajectory_idx:02d}_retry_{attempt}.jsonl"
            logger = RLMLogger(log_dir=str(task_dir), file_name=traj_log_file.name)
            rlm = RLM(
                backend="openai",
                backend_kwargs=b_kwargs,
                other_backends=["openai"],
                other_backend_kwargs=[sub_kwargs],
                environment="local",
                max_depth=depth,
                max_iterations=args.max_iterations,
                enable_m1=False,
                enable_m2=False,
                enable_m1_m2=False,
                paper_mode=True,
                custom_system_prompt=sys_prompt,
                logger=logger,
                verbose=False,
            )

        start_t = time.perf_counter()
        try:
            comp = rlm.completion(context, root_prompt=root_prompt)
            raw_response = comp.response.strip() if comp and comp.response else ""
            if raw_response:
                break
            else:
                print(f"    [Traj {trajectory_idx} Attempt {attempt}] Empty response received. Retrying with backoff...")
                time.sleep(3 * attempt)
        except Exception as e:
            print(f"    [Traj {trajectory_idx} Attempt {attempt}] Network/socket error: {e}. Retrying in {5 * attempt}s...")
            time.sleep(5 * attempt)

    duration = time.perf_counter() - start_t

    # Parse trajectory log for tokens, calls, and step-level confidences
    step_confidences: List[float] = []
    in_tok = 0
    out_tok = 0
    llm_calls = 0
    rlm_calls = 0
    matched_logs = sorted(list(task_dir.glob(f"traj_{trajectory_idx:02d}*.jsonl")), key=lambda p: p.stat().st_mtime)
    actual_log = matched_logs[-1] if matched_logs else traj_log_file

    if actual_log.exists():
        with open(actual_log, "r", encoding="utf-8", errors="ignore") as fp:
            for line in fp:
                if not line.strip():
                    continue
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                ev_type = ev.get("type")
                if ev_type == "iteration":
                    p_str = str(ev.get("prompt", ""))
                    r_str = str(ev.get("response", ""))
                    # Tokens approx 3.8 chars/tok for root prompt/response
                    in_tok += int(len(p_str) / 3.8)
                    out_tok += int(len(r_str) / 3.8)

                    # Extract subcall tokens and counts from REPL execution result
                    for cb in ev.get("code_blocks", []):
                        res = cb.get("result", {})
                        if isinstance(res, dict):
                            for call in res.get("rlm_calls", []):
                                if isinstance(call, dict):
                                    ctype = call.get("call_type", "rlm_query")
                                    if ctype == "llm_query":
                                        llm_calls += 1
                                    else:
                                        rlm_calls += 1
                                    u = call.get("usage_summary", {})
                                    in_tok += u.get("total_input_tokens", 0)
                                    out_tok += u.get("total_output_tokens", 0)

                    conf = extract_step_confidence(r_str)
                    if conf is not None:
                        step_confidences.append(conf)
                    else:
                        step_confidences.append(None)

    # Impute missing confidences using average of known steps or 90.0 fallback
    known_confs = [c for c in step_confidences if c is not None]
    avg_conf = float(np.mean(known_confs)) if known_confs else 90.0
    imputed_confs = [c if c is not None else avg_conf for c in step_confidences]
    if not imputed_confs:
        imputed_confs = [avg_conf]

    vc_score = calculate_verbalized_confidence(imputed_confs)
    trace_length = out_tok
    srlm_score = calculate_srlm_selection_score(vc_score, trace_length)

    # Cost calculation
    cost = in_tok * RATES["short_input"] + out_tok * RATES["short_output"]

    # Score and parse answer depending on benchmark
    if benchmark == "oolong_pairs":
        pred_pairs = parse_predicted_pairs(raw_response)
        eval_res = score_pairs(pred_pairs, task.gold_pairs)
        bench_score = eval_res["f1"]
        correctness = (bench_score >= 0.95)
        ans_repr = f"pairs_count={len(pred_pairs)}"
    else:  # codeqa
        bench_score = score_codeqa_answer(task, raw_response)
        correctness = bool(bench_score > 0.0)
        ans_repr = raw_response

    return {
        "benchmark": benchmark,
        "task_id": str(getattr(task, "task_id", getattr(task, "id", "unknown"))),
        "method": f"SRLM (K={k}, {variant})",
        "trajectory_id": trajectory_idx,
        "recursive_enabled": (depth > 0),
        "recursion_depth": depth,
        "K": k,
        "final_answer": raw_response,
        "normalized_answer": ans_repr,
        "correctness": correctness,
        "benchmark_score": float(bench_score),
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "total_tokens": in_tok + out_tok,
        "API_cost": float(cost),
        "reasoning_trace_length": trace_length,
        "confidence_per_step": imputed_confs,
        "aggregated_confidence": float(vc_score),
        "SRLM_selection_score": float(srlm_score),
        "number_of_llm_query_calls": llm_calls,
        "number_of_rlm_query_calls": rlm_calls,
        "execution_time_s": duration,
    }


def select_srlm_trajectory(candidates: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Performs SRLM multi-signal joint selection across K candidate rollouts.
    
    1. Plurality answer agreement filter
    2. Joint selection score s(p) = VC(p) * Len(p) ranking
    """
    answers = [c["normalized_answer"] for c in candidates]
    counts = Counter(answers)
    plurality_ans, plurality_count = counts.most_common(1)[0]

    # Filter to candidates agreeing with plurality
    consistent_candidates = [c for c in candidates if c["normalized_answer"] == plurality_ans]

    # Pick candidate with max s(p) (closest to 0)
    selected = max(consistent_candidates, key=lambda c: c["SRLM_selection_score"])

    # Aggregate search budget across ALL 5 candidates
    total_cost = sum(c["API_cost"] for c in candidates)
    total_in = sum(c["input_tokens"] for c in candidates)
    total_out = sum(c["output_tokens"] for c in candidates)
    total_tok = total_in + total_out

    task_summary = {
        "task_id": selected["task_id"],
        "benchmark": selected["benchmark"],
        "method": selected["method"],
        "plurality_answer": plurality_ans,
        "number_of_trajectories_agreeing_with_plurality": plurality_count,
        "selected_trajectory_id": selected["trajectory_id"],
        "selected_final_answer": selected["final_answer"],
        "final_task_score": selected["benchmark_score"],
        "is_correct": selected["correctness"],
        "total_cost_across_all_5": total_cost,
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "total_tokens": total_tok,
        "all_candidate_scores": [c["benchmark_score"] for c in candidates],
        "all_candidate_srlm_scores": [c["SRLM_selection_score"] for c in candidates],
    }
    return selected, task_summary


def main():
    parser = argparse.ArgumentParser(description="Official SRLM Runner for Informed Recursion Paper")
    parser.add_argument("--benchmark", choices=["oolong_pairs", "codeqa"], required=True, help="Benchmark suite")
    parser.add_argument("--variant", choices=["recursive", "no_subcall"], required=True, help="SRLM Variant A (recursive) or B (no_subcall)")
    parser.add_argument("--k", type=int, default=5, help="Number of candidate trajectories (default 5)")
    parser.add_argument("--model", default="gpt-5.6-luna", help="Model deployment name")
    parser.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL", ""))
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", ""))
    parser.add_argument("--max-iterations", type=int, default=40, help="Max iterations per trajectory rollout")
    parser.add_argument("--max-tasks", type=int, default=None, help="Limit number of tasks")
    parser.add_argument("--task-indices", type=str, default=None, help="Comma-separated task IDs to evaluate")
    parser.add_argument("--output-dir", default=None, help="Directory to save SRLM results")
    args = parser.parse_args()

    default_out = f"results/luna_eval/srlm_{args.benchmark}_{args.variant}_k{args.k}"
    out_dir = Path(args.output_dir or default_out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load tasks
    if args.benchmark == "oolong_pairs":
        data_file = REPO_ROOT / "oolong_64k_context_0.json"
        tasks = load_pairs_tasks(data_file)
        if args.task_indices:
            t_ids = {int(x.strip()) for x in args.task_indices.split(",") if x.strip()}
            tasks = [t for t in tasks if t.task_id in t_ids]
    else:  # codeqa
        tasks = load_codeqa_tasks(seed=42)
        if args.task_indices:
            t_ids = {x.strip() for x in args.task_indices.split(",") if x.strip()}
            tasks = [t for idx, t in enumerate(tasks, 1) if str(idx) in t_ids or t.task_id in t_ids]

    if args.max_tasks:
        tasks = tasks[:args.max_tasks]

    print("=" * 80)
    print(f"SRLM BASELINE EVALUATION (K={args.k})")
    print(f"Benchmark: {args.benchmark.upper()} | Variant: {args.variant.upper()}")
    print(f"Model: {args.model} | Tasks: {len(tasks)}")
    print(f"Output: {out_dir}")
    print("=" * 80)

    summary_file = out_dir / "task_results.jsonl"
    traj_meta_file = out_dir / "per_trajectory_metadata.jsonl"

    # Resume capability: load existing candidate trajectories
    existing_cands: Dict[Tuple[str, int], Dict[str, Any]] = {}
    if traj_meta_file.exists():
        with open(traj_meta_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        rec = json.loads(line)
                        k_key = (str(rec.get("task_id")), int(rec.get("trajectory_id")))
                        existing_cands[k_key] = rec
                    except Exception:
                        pass

    completed_task_ids = set()
    existing_summaries: Dict[str, Dict[str, Any]] = {}
    if summary_file.exists():
        with open(summary_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        rec = json.loads(line)
                        tid_str = str(rec.get("task_id"))
                        c_scores = rec.get("all_candidate_scores", [])
                        if len(c_scores) >= args.k:
                            completed_task_ids.add(tid_str)
                        existing_summaries[tid_str] = rec
                    except Exception:
                        pass

    task_summaries: List[Dict[str, Any]] = []

    for t_idx, task in enumerate(tasks, 1):
        tid = str(getattr(task, "task_id", getattr(task, "id", f"task_{t_idx}")))
        if tid in completed_task_ids:
            print(f"[{t_idx}/{len(tasks)}] Task {tid} already has K>={args.k} evaluated. Skipping.")
            continue

        print(f"\n[{t_idx}/{len(tasks)}] Evaluating Task {tid} with K={args.k} SRLM rollouts...")
        task_dir = out_dir / f"task_{tid}"
        task_dir.mkdir(parents=True, exist_ok=True)

        candidates: List[Dict[str, Any]] = []
        for k_idx in range(1, args.k + 1):
            k_key = (tid, k_idx)
            if k_key in existing_cands:
                cand = existing_cands[k_key]
                print(f"  --> Rollout [{k_idx}/{args.k}] (Loaded from existing): Score={cand['benchmark_score']:.4f} | In={cand['input_tokens']} | Out={cand['output_tokens']} | Cost=${cand['API_cost']:.4f}")
                candidates.append(cand)
                continue

            print(f"  --> Rollout [{k_idx}/{args.k}]...")
            cand = evaluate_candidate_trajectory(
                task=task,
                benchmark=args.benchmark,
                trajectory_idx=k_idx,
                variant=args.variant,
                k=args.k,
                task_dir=task_dir,
                args=args,
            )
            candidates.append(cand)
            print(f"      Score={cand['benchmark_score']:.4f} | In={cand['input_tokens']} | Out={cand['output_tokens']} | Cost=${cand['API_cost']:.4f} | s(p)={cand['SRLM_selection_score']:.4f}")

            # Append per-trajectory metadata
            with open(traj_meta_file, "a", encoding="utf-8") as fp:
                fp.write(json.dumps(cand) + "\n")
            existing_cands[k_key] = cand

        # Perform SRLM selection across all K candidates
        winner, summary = select_srlm_trajectory(candidates)
        print(f"  ==> SELECTED Trajectory {winner['trajectory_id']} (Plurality: {summary['number_of_trajectories_agreeing_with_plurality']}/{args.k})")
        print(f"      Final Task Score: {summary['final_task_score']:.4f} | Total {args.k}-Rollout Cost: ${summary['total_cost_across_all_5']:.4f} (INR {summary['total_cost_across_all_5']*83.5:.2f})")

        existing_summaries[tid] = summary
        task_summaries.append(summary)
        # Rewrite summary_file so task entry reflects latest K
        with open(summary_file, "w", encoding="utf-8") as fp:
            for s in existing_summaries.values():
                fp.write(json.dumps(s) + "\n")

    # Aggregate benchmark score and cost
    if summary_file.exists():
        all_summaries = []
        with open(summary_file, "r", encoding="utf-8") as f:
            for l in f:
                if l.strip():
                    all_summaries.append(json.loads(l))

        scores = [s["final_task_score"] for s in all_summaries]
        costs = [s["total_cost_across_all_5"] for s in all_summaries]
        in_toks = [s["total_input_tokens"] for s in all_summaries]
        out_toks = [s["total_output_tokens"] for s in all_summaries]

        mean_score = float(np.mean(scores)) if scores else 0.0
        mean_cost = float(np.mean(costs)) if costs else 0.0
        std_cost = float(np.std(costs)) if costs else 0.0
        mean_in = float(np.mean(in_toks)) if in_toks else 0.0
        std_in = float(np.std(in_toks)) if in_toks else 0.0
        mean_out = float(np.mean(out_toks)) if out_toks else 0.0
        std_out = float(np.std(out_toks)) if out_toks else 0.0

        print("\n" + "=" * 80)
        print(f"FINAL AGGREGATE SRLM RESULTS: {args.benchmark.upper()} ({args.variant.upper()})")
        print(f"Tasks Completed: {len(scores)}")
        print(f"Benchmark Mean Score: {mean_score:.4f} ({mean_score*100:.2f}%)")
        print(f"Search Cost / Task (Across all 5): ${mean_cost:.4f} +/- ${std_cost:.4f} (INR {mean_cost*83.5:.2f} +/- {std_cost*83.5:.2f})")
        print(f"Total Input Tokens / Task: {mean_in/1000:.1f}k +/- {std_in/1000:.1f}k")
        print(f"Total Output Tokens / Task: {mean_out/1000:.1f}k +/- {std_out/1000:.1f}k")
        print("=" * 80)


if __name__ == "__main__":
    main()

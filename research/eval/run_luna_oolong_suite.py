#!/usr/bin/env python3
"""Run missing OOLONG benchmarks on Azure OpenAI GPT-5.6-Luna.

Evaluates:
1. OOLONG-Pairs 64K Base LLM (Direct Context-Stuffing, N=20)
2. OOLONG-Pairs 64K Depth-0 (Code-only REPL without subagents, N=20)
3. OOLONG 131K Depth-0 (Code-only REPL without subagents, N=50)
4. OOLONG 131K Base LLM (Direct Context-Stuffing, N=50)
5. OOLONG 131K Depth-2 (Recursive RLM, N=50)
"""

import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path

from openai import OpenAI

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.eval.oolong_pairs import load_pairs_tasks, parse_predicted_pairs, score_pairs
from research.eval.oolong import load_tasks, score_answer
from rlm import RLM
from rlm.logger import RLMLogger
from rlm.utils.prompts import get_contract_prompt

API_KEY = os.getenv("OPENAI_API_KEY")
BASE_URL = os.getenv("OPENAI_BASE_URL")
MODEL_NAME = "gpt-5.6-luna"

OPENAI_HARDENED_SUFFIX = """
Output-format constraint:
Respond with plain text only. In your responses, you may include executable Python code blocks wrapped in ```repl and ```.
Do not emit JSON or structured tool-call objects. The functions llm_query and rlm_query are available in the REPL.

Execution constraint:
The context dataset is already pre-loaded into the Python variable `context` in the REPL environment. Always run code in ```repl``` to inspect and manipulate it.
""".strip()

def run_pairs_base_llm():
    out_dir = REPO_ROOT / "results" / "luna_eval" / "pairs_64k_base_llm"
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "task_results.jsonl"
    
    completed = set()
    if res_path.exists():
        for line in open(res_path, 'r', encoding='utf-8'):
            if line.strip():
                completed.add(json.loads(line).get("task_id"))

    data_file = REPO_ROOT / "oolong_64k_context_0.json"
    tasks = load_pairs_tasks(data_file)
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    
    print("=" * 80)
    print(f"RUNNING OOLONG-PAIRS 64K BASE LLM (LUNA, N={len(tasks)})")
    print("=" * 80)
    
    for idx, t in enumerate(tasks, 1):
        if t.task_id in completed:
            print(f"[{idx}/{len(tasks)}] Task {t.task_id} already evaluated. Skipping.")
            continue
            
        print(f"[{idx}/{len(tasks)}] Evaluating Task {t.task_id} ...", flush=True)
        t0 = time.time()
        prompt = f"{t.context}\n\n{t.root_prompt}\nProvide the final answer as a list of pairs in the form [(u1, u2), ...]."
        
        try:
            resp = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                max_completion_tokens=4096,
                timeout=180.0,
            )
            raw = resp.choices[0].message.content or ""
            tin = resp.usage.prompt_tokens if resp.usage else 0
            tout = resp.usage.completion_tokens if resp.usage else 0
            cost = (tin * 0.20 + tout * 1.20) / 1e6
        except Exception as e:
            raw = f"Error: {e}"
            tin, tout, cost = 0, 0, 0.0
            
        preds = parse_predicted_pairs(raw)
        eval_metrics = score_pairs(preds, t.gold_pairs)
        f1 = eval_metrics.get("f1", 0.0)
        
        record = {
            "task_id": t.task_id,
            "task_number": t.task_id,
            "f1": f1,
            "precision": eval_metrics.get("precision", 0.0),
            "recall": eval_metrics.get("recall", 0.0),
            "score": f1,
            "latency_s": time.time() - t0,
            "input_tokens": tin,
            "output_tokens": tout,
            "cost_usd": cost,
            "raw_response": raw[:200],
        }
        with open(res_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record) + "\n")
        print(f"  Task {t.task_id} -> F1={f1:.4f} | Cost=${cost:.4f} | Time={time.time()-t0:.1f}s")


def run_pairs_depth0():
    out_dir = REPO_ROOT / "results" / "luna_eval" / "pairs_64k_depth0_vanilla"
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "task_results.jsonl"
    
    completed = set()
    if res_path.exists():
        for line in open(res_path, 'r', encoding='utf-8'):
            if line.strip():
                completed.add(json.loads(line).get("task_id"))

    data_file = REPO_ROOT / "oolong_64k_context_0.json"
    tasks = load_pairs_tasks(data_file)
    
    print("=" * 80)
    print(f"RUNNING OOLONG-PAIRS 64K DEPTH-0 (LUNA, N={len(tasks)})")
    print("=" * 80)
    
    for idx, t in enumerate(tasks, 1):
        if t.task_id in completed:
            print(f"[{idx}/{len(tasks)}] Task {t.task_id} already evaluated. Skipping.")
            continue
            
        print(f"[{idx}/{len(tasks)}] Evaluating Task {t.task_id} with Depth-0 ...", flush=True)
        t0 = time.time()
        logger = RLMLogger(log_dir=str(out_dir / f"task_{t.task_id}"), file_name=f"traj_{t.task_id}.jsonl")
        
        b_kwargs = {
            "model_name": MODEL_NAME,
            "api_key": API_KEY,
            "base_url": BASE_URL,
            "sampling_args": {"reasoning_effort": "medium"},
            "timeout": 180.0,
            "max_retries": 5,
        }
        
        sys_prompt = get_contract_prompt(0) + "\n\n" + OPENAI_HARDENED_SUFFIX
        rlm = RLM(
            backend="openai",
            backend_kwargs=b_kwargs,
            environment="local",
            max_depth=0,
            max_iterations=30,
            paper_mode=True,
            custom_system_prompt=sys_prompt,
            logger=logger,
            verbose=False,
        )
        
        try:
            res = rlm.completion(t.context, root_prompt=t.root_prompt)
            raw = res.response or ""
            usage = getattr(res, "usage_summary", None)
            tin = getattr(usage, "total_input_tokens", 0) if usage else 0
            tout = getattr(usage, "total_output_tokens", 0) if usage else 0
            cost = (tin * 0.20 + tout * 1.20) / 1e6
        except Exception as e:
            raw = f"Error: {e}"
            tin, tout, cost = 0, 0, 0.0
            
        preds = parse_predicted_pairs(raw)
        eval_metrics = score_pairs(preds, t.gold_pairs)
        f1 = eval_metrics.get("f1", 0.0)
        
        record = {
            "task_id": t.task_id,
            "task_number": t.task_id,
            "f1": f1,
            "precision": eval_metrics.get("precision", 0.0),
            "recall": eval_metrics.get("recall", 0.0),
            "score": f1,
            "latency_s": time.time() - t0,
            "input_tokens": tin,
            "output_tokens": tout,
            "cost_usd": cost,
            "raw_response": raw[:200],
        }
        with open(res_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record) + "\n")
        print(f"  Task {t.task_id} -> F1={f1:.4f} | Cost=${cost:.4f} | Time={time.time()-t0:.1f}s")


def run_oolong_131k_depth0():
    out_dir = REPO_ROOT / "results" / "luna_eval" / "oolong_131k_depth0_vanilla"
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "task_results.jsonl"
    
    completed = set()
    if res_path.exists():
        for line in open(res_path, 'r', encoding='utf-8'):
            if line.strip():
                completed.add(json.loads(line).get("task_id"))

    tasks = load_tasks(dataset_name="trec_coarse", context_len=131072, num_examples=50, seed=42)
    
    print("=" * 80)
    print(f"RUNNING OOLONG 131K DEPTH-0 (LUNA, N={len(tasks)})")
    print("=" * 80)
    
    for idx, t in enumerate(tasks, 1):
        tid = getattr(t, "source_id", getattr(t, "id", str(idx)))
        if tid in completed:
            print(f"[{idx}/{len(tasks)}] Task {tid} already evaluated. Skipping.")
            continue
            
        print(f"[{idx}/{len(tasks)}] Evaluating Task {tid} with Depth-0 ...", flush=True)
        t0 = time.time()
        logger = RLMLogger(log_dir=str(out_dir / f"task_{tid}"), file_name=f"traj_{tid}.jsonl")
        
        b_kwargs = {
            "model_name": MODEL_NAME,
            "api_key": API_KEY,
            "base_url": BASE_URL,
            "sampling_args": {"reasoning_effort": "medium"},
            "timeout": 180.0,
            "max_retries": 5,
        }
        
        sys_prompt = get_contract_prompt(0) + "\n\n" + OPENAI_HARDENED_SUFFIX
        rlm = RLM(
            backend="openai",
            backend_kwargs=b_kwargs,
            environment="local",
            max_depth=0,
            max_iterations=30,
            paper_mode=True,
            custom_system_prompt=sys_prompt,
            logger=logger,
            verbose=False,
        )
        
        try:
            res = rlm.completion(t.context, root_prompt=t.root_prompt)
            raw = res.response or ""
            usage = getattr(res, "usage_summary", None)
            tin = getattr(usage, "total_input_tokens", 0) if usage else 0
            tout = getattr(usage, "total_output_tokens", 0) if usage else 0
            cost = (tin * 0.20 + tout * 1.20) / 1e6
        except Exception as e:
            raw = f"Error: {e}"
            tin, tout, cost = 0, 0, 0.0
            
        score = score_answer(t, raw)
        
        record = {
            "task_id": tid,
            "score": score,
            "latency_s": time.time() - t0,
            "input_tokens": tin,
            "output_tokens": tout,
            "cost_usd": cost,
            "raw_response": raw[:200],
        }
        with open(res_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record) + "\n")
        print(f"  Task {tid} -> Score={score:.2f} | Cost=${cost:.4f} | Time={time.time()-t0:.1f}s")


def run_oolong_131k_depth2():
    out_dir = REPO_ROOT / "results" / "luna_eval" / "oolong_131k_depth2_vanilla"
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "task_results.jsonl"
    
    completed = set()
    if res_path.exists():
        for line in open(res_path, 'r', encoding='utf-8'):
            if line.strip():
                completed.add(json.loads(line).get("task_id"))

    tasks = load_tasks(dataset_name="trec_coarse", context_len=131072, num_examples=50, seed=42)
    
    print("=" * 80)
    print(f"RUNNING OOLONG 131K DEPTH-2 (LUNA, N={len(tasks)})")
    print("=" * 80)
    
    for idx, t in enumerate(tasks, 1):
        tid = getattr(t, "source_id", getattr(t, "id", str(idx)))
        if tid in completed:
            print(f"[{idx}/{len(tasks)}] Task {tid} already evaluated. Skipping.")
            continue
            
        print(f"[{idx}/{len(tasks)}] Evaluating Task {tid} with Depth-2 ...", flush=True)
        t0 = time.time()
        logger = RLMLogger(log_dir=str(out_dir / f"task_{tid}"), file_name=f"traj_{tid}.jsonl")
        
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
        
        sys_prompt = get_contract_prompt(2) + "\n\n" + OPENAI_HARDENED_SUFFIX
        rlm = RLM(
            backend="openai",
            backend_kwargs=b_kwargs,
            other_backends=["openai"],
            other_backend_kwargs=[sub_kwargs],
            environment="local",
            max_depth=2,
            max_iterations=30,
            paper_mode=True,
            custom_system_prompt=sys_prompt,
            logger=logger,
            verbose=False,
        )
        
        try:
            res = rlm.completion(t.context, root_prompt=t.root_prompt)
            raw = res.response or ""
            usage = getattr(res, "usage_summary", None)
            tin = getattr(usage, "total_input_tokens", 0) if usage else 0
            tout = getattr(usage, "total_output_tokens", 0) if usage else 0
            cost = (tin * 0.20 + tout * 1.20) / 1e6
        except Exception as e:
            raw = f"Error: {e}"
            tin, tout, cost = 0, 0, 0.0
            
        score = score_answer(t, raw)
        
        record = {
            "task_id": tid,
            "score": score,
            "latency_s": time.time() - t0,
            "input_tokens": tin,
            "output_tokens": tout,
            "cost_usd": cost,
            "raw_response": raw[:200],
        }
        with open(res_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record) + "\n")
        print(f"  Task {tid} -> Score={score:.2f} | Cost=${cost:.4f} | Time={time.time()-t0:.1f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", choices=["all", "pairs_base", "pairs_d0", "131k_d0", "131k_d2"], default="all")
    args = parser.parse_args()
    
    if args.step in ("all", "pairs_base"):
        run_pairs_base_llm()
    if args.step in ("all", "pairs_d0"):
        run_pairs_depth0()
    if args.step in ("all", "131k_d0"):
        run_oolong_131k_depth0()
    if args.step in ("all", "131k_d2"):
        run_oolong_131k_depth2()

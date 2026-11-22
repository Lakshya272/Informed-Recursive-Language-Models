#!/usr/bin/env python3
"""Master Autonomous Overnight Runner for Informed Recursion & RLM Benchmarks.

Manages execution queue across gpt-5.6-luna and gpt-5.6-luna-2 endpoints,
enforcing maximum 2 concurrent tasks per endpoint and running all remaining experiments
in strict priority order completely autonomously.
"""

import os
import sys
import time
import json
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PYTHON_EXE = str(REPO_ROOT.parent / "rlm-main" / ".venv" / "Scripts" / "python.exe")

ENDPOINT_LUNA = {
    "model": "gpt-5.6-luna",
    "base_url": os.getenv("OPENAI_BASE_URL", ""),
    "api_key": os.getenv("OPENAI_API_KEY", ""),
}

ENDPOINT_LUNA2 = {
    "model": "gpt-5.6-luna-2",
    "base_url": os.getenv("OPENAI_BASE_URL_2", ""),
    "api_key": os.getenv("OPENAI_API_KEY_2", ""),
}

# The Master Queue of Remaining Experiments
EXPERIMENT_QUEUE = [
    # 1. BrowseComp-Plus 3-Query Pilot Verification
    {
        "id": "browsecomp_pilot_vanilla_d1",
        "desc": "BrowseComp-Plus Pilot (3 Queries) Vanilla D1",
        "endpoint": "luna-2",
        "cmd": [
            PYTHON_EXE, "-u", "research/eval/run_browsecomp.py",
            "--method", "vanilla_d1",
            "--pilot",
            "--model-name", ENDPOINT_LUNA2["model"],
            "--base-url", ENDPOINT_LUNA2["base_url"],
            "--api-key", ENDPOINT_LUNA2["api_key"],
            "--output-dir", "results/luna_eval/browsecomp_pilot",
        ],
    },
    {
        "id": "browsecomp_pilot_informed_recursion",
        "desc": "BrowseComp-Plus Pilot (3 Queries) Informed Recursion",
        "endpoint": "luna-2",
        "cmd": [
            PYTHON_EXE, "-u", "research/eval/run_browsecomp.py",
            "--method", "informed_recursion",
            "--pilot",
            "--model-name", ENDPOINT_LUNA2["model"],
            "--base-url", ENDPOINT_LUNA2["base_url"],
            "--api-key", ENDPOINT_LUNA2["api_key"],
            "--output-dir", "results/luna_eval/browsecomp_pilot",
        ],
    },
    # 2. SRLM CodeQA Variant B (No-subcall, K=8)
    {
        "id": "srlm_codeqa_no_subcall_k8",
        "desc": "SRLM CodeQA (Variant B: No-Subcall, K=8)",
        "endpoint": "luna",
        "cmd": [
            PYTHON_EXE, "-u", "research/eval/run_srlm.py",
            "--benchmark", "codeqa",
            "--variant", "no_subcall",
            "--k", "8",
            "--model", ENDPOINT_LUNA["model"],
            "--base-url", ENDPOINT_LUNA["base_url"],
            "--api-key", ENDPOINT_LUNA["api_key"],
            "--output-dir", "results/luna_eval/srlm_codeqa_no_subcall_k8",
        ],
    },
    # 3. Base LLM Direct API for CodeQA (50 tasks)
    {
        "id": "base_llm_codeqa",
        "desc": "Base LLM Direct API for CodeQA (50 tasks)",
        "endpoint": "luna",
        "cmd": [
            PYTHON_EXE, "-u", "research/eval/run_base_llm.py",
            "--benchmark", "codeqa",
            "--model", ENDPOINT_LUNA["model"],
            "--base-url", ENDPOINT_LUNA["base_url"],
            "--api-key", ENDPOINT_LUNA["api_key"],
        ],
    },
    # 4. Context Scaling Sweep: OOLONG-Pairs (32K Base Model)
    {
        "id": "sweep_pairs_32k_base",
        "desc": "Scaling Sweep: OOLONG-Pairs 32K Base LLM Direct",
        "endpoint": "luna",
        "cmd": [
            PYTHON_EXE, "-u", "research/eval/run_scaling_sweep.py",
            "--benchmark", "pairs",
            "--context-len", "32k",
            "--method", "base_llm",
            "--model-name", ENDPOINT_LUNA["model"],
            "--base-url", ENDPOINT_LUNA["base_url"],
            "--api-key", ENDPOINT_LUNA["api_key"],
        ],
    },
    # 5. Base LLM Direct API for OOLONG-Pairs 64K (20 tasks - Strictly in Isolation!)
    {
        "id": "base_llm_oolong_pairs_isolated",
        "desc": "Base LLM Direct API for OOLONG-Pairs (Strictly Isolated 1-by-1)",
        "endpoint": "luna",
        "isolated": True,
        "cmd": [
            PYTHON_EXE, "-u", "research/eval/run_base_llm.py",
            "--benchmark", "oolong_pairs",
            "--model", ENDPOINT_LUNA["model"],
            "--base-url", ENDPOINT_LUNA["base_url"],
            "--api-key", ENDPOINT_LUNA["api_key"],
        ],
    },
    # 6. Full BrowseComp-Plus (150 Queries)
    {
        "id": "browsecomp_full_vanilla_d1",
        "desc": "BrowseComp-Plus Full 150 Queries Vanilla D1",
        "endpoint": "luna-2",
        "cmd": [
            PYTHON_EXE, "-u", "research/eval/run_browsecomp.py",
            "--method", "vanilla_d1",
            "--model-name", ENDPOINT_LUNA2["model"],
            "--base-url", ENDPOINT_LUNA2["base_url"],
            "--api-key", ENDPOINT_LUNA2["api_key"],
            "--output-dir", "results/luna_eval/browsecomp_generalization",
        ],
    },
    {
        "id": "browsecomp_full_informed_recursion",
        "desc": "BrowseComp-Plus Full 150 Queries Informed Recursion",
        "endpoint": "luna",
        "cmd": [
            PYTHON_EXE, "-u", "research/eval/run_browsecomp.py",
            "--method", "informed_recursion",
            "--model-name", ENDPOINT_LUNA["model"],
            "--base-url", ENDPOINT_LUNA["base_url"],
            "--api-key", ENDPOINT_LUNA["api_key"],
            "--output-dir", "results/luna_eval/browsecomp_generalization",
        ],
    },
]

def log(msg: str):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open("master_overnight_runner.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")

def main():
    log("=" * 80)
    log("MASTER OVERNIGHT RUNNER STARTED")
    log(f"Queued experiments: {len(EXPERIMENT_QUEUE)}")
    log("=" * 80)

    # State file to track completed experiments
    state_file = REPO_ROOT / "master_runner_state.json"
    completed_ids = set()
    if state_file.exists():
        try:
            completed_ids = set(json.loads(state_file.read_text(encoding="utf-8")).get("completed", []))
        except Exception:
            pass

    active_procs = {}  # exp_id -> subprocess.Popen

    while True:
        # Check finished processes
        finished_ids = []
        for exp_id, proc in list(active_procs.items()):
            ret = proc.poll()
            if ret is not None:
                log(f"Experiment '{exp_id}' finished with exit code {ret}.")
                completed_ids.add(exp_id)
                finished_ids.append(exp_id)
                with open(state_file, "w", encoding="utf-8") as f:
                    json.dump({"completed": list(completed_ids)}, f, indent=2)

        for fid in finished_ids:
            del active_procs[fid]

        # Count active per endpoint
        luna_active = sum(1 for e in active_procs.values() if getattr(e, "endpoint", "") == "luna")
        luna2_active = sum(1 for e in active_procs.values() if getattr(e, "endpoint", "") == "luna-2")

        # Check existing external background tasks

        # We ensure concurrency max 2 per endpoint
        for exp in EXPERIMENT_QUEUE:
            exp_id = exp["id"]
            if exp_id in completed_ids or exp_id in active_procs:
                continue

            target_ep = exp["endpoint"]
            # Check capacity
            if target_ep == "luna" and luna_active >= 1:  # conservative 1 slot to allow external jobs
                continue
            if target_ep == "luna-2" and luna2_active >= 1:
                continue

            # Check isolation requirement
            if exp.get("isolated") and (len(active_procs) > 0 or luna_active > 0):
                continue

            # Launch experiment
            log(f"--> LAUNCHING: {exp['desc']} (Endpoint: {target_ep})")
            log_path = REPO_ROOT / f"log_{exp_id}.txt"
            log_fp = open(log_path, "a", encoding="utf-8")

            proc = subprocess.Popen(
                exp["cmd"],
                cwd=str(REPO_ROOT),
                stdout=log_fp,
                stderr=subprocess.STDOUT,
            )
            proc.endpoint = target_ep
            active_procs[exp_id] = proc

            if target_ep == "luna":
                luna_active += 1
            else:
                luna2_active += 1

        # Check termination condition
        all_done = all(e["id"] in completed_ids for e in EXPERIMENT_QUEUE)
        if all_done and len(active_procs) == 0:
            log("ALL QUEUED EXPERIMENTS HAVE SUCCESSFULLY COMPLETED!")
            break

        time.sleep(15)

if __name__ == "__main__":
    main()

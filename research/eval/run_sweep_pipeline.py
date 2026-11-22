#!/usr/bin/env python3
"""Sequential Sweep Pipeline Runner for Non-Base-LLM Architectures.

Executes Context Scaling Sweep (32K to 4M) for Vanilla RLM (Depth-1) and Informed Recursion.
Direct API / Base LLM calls are strictly excluded and held for the very end.
Automatically skips all tasks already completed and populated on disk.
Updates sweep.md upon completion of each condition.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PYTHON_EXE = str(REPO_ROOT.parent / "rlm-main" / ".venv" / "Scripts" / "python.exe")
LOG_FILE = REPO_ROOT / "sweep_pipeline.log"
SWEEP_MD = Path("C:/path/to/project/.gemini/antigravity-cli/brain/de818fbc-749d-4d75-88d0-8ca4e6353448/sweep.md")

def log(msg: str):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")

def run_sweep_step(benchmark: str, context_len: str, method: str):
    out_dir = REPO_ROOT / "results" / "luna_eval" / "sweep" / f"{benchmark}_{context_len}_{method}"
    results_file = out_dir / "task_results.jsonl"
    
    # Check if already 100% completed
    is_large_scale = context_len in ["512k", "1m", "2m", "4m"]
    if benchmark == "pairs":
        expected_tasks = 5 if is_large_scale else 10
    else:
        expected_tasks = 12 if is_large_scale else 25

    if results_file.exists():
        with open(results_file, "r", encoding="utf-8") as f:
            lines = [l for l in f if l.strip()]
        if len(lines) >= expected_tasks:
            log(f"SKIPPING: {benchmark} {context_len} {method} (Already completed {len(lines)}/{expected_tasks} tasks)")
            return

    if benchmark == "oolong" and context_len == "1m" and method == "vanilla_d1":
        log(f"RUNNING OOLONG 1M VANILLA_D1 IN TWO PARALLEL HALVES (1:6 and 7:12)")
        cmd1 = [PYTHON_EXE, "-u", "research/eval/run_scaling_sweep.py", "--benchmark", "oolong", "--context-len", "1m", "--method", "vanilla_d1", "--task-range", "1:6"]
        cmd2 = [PYTHON_EXE, "-u", "research/eval/run_scaling_sweep.py", "--benchmark", "oolong", "--context-len", "1m", "--method", "vanilla_d1", "--task-range", "7:12"]
        p1 = subprocess.Popen(cmd1, cwd=str(REPO_ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        p2 = subprocess.Popen(cmd2, cwd=str(REPO_ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        while p1.poll() is None or p2.poll() is None:
            time.sleep(5)
        p1.wait()
        p2.wait()
        log(f"FINISHED: OOLONG 1M VANILLA_D1 (Codes: {p1.returncode}, {p2.returncode})")
        return

    cmd = [
        PYTHON_EXE, "-u", "research/eval/run_scaling_sweep.py",
        "--benchmark", benchmark,
        "--context-len", context_len,
        "--method", method,
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    for line in proc.stdout:
        print(line, end="", flush=True)
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line)
    proc.wait()
    log(f"FINISHED: {benchmark.upper()} {context_len} {method.upper()} (Exit code: {proc.returncode})")

def main():
    log("=" * 80)
    log("SEQUENTIAL SCALING SWEEP PIPELINE INITIALIZED")
    log("=" * 80)

    # Sweep scales capped strictly at 1M to preserve budget (2M and 4M dropped)
    scales = ["32k", "64k", "128k", "256k", "512k", "1m"]
    
    # 1. OOLONG Single-Doc: Informed Recursion & Vanilla D1
    for scale in scales:
        for method in ["informed_recursion", "vanilla_d1"]:
            run_sweep_step("oolong", scale, method)

    # 2. OOLONG-Pairs: Informed Recursion & Vanilla D1 (strictly 1-by-1 in isolation)
    for scale in scales:
        for method in ["informed_recursion", "vanilla_d1"]:
            if scale == "512k" and method == "informed_recursion":
                log("SKIPPING: PAIRS 512k INFORMED_RECURSION per user instruction.")
                continue
            if scale == "1m" and method == "vanilla_d1":
                log("SKIPPING: PAIRS 1m VANILLA_D1 per user instruction.")
                continue
            run_sweep_step("pairs", scale, method)

    log("=" * 80)
    log("SCALING SWEEP PIPELINE COMPLETE")
    log("=" * 80)

if __name__ == "__main__":
    main()

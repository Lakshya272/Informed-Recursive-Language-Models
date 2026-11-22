#!/usr/bin/env python3
"""SRLM K=5 Sequential Pipeline Runner.

Completes all 4 SRLM experiments at K=5 candidate budget, respecting strict 1-by-1 isolation
for OOLONG-Pairs and picking up from existing completed tasks on disk:
1. OOLONG-Pairs Variant B (No-subcall, K=5) -> Tasks 9 to 20
2. OOLONG-Pairs Variant A (Recursive, K=5)  -> Tasks 5 to 20
3. CodeQA Variant A (Recursive, K=5)        -> Tasks 19 to 50
4. CodeQA Variant B (No-subcall, K=5)       -> Tasks 9 to 50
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
LOG_FILE = REPO_ROOT / "srlm_k5_pipeline.log"

BASE_URL = os.getenv("OPENAI_BASE_URL")
API_KEY = os.getenv("OPENAI_API_KEY")
MODEL = "gpt-5.6-luna"

def log(msg: str):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")

def run_suite(desc: str, cmd: list[str]) -> int:
    log("=" * 80)
    log(f"STARTING SUITE: {desc}")
    log(f"CMD: {' '.join(cmd)}")
    log("=" * 80)
    t0 = time.time()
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
    duration = time.time() - t0
    log(f"FINISHED SUITE: {desc} (Exit Code: {proc.returncode}, Duration: {duration/60:.1f} mins)\n")
    return proc.returncode

def main():
    log("================================================================================")
    log("SRLM K=5 MASTER PIPELINE INITIALIZED")
    log("Executing 4 SRLM experiments strictly sequentially")
    log("================================================================================")

    suites = [
        # Suite 1: OOLONG-Pairs No-Subcall K=5 (Tasks 9-20)
        {
            "desc": "SRLM OOLONG-Pairs (Variant B: No-Subcall, K=5)",
            "cmd": [
                PYTHON_EXE, "-u", "research/eval/run_srlm.py",
                "--benchmark", "oolong_pairs",
                "--variant", "no_subcall",
                "--k", "5",
                "--model", MODEL,
                "--base-url", BASE_URL,
                "--api-key", API_KEY,
                "--output-dir", "results/luna_eval/srlm_oolong_pairs_no_subcall_k5",
            ],
        },
        # Suite 2: OOLONG-Pairs Recursive K=5 (Tasks 5-20)
        {
            "desc": "SRLM OOLONG-Pairs (Variant A: Recursive, K=5)",
            "cmd": [
                PYTHON_EXE, "-u", "research/eval/run_srlm.py",
                "--benchmark", "oolong_pairs",
                "--variant", "recursive",
                "--k", "5",
                "--model", MODEL,
                "--base-url", BASE_URL,
                "--api-key", API_KEY,
                "--output-dir", "results/luna_eval/srlm_oolong_pairs_recursive_k5",
            ],
        },
        # Suite 3: CodeQA Recursive K=5 (Tasks 19-50)
        {
            "desc": "SRLM CodeQA (Variant A: Recursive, K=5)",
            "cmd": [
                PYTHON_EXE, "-u", "research/eval/run_srlm.py",
                "--benchmark", "codeqa",
                "--variant", "recursive",
                "--k", "5",
                "--model", MODEL,
                "--base-url", BASE_URL,
                "--api-key", API_KEY,
                "--output-dir", "results/luna_eval/srlm_codeqa_recursive_k5",
            ],
        },
        # Suite 4: CodeQA No-Subcall K=5 (Tasks 9-50)
        {
            "desc": "SRLM CodeQA (Variant B: No-Subcall, K=5)",
            "cmd": [
                PYTHON_EXE, "-u", "research/eval/run_srlm.py",
                "--benchmark", "codeqa",
                "--variant", "no_subcall",
                "--k", "5",
                "--model", MODEL,
                "--base-url", BASE_URL,
                "--api-key", API_KEY,
                "--output-dir", "results/luna_eval/srlm_codeqa_no_subcall_k5",
            ],
        },
    ]

    for s in suites:
        ret = run_suite(s["desc"], s["cmd"])
        if ret != 0:
            log(f"WARNING: Suite '{s['desc']}' exited with code {ret}. Proceeding to next suite...")

    log("================================================================================")
    log("ALL 4 SRLM K=5 EXPERIMENTS COMPLETED!")
    log("================================================================================")

if __name__ == "__main__":
    main()

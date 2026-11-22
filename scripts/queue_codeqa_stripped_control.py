#!/usr/bin/env python3
"""Orchestrator for CodeQA Stripped Control Evaluation (50 tasks).

Sharded concurrently across 2 GCP projects to maximize throughput and avoid quota exhaustion:
- Worker 1: Tasks 1..25 on YOUR_GCP_PROJECT_ID
- Worker 2: Tasks 26..50 on YOUR_GCP_PROJECT_ID
"""

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_EXE = Path(r"C:\path\to\project\Downloads\Recursive language models\rlm-main\.venv\Scripts\python.exe")

OUTPUT_DIR = REPO_ROOT / "results" / "codeqa" / "stripped_rlm_control"
LOGS_DIR = REPO_ROOT / "results" / "codeqa" / "logs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("STARTING LONGBENCH-V2 CODEQA STRIPPED CONTROL EVALUATION")
print("Prompt: Depth-2 (PAPER_RLM_DEPTH2_PROMPT)")
print("Affordance: Stripped (rlm_query unavailable in REPL sandbox)")
print("Worker 1: Tasks 1..25 on project YOUR_GCP_PROJECT_ID")
print("Worker 2: Tasks 26..50 on project YOUR_GCP_PROJECT_ID")
print("=" * 80)

cmd1 = [
    str(PYTHON_EXE),
    "-u",
    "research/eval/run_codeqa_stripped_control.py",
    "--start-idx", "1",
    "--end-idx", "25",
    "--worker-id", "1",
    "--project-id", "YOUR_GCP_PROJECT_ID",
    "--output-dir", str(OUTPUT_DIR),
]

cmd2 = [
    str(PYTHON_EXE),
    "-u",
    "research/eval/run_codeqa_stripped_control.py",
    "--start-idx", "26",
    "--end-idx", "50",
    "--worker-id", "2",
    "--project-id", "YOUR_GCP_PROJECT_ID",
    "--output-dir", str(OUTPUT_DIR),
]

f1 = open(LOGS_DIR / "stripped_control_w1.log", "w", encoding="utf-8")
p1 = subprocess.Popen(cmd1, stdout=f1, stderr=subprocess.STDOUT, cwd=str(REPO_ROOT))
print(f"Launched Worker 1 (PID: {p1.pid})")

f2 = open(LOGS_DIR / "stripped_control_w2.log", "w", encoding="utf-8")
p2 = subprocess.Popen(cmd2, stdout=f2, stderr=subprocess.STDOUT, cwd=str(REPO_ROOT))
print(f"Launched Worker 2 (PID: {p2.pid})")

# Wait for both workers to finish
p1.wait()
f1.close()
print(f"Worker 1 finished with return code {p1.returncode}")

p2.wait()
f2.close()
print(f"Worker 2 finished with return code {p2.returncode}")

print("Both workers completed!")

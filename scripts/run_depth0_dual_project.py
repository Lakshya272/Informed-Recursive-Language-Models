#!/usr/bin/env python3
"""Run Depth-0 for LongBench-v2 CodeQA partitioned across 2 GCP projects.

Worker 1:
  Tasks: 1 - 25
  Project: YOUR_GCP_PROJECT_ID
  Log: results/codeqa/logs/run_codeqa_d0_w1.log
  Output: results/codeqa/depth-0/task_results_w1.jsonl

Worker 2:
  Tasks: 26 - 50
  Project: YOUR_GCP_PROJECT_ID
  Log: results/codeqa/logs/run_codeqa_d0_w2.log
  Output: results/codeqa/depth-0/task_results_w2.jsonl

Guarded by cost watchdog (hard abort at $49.50 / $50.00).
Full run: max_iterations=40, no timing limits.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_EXE = sys.executable

logs_dir = REPO_ROOT / "results" / "codeqa" / "logs"
logs_dir.mkdir(parents=True, exist_ok=True)

# 1. Start Watchdog
watchdog_log = open(logs_dir / "watchdog.log", "a", encoding="utf-8")
watchdog_proc = subprocess.Popen(
    [PYTHON_EXE, "-u", "research/eval/cost_watchdog.py"],
    stdout=watchdog_log,
    stderr=subprocess.STDOUT,
    cwd=str(REPO_ROOT),
)
print(f"Watchdog active (PID: {watchdog_proc.pid}) with CodeQA budget ceiling ($49.50 / $50.00).")

# 2. Launch Worker 1 (Tasks 1-25 on YOUR_GCP_PROJECT_ID)
log_w1 = open(logs_dir / "run_codeqa_d0_w1.log", "a", encoding="utf-8")
cmd_w1 = [
    PYTHON_EXE,
    "-u",
    "research/eval/run_codeqa.py",
    "--max-depth", "0",
    "--max-iterations", "40",
    "--project-id", "YOUR_GCP_PROJECT_ID",
    "--worker-id", "1",
    "--start-idx", "1",
    "--end-idx", "25",
    "--seed", "42",
]
p_w1 = subprocess.Popen(cmd_w1, stdout=log_w1, stderr=subprocess.STDOUT, cwd=str(REPO_ROOT))
print(f" -> Launched Worker 1 [Tasks 1..25 | Project: YOUR_GCP_PROJECT_ID] (PID: {p_w1.pid})")

# 3. Launch Worker 2 (Tasks 26-50 on YOUR_GCP_PROJECT_ID)
log_w2 = open(logs_dir / "run_codeqa_d0_w2.log", "a", encoding="utf-8")
cmd_w2 = [
    PYTHON_EXE,
    "-u",
    "research/eval/run_codeqa.py",
    "--max-depth", "0",
    "--max-iterations", "40",
    "--project-id", "YOUR_GCP_PROJECT_ID",
    "--worker-id", "2",
    "--start-idx", "26",
    "--end-idx", "50",
    "--seed", "42",
]
p_w2 = subprocess.Popen(cmd_w2, stdout=log_w2, stderr=subprocess.STDOUT, cwd=str(REPO_ROOT))
print(f" -> Launched Worker 2 [Tasks 26..50 | Project: YOUR_GCP_PROJECT_ID] (PID: {p_w2.pid})")

# 4. Wait for both workers to finish
p_w1.wait()
print(f"Worker 1 finished with exit code {p_w1.returncode}.")
p_w2.wait()
print(f"Worker 2 finished with exit code {p_w2.returncode}.")

# 5. Merge results into canonical task_results.jsonl
run_dir = REPO_ROOT / "results" / "codeqa" / "depth-0"
all_records = {}

for f in sorted(run_dir.glob("task_results*.jsonl")):
    with open(f, "r", encoding="utf-8", errors="ignore") as fp:
        for line in fp:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                tid = str(rec.get("task_id"))
                all_records[tid] = rec
            except Exception:
                pass

merged_path = run_dir / "task_results.jsonl"
with open(merged_path, "w", encoding="utf-8") as fp:
    for rec in all_records.values():
        fp.write(json.dumps(rec, ensure_ascii=False) + "\n")

print(f"\nMerged {len(all_records)} tasks into {merged_path}")

try:
    watchdog_proc.terminate()
except Exception:
    pass

print("ALL DEPTH-0 TASKS COMPLETED ACROSS BOTH GCP PROJECTS!")

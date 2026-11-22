#!/usr/bin/env python3
"""Run Depth-0 for LongBench-v2 CodeQA with full iterations (max_iterations=40)
guarded by the cost watchdog ($50 budget hard abort).
"""

import subprocess
import sys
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

# 2. Run Depth-0 with full 40 iterations
print("Launching Depth-0 with full max_iterations=40 (no artificial 15-iteration cap)...")
d0_log = open(logs_dir / "run_codeqa_d0.log", "a", encoding="utf-8")
d0_cmd = [
    PYTHON_EXE,
    "-u",
    "research/eval/run_codeqa.py",
    "--max-depth",
    "0",
    "--max-iterations",
    "40",
    "--seed",
    "42",
]

d0_proc = subprocess.Popen(
    d0_cmd,
    stdout=d0_log,
    stderr=subprocess.STDOUT,
    cwd=str(REPO_ROOT),
)
print(f"Depth-0 process running (PID: {d0_proc.pid}). Monitoring...")

# Wait for completion
d0_proc.wait()
print(f"Depth-0 finished with exit code {d0_proc.returncode}.")

try:
    watchdog_proc.terminate()
except Exception:
    pass

print("Finished Depth-0 execution.")

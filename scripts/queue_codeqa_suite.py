#!/usr/bin/env python3
"""Queue orchestration for LongBench-v2 CodeQA.

Runs:
Phase 1 (Parallel):
  - RLM Depth-1
  - RLM Depth-2
  - Base Model (Zero-Shot CoT)

Phase 2 (Sequential at the end):
  - RLM Depth-0 ("run depth-0 at last tho")
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_EXE = sys.executable


def run_command_logged(cmd: list[str], log_path: Path) -> subprocess.Popen:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        stdout=f,
        stderr=subprocess.STDOUT,
        cwd=str(REPO_ROOT),
    )
    return proc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-examples", type=int, default=None)
    args = parser.parse_args()

    logs_dir = REPO_ROOT / "results" / "codeqa" / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("STARTING LONGBENCH-V2 CODEQA EXPERIMENT SUITE")
    print("Phase 1: Depth-1, Depth-2, and Base Model in parallel")
    print("Phase 2: Depth-0 executed at the end")
    print("=" * 80)

    # Start cost watchdog if not running
    watchdog_cmd = [PYTHON_EXE, "-u", "research/eval/cost_watchdog.py"]
    watchdog_proc = run_command_logged(watchdog_cmd, logs_dir / "watchdog.log")
    print(f"Cost watchdog started (PID: {watchdog_proc.pid})")

    # Launch Phase 1
    num_arg = ["--num-examples", str(args.num_examples)] if args.num_examples else []

    d1_cmd = [PYTHON_EXE, "-u", "research/eval/run_codeqa.py", "--max-depth", "1", "--seed", str(args.seed)] + num_arg
    d2_cmd = [PYTHON_EXE, "-u", "research/eval/run_codeqa.py", "--max-depth", "2", "--seed", str(args.seed)] + num_arg
    base_cmd = [PYTHON_EXE, "-u", "research/eval/run_codeqa_base.py", "--seed", str(args.seed)] + num_arg

    print("\nLaunching Phase 1 tasks...")
    p_d1 = run_command_logged(d1_cmd, logs_dir / "run_codeqa_d1.log")
    print(f" -> Launched RLM Depth-1 (PID: {p_d1.pid})")

    p_d2 = run_command_logged(d2_cmd, logs_dir / "run_codeqa_d2.log")
    print(f" -> Launched RLM Depth-2 (PID: {p_d2.pid})")

    p_base = run_command_logged(base_cmd, logs_dir / "run_codeqa_base.log")
    print(f" -> Launched Base Model (PID: {p_base.pid})")

    # Wait for Phase 1 to complete
    phase1_procs = [("Depth-1", p_d1), ("Depth-2", p_d2), ("Base Model", p_base)]
    for name, proc in phase1_procs:
        proc.wait()
        print(f"Phase 1 task '{name}' finished with exit code {proc.returncode}.")

    # Phase 2: Run Depth-0 at last
    print("\n" + "=" * 80)
    print("PHASE 1 COMPLETE. Starting Phase 2: RLM Depth-0 (Run at the end)")
    print("=" * 80)

    d0_cmd = [PYTHON_EXE, "-u", "research/eval/run_codeqa.py", "--max-depth", "0", "--seed", str(args.seed)] + num_arg
    p_d0 = run_command_logged(d0_cmd, logs_dir / "run_codeqa_d0.log")
    print(f" -> Launched RLM Depth-0 (PID: {p_d0.pid})")
    p_d0.wait()
    print(f"Phase 2 task 'Depth-0' finished with exit code {p_d0.returncode}.")

    # Terminate watchdog
    try:
        watchdog_proc.terminate()
    except Exception:
        pass

    print("\n" + "=" * 80)
    print("ALL CODEQA DEPTHS (D1, D2, BASE, D0) COMPLETED SUCCESSFULLY!")
    print("=" * 80)


if __name__ == "__main__":
    main()

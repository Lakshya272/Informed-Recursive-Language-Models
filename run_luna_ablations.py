#!/usr/bin/env python3
"""Sequential runner and self-healing auditor for Luna Ablation Suite (A1 - A4).

Ensures single-key Azure rate limit safety by executing strictly sequentially:
  1. Ablation A1: Vanilla RLM Baseline (Depth 1, M1/M2 disabled)
  2. Ablation A2: RLM + M1 Only (Depth auto via M1 classifier, M2 disabled)
  3. Ablation A3: RLM + M2 Only (Depth 1, M1 disabled, M2 active)
  4. Ablation A4: Proposed Full System (Depth 1, M1 + M2 active)

After each condition finishes, audits every task for 0 predictions, 429 errors,
or missing context hallucinations, reruns failed tasks until 100% clean,
and only then advances to the next ablation.
"""

import os
import subprocess
import sys
import time
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

REPO_ROOT = Path(__file__).resolve().parent
PYTHON_EXE = REPO_ROOT.parent / "rlm-main" / ".venv" / "Scripts" / "python.exe"
if not PYTHON_EXE.exists():
    PYTHON_EXE = Path(sys.executable)

BASE_URL = os.getenv("OPENAI_BASE_URL")
API_KEY = os.getenv("OPENAI_API_KEY")
MODEL_NAME = "gpt-5.6-luna"

RUNNER_SCRIPT = REPO_ROOT / "research" / "eval" / "run_phase_b_oolong_pairs.py"
AUDIT_SCRIPT = REPO_ROOT / "audit_luna_run.py"

from audit_luna_run import audit_directory


def execute_runner(extra_args: list[str], out_dir: Path) -> int:
    cmd = [
        str(PYTHON_EXE),
        "-u",
        str(RUNNER_SCRIPT),
        "--backend", "openai",
        "--base-url", BASE_URL,
        "--api-key", API_KEY,
        "--model-name", MODEL_NAME,
        "--output-dir", str(out_dir),
    ] + extra_args

    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    ret = subprocess.run(cmd, env=env)
    return ret.returncode


def run_and_verify_ablation(name: str, base_args: list[str], out_dir: Path, max_rerun_passes: int = 3) -> bool:
    out_dir.mkdir(parents=True, exist_ok=True)
    print("\n" + "=" * 80)
    print(f"STARTING ABLATION: {name}")
    print(f"Output Directory: {out_dir}")
    print(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)

    start_time = time.time()

    # Initial full run (resumes tasks that are already complete with positive scores)
    rc = execute_runner(base_args, out_dir)
    print(f"Initial run completed with exit code: {rc}")

    # Audit phase
    for attempt in range(1, max_rerun_passes + 1):
        print(f"\n[Audit Check #{attempt}] Verifying results in {out_dir.name}...")
        is_clean, bad_tasks = audit_directory(out_dir, expected_tasks=20)
        if is_clean:
            elapsed = time.time() - start_time
            print("\n" + "=" * 80)
            print(f"[SUCCESS] Ablation '{name}' PASSED AUDIT (20/20 tasks verified clean)!")
            print(f"Total time elapsed: {elapsed / 60.0:.2f} minutes")
            print("=" * 80)
            return True

        print(f"\n[ATTENTION] Audit found {len(bad_tasks)} task(s) needing rerun: {bad_tasks}")
        print(f"Launching targeted rerun pass {attempt}/{max_rerun_passes}...")
        time.sleep(5)

        task_arg = ",".join(str(t) for t in bad_tasks)
        rerun_args = base_args + ["--task-indices", task_arg]
        rerun_rc = execute_runner(rerun_args, out_dir)
        print(f"Rerun pass {attempt} finished with exit code {rerun_rc}")

    # Final audit check
    is_clean, remaining_bad = audit_directory(out_dir, expected_tasks=20)
    if is_clean:
        print(f"[SUCCESS] Ablation '{name}' passed after retries!")
        return True
    else:
        print(f"[ERROR] Ablation '{name}' still has unverified tasks: {remaining_bad}")
        return False


def main():
    print("================================================================================")
    print("         LUNA ABLATION SUITE (A1 - A4) SEQUENTIAL EXECUTION PIPELINE            ")
    print("================================================================================")
    print(f"Model: {MODEL_NAME}")
    print(f"Endpoint: {BASE_URL}")
    print(f"Python: {PYTHON_EXE}")
    print("Order: A1 (Vanilla) -> A2 (M1 Only) -> A3 (M2 Only) -> A4 (Full M1+M2)")
    print("================================================================================\n")

    ablations = [
        {
            "id": "A1",
            "name": "A1: Vanilla RLM Baseline (Depth 1, No M1/M2)",
            "args": ["--depth", "1", "--disable-m1-m2"],
            "out_dir": REPO_ROOT / "results" / "luna_eval" / "oolong_pairs_depth1_vanilla",
        },
        {
            "id": "A2",
            "name": "A2: RLM + M1 Only (Dynamic Depth, No M2)",
            "args": ["--disable-m2"],
            "out_dir": REPO_ROOT / "results" / "luna_eval" / "oolong_pairs_depth_auto_m1",
        },
        {
            "id": "A3",
            "name": "A3: RLM + M2 Only (Depth 1, No M1)",
            "args": ["--depth", "1", "--disable-m1"],
            "out_dir": REPO_ROOT / "results" / "luna_eval" / "oolong_pairs_depth1_m2",
        },
        {
            "id": "A4",
            "name": "A4: Proposed Full System (Depth 1, M1 + M2 Active)",
            "args": ["--depth", "1"],
            "out_dir": REPO_ROOT / "results" / "luna_eval" / "oolong_pairs_depth1_m1_m2",
        },
        {
            "id": "A1_D2",
            "name": "A1-D2: Vanilla RLM Baseline (Depth 2, No M1/M2)",
            "args": ["--depth", "2", "--disable-m1-m2"],
            "out_dir": REPO_ROOT / "results" / "luna_eval" / "oolong_pairs_depth2_vanilla",
        },
    ]

    for abl in ablations:
        print(f"\n>>> Starting Stage: {abl['name']} ...")
        success = run_and_verify_ablation(
            name=abl["name"],
            base_args=abl["args"],
            out_dir=abl["out_dir"],
        )
        if not success:
            print(f"[FATAL] Ablation {abl['id']} failed audit after retries. Pausing to avoid cascaded failure.")
            sys.exit(1)

        print(f"[DONE] {abl['id']} complete. Cooling down for 15s before next ablation...")
        time.sleep(15)

    print("\n" + "=" * 80)
    print("ALL 4 ABLATIONS (A1, A2, A3, A4) COMPLETED AND AUDITED CLEANLY!")
    print("=" * 80)


if __name__ == "__main__":
    main()

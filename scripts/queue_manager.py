"""Automated Queue Manager for Overnight OOLONG and OOLONG-Pairs Benchmarks.

Coordinates two independent GCP projects:
1. YOUR_GCP_PROJECT_ID:
   - Waits for ongoing OOLONG trec_coarse Depth-1 run to finish.
   - Automatically launches OOLONG-Pairs 32K Depth-1.
   - When complete, attempts to claim and run OOLONG-Pairs 32K Depth-0 if not yet claimed.

2. YOUR_GCP_PROJECT_ID:
   - Waits for ongoing OOLONG trec_coarse Depth-0 run to finish.
   - Automatically launches OOLONG-Pairs 32K Depth-2.
   - When complete, attempts to claim and run OOLONG-Pairs 32K Depth-0 if not yet claimed.

Safety & Power:
   - Keeps Windows host awake via SetThreadExecutionState.
   - Real-time logging to queue_manager.log and queue_status.json.
"""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PYTHON_EXE = sys.executable

MONITORED_RUNS = {
    "worker1": {
        "name": "Worker 1 (YOUR_GCP_PROJECT_ID)",
        "project_id": "YOUR_GCP_PROJECT_ID",
        "predecessor_dir": BASE_DIR / "results/vertex_paper_gemini_depth1/20260914T132242Z__vertex_openai__trec_coarse__ctx131072__d1__n50__seed42",
        "pairs_depth": 1,
    },
    "worker2": {
        "name": "Worker 2 (YOUR_GCP_PROJECT_ID)",
        "project_id": "YOUR_GCP_PROJECT_ID",
        "predecessor_dir": BASE_DIR / "results/vertex_paper_gemini_depth0/20260914T165152Z__vertex_openai__trec_coarse__ctx131072__d0__n50__seed42",
        "pairs_depth": 2,
    },
}

LOG_FILE = BASE_DIR / "logs/queue_manager.log"
STATUS_FILE = BASE_DIR / "logs/queue_status.json"
D0_CLAIM_FILE = BASE_DIR / "logs/queue_depth0_claimed.json"

LOG_LOCK = threading.Lock()
CLAIM_LOCK = threading.Lock()


def log(msg: str) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formatted = f"[{timestamp}] {msg}"
    with LOG_LOCK:
        print(formatted, flush=True)
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(formatted + "\n")


def update_status(worker_key: str, state: dict) -> None:
    with LOG_LOCK:
        STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
        current = {}
        if STATUS_FILE.exists():
            try:
                with open(STATUS_FILE, "r", encoding="utf-8") as f:
                    current = json.load(f)
            except Exception:
                current = {}
        current[worker_key] = {
            **state,
            "updated_at": datetime.now(UTC).isoformat(),
        }
        with open(STATUS_FILE, "w", encoding="utf-8") as f:
            json.dump(current, f, indent=2)


def keep_awake() -> None:
    if sys.platform == "win32":
        try:
            # ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001 | 0x00000040)
        except Exception as e:
            log(f"Warning: SetThreadExecutionState failed: {e}")


def is_run_completed(run_dir: Path) -> bool:
    status_path = run_dir / "status.json"
    if not status_path.exists():
        return False
    try:
        with open(status_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("status") == "completed"
    except Exception:
        return False


def get_completed_tasks_count(run_dir: Path) -> int:
    results_path = run_dir / "task_results.jsonl"
    if not results_path.exists():
        return 0
    try:
        count = 0
        with open(results_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        rec = json.loads(line)
                        if rec.get("status") == "completed":
                            count += 1
                    except Exception:
                        pass
        return count
    except Exception:
        return 0


def execute_pairs_run(max_depth: int, project_id: str, log_prefix: str) -> bool:
    cmd = [
        PYTHON_EXE,
        "-u",
        "-m",
        "research.eval.run_oolong_pairs",
        "--max-depth",
        str(max_depth),
        "--project-id",
        project_id,
        "--prompt-variant",
        "paper_gemini",
    ]
    log(f"{log_prefix}: Starting command: {' '.join(cmd)}")
    log_file_path = BASE_DIR / f"logs/pairs_d{max_depth}_{project_id}.log"
    log_file_path.parent.mkdir(parents=True, exist_ok=True)

    with open(log_file_path, "a", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd,
            cwd=str(BASE_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        for line in iter(proc.stdout.readline, ""):
            lf.write(line)
            lf.flush()
            if "completed!" in line.lower() or "running task" in line.lower() or "f1:" in line.lower():
                log(f"{log_prefix} [stdout]: {line.strip()}")
        proc.stdout.close()
        ret = proc.wait()

    if ret == 0:
        log(f"{log_prefix}: Completed successfully (exit code 0). Log: {log_file_path}")
        return True
    else:
        log(f"{log_prefix}: Process exited with error code {ret}. Log: {log_file_path}")
        return False


def run_worker(worker_key: str, config: dict) -> None:
    worker_name = config["name"]
    project_id = config["project_id"]
    pred_dir = config["predecessor_dir"]
    pairs_depth = config["pairs_depth"]

    log(f"[{worker_name}] Worker thread started. Monitoring {pred_dir.name}...")

    # Phase 1: Wait for ongoing predecessor run
    last_reported_count = -1
    while not is_run_completed(pred_dir):
        keep_awake()
        count = get_completed_tasks_count(pred_dir)
        if count != last_reported_count:
            last_reported_count = count
            log(f"[{worker_name}] Predecessor run progress: {count}/50 tasks completed.")
            update_status(worker_key, {
                "phase": "waiting_predecessor",
                "predecessor": pred_dir.name,
                "predecessor_completed_tasks": count,
            })
        time.sleep(15)

    log(f"[{worker_name}] Predecessor run {pred_dir.name} is COMPLETE!")

    # Phase 2: Run primary assigned pairs depth
    update_status(worker_key, {
        "phase": f"running_pairs_d{pairs_depth}",
        "project_id": project_id,
        "max_depth": pairs_depth,
    })
    log(f"[{worker_name}] Launching OOLONG-Pairs 32K (Depth-{pairs_depth}) on {project_id}...")
    success = execute_pairs_run(pairs_depth, project_id, f"[{worker_name} D{pairs_depth}]")

    if not success:
        log(f"[{worker_name}] Pairs Depth-{pairs_depth} encountered an error. Attempting retry...")
        time.sleep(10)
        success = execute_pairs_run(pairs_depth, project_id, f"[{worker_name} D{pairs_depth} RETRY]")

    # Phase 3: Claim and run Depth-0 if not already claimed
    claimed = False
    with CLAIM_LOCK:
        if not D0_CLAIM_FILE.exists():
            with open(D0_CLAIM_FILE, "w", encoding="utf-8") as f:
                json.dump({
                    "claimed_by": worker_key,
                    "project_id": project_id,
                    "claimed_at": datetime.now(UTC).isoformat(),
                }, f, indent=2)
            claimed = True

    if claimed:
        log(f"[{worker_name}] Successfully claimed OOLONG-Pairs Depth-0! Launching on {project_id}...")
        update_status(worker_key, {
            "phase": "running_pairs_d0",
            "project_id": project_id,
            "max_depth": 0,
        })
        success_d0 = execute_pairs_run(0, project_id, f"[{worker_name} D0]")
        if not success_d0:
            log(f"[{worker_name}] Pairs Depth-0 encountered an error. Retrying...")
            time.sleep(10)
            execute_pairs_run(0, project_id, f"[{worker_name} D0 RETRY]")
    else:
        log(f"[{worker_name}] OOLONG-Pairs Depth-0 was already claimed by another worker. Worker finished.")

    update_status(worker_key, {
        "phase": "finished",
        "finished_at": datetime.now(UTC).isoformat(),
    })
    log(f"[{worker_name}] Worker thread completed all assigned duties.")


def main() -> int:
    log("=" * 70)
    log("STARTING OVERNIGHT QUEUE MANAGER FOR OOLONG & OOLONG-PAIRS")
    log(f"Python executable: {PYTHON_EXE}")
    log(f"Base directory: {BASE_DIR}")
    log("=" * 70)

    keep_awake()

    threads = []
    for key, cfg in MONITORED_RUNS.items():
        t = threading.Thread(target=run_worker, args=(key, cfg), name=key)
        t.daemon = True
        t.start()
        threads.append(t)

    # Main loop keeps process alive and ensures host stays awake
    try:
        while any(t.is_alive() for t in threads):
            keep_awake()
            time.sleep(30)
    except KeyboardInterrupt:
        log("Queue Manager interrupted by user. Exiting.")
        return 1

    log("=" * 70)
    log("ALL QUEUED OVERNIGHT JOBS HAVE COMPLETED SUCCESSFULLY!")
    log("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

import json
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CODEQA_DIR = REPO_ROOT / "results" / "codeqa"

def scan_trajectory_calls(cond):
    t0 = time.time()
    run_dir = CODEQA_DIR / cond
    traj_dir = run_dir / "trajectories"
    
    traj_files = sorted(list(traj_dir.glob("*.jsonl")), key=lambda p: p.stat().st_mtime)

    total_tasks = 0
    tasks_with_rlm = 0
    tasks_with_llm = 0
    tasks_pure_python = 0
    total_rlm_calls = 0
    total_llm_calls = 0

    target_rlm = b'"call_type": "rlm_query"'
    target_llm = b'"call_type": "llm_query"'

    for tf in traj_files:
        if tf.stat().st_size < 1000:
            continue
            
        c_rlm = 0
        c_llm = 0
        with open(tf, "rb") as fp:
            while chunk := fp.read(4 * 1024 * 1024):
                c_rlm += chunk.count(target_rlm)
                c_llm += chunk.count(target_llm)

        total_tasks += 1
        if c_rlm > 0:
            tasks_with_rlm += 1
            total_rlm_calls += c_rlm
        if c_llm > 0:
            tasks_with_llm += 1
            total_llm_calls += c_llm
        if c_rlm == 0 and c_llm == 0:
            tasks_pure_python += 1

    print(f"Summary for {cond.upper()} (scanned {total_tasks} files in {time.time() - t0:.2f}s):")
    print(f"  Total rlm_query calls executed: {total_rlm_calls} (in {tasks_with_rlm} tasks)")
    print(f"  Total llm_query calls executed: {total_llm_calls} (in {tasks_with_llm} tasks)")
    print(f"  Tasks with 0 subcalls (pure Python REPL): {tasks_pure_python} / {total_tasks} ({tasks_pure_python/total_tasks*100:.1f}%)")
    print("-" * 60)

scan_trajectory_calls("depth-1")
scan_trajectory_calls("depth-2")

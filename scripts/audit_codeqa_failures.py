import glob
import json
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CODEQA_DIR = REPO_ROOT / "results" / "codeqa"

def audit_depth2_subcalls():
    d2_dir = CODEQA_DIR / "depth-2" / "trajectories"
    traj_files = sorted(list(d2_dir.glob("*.jsonl")), key=os.path.getmtime)
    print(f"Total Depth-2 trajectory files: {len(traj_files)}")

    rlm_query_calls = 0
    llm_query_calls = 0
    tasks_with_rlm = 0
    tasks_with_llm = 0
    tasks_pure_python = 0

    per_task_stats = []

    for tf in traj_files:
        has_rlm = False
        has_llm = False
        task_rlm_count = 0
        task_llm_count = 0
        iterations = 0
        
        with open(tf, "r", encoding="utf-8", errors="ignore") as fp:
            for line in fp:
                if not line.strip():
                    continue
                iterations += 1
                try:
                    step = json.loads(line)
                except Exception:
                    continue
                
                # Check code blocks
                cbs = step.get("code_blocks", [])
                for cb in cbs:
                    code = cb.get("code", "") if isinstance(cb, dict) else str(cb)
                    if "rlm_query" in code:
                        c = code.count("rlm_query")
                        task_rlm_count += c
                        has_rlm = True
                    if "llm_query" in code:
                        c = code.count("llm_query")
                        task_llm_count += c
                        has_llm = True

        if has_rlm:
            tasks_with_rlm += 1
            rlm_query_calls += task_rlm_count
        if has_llm:
            tasks_with_llm += 1
            llm_query_calls += task_llm_count
        if not has_rlm and not has_llm:
            tasks_pure_python += 1

        per_task_stats.append({
            "file": tf.name,
            "iterations": iterations,
            "rlm_query": task_rlm_count,
            "llm_query": task_llm_count,
        })

    print("=" * 60)
    print("DEPTH-2 SUBCALL USAGE AUDIT (Across all trajectories)")
    print(f"Total Trajectory Files Analyzed: {len(traj_files)}")
    print(f"Total rlm_query (2nd-level recursive sub-calls) invoked: {rlm_query_calls}")
    print(f"Tasks invoking rlm_query: {tasks_with_rlm} / {len(traj_files)} ({tasks_with_rlm/len(traj_files)*100:.1f}%)")
    print(f"Total llm_query (1-hop flat sub-calls) invoked: {llm_query_calls}")
    print(f"Tasks invoking llm_query: {tasks_with_llm} / {len(traj_files)} ({tasks_with_llm/len(traj_files)*100:.1f}%)")
    print(f"Tasks solving purely in Python REPL (0 sub-calls of any kind): {tasks_pure_python} / {len(traj_files)} ({tasks_pure_python/len(traj_files)*100:.1f}%)")
    print("=" * 60)

if __name__ == "__main__":
    audit_depth2_subcalls()

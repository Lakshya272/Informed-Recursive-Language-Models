#!/usr/bin/env python3
"""Prune heavy redundant variables (locals context copy) from trajectories with multiprocessing.

Preserves:
- metadata (environment, model, parameters)
- prompt & response (exact LLM dialogue turns)
- code executed
- stdout & stderr (up to 10KB)
- rlm_calls (nested subcall usages, prompts, outputs)
- final_answer and execution_time

Deletes:
- cb.result.locals (which duplicates the 100K-4M context variable on EVERY turn, wasting 90% of disk space).
"""

import glob
import json
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

def prune_trajectory_file(file_path):
    temp_path = file_path + ".tmp"
    modified = False
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as fin, \
             open(temp_path, "w", encoding="utf-8") as fout:
            for line in fin:
                if not line.strip():
                    continue
                try:
                    ev = json.loads(line)
                except Exception:
                    fout.write(line)
                    continue
                
                if ev.get("type") == "iteration":
                    cbs = ev.get("code_blocks", [])
                    for cb in cbs:
                        res = cb.get("result")
                        if isinstance(res, dict) and "locals" in res:
                            del res["locals"]
                            modified = True
                        if isinstance(res, dict) and "stdout" in res and len(res["stdout"]) > 10000:
                            res["stdout"] = res["stdout"][:10000] + "\n...[truncated long stdout]..."
                            modified = True
                    fout.write(json.dumps(ev) + "\n")
                else:
                    fout.write(line)
                    
        if modified:
            os.replace(temp_path, file_path)
        else:
            if os.path.exists(temp_path):
                os.remove(temp_path)
        return True, file_path
    except Exception as e:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass
        return False, f"{file_path}: {e}"

def main():
    root = pathlib.Path("results/luna_eval")
    files = list(root.glob("**/*.jsonl*"))
    traj_files = [str(f) for f in files if "task_results" not in f.name and "summary" not in f.name and not f.name.endswith(".tmp")]
    print(f"Found {len(traj_files)} trajectory files to prune...", flush=True)
    
    workers = min(8, os.cpu_count() or 4)
    print(f"Using {workers} parallel workers...", flush=True)
    
    completed = 0
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(prune_trajectory_file, f): f for f in traj_files}
        for fut in as_completed(futures):
            completed += 1
            ok, msg = fut.result()
            if not ok:
                print(f"Error: {msg}", flush=True)
            if completed % 100 == 0 or completed == len(traj_files):
                print(f"Progress: {completed}/{len(traj_files)} ({(completed/len(traj_files))*100:.1f}%)", flush=True)
                
    print("Pruning fully completed!", flush=True)

if __name__ == "__main__":
    main()

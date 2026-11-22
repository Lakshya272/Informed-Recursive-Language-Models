import json
from pathlib import Path

traj_dir = Path("results/codeqa/stripped_rlm_control/trajectories")
files = sorted(list(traj_dir.glob("*.jsonl")))

file_stats = []
total_llm = 0
total_rlm = 0

for f in files:
    llm_count = 0
    rlm_count = 0
    with open(f, "r", encoding="utf-8", errors="ignore") as lf:
        for line in lf:
            # Only check lines that have code execution
            if '"code"' in line or 'llm_query' in line or 'rlm_query' in line:
                llm_count += line.count("llm_query(") + line.count("llm_query_batched(")
                rlm_count += line.count("rlm_query(") + line.count("rlm_query_batched(")
    file_stats.append({
        "file": f.name,
        "llm_calls": llm_count,
        "rlm_calls": rlm_count,
    })
    total_llm += llm_count
    total_rlm += rlm_count

zero_call_files = [s for s in file_stats if s["llm_calls"] == 0 and s["rlm_calls"] == 0]
calling_files = [s for s in file_stats if s["llm_calls"] > 0]

print("=" * 80)
print(f"Total Trajectory Files:              {len(files)}")
print(f"Total llm_query subcalls (all files): {total_llm}")
print(f"Total rlm_query subcalls (all files): {total_rlm}")
print(f"Files with 0 subcalls (pure Python): {len(zero_call_files)} / {len(files)} ({len(zero_call_files)/len(files)*100:.1f}%)")
print(f"Files with >=1 subcalls:             {len(calling_files)} / {len(files)} ({len(calling_files)/len(files)*100:.1f}%)")
print("=" * 80)

import json
from pathlib import Path
from collections import defaultdict

run_dir = Path("results/codeqa/stripped_rlm_control")
traj_dir = run_dir / "trajectories"

with open(run_dir / "task_results.jsonl", encoding="utf-8") as f:
    task_results = [json.loads(l) for l in f if l.strip()]

# Match latest trajectory file to each task by question
file_matches = defaultdict(list)
all_traj_files = sorted(list(traj_dir.glob("*.jsonl")), key=lambda f: f.stat().st_mtime)

for tf in all_traj_files:
    with open(tf, encoding="utf-8", errors="ignore") as f:
        # read first 5000 chars
        header = f.read(5000)
        for r in task_results:
            q_snip = r["question"][:60]
            if q_snip in header:
                file_matches[r["task_id"]].append(tf)
                break

print(f"Matched {len(file_matches)} / 50 tasks to trajectory files")

task_subcalls = {}
pure_python = 0

for r in task_results:
    tid = r["task_id"]
    m_files = file_matches.get(tid, [])
    if not m_files:
        continue
    latest_file = m_files[-1]
    
    num_llm = 0
    with open(latest_file, encoding="utf-8", errors="ignore") as f:
        for line in f:
            if '"code"' in line:
                if "llm_query(" in line or "llm_query_batched(" in line:
                    num_llm += 1
    task_subcalls[tid] = num_llm
    if num_llm == 0:
        pure_python += 1

print("=" * 80)
print("LONGBENCH-V2 CODEQA: DEPTH-1 vs DEPTH-2 vs STRIPPED CONTROL")
print("=" * 80)
print(f"Total llm_query subcalls:    {sum(task_subcalls.values())}")
print(f"Pure-Python tasks (0 calls): {pure_python} / {len(task_subcalls)} ({pure_python/len(task_subcalls)*100:.1f}%)")
print(f"Tasks using subcalls:        {len(task_subcalls) - pure_python} / {len(task_subcalls)}")

import json
import re
from pathlib import Path

traj_dir = Path("results/codeqa/stripped_rlm_control/trajectories")
files = sorted(list(traj_dir.glob("*.jsonl")), key=lambda f: f.stat().st_mtime)

subcall_counts = []
pure_py = 0

for f in files:
    llm_subcalls_in_file = 0
    with open(f, "r", encoding="utf-8", errors="ignore") as lf:
        for line in lf:
            # Slices after "code_blocks":
            idx = line.find('"code_blocks":')
            if idx != -1:
                cb_section = line[idx:]
                # Check for llm_query calls in code execution
                matches = re.findall(r'llm_query(?:_batched)?\(', cb_section)
                llm_subcalls_in_file += len(matches)
    subcall_counts.append(llm_subcalls_in_file)
    if llm_subcalls_in_file == 0:
        pure_py += 1

print("=" * 80)
print(f"Total Trajectory Files:      {len(files)}")
print(f"Total llm_query Subcalls:    {sum(subcall_counts)}")
print(f"Files with 0 Subcalls:       {pure_py} / {len(files)} ({pure_py/len(files)*100:.1f}%)")
print(f"Files with >=1 Subcalls:     {len(files) - pure_py} / {len(files)} ({(len(files) - pure_py)/len(files)*100:.1f}%)")
print("=" * 80)

import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

def print_final_steps(traj_path, name):
    print(f"\n==================== {name} ====================")
    with open(traj_path, "r", encoding="utf-8") as f:
        lines = [json.loads(l) for l in f if l.strip()]
    
    # Iterate over last 10 iteration steps
    iter_steps = [s for s in lines if s.get("type") == "iteration"]
    for step in iter_steps[-6:]:
        it = step.get("iteration")
        resp = step.get("response", "")
        cbs = re.findall(r"```(?:repl|python)?\n(.*?)```", resp, re.DOTALL)
        if cbs:
            print(f"\n--- Iteration {it} ---")
            for cb in cbs:
                print(cb)
                print("-" * 30)

p15_32k = Path(r"results/oolong/pairs/20260914T213436Z__vertex_openai__oolong_pairs__ctx32768__d1__n20__YOUR_GCP_PROJECT_ID/trajectories/15_pairs_task_15/task_15_2026-09-15_08-09-29_b81a9cf6.jsonl")
p20_32k = Path(r"results/oolong/pairs/20260914T213436Z__vertex_openai__oolong_pairs__ctx32768__d1__n20__YOUR_GCP_PROJECT_ID/trajectories/20_pairs_task_20/task_20_2026-09-15_09-41-35_07c171f5.jsonl")

print_final_steps(p15_32k, "TASK 15 (32K)")
print_final_steps(p20_32k, "TASK 20 (32K)")

import json
import re
from pathlib import Path

def get_final_answer_and_locals(traj_file):
    with open(traj_file, "r", encoding="utf-8") as f:
        lines = [json.loads(l) for l in f if l.strip()]
    
    # Check last iterations
    for step in reversed(lines):
        if step.get("type") == "iteration":
            resp = step.get("response", "")
            # check if answer["ready"] = True
            if 'answer["ready"] = True' in resp or "answer['ready'] = True" in resp:
                return resp
    return "Not found"

p15_32k = Path(r"results/oolong/pairs/20260914T213436Z__vertex_openai__oolong_pairs__ctx32768__d1__n20__YOUR_GCP_PROJECT_ID/trajectories/15_pairs_task_15/task_15_2026-09-15_08-09-29_b81a9cf6.jsonl")
p20_32k = Path(r"results/oolong/pairs/20260914T213436Z__vertex_openai__oolong_pairs__ctx32768__d1__n20__YOUR_GCP_PROJECT_ID/trajectories/20_pairs_task_20/task_20_2026-09-15_09-41-35_07c171f5.jsonl")

print("=== Task 15 Final REPL Turn ===")
ans15 = get_final_answer_and_locals(p15_32k)
print(ans15[-3000:])

print("\n=== Task 20 Final REPL Turn ===")
ans20 = get_final_answer_and_locals(p20_32k)
print(ans20[-3000:])

import json
import pathlib
import numpy as np

p = pathlib.Path("results/luna_eval")
dirs = [d for d in p.iterdir() if d.is_dir() and (d / "task_results.jsonl").exists()]

print(f"{'Condition':<35} | {'Count':<6} | {'Mean Cost':<10} | {'Std Cost':<10}")
print("-" * 70)
for d in sorted(dirs, key=lambda x: x.name):
    lines = [json.loads(l) for l in (d / "task_results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    costs = [l.get("cost_usd", l.get("cost", 0)) for l in lines]
    if costs:
        m = np.mean(costs)
        s = np.std(costs)
        print(f"{d.name:<35} | {len(costs):<6} | ${m:.4f}    | ${s:.4f}")

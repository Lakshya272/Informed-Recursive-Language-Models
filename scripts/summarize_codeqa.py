import json
from pathlib import Path

codeqa_dir = Path("results/codeqa")

print("=" * 85)
print(f"{'Condition':<12} | {'Tasks':<6} | {'Accuracy':<10} | {'Mean Time':<10} | {'Mean Cost':<10} | {'Total Cost':<10}")
print("-" * 85)

for cond in ["baseline", "depth-0", "depth-1", "depth-2"]:
    p = codeqa_dir / cond / "task_results.jsonl"
    records = []
    with open(p, "r", encoding="utf-8", errors="ignore") as fp:
        for line in fp:
            if line.strip():
                records.append(json.loads(line))
    
    n = len(records)
    correct = sum(1 for r in records if r.get("is_correct") or r.get("score") == 1.0)
    acc = (correct / n * 100) if n else 0.0
    tot_cost = sum(r.get("total_cost_usd", 0.0) or 0.0 for r in records)
    mean_cost = (tot_cost / n) if n else 0.0
    mean_time = (sum(r.get("execution_time_s", 0.0) or 0.0 for r in records) / n) if n else 0.0
    
    print(f"{cond:<12} | {n:<6} | {correct}/{n} ({acc:5.1f}%) | {mean_time:7.1f}s | ${mean_cost:8.4f} | ${tot_cost:8.4f}")

print("=" * 85)

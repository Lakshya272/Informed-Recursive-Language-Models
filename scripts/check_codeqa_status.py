import json
from pathlib import Path

total_cost = 0.0
codeqa_dir = Path("results/codeqa")

for cond_dir in sorted(codeqa_dir.iterdir()):
    if not cond_dir.is_dir() or cond_dir.name == "logs":
        continue
    
    seen_tasks = {}
    for f in sorted(cond_dir.glob("task_results*.jsonl")):
        with open(f, "r", encoding="utf-8", errors="ignore") as fp:
            for line in fp:
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                    tid = str(data.get("task_id"))
                    seen_tasks[tid] = data
                except Exception:
                    pass
                    
    subtotal = sum((d.get("total_cost_usd", 0.0) or 0.0) for d in seen_tasks.values())
    correct = sum(1 for d in seen_tasks.values() if d.get("is_correct") or d.get("score") == 1.0)
    total = len(seen_tasks)
    total_cost += subtotal
    acc = (correct / total * 100) if total > 0 else 0
    print(f"{cond_dir.name:10s}: {total:2d}/50 tasks | Acc: {correct:2d}/{total:2d} ({acc:5.1f}%) | Spend: ${subtotal:.4f}")

print(f"\nTotal CodeQA Spend so far: ${total_cost:.4f} / $50.00 budget ({total_cost/50.0*100:.1f}%)")
print(f"Remaining CodeQA budget: ${50.00 - total_cost:.4f}")


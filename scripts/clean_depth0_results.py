import json
from pathlib import Path

p = Path("results/codeqa/depth-0/task_results.jsonl")
if p.exists():
    with open(p, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    valid_records = []
    dropped_records = []
    for r in records:
        # A task that had execution/connection error resulted in empty pred_answer
        if not r.get("pred_answer") and r.get("total_cost_usd", 0) == 0.0:
            dropped_records.append(r["task_id"])
        else:
            valid_records.append(r)

    print(f"Total records: {len(records)}")
    print(f"Valid records kept: {len(valid_records)}")
    print(f"Dropped network error records to re-run: {len(dropped_records)} -> {dropped_records}")

    with open(p, "w", encoding="utf-8") as f:
        for r in valid_records:
            f.write(json.dumps(r) + "\n")
    print("Cleaned task_results.jsonl successfully.")

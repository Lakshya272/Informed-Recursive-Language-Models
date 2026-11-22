import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CODEQA_DIR = REPO_ROOT / "results" / "codeqa"

# Load task results
with open(CODEQA_DIR / "depth-1" / "task_results.jsonl", "r", encoding="utf-8") as f:
    d1_records = {json.loads(l)["task_id"]: json.loads(l) for l in f if l.strip()}

with open(CODEQA_DIR / "depth-2" / "task_results.jsonl", "r", encoding="utf-8") as f:
    d2_records = {json.loads(l)["task_id"]: json.loads(l) for l in f if l.strip()}

failing_ids = set()
for tid, r in d1_records.items():
    if not r.get("is_correct") and r.get("score") != 1.0:
        failing_ids.add(tid)
for tid, r in d2_records.items():
    if not r.get("is_correct") and r.get("score") != 1.0:
        failing_ids.add(tid)

print(f"Total unique failing tasks across Depth-1 and Depth-2: {len(failing_ids)}")

for tid in sorted(failing_ids):
    r1 = d1_records.get(tid, {})
    r2 = d2_records.get(tid, {})
    
    print("=" * 80)
    print(f"TASK ID: {tid}")
    print(f"Question: {r1.get('question', r2.get('question'))}")
    print(f"Gold Index: {r1.get('gold_index')} | Letter: {r1.get('gold_letter')}")
    print(f"Choices:")
    for ci, c in enumerate(r1.get("choices", [])):
        print(f"  [{ci}] {c}")
    print(f"Depth-1: Correct={r1.get('is_correct')} | Pred={r1.get('pred_answer')} | Time={r1.get('execution_time_s'):.1f}s | Cost=${r1.get('total_cost_usd'):.4f}")
    print(f"Depth-2: Correct={r2.get('is_correct')} | Pred={r2.get('pred_answer')} | Time={r2.get('execution_time_s'):.1f}s | Cost=${r2.get('total_cost_usd'):.4f}")

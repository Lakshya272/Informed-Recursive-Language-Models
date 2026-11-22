import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CODEQA_DIR = REPO_ROOT / "results" / "codeqa"

def load_failures(cond):
    p = CODEQA_DIR / cond / "task_results.jsonl"
    fails = []
    with open(p, "r", encoding="utf-8", errors="ignore") as fp:
        for line in fp:
            if not line.strip():
                continue
            r = json.loads(line)
            if not r.get("is_correct") and r.get("score", 0) != 1.0:
                fails.append(r)
    return fails

d1_fails = load_failures("depth-1")
d2_fails = load_failures("depth-2")

print("=" * 80)
print(f"DEPTH-1 FAILURES (Total: {len(d1_fails)} / 50)")
print("=" * 80)
for idx, f in enumerate(d1_fails, 1):
    print(f"[{idx}] Task ID: {f['task_id']}")
    print(f"    Context Length: {f['context_length_chars']:,} chars | Time: {f['execution_time_s']:.1f}s | Cost: ${f['total_cost_usd']:.4f}")
    print(f"    Gold: {f['gold_index']} ({f['gold_letter']}) | Pred: '{f['pred_answer']}'")
    print(f"    Question: {f['question'][:200]}...")
    print(f"    Choices:")
    for ci, c in enumerate(f['choices']):
        print(f"      [{ci}] {c[:100]}...")
    print()

print("=" * 80)
print(f"DEPTH-2 FAILURES (Total: {len(d2_fails)} / 50)")
print("=" * 80)
for idx, f in enumerate(d2_fails, 1):
    print(f"[{idx}] Task ID: {f['task_id']}")
    print(f"    Context Length: {f['context_length_chars']:,} chars | Time: {f['execution_time_s']:.1f}s | Cost: ${f['total_cost_usd']:.4f}")
    print(f"    Gold: {f['gold_index']} ({f['gold_letter']}) | Pred: '{f['pred_answer']}'")
    print(f"    Question: {f['question'][:200]}...")
    print(f"    Choices:")
    for ci, c in enumerate(f['choices']):
        print(f"      [{ci}] {c[:100]}...")
    print()

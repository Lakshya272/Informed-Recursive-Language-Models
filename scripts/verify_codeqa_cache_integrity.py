import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.eval.codeqa import load_tasks, DEFAULT_DATA_PATH
data_path = DEFAULT_DATA_PATH
cache_path = data_path.parent / "codeqa_tasks_cache.json"

print(f"Data path: {data_path}")
print(f"Cache path: {cache_path}")

# Load raw from data.json directly (bypassing cache)
print("Loading directly from data.json (original un-cached loader logic)...")
with open(data_path, "r", encoding="utf-8") as f:
    raw_data = json.load(f)

raw_codeqa_items = []
for item in raw_data:
    domain = item.get("domain", "").lower()
    subtask = item.get("subtask", item.get("category", "")).lower()
    is_codeqa = (
        "code" in domain or 
        "code" in subtask or 
        "repository" in subtask or
        item.get("task", "").lower() == "codeqa"
    )
    if is_codeqa:
        raw_codeqa_items.append(item)

# Load from cache
print("Loading from codeqa_tasks_cache.json...")
with open(cache_path, "r", encoding="utf-8") as f:
    cached_codeqa_items = json.load(f)

print(f"\nItem count check: raw = {len(raw_codeqa_items)}, cached = {len(cached_codeqa_items)}")
assert len(raw_codeqa_items) == len(cached_codeqa_items), "Length mismatch!"

# Check order and byte-identity of each item
all_identical = True
for idx, (raw_it, cached_it) in enumerate(zip(raw_codeqa_items, cached_codeqa_items)):
    raw_id = raw_it.get("_id", raw_it.get("id"))
    cached_id = cached_it.get("_id", cached_it.get("id"))
    if raw_id != cached_id:
        print(f"Mismatch at index {idx}: raw_id={raw_id} vs cached_id={cached_id}")
        all_identical = False
        break
    
    # Check JSON dump equivalence
    raw_json_str = json.dumps(raw_it, sort_keys=True)
    cached_json_str = json.dumps(cached_it, sort_keys=True)
    if raw_json_str != cached_json_str:
        print(f"Content difference at index {idx} (ID: {raw_id})!")
        all_identical = False
        break

if all_identical:
    print("SUCCESS: Every single task in codeqa_tasks_cache.json is byte-identical in content and in exact same order!")

# Now test load_tasks(seed=42) output identity
tasks_from_cache = load_tasks(seed=42)
print(f"load_tasks(seed=42) produced {len(tasks_from_cache)} tasks.")
print("First 3 task IDs:", [t.task_id for t in tasks_from_cache[:3]])
print("Last 3 task IDs:", [t.task_id for t in tasks_from_cache[-3:]])

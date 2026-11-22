import json
from pathlib import Path
from research.eval.oolong_pairs import _build_task_definitions, load_pairs_tasks

defs = _build_task_definitions()
print(f"Total task definitions in _build_task_definitions(): {len(defs)}")
for d in defs:
    print(f"ID {d['id']:2d}: {d['title']}")

print("\n--- Checking Task 10 specifically ---")
t10 = [d for d in defs if d['id'] == 10][0]
print("Title:", t10['title'])
print("Type:", t10['type'])
print("Query:", t10['query'])

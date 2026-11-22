import json
from pathlib import Path

all_fails = [
    '66ebd3ba5a08c7b9b35e0446',
    '66ebdd1c5a08c7b9b35e113b',
    '66ec3644821e116aacb1c312',
    '66f40c5e821e116aacb30ad2',
    '66f57379821e116aacb33b7a',
    '66fa6702bb02136c067c6abb',
    '66fa788abb02136c067c6d75',
    '66fa7c81bb02136c067c6e09',
    '6708ae87bb02136c067d1847',
    '66ecf139821e116aacb1e0e1',
    '66f39ac5821e116aacb2da81',
    '66fa700bbb02136c067c6c06',
    '670cb73fbb02136c067d2502'
]

with open('data/longbench_v2/codeqa_tasks_cache.json', encoding='utf-8') as f:
    task_cache = {t['_id']: t for t in json.load(f)}

for i, tid in enumerate(all_fails, 1):
    t = task_cache[tid]
    print(f"=== [{i:02d}] Task ID: {tid} ===")
    print(f"Question: {t['question']}")
    print("Choices:")
    for c_idx, c in enumerate(['choice_A', 'choice_B', 'choice_C', 'choice_D']):
        print(f"  [{c_idx}] ({c[-1]}): {t.get(c)}")
    print(f"Gold: {t['answer']}")
    print()

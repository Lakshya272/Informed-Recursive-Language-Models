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

def get_res(cond, tid):
    p = Path('results/codeqa') / cond / 'task_results.jsonl'
    with open(p, encoding='utf-8', errors='ignore') as f:
        for l in f:
            r = json.loads(l)
            if r['task_id'] == tid:
                return r
    return None

print('Total unique failure tasks:', len(all_fails))
for i, tid in enumerate(all_fails, 1):
    t = task_cache[tid]
    r1 = get_res('depth-1', tid)
    r2 = get_res('depth-2', tid)
    c1 = r1.get('is_correct') or r1.get('score') == 1.0
    c2 = r2.get('is_correct') or r2.get('score') == 1.0
    status = 'BOTH FAIL' if (not c1 and not c2) else ('D1 ONLY FAIL' if not c1 else 'D2 ONLY FAIL')
    q = t['question'].replace('\n', ' ')[:100]
    ans = t['answer']
    p1 = r1.get('pred_answer') if r1 else 'N/A'
    p2 = r2.get('pred_answer') if r2 else 'N/A'
    print(f"[{i:02d}] {tid} | Status: {status}")
    print(f"     Question: {q}...")
    print(f"     Gold: {ans} | D1 pred: {p1} | D2 pred: {p2}")

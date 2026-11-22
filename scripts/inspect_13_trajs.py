import json
from pathlib import Path

REPO_ROOT = Path(r"C:\path\to\project\Downloads\Recursive language models\rlm-main-openai-vertex")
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

def inspect_trajectory(cond, tid):
    p = REPO_ROOT / "results/codeqa" / cond / "trajectories"
    tfiles = sorted(list(p.glob(f"*{tid}*.jsonl")), key=lambda f: f.stat().st_mtime)
    if not tfiles:
        # try matching by question snippet
        q_snip = task_cache[tid]['question'][:50]
        for f in p.glob("*.jsonl"):
            with open(f, encoding='utf-8', errors='ignore') as fp:
                txt = fp.read(4000)
                if q_snip in txt:
                    tfiles.append(f)
    if not tfiles:
        return "No trajectory file found"
    tf = tfiles[-1]
    # Read last few steps
    with open(tf, 'r', encoding='utf-8', errors='ignore') as fp:
        lines = [l for l in fp if l.strip()]
    
    summary = []
    summary.append(f"File: {tf.name} ({len(lines)} steps)")
    for i in range(max(0, len(lines)-3), len(lines)):
        try:
            s = json.loads(lines[i])
            fa = s.get('final_answer')
            if fa:
                summary.append(f"  Step {i} final_answer: {fa}")
            for cb in s.get('code_blocks', []):
                code = cb.get('code', '').strip().replace('\n', ' ')[:100]
                summary.append(f"  Step {i} code: {code}")
        except Exception:
            pass
    return "\n".join(summary)

for tid in all_fails:
    print(f"==================== {tid} ====================")
    t = task_cache[tid]
    print(f"Question: {t['question'][:120]}...")
    print(f"Gold: {t['answer']}")
    print("--- D1 Trajectory ---")
    print(inspect_trajectory('depth-1', tid))
    print("--- D2 Trajectory ---")
    print(inspect_trajectory('depth-2', tid))
    print()

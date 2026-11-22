import json
from pathlib import Path

for cond in ['depth-1', 'depth-2']:
    for f in Path(f'results/codeqa/{cond}/trajectories').glob('*.jsonl'):
        found = False
        with open(f, 'r', encoding='utf-8', errors='ignore') as fp:
            for line in fp:
                if '"call_type": "llm_query"' in line:
                    data = json.loads(line)
                    def find_path(obj, path=''):
                        if isinstance(obj, dict):
                            for k, v in obj.items():
                                if k == 'call_type':
                                    print(f"[{cond}] In {f.name}: path = {path}.call_type = {v}")
                                find_path(v, f"{path}.{k}")
                        elif isinstance(obj, list):
                            for i, item in enumerate(obj):
                                find_path(item, f"{path}[{i}]")
                    find_path(data)
                    found = True
                    break
        if found:
            break

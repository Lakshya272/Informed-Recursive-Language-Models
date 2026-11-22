import glob
import re
import json
from pathlib import Path

for cond in ['depth-1', 'depth-2']:
    files = sorted(glob.glob(f'results/codeqa/{cond}/trajectories/*.jsonl'))
    call_type_llm = 0
    regex_in_code = 0
    raw_str_in_code = 0
    tasks_with_call = 0
    tasks_with_regex = 0
    tasks_with_str = 0
    
    # Also track per-file stats
    for f in files:
        f_call_type = 0
        f_regex = 0
        f_str = 0
        with open(f, 'rb') as fp:
            content = fp.read()
            f_call_type = content.count(b'"call_type": "llm_query"')
        
        # Now check json iterations
        with open(f, 'r', encoding='utf-8', errors='ignore') as fp:
            for line in fp:
                try:
                    data = json.loads(line)
                    if data.get('type') == 'iteration':
                        for cb in data.get('code_blocks', []):
                            code = cb.get('code', '') if isinstance(cb, dict) else str(cb)
                            f_str += code.count('llm_query')
                            f_regex += len(re.findall(r'\bllm_query\s*\(', code))
                except:
                    pass
        
        call_type_llm += f_call_type
        regex_in_code += f_regex
        raw_str_in_code += f_str
        if f_call_type > 0: tasks_with_call += 1
        if f_regex > 0: tasks_with_regex += 1
        if f_str > 0: tasks_with_str += 1

    print(f"=== {cond.upper()} ({len(files)} files) ===")
    print(f"1. Execution log ('call_type': 'llm_query'): {call_type_llm} calls across {tasks_with_call} files (0-call files: {len(files)-tasks_with_call})")
    print(f"2. Regex function calls in code blocks ('llm_query('): {regex_in_code} calls across {tasks_with_regex} files (0-call files: {len(files)-tasks_with_regex})")
    print(f"3. Raw string 'llm_query' in code blocks: {raw_str_in_code} mentions across {tasks_with_str} files (0-call files: {len(files)-tasks_with_str})")

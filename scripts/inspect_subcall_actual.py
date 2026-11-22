import glob
import json
import os
import re

files = sorted(glob.glob("results/codeqa/depth-2/trajectories/*.jsonl"), key=os.path.getsize)

total_actual_rlm_calls = 0
total_actual_llm_calls = 0
tasks_with_actual_rlm = 0
tasks_with_actual_llm = 0
pure_python_tasks = 0

rlm_call_details = []

for idx, f in enumerate(files, 1):
    file_rlm = 0
    file_llm = 0
    
    with open(f, "r", encoding="utf-8", errors="ignore") as fp:
        for line in fp:
            if not line.strip():
                continue
            try:
                # To avoid parsing giant prompts in json.loads, extract only "code_blocks": [...]
                # code blocks are within `"code_blocks": [...]`
                idx_cb = line.find('"code_blocks":')
                if idx_cb == -1:
                    continue
                # extract snippet around code_blocks
                sub = line[idx_cb:]
                # find actual calls in python code: rlm_query(
                # Pattern: rlm_query( with optional whitespace
                rlm_matches = re.findall(r'rlm_query\s*\(', sub)
                llm_matches = re.findall(r'llm_query\s*\(', sub)
                
                if rlm_matches:
                    file_rlm += len(rlm_matches)
                    rlm_call_details.append((f, sub[:300]))
                if llm_matches:
                    file_llm += len(llm_matches)
            except Exception:
                pass
                
    if file_rlm > 0:
        tasks_with_actual_rlm += 1
        total_actual_rlm_calls += file_rlm
    if file_llm > 0:
        tasks_with_actual_llm += 1
        total_actual_llm_calls += file_llm
    if file_rlm == 0 and file_llm == 0:
        pure_python_tasks += 1

print(f"Scanned {len(files)} trajectory files.")
print(f"ACTUAL CODE CALLS:")
print(f"  Total rlm_query calls in model code: {total_actual_rlm_calls} across {tasks_with_actual_rlm} tasks")
print(f"  Total llm_query calls in model code: {total_actual_llm_calls} across {tasks_with_actual_llm} tasks")
print(f"  Tasks with 0 subcalls (pure python REPL): {pure_python_tasks} / {len(files)}")

if rlm_call_details:
    print("\nSample rlm_query calls found:")
    for f, snippet in rlm_call_details[:5]:
        print(f"File: {f}")
        print(f"Snippet: {snippet[:200]}\n")

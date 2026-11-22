import json
import os
import re
from pathlib import Path
from collections import defaultdict

def audit_condition(cond_name):
    cond_dir = Path(f"results/codeqa/{cond_name}")
    results_path = cond_dir / "task_results.jsonl"
    traj_dir = cond_dir / "trajectories"
    
    with open(results_path, "r", encoding="utf-8") as f:
        clean_records = [json.loads(l) for l in f if l.strip()]
    
    print(f"\n=======================================================")
    print(f"AUDITING {cond_name.upper()}: {len(clean_records)} clean records in task_results.jsonl")
    print(f"=======================================================")
    
    traj_files = sorted(list(traj_dir.glob("*.jsonl")), key=lambda p: p.stat().st_mtime)
    print(f"Total trajectory files found: {len(traj_files)}")
    
    file_info = []
    
    for tf in traj_files:
        size = tf.stat().st_size
        mtime = tf.stat().st_mtime
        if size < 1000:
            continue
            
        # 1. Read first 64KB to find matching question snippet
        with open(tf, "rb") as fp:
            head = fp.read(65536).decode("utf-8", errors="ignore")
            
        matched_tid = None
        for cr in clean_records:
            q_snip = cr["question"][:60]
            if q_snip in head:
                matched_tid = cr["task_id"]
                break
        if not matched_tid:
            # Try second snippet
            for cr in clean_records:
                q_snip = cr["question"][20:80]
                if q_snip in head:
                    matched_tid = cr["task_id"]
                    break
        
        # 2. Fast chunk scan for call_type and mentions
        call_type_llm = 0
        call_type_rlm = 0
        regex_llm = 0
        raw_str_llm = 0
        
        with open(tf, "rb") as fp:
            while chunk := fp.read(4 * 1024 * 1024):
                call_type_llm += chunk.count(b'"call_type": "llm_query"')
                call_type_rlm += chunk.count(b'"call_type": "rlm_query"')
                raw_str_llm += chunk.count(b'llm_query')
                regex_llm += len(re.findall(rb'llm_query\s*\(', chunk))
                
        file_info.append({
            "path": tf,
            "filename": tf.name,
            "task_id": matched_tid,
            "size": size,
            "mtime": mtime,
            "call_type_llm": call_type_llm,
            "call_type_rlm": call_type_rlm,
            "regex_llm": regex_llm,
            "raw_str_llm": raw_str_llm,
        })

    # Group by task_id
    task_map = defaultdict(list)
    unmatched = []
    for fi in file_info:
        if fi["task_id"]:
            task_map[fi["task_id"]].append(fi)
        else:
            unmatched.append(fi)
            
    print(f"Mapped {len(task_map)} unique tasks across {len(file_info)} non-empty files. Unmatched files: {len(unmatched)}")
    
    # Analyze clean matched 50 tasks (taking latest run for tasks with multiple attempts)
    clean_chosen = {}
    superseded = []
    for tid, flist in task_map.items():
        flist.sort(key=lambda x: x["mtime"])
        clean_chosen[tid] = flist[-1]
        if len(flist) > 1:
            superseded.extend(flist[:-1])
            
    print(f"Tasks with multiple attempts: {len(task_map) - (len(file_info) - len(superseded) - len(unmatched))}")
    print(f"Superseded attempts: {len(superseded)}")
    
    # Metrics on clean chosen N=50
    calls_exec = sum(fi["call_type_llm"] for fi in clean_chosen.values())
    zero_exec = sum(1 for fi in clean_chosen.values() if fi["call_type_llm"] == 0)
    tasks_with_exec = sum(1 for fi in clean_chosen.values() if fi["call_type_llm"] > 0)
    
    regex_calls = sum(fi["regex_llm"] for fi in clean_chosen.values())
    zero_regex = sum(1 for fi in clean_chosen.values() if fi["regex_llm"] == 0)
    
    raw_str_calls = sum(fi["raw_str_llm"] for fi in clean_chosen.values())
    zero_raw_str = sum(1 for fi in clean_chosen.values() if fi["raw_str_llm"] == 0)
    
    rlm_calls = sum(fi["call_type_rlm"] for fi in clean_chosen.values())
    
    print("\n--- RESULTS ON CLEAN MATCHED N=50 TASKS ---")
    print(f"rlm_query (recursive calls): {rlm_calls}")
    print(f"Method 1 (Execution log 'call_type': 'llm_query'):")
    print(f"  Total calls: {calls_exec} across {tasks_with_exec} tasks")
    print(f"  Zero-call tasks: {zero_exec} / {len(clean_chosen)} ({zero_exec / len(clean_chosen) * 100:.1f}%)")
    print(f"Method 2 (Regex function calls 'llm_query(' in code/logs):")
    print(f"  Total calls: {regex_calls}")
    print(f"  Zero-call tasks: {zero_regex} / {len(clean_chosen)} ({zero_regex / len(clean_chosen) * 100:.1f}%)")
    print(f"Method 3 (Raw string count 'llm_query'):")
    print(f"  Total mentions: {raw_str_calls}")
    print(f"  Zero-mention tasks: {zero_raw_str} / {len(clean_chosen)} ({zero_raw_str / len(clean_chosen) * 100:.1f}%)")

    # Also compute ALL files (including superseded)
    all_calls_exec = sum(fi["call_type_llm"] for fi in file_info)
    all_zero_exec = sum(1 for fi in file_info if fi["call_type_llm"] == 0)
    print("\n--- RESULTS ON ALL NON-EMPTY FILES (N={len(file_info)}) ---")
    print(f"Method 1 (call_type): Total calls = {all_calls_exec}, 0-call files = {all_zero_exec}")
    
    return clean_chosen, superseded, unmatched

d1_clean, d1_sup, d1_unm = audit_condition("depth-1")
d2_clean, d2_sup, d2_unm = audit_condition("depth-2")

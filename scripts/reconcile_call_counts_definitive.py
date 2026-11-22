import json
import os
from pathlib import Path
from collections import defaultdict

def run_audit():
    for cond in ['depth-1', 'depth-2']:
        cond_dir = Path(f"results/codeqa/{cond}")
        results_file = cond_dir / "task_results.jsonl"
        with open(results_file, "r", encoding="utf-8") as f:
            clean_records = [json.loads(l) for l in f if l.strip()]
            
        traj_dir = cond_dir / "trajectories"
        traj_files = sorted(list(traj_dir.glob("*.jsonl")), key=lambda p: p.stat().st_mtime)
        
        # Map each trajectory to a clean record by question or task_id
        parsed_files = []
        for tf in traj_files:
            if tf.stat().st_size < 1000:
                continue
            with open(tf, "r", encoding="utf-8", errors="ignore") as fp:
                first_line = fp.readline()
                second_line = fp.readline()
            
            matched_tid = None
            for cr in clean_records:
                q = cr["question"]
                if q[:50] in second_line or q[20:70] in second_line or q[-50:] in second_line:
                    matched_tid = cr["task_id"]
                    break
            
            # Now parse iterations
            executed_llm_calls = 0
            executed_rlm_calls = 0
            code_str_llm_mentions = 0
            code_str_rlm_mentions = 0
            
            with open(tf, "r", encoding="utf-8", errors="ignore") as fp:
                for line in fp:
                    try:
                        data = json.loads(line)
                        if data.get("type") == "iteration":
                            for cb in data.get("code_blocks", []):
                                if isinstance(cb, dict):
                                    code = cb.get("code", "")
                                    code_str_llm_mentions += code.count("llm_query")
                                    code_str_rlm_mentions += code.count("rlm_query")
                                    res = cb.get("result")
                                    if isinstance(res, dict):
                                        rlm_calls_list = res.get("rlm_calls", [])
                                        for rc in rlm_calls_list:
                                            ct = rc.get("call_type")
                                            if ct == "llm_query":
                                                executed_llm_calls += 1
                                            elif ct == "rlm_query":
                                                executed_rlm_calls += 1
                    except:
                        pass
                        
            parsed_files.append({
                "file": tf,
                "filename": tf.name,
                "mtime": tf.stat().st_mtime,
                "task_id": matched_tid,
                "executed_llm": executed_llm_calls,
                "executed_rlm": executed_rlm_calls,
                "code_str_llm": code_str_llm_mentions,
                "code_str_rlm": code_str_rlm_mentions,
            })
            
        # Match to the 50 clean tasks
        task_to_files = defaultdict(list)
        for pf in parsed_files:
            if pf["task_id"]:
                task_to_files[pf["task_id"]].append(pf)
                
        # Take latest run for each clean task
        clean_chosen = {}
        for tid in [cr["task_id"] for cr in clean_records]:
            flist = task_to_files.get(tid, [])
            if flist:
                flist.sort(key=lambda x: x["mtime"])
                clean_chosen[tid] = flist[-1]
            else:
                print(f"Warning: could not match task {tid}")
                
        print(f"\n==================================================================")
        print(f"DEFINITIVE SUB-CALL BREAKDOWN FOR {cond.upper()} (N={len(clean_chosen)})")
        print(f"==================================================================")
        
        # Metric 1: ACTUALLY EXECUTED runtime calls
        tot_exec_llm = sum(x["executed_llm"] for x in clean_chosen.values())
        tot_exec_rlm = sum(x["executed_rlm"] for x in clean_chosen.values())
        tasks_with_exec = sum(1 for x in clean_chosen.values() if x["executed_llm"] > 0)
        tasks_zero_exec = sum(1 for x in clean_chosen.values() if x["executed_llm"] == 0 and x["executed_rlm"] == 0)
        
        # Metric 2: Raw string code.count("llm_query")
        tot_code_llm = sum(x["code_str_llm"] for x in clean_chosen.values())
        tot_code_rlm = sum(x["code_str_rlm"] for x in clean_chosen.values())
        tasks_with_code = sum(1 for x in clean_chosen.values() if x["code_str_llm"] > 0)
        tasks_zero_code = sum(1 for x in clean_chosen.values() if x["code_str_llm"] == 0 and x["code_str_rlm"] == 0)
        
        print(f"METRIC A: ACTUALLY EXECUTED CALLS (from cb['result']['rlm_calls']):")
        print(f"  Total executed llm_query calls: {tot_exec_llm} across {tasks_with_exec} tasks")
        print(f"  Total executed rlm_query calls: {tot_exec_rlm}")
        print(f"  Tasks with ZERO executed sub-calls: {tasks_zero_exec} / {len(clean_chosen)} ({tasks_zero_exec/len(clean_chosen)*100:.1f}%)")
        print()
        print(f"METRIC B: CODE STRING MENTIONS (code.count('llm_query')):")
        print(f"  Total string occurrences in code blocks: {tot_code_llm} across {tasks_with_code} tasks")
        print(f"  Total rlm_query string occurrences: {tot_code_rlm}")
        print(f"  Tasks with ZERO string mentions: {tasks_zero_code} / {len(clean_chosen)} ({tasks_zero_code/len(clean_chosen)*100:.1f}%)")
        
        # Discrepancy details
        diff_tasks = [
            (tid, x["executed_llm"], x["code_str_llm"])
            for tid, x in clean_chosen.items()
            if x["executed_llm"] != x["code_str_llm"]
        ]
        if diff_tasks:
            print(f"\nTasks where string count != executed calls ({len(diff_tasks)} tasks):")
            for tid, ex, cd in diff_tasks:
                print(f"  Task {tid[:8]}: Executed = {ex}, Code string = {cd} (diff = {cd - ex:+d})")

run_audit()

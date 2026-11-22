import json
import os
from pathlib import Path

REPO_ROOT = Path(r"C:\path\to\project\Downloads\Recursive language models\rlm-main-openai-vertex")
D2_DIR = REPO_ROOT / "results" / "codeqa" / "depth-2"
D2_RESULTS = D2_DIR / "task_results.jsonl"
D2_TRAJ_DIR = D2_DIR / "trajectories"

# Load the clean 50 tasks from task_results.jsonl
clean_records = []
clean_task_ids = set()
with open(D2_RESULTS, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            rec = json.loads(line)
            clean_records.append(rec)
            clean_task_ids.add(str(rec.get("task_id")))

print(f"Clean task_results.jsonl count: {len(clean_records)} tasks (unique IDs: {len(clean_task_ids)})")

# List all trajectory files
traj_files = sorted(list(D2_TRAJ_DIR.glob("*.jsonl")), key=os.path.getmtime)
print(f"Total trajectory files on disk: {len(traj_files)}")

# Map each trajectory file to task_id
file_to_task = {}
task_to_files = {}

for tf in traj_files:
    tid = None
    with open(tf, "r", encoding="utf-8", errors="ignore") as fp:
        for line in fp:
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                # Look for user prompt or task_id
                if data.get("type") == "iteration":
                    prompt_list = data.get("prompt", [])
                    for p in prompt_list:
                        if isinstance(p, dict) and p.get("role") == "user":
                            c = p.get("content", "")
                            # Check which clean task matches question or choices
                            for cr in clean_records:
                                q_snip = cr["question"][:50]
                                if q_snip in c:
                                    tid = cr["task_id"]
                                    break
                    if tid:
                        break
            except Exception:
                pass
    file_to_task[tf.name] = tid
    if tid:
        task_to_files.setdefault(tid, []).append(tf)

print(f"Mapped {sum(1 for v in file_to_task.values() if v is not None)} / {len(traj_files)} trajectory files to clean task IDs.")

# Identify multi-file tasks (tasks with superseded runs)
superseded_files = []
clean_chosen_files = {}

for tid, flist in task_to_files.items():
    if len(flist) > 1:
        print(f"\nTask {tid} has {len(flist)} trajectory files:")
        for f in flist:
            print(f"  - {f.name} (mtime: {os.path.getmtime(f)}, size: {f.stat().st_size} bytes)")
        # The latest one is the final completed run that produced the result in task_results.jsonl
        clean_chosen_files[tid] = flist[-1]
        superseded_files.extend(flist[:-1])
    else:
        clean_chosen_files[tid] = flist[0]

print(f"\nTotal clean matched trajectories: {len(clean_chosen_files)}")
print(f"Total superseded/stale trajectory files: {len(superseded_files)}")

# Now run subcall audit ONLY on the clean 50 trajectories:
clean_rlm_query_calls = 0
clean_llm_query_calls = 0
clean_tasks_with_rlm = 0
clean_tasks_with_llm = 0
clean_tasks_pure_python = 0

for tid, tf in clean_chosen_files.items():
    has_rlm = False
    has_llm = False
    task_rlm = 0
    task_llm = 0
    with open(tf, "r", encoding="utf-8", errors="ignore") as fp:
        for line in fp:
            if not line.strip():
                continue
            try:
                step = json.loads(line)
            except Exception:
                continue
            cbs = step.get("code_blocks", [])
            for cb in cbs:
                code = cb.get("code", "") if isinstance(cb, dict) else str(cb)
                if "rlm_query" in code:
                    c = code.count("rlm_query")
                    task_rlm += c
                    has_rlm = True
                if "llm_query" in code:
                    c = code.count("llm_query")
                    task_llm += c
                    has_llm = True
    if has_rlm:
        clean_tasks_with_rlm += 1
        clean_rlm_query_calls += task_rlm
    if has_llm:
        clean_tasks_with_llm += 1
        clean_llm_query_calls += task_llm
    if not has_rlm and not has_llm:
        clean_tasks_pure_python += 1

print("\n" + "=" * 70)
print("AUDIT ON STRICT CLEAN N=50 DEPTH-2 TRAJECTORIES:")
print(f"Total Trajectories: {len(clean_chosen_files)}")
print(f"Total rlm_query calls: {clean_rlm_query_calls} (in {clean_tasks_with_rlm} tasks)")
print(f"Total llm_query calls: {clean_llm_query_calls} (in {clean_tasks_with_llm} tasks)")
print(f"Total Pure-Python tasks (0 sub-calls): {clean_tasks_pure_python} / {len(clean_chosen_files)} ({clean_tasks_pure_python/len(clean_chosen_files)*100:.1f}%)")
print("=" * 70)

# Also audit the superseded files:
sup_llm_calls = 0
for tf in superseded_files:
    with open(tf, "r", encoding="utf-8", errors="ignore") as fp:
        for line in fp:
            if not line.strip(): continue
            try: step = json.loads(line)
            except Exception: continue
            for cb in step.get("code_blocks", []):
                code = cb.get("code", "") if isinstance(cb, dict) else str(cb)
                sup_llm_calls += code.count("llm_query")

print(f"llm_query calls inside the {len(superseded_files)} superseded files: {sup_llm_calls}")

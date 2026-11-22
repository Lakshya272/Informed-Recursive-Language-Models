import json
import os
from pathlib import Path

REPO_ROOT = Path(r"C:\path\to\project\Downloads\Recursive language models\rlm-main-openai-vertex")
D2_DIR = REPO_ROOT / "results" / "codeqa" / "depth-2"
D2_RESULTS = D2_DIR / "task_results.jsonl"
D2_TRAJ_DIR = D2_DIR / "trajectories"

clean_records = [json.loads(l) for l in open(D2_RESULTS, encoding="utf-8") if l.strip()]
print(f"Loaded {len(clean_records)} clean records from task_results.jsonl")

traj_files = sorted(list(D2_TRAJ_DIR.glob("*.jsonl")), key=os.path.getmtime)
print(f"Loaded {len(traj_files)} trajectory files from disk")

# For each trajectory file, extract:
# - question / context snippet from iteration 1
# - final response / pred_answer
# - subcalls (count of llm_query calls executed)
parsed_trajs = []
for tf in traj_files:
    if tf.stat().st_size < 1000:
        # Empty / abort at startup
        continue
    
    first_user_content = ""
    last_resp = ""
    llm_calls = 0
    rlm_calls = 0
    iter_count = 0
    
    with open(tf, "r", encoding="utf-8", errors="ignore") as fp:
        for line in fp:
            if not line.strip(): continue
            try:
                data = json.loads(line)
                if data.get("type") == "iteration":
                    iter_count += 1
                    if not first_user_content:
                        for p in data.get("prompt", []):
                            if isinstance(p, dict) and p.get("role") == "user":
                                first_user_content = p.get("content", "")
                                break
                    resp = data.get("response", "")
                    if resp:
                        last_resp = resp
                    for cb in data.get("code_blocks", []):
                        code = cb.get("code", "") if isinstance(cb, dict) else str(cb)
                        llm_calls += code.count("llm_query")
                        rlm_calls += code.count("rlm_query")
            except Exception:
                pass
                
    parsed_trajs.append({
        "file": tf,
        "filename": tf.name,
        "mtime": os.path.getmtime(tf),
        "size": tf.stat().st_size,
        "first_user": first_user_content,
        "last_resp": last_resp,
        "llm_calls": llm_calls,
        "rlm_calls": rlm_calls,
        "iter_count": iter_count,
    })

print(f"Non-empty trajectory files: {len(parsed_trajs)}")

# Match each clean record to the best trajectory file
matched_records = []
unmatched_records = []

for rec in clean_records:
    tid = rec["task_id"]
    q = rec["question"]
    pred = rec["pred_answer"]
    
    # Match candidate trajectories
    candidates = []
    for pt in parsed_trajs:
        if q[:60] in pt["first_user"]:
            candidates.append(pt)
            
    if not candidates:
        # Try matching by a distinctive substring of question
        for pt in parsed_trajs:
            if q[20:80] in pt["first_user"]:
                candidates.append(pt)
                
    if not candidates:
        unmatched_records.append(rec)
    else:
        # Sort candidates by mtime descending (most recent completed attempt)
        candidates.sort(key=lambda x: x["mtime"])
        # The chosen one is candidates[-1]
        chosen = candidates[-1]
        superseded = candidates[:-1]
        matched_records.append((rec, chosen, superseded))

print(f"\nSuccessfully matched {len(matched_records)} / {len(clean_records)} tasks to clean trajectories!")
if unmatched_records:
    print(f"Unmatched records: {len(unmatched_records)}")
    for ur in unmatched_records:
        print(f"  Unmatched: {ur['task_id']} | Q: {ur['question'][:80]}")

# Compute subcall statistics ONLY on the matched clean trajectories
total_llm_calls_clean = 0
total_rlm_calls_clean = 0
zero_subcall_tasks_clean = 0

for rec, chosen, superseded in matched_records:
    total_llm_calls_clean += chosen["llm_calls"]
    total_rlm_calls_clean += chosen["rlm_calls"]
    if chosen["llm_calls"] == 0 and chosen["rlm_calls"] == 0:
        zero_subcall_tasks_clean += 1

print("\n" + "=" * 80)
print(f"STRICT CLEAN N={len(matched_records)} DEPTH-2 STATS:")
print(f"Total rlm_query calls: {total_rlm_calls_clean}")
print(f"Total llm_query calls: {total_llm_calls_clean}")
print(f"Zero-subcall (pure-Python) tasks: {zero_subcall_tasks_clean} / {len(matched_records)} ({zero_subcall_tasks_clean/len(matched_records)*100:.1f}%)")
print("=" * 80)

# Check superseded attempts
total_superseded_files = sum(len(sup) for _, _, sup in matched_records)
total_superseded_llm = sum(pt["llm_calls"] for _, _, sup in matched_records for pt in sup)
print(f"Total superseded trajectory files: {total_superseded_files}")
print(f"llm_query calls in superseded trajectory files: {total_superseded_llm}")
print(f"Sum clean ({total_llm_calls_clean}) + superseded ({total_superseded_llm}) = {total_llm_calls_clean + total_superseded_llm}")

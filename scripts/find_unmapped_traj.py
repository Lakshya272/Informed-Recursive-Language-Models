import json
import os
from pathlib import Path

D2_DIR = Path("results/codeqa/depth-2")
D2_RESULTS = D2_DIR / "task_results.jsonl"
D2_TRAJ_DIR = D2_DIR / "trajectories"

clean_records = [json.loads(l) for l in open(D2_RESULTS, encoding="utf-8") if l.strip()]
clean_task_ids = {str(r["task_id"]): r for r in clean_records}

traj_files = sorted(list(D2_TRAJ_DIR.glob("*.jsonl")), key=os.path.getmtime)

file_info = []

for tf in traj_files:
    found_tid = None
    first_q = ""
    subcalls = 0
    with open(tf, "r", encoding="utf-8", errors="ignore") as fp:
        for line in fp:
            if not line.strip(): continue
            try:
                data = json.loads(line)
                if data.get("type") == "iteration":
                    for p in data.get("prompt", []):
                        if isinstance(p, dict) and p.get("role") == "user":
                            c = p.get("content", "")
                            if not first_q: first_q = c[:100]
                            for tid, cr in clean_task_ids.items():
                                if cr["question"][:40] in c:
                                    found_tid = tid
                                    break
                    cbs = data.get("code_blocks", [])
                    for cb in cbs:
                        code = cb.get("code", "") if isinstance(cb, dict) else str(cb)
                        subcalls += code.count("llm_query")
            except Exception:
                pass
    file_info.append((tf.name, found_tid, subcalls, tf.stat().st_size, first_q))

unmapped = [x for x in file_info if x[1] is None]
print(f"Total unmapped files: {len(unmapped)}")
for u in unmapped:
    print(f"  Unmapped file: {u[0]}, size={u[3]}, subcalls={u[2]}, snip={u[4][:80]}")

# Check all 50 clean tasks: which ones are mapped?
mapped_tids = set(x[1] for x in file_info if x[1] is not None)
missing_tids = set(clean_task_ids.keys()) - mapped_tids
print(f"\nMissing task IDs from mapping ({len(missing_tids)}): {missing_tids}")
for mtid in missing_tids:
    q = clean_task_ids[mtid]["question"]
    print(f"  Missing Task {mtid} question: {q[:100]}")

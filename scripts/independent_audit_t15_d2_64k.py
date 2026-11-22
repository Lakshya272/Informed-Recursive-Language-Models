import json
import re
from pathlib import Path
from collections import defaultdict
import dateutil.parser

REPO_ROOT = Path(r"C:\path\to\project\Downloads\Recursive language models\rlm-main-openai-vertex")

# 1. Load 64K ground truth
ctx_file = REPO_ROOT / "oolong_64k_context_0.json"
with open(ctx_file, "r", encoding="utf-8") as f:
    payload = json.load(f)

labeled = payload["context_with_labels"]
pattern = re.compile(r"Date:\s*(.*?)\s*\|\|\s*User:\s*(.*?)\s*\|\|\s*Instance:\s*(.*?)\s*\|\|\s*Label:\s*(.*)")
parsed = []
for line in labeled.split("\n"):
    m = pattern.match(line.strip())
    if m:
        parsed.append({
            "date": dateutil.parser.parse(m.group(1)).date(),
            "user": m.group(2).strip(),
            "instance": m.group(3).strip(),
            "label": m.group(4).strip()
        })

users_map = defaultdict(list)
for p in parsed:
    users_map[p["user"]].append(p)
user_ids = sorted(list(users_map.keys()), key=lambda x: int(x))

print(f"Total users in 64K dataset: {len(user_ids)}")


# Condition A (Existential): >=1 entity AND >=1 location AND >=1 abbreviation
# Condition B (Exact-Count): ==1 numeric value
gold_E = set(
    u for u in user_ids
    if any(i["label"] == "entity" for i in users_map[u])
    and any(i["label"] == "location" for i in users_map[u])
    and any(i["label"] == "abbreviation" for i in users_map[u])
)

gold_C = set(
    u for u in user_ids
    if sum(1 for i in users_map[u] if i["label"] == "numeric value") == 1
)

gold_pairs = set()
for u1 in user_ids:
    for u2 in user_ids:
        if int(u1) < int(u2):
            if (u1 in gold_E and u2 in gold_C) or (u1 in gold_C and u2 in gold_E):
                gold_pairs.add((u1, u2))

print(f"Gold |U_E|: {len(gold_E)}")
print(f"Gold |U_C|: {len(gold_C)}")
print(f"Gold Overlap |U_E cap U_C|: {len(gold_E & gold_C)}")
print(f"Gold Pairs count: {len(gold_pairs)}")


traj_file = REPO_ROOT / "results/oolong/pairs/20260915T054641Z__vertex_openai__oolong_pairs__ctx65536__d2__n20__YOUR_GCP_PROJECT_ID/trajectories/15_pairs_task_15/task_15_2026-09-15_15-55-26_04b8e5a3.jsonl"
print(f"\nReading raw trajectory file: {traj_file.name} ({traj_file.stat().st_size} bytes)")

steps = []
with open(traj_file, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            steps.append(json.loads(line))

print(f"Total trajectory steps: {len(steps)}")

# Extract final answer
last_step = steps[-1]
final_ans = last_step.get("final_answer")
print(f"Final answer string length: {len(final_ans)} chars")

# Parse predicted pairs
def parse_pairs(text):
    pairs = set()
    matches = re.findall(r"\(?\s*(\d+)\s*,\s*(\d+)\s*\)?", text)
    for u1, u2 in matches:
        pair = (min(u1, u2, key=lambda x: int(x)), max(u1, u2, key=lambda x: int(x)))
        pairs.add(pair)
    return pairs

pred_pairs = parse_pairs(final_ans)
print(f"Total parsed predicted pairs: {len(pred_pairs)}")

# Verify against task_results.jsonl for that run
res_file = REPO_ROOT / "results/oolong/pairs/20260915T054641Z__vertex_openai__oolong_pairs__ctx65536__d2__n20__YOUR_GCP_PROJECT_ID/task_results.jsonl"
with open(res_file, "r", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r.get("task_number") == 15:
            rec_tp = r.get("true_positives")
            rec_pred = r.get("pred_count")
            rec_gold = r.get("gold_count")
            rec_f1 = r.get("f1")
            print(f"Recorded in task_results.jsonl: tp={rec_tp}, pred={rec_pred}, gold={rec_gold}, f1={rec_f1:.4f}")

# Compute exact pair-level metrics
tp_pairs = pred_pairs & gold_pairs
fp_pairs = pred_pairs - gold_pairs
fn_pairs = gold_pairs - pred_pairs

tp = len(tp_pairs)
fp = len(fp_pairs)
fn = len(fn_pairs)
gross_pair_err = fp + fn
net_pair_err = abs(len(pred_pairs) - len(gold_pairs))
prec = tp / len(pred_pairs) if pred_pairs else 0
rec = tp / len(gold_pairs) if gold_pairs else 0
f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0

print(f"\n--- PAIR LEVEL METRICS ---")
print(f"True Positives: {tp}")
print(f"False Positives: {fp}")
print(f"False Negatives: {fn}")
print(f"Gross Pair Error (FP + FN): {gross_pair_err}")
print(f"Net Pair Error |Pred - Gold|: {net_pair_err}")
print(f"Precision: {prec:.4f}")
print(f"Recall: {rec:.4f}")
print(f"F1: {f1:.4f}")

# 3. Inspect REPL execution to find user sets defined by the model
print(f"\n--- REPL CODE BLOCKS FOR USER SETS ---")
for s_idx in range(len(steps)-10, len(steps)):
    s = steps[s_idx]
    for cb in s.get("code_blocks", []):
        code = cb.get("code", "")
        res = cb.get("result", "")
        # look for group definitions
        for line in (code + "\n" + str(res)).splitlines():
            if any(k in line.lower() for k in ["len(u", "len(group", "len(set", "|u1|", "|u2|", "group_a", "group_b", "u1_only", "u2_only", "overlap"]):
                print(f"  [Step {s_idx}] {line[:120]}")

# 4. Independent Graph Decomposition of Predicted Pairs
deg = defaultdict(int)
for u1, u2 in pred_pairs:
    deg[u1] += 1
    deg[u2] += 1

deg_groups = defaultdict(set)
for u, d in deg.items():
    deg_groups[d].add(u)

print(f"\n--- GRAPH DEGREE SPECTRUM ---")
for d in sorted(deg_groups.keys()):
    print(f"Degree {d}: {len(deg_groups[d])} users")

# Match user sets
sorted_degs = sorted(deg_groups.keys())
if len(sorted_degs) == 3:
    d_min, d_mid, d_max = sorted_degs
    set_1 = deg_groups[d_min] | deg_groups[d_max]
    set_2 = deg_groups[d_mid] | deg_groups[d_max]
    overlap_pred = deg_groups[d_max]
elif len(sorted_degs) == 2:
    d_min, d_max = sorted_degs
    set_1 = deg_groups[d_min]
    set_2 = deg_groups[d_max]
    overlap_pred = set()
else:
    # approximate
    set_1 = set()
    set_2 = set()
    overlap_pred = set()
    for u in deg.keys():
        nbrs = {v for (u1, v) in pred_pairs if u1 == u} | {v for (v, u2) in pred_pairs if u2 == u}
        c_E = len(nbrs & gold_E) / len(gold_E) if gold_E else 0
        c_C = len(nbrs & gold_C) / len(gold_C) if gold_C else 0
        if c_E > c_C: set_2.add(u)
        else: set_1.add(u)

# Assign to E and C by overlap with gold
if len(set_1 & gold_E) + len(set_2 & gold_C) >= len(set_1 & gold_C) + len(set_2 & gold_E):
    pred_E, pred_C = set_1, set_2
else:
    pred_E, pred_C = set_2, set_1

print(f"\n--- INDEPENDENT USER-LEVEL RE-DERIVATION ---")
print(f"Pred |U_E|: {len(pred_E)}")
print(f"Pred |U_C|: {len(pred_C)}")
print(f"Pred Overlap |U_E cap U_C|: {len(overlap_pred)}")

fp_C = len(pred_C - gold_C)
fn_C = len(gold_C - pred_C)
err_C = fp_C + fn_C

fp_E = len(pred_E - gold_E)
fn_E = len(gold_E - pred_E)
err_E = fp_E + fn_E

print(f"\nCount Predicate (C):")
print(f"  Gold: {len(gold_C)} users")
print(f"  Pred: {len(pred_C)} users")
print(f"  FP_C: {fp_C}")
print(f"  FN_C: {fn_C}")
print(f"  Err_C: {err_C}")
if fp_C > 0: print(f"  FP_C users: {pred_C - gold_C}")
if fn_C > 0: print(f"  FN_C users: {gold_C - pred_C}")

print(f"\nExistential Predicate (E):")
print(f"  Gold: {len(gold_E)} users")
print(f"  Pred: {len(pred_E)} users")
print(f"  FP_E: {fp_E}")
print(f"  FN_E: {fn_E}")
print(f"  Err_E: {err_E}")
print(f"  FP_E users: {sorted(list(pred_E - gold_E), key=int)}")
print(f"  FN_E users: {sorted(list(gold_E - pred_E), key=int)}")

# Scaling ratios and theoretical checks
naive_ratio = gross_pair_err / len(gold_E)
theo_2sided = len(gold_E) * err_C + len(gold_C) * err_E
diff_theo = gross_pair_err - theo_2sided

print(f"\n--- SCALING LAW EVALUATION ---")
print(f"Naive ratio Gross / |U_E|: {naive_ratio:.4f}")
print(f"Ratio Gross / |U_C|:       {gross_pair_err / len(gold_C):.4f}")
print(f"Two-sided Theoretical:    |U_E|*Err_C + |U_C|*Err_E = {len(gold_E)}*{err_C} + {len(gold_C)}*{err_E} = {theo_2sided}")
print(f"Actual Gross Pair Error:  {gross_pair_err}")
print(f"Difference (Overlap delta): {diff_theo}")

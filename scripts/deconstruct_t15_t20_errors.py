import json
import re
from pathlib import Path
from collections import defaultdict

# Load true users
def get_true_users(ctx_path):
    with open(ctx_path, 'r', encoding='utf-8') as f:
        payload = json.load(f)
    labeled = payload['context_with_labels']
    pattern = re.compile(r'Date:\s*(.*?)\s*\|\|\s*User:\s*(.*?)\s*\|\|\s*Instance:\s*(.*?)\s*\|\|\s*Label:\s*(.*)')
    parsed = []
    for line in labeled.split('\n'):
        m = pattern.match(line.strip())
        if m:
            parsed.append({
                'user': m.group(2).strip(),
                'instance': m.group(3).strip(),
                'label': m.group(4).strip()
            })
    users_map = defaultdict(list)
    for p in parsed:
        users_map[p['user']].append(p)
    user_ids = sorted(list(users_map.keys()), key=lambda x: int(x))
    

    t15_a = set(u for u in user_ids if any(i['label'] == 'entity' for i in users_map[u])
                and any(i['label'] == 'location' for i in users_map[u])
                and any(i['label'] == 'abbreviation' for i in users_map[u]))
    t15_b = set(u for u in user_ids if sum(1 for i in users_map[u] if i['label'] == 'numeric value') == 1)
    

    t20_a = set(u for u in user_ids if any(i['label'] == 'numeric value' for i in users_map[u])
                and any(i['label'] == 'human being' for i in users_map[u]))
    t20_b = set(u for u in user_ids if any(i['label'] == 'location' for i in users_map[u])
                and any(i['label'] == 'entity' for i in users_map[u])
                and sum(1 for i in users_map[u] if i['label'] == 'abbreviation') == 1)
    
    return {
        15: (t15_a, t15_b),
        20: (t20_a, t20_b),
    }

true_32k = get_true_users(Path('oolong_32k_context_0.json'))
true_64k = get_true_users(Path('oolong_64k_context_0.json'))

# Parse predicted pairs from runs
def parse_pred_pairs_from_record(rec):
    ans = rec.get('answer', '')
    pairs = set()
    matches = re.findall(r"\(?\s*(\d+)\s*,\s*(\d+)\s*\)?", ans)
    for u1, u2 in matches:
        pair = (min(u1, u2, key=lambda x: int(x)), max(u1, u2, key=lambda x: int(x)))
        pairs.add(pair)
    return pairs

runs = [
    ("32K D1", Path("results/oolong/pairs/20260914T213436Z__vertex_openai__oolong_pairs__ctx32768__d1__n20__YOUR_GCP_PROJECT_ID/task_results.jsonl"), true_32k),
    ("64K D1", Path("results/oolong/pairs/20260917T083311Z__vertex_openai__oolong_pairs__ctx65536__d1__n20__YOUR_GCP_PROJECT_ID/task_results.jsonl"), true_64k),
]

for run_name, fpath, true_dict in runs:
    print(f"\n==================== {run_name} ====================")
    with open(fpath, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            tid_raw = str(rec.get("task_id"))
            tid_num = int(tid_raw.replace("pairs_task_", "").replace("task_", "").lstrip("0"))
            if tid_num in [15, 20]:
                true_a, true_b = true_dict[tid_num]
                pred_pairs = parse_pred_pairs_from_record(rec)
                
                # Check which users appear in predicted pairs
                pred_users = set(u for pair in pred_pairs for u in pair)
                
                print(f"\n--- Task {tid_num} ---")
                print(f"F1: {rec.get('f1', 0)*100:.2f}% | Precision: {rec.get('precision', 0)*100:.2f}% | Recall: {rec.get('recall', 0)*100:.2f}%")
                print(f"Gold pairs: {rec.get('gold_count')}, Pred pairs: {len(pred_pairs)}, TP: {rec.get('true_positives')}")
                
                # Decompose errors
                # If a user is in true_a or true_b vs neither
                users_neither = pred_users - (true_a | true_b)
                users_only_a = pred_users & (true_a - true_b)
                users_only_b = pred_users & (true_b - true_a)
                users_both = pred_users & (true_a & true_b)
                
                print(f"True |A|: {len(true_a)}, True |B|: {len(true_b)}, True |A & B|: {len(true_a & true_b)}")
                print(f"Pred users participating in pairs: {len(pred_users)}")
                print(f"Users in pred that belong to NEITHER A nor B (Total Hallucinated Users): {len(users_neither)}: {list(users_neither)}")
                
                # Check false positive pairs
                # Reconstruct gold pairs
                gold_pairs = set()
                user_ids = sorted(list(set(list(true_a) + list(true_b) + list(pred_users))), key=lambda x: int(x))
                for u1 in user_ids:
                    for u2 in user_ids:
                        if int(u1) < int(u2):
                            if (u1 in true_a and u2 in true_b) or (u1 in true_b and u2 in true_a):
                                gold_pairs.add((u1, u2))
                
                fp_pairs = pred_pairs - gold_pairs
                fn_pairs = gold_pairs - pred_pairs
                print(f"FP pairs: {len(fp_pairs)}, FN pairs: {len(fn_pairs)}")
                
                # Break down FP pairs:
                # Type 1: pair contains a user from users_neither
                fp_from_invalid_user = [p for p in fp_pairs if p[0] in users_neither or p[1] in users_neither]
                # Type 2: both users are valid, but both are in A-only (A-A pair)
                fp_a_a = [p for p in fp_pairs if p[0] in (true_a - true_b) and p[1] in (true_a - true_b)]
                # Type 3: both users are valid, but both are in B-only (B-B pair)
                fp_b_b = [p for p in fp_pairs if p[0] in (true_b - true_a) and p[1] in (true_b - true_a)]
                # Type 4: user was incorrectly classified into A or B
                print(f"  FP breakdown:")
                print(f"    - Involving completely invalid users (neither A nor B): {len(fp_from_invalid_user)}")
                print(f"    - Involving two A-only users paired together (A-A clash): {len(fp_a_a)}")
                print(f"    - Involving two B-only users paired together (B-B clash): {len(fp_b_b)}")
                print(f"    - Other FP pairs: {len(fp_pairs) - len(fp_from_invalid_user) - len(fp_a_a) - len(fp_b_b)}")

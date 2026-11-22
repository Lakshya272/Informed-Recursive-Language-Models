import json
import re
from pathlib import Path
from collections import defaultdict

def analyze_user_classification(ctx_file, traj_file, task_id):
    with open(ctx_file, 'r', encoding='utf-8') as f:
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
    
    if task_id == 15:
        gold_a = set(u for u in user_ids if any(i['label'] == 'entity' for i in users_map[u])
                     and any(i['label'] == 'location' for i in users_map[u])
                     and any(i['label'] == 'abbreviation' for i in users_map[u]))
        gold_b = set(u for u in user_ids if sum(1 for i in users_map[u] if i['label'] == 'numeric value') == 1)
    else: # 20
        gold_a = set(u for u in user_ids if any(i['label'] == 'numeric value' for i in users_map[u])
                     and any(i['label'] == 'human being' for i in users_map[u]))
        gold_b = set(u for u in user_ids if any(i['label'] == 'location' for i in users_map[u])
                     and any(i['label'] == 'entity' for i in users_map[u])
                     and sum(1 for i in users_map[u] if i['label'] == 'abbreviation') == 1)

    # Find the final submitted pairs from traj_file
    with open(traj_file, "r", encoding="utf-8") as f:
        lines = [json.loads(l) for l in f if l.strip()]
    
    final_resp = ""
    for step in reversed(lines):
        if step.get("type") == "iteration":
            resp = step.get("response", "")
            if 'answer["ready"] = True' in resp or "answer['ready'] = True" in resp:
                final_resp = resp
                break
    
    # Also find if pred_pairs was logged in events or task_results
    # Extract pairs from final_resp or execution outputs
    # Let's inspect variables in the trajectory
    print(f"Task {task_id}: Gold |A| = {len(gold_a)}, Gold |B| = {len(gold_b)}")
    return gold_a, gold_b

print("=== 32K Context ===")
analyze_user_classification("oolong_32k_context_0.json", "", 15)
analyze_user_classification("oolong_32k_context_0.json", "", 20)

print("\n=== 64K Context ===")
analyze_user_classification("oolong_64k_context_0.json", "", 15)
analyze_user_classification("oolong_64k_context_0.json", "", 20)

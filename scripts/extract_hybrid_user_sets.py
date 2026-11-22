import json
import re
from pathlib import Path
from collections import defaultdict

REPO_ROOT = Path(r"C:\path\to\project\Downloads\Recursive language models\rlm-main-openai-vertex")

# Load labeled context and user map
def load_dataset(ctx_file):
    with open(ctx_file, "r", encoding="utf-8") as f:
        payload = json.load(f)
    labeled = payload["context_with_labels"]
    pattern = re.compile(r"Date:\s*(.*?)\s*\|\|\s*User:\s*(.*?)\s*\|\|\s*Instance:\s*(.*?)\s*\|\|\s*Label:\s*(.*)")
    parsed = []
    for line in labeled.split("\n"):
        m = pattern.match(line.strip())
        if m:
            parsed.append({
                "user": m.group(2).strip(),
                "instance": m.group(3).strip(),
                "label": m.group(4).strip()
            })
    users_map = defaultdict(list)
    for p in parsed:
        users_map[p["user"]].append(p)
    user_ids = sorted(list(users_map.keys()), key=lambda x: int(x))
    return user_ids, users_map

# 9 Hybrid predicates
HYBRID_TASKS = {
    11: {
        "title": "T11 (A: >=1 ent & >=1 abbr, B: ==1 ent)",
        "pred_a": lambda insts: any(i["label"] == "entity" for i in insts) and any(i["label"] == "abbreviation" for i in insts),
        "pred_b": lambda insts: sum(1 for i in insts if i["label"] == "entity") == 1,
        "side_E": "A", "side_C": "B",
    },
    13: {
        "title": "T13 (A: ==1 desc, B: >=1 abbr & >=1 ent)",
        "pred_a": lambda insts: sum(1 for i in insts if i["label"] == "description and abstract concept") == 1,
        "pred_b": lambda insts: any(i["label"] == "abbreviation" for i in insts) and any(i["label"] == "entity" for i in insts),
        "side_E": "B", "side_C": "A",
    },
    14: {
        "title": "T14 (A: >=1 hum & >=1 num, B: ==2 loc)",
        "pred_a": lambda insts: any(i["label"] == "human being" for i in insts) and any(i["label"] == "numeric value" for i in insts),
        "pred_b": lambda insts: sum(1 for i in insts if i["label"] == "location") == 2,
        "side_E": "A", "side_C": "B",
    },
    15: {
        "title": "T15 (A: >=1 ent & >=1 loc & >=1 abbr, B: ==1 num)",
        "pred_a": lambda insts: any(i["label"] == "entity" for i in insts) and any(i["label"] == "location" for i in insts) and any(i["label"] == "abbreviation" for i in insts),
        "pred_b": lambda insts: sum(1 for i in insts if i["label"] == "numeric value") == 1,
        "side_E": "A", "side_C": "B",
    },
    16: {
        "title": "T16 (A: >=1 desc & >=1 hum, B: >=2 ent & ==1 abbr)",
        "pred_a": lambda insts: any(i["label"] == "description and abstract concept" for i in insts) and any(i["label"] == "human being" for i in insts),
        "pred_b": lambda insts: sum(1 for i in insts if i["label"] == "entity") >= 2 and sum(1 for i in insts if i["label"] == "abbreviation") == 1,
        "side_E": "A", "side_C": "B",
    },
    17: {
        "title": "T17 (A: ==1 num, B: >=1 loc & >=1 desc)",
        "pred_a": lambda insts: sum(1 for i in insts if i["label"] == "numeric value") == 1,
        "pred_b": lambda insts: any(i["label"] == "location" for i in insts) and any(i["label"] == "description and abstract concept" for i in insts),
        "side_E": "B", "side_C": "A",
    },
    18: {
        "title": "T18 (A: >=1 abbr & ==1 hum, B: >=1 ent & >=1 num)",
        "pred_a": lambda insts: any(i["label"] == "abbreviation" for i in insts) and sum(1 for i in insts if i["label"] == "human being") == 1,
        "pred_b": lambda insts: any(i["label"] == "entity" for i in insts) and any(i["label"] == "numeric value" for i in insts),
        "side_E": "B", "side_C": "A",
    },
    19: {
        "title": "T19 (A: >=2 loc & >=1 ent, B: ==1 desc & ==1 abbr)",
        "pred_a": lambda insts: sum(1 for i in insts if i["label"] == "location") >= 2 and any(i["label"] == "entity" for i in insts),
        "pred_b": lambda insts: sum(1 for i in insts if i["label"] == "description and abstract concept") == 1 and sum(1 for i in insts if i["label"] == "abbreviation") == 1,
        "side_E": "A", "side_C": "B",
    },
    20: {
        "title": "T20 (A: >=1 num & >=1 hum, B: >=1 loc & >=1 ent & ==1 abbr)",
        "pred_a": lambda insts: any(i["label"] == "numeric value" for i in insts) and any(i["label"] == "human being" for i in insts),
        "pred_b": lambda insts: any(i["label"] == "location" for i in insts) and any(i["label"] == "entity" for i in insts) and sum(1 for i in insts if i["label"] == "abbreviation") == 1,
        "side_E": "A", "side_C": "B",
    },
}

# Function to extract predicted pairs from run directory
def get_run_data(run_dir):
    fpath = run_dir / "task_results.jsonl"
    records = {}
    with open(fpath, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            r = json.loads(line)
            tid_num = int(str(r.get("task_id")).replace("pairs_task_", "").replace("task_", "").lstrip("0"))
            records[tid_num] = r
    return records

# Function to reconstruct the gold pairs exactly
def make_gold_pairs(user_ids, u_a, u_b):
    pairs = set()
    for u1 in user_ids:
        for u2 in user_ids:
            if int(u1) < int(u2):
                if (u1 in u_a and u2 in u_b) or (u1 in u_b and u2 in u_a):
                    pairs.add((u1, u2))
    return pairs

# Function to parse pairs from string
def parse_pairs_from_text(text):
    pairs = set()
    matches = re.findall(r"\(?\s*(\d+)\s*,\s*(\d+)\s*\)?", text)
    for u1, u2 in matches:
        pair = (min(u1, u2, key=lambda x: int(x)), max(u1, u2, key=lambda x: int(x)))
        pairs.add(pair)
    return pairs

# Derive user sets from predicted pairs via bipartite graph decomposition
def derive_user_sets_from_pairs(pred_pairs, gold_E, gold_C, user_ids):
    # For each user u in user_ids, find its degree (how many pairs contain u)
    deg = defaultdict(int)
    neighbors = defaultdict(set)
    for u1, u2 in pred_pairs:
        deg[u1] += 1
        deg[u2] += 1
        neighbors[u1].add(u2)
        neighbors[u2].add(u1)
        
    # In an asymmetric biclique between E and C:
    # A user in E connects to all/most users in C (degree ~ |C|)
    # A user in C connects to all/most users in E (degree ~ |E|)
    # If a user is in both E and C, its degree is ~ (|E| + |C|)
    
    # We can also classify each user based on its overlap with gold_E vs gold_C:
    # If u's neighbors overlap heavily with gold_E, u is likely in C!
    # If u's neighbors overlap heavily with gold_C, u is likely in E!
    pred_E = set()
    pred_C = set()
    
    for u, nbrs in neighbors.items():
        overlap_with_gold_E = len(nbrs & gold_E)
        overlap_with_gold_C = len(nbrs & gold_C)
        
        frac_E = overlap_with_gold_E / len(gold_E) if gold_E else 0
        frac_C = overlap_with_gold_C / len(gold_C) if gold_C else 0
        
        # If user connects to most of gold_E, it is in C
        if frac_E > 0.5:
            pred_C.add(u)
        # If user connects to most of gold_C, it is in E
        if frac_C > 0.5:
            pred_E.add(u)
            
        # Fallback if both fractions are moderate (e.g. low precision):
        if frac_E <= 0.5 and frac_C <= 0.5:
            if overlap_with_gold_E > overlap_with_gold_C:
                pred_C.add(u)
            else:
                pred_E.add(u)
                
    return pred_E, pred_C

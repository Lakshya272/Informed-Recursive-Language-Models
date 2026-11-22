import json
import re
from pathlib import Path
from collections import defaultdict
import dateutil.parser

REPO_ROOT = Path(r"C:\path\to\project\Downloads\Recursive language models\rlm-main-openai-vertex")

def load_data(ctx_path):
    with open(ctx_path, "r", encoding="utf-8") as f:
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
    return user_ids, users_map

# Definitions for all 9 hybrid tasks (11, 13, 14, 15, 16, 17, 18, 19, 20)
HYBRID_DEFS = {
    11: {
        "title": "T11 (A: >=1 ent & >=1 abbr, B: ==1 ent)",
        "pred_E": lambda insts: any(i["label"] == "entity" for i in insts) and any(i["label"] == "abbreviation" for i in insts),
        "pred_C": lambda insts: sum(1 for i in insts if i["label"] == "entity") == 1,
        "name_E": ">=1 ent & >=1 abbr", "name_C": "==1 ent",
    },
    13: {
        "title": "T13 (A: ==1 desc, B: >=1 abbr & >=1 ent)",
        "pred_C": lambda insts: sum(1 for i in insts if i["label"] == "description and abstract concept") == 1,
        "pred_E": lambda insts: any(i["label"] == "abbreviation" for i in insts) and any(i["label"] == "entity" for i in insts),
        "name_E": ">=1 abbr & >=1 ent", "name_C": "==1 desc",
    },
    14: {
        "title": "T14 (A: >=1 hum & >=1 num, B: ==2 loc)",
        "pred_E": lambda insts: any(i["label"] == "human being" for i in insts) and any(i["label"] == "numeric value" for i in insts),
        "pred_C": lambda insts: sum(1 for i in insts if i["label"] == "location") == 2,
        "name_E": ">=1 hum & >=1 num", "name_C": "==2 loc",
    },
    15: {
        "title": "T15 (A: >=1 ent & >=1 loc & >=1 abbr, B: ==1 num)",
        "pred_E": lambda insts: any(i["label"] == "entity" for i in insts) and any(i["label"] == "location" for i in insts) and any(i["label"] == "abbreviation" for i in insts),
        "pred_C": lambda insts: sum(1 for i in insts if i["label"] == "numeric value") == 1,
        "name_E": ">=1 ent & >=1 loc & >=1 abbr", "name_C": "==1 num",
    },
    16: {
        "title": "T16 (A: >=1 desc & >=1 hum, B: >=2 ent & ==1 abbr)",
        "pred_E": lambda insts: any(i["label"] == "description and abstract concept" for i in insts) and any(i["label"] == "human being" for i in insts),
        "pred_C": lambda insts: sum(1 for i in insts if i["label"] == "entity") >= 2 and sum(1 for i in insts if i["label"] == "abbreviation") == 1,
        "name_E": ">=1 desc & >=1 hum", "name_C": ">=2 ent & ==1 abbr",
    },
    17: {
        "title": "T17 (A: ==1 num, B: >=1 loc & >=1 desc)",
        "pred_C": lambda insts: sum(1 for i in insts if i["label"] == "numeric value") == 1,
        "pred_E": lambda insts: any(i["label"] == "location" for i in insts) and any(i["label"] == "description and abstract concept" for i in insts),
        "name_E": ">=1 loc & >=1 desc", "name_C": "==1 num",
    },
    18: {
        "title": "T18 (A: >=1 abbr & ==1 hum, B: >=1 ent & >=1 num)",
        "pred_C": lambda insts: any(i["label"] == "abbreviation" for i in insts) and sum(1 for i in insts if i["label"] == "human being") == 1,
        "pred_E": lambda insts: any(i["label"] == "entity" for i in insts) and any(i["label"] == "numeric value" for i in insts),
        "name_E": ">=1 ent & >=1 num", "name_C": ">=1 abbr & ==1 hum",
    },
    19: {
        "title": "T19 (A: >=2 loc & >=1 ent, B: ==1 desc & ==1 abbr)",
        "pred_E": lambda insts: sum(1 for i in insts if i["label"] == "location") >= 2 and any(i["label"] == "entity" for i in insts),
        "pred_C": lambda insts: sum(1 for i in insts if i["label"] == "description and abstract concept") == 1 and sum(1 for i in insts if i["label"] == "abbreviation") == 1,
        "name_E": ">=2 loc & >=1 ent", "name_C": "==1 desc & ==1 abbr",
    },
    20: {
        "title": "T20 (A: >=1 num & >=1 hum, B: >=1 loc & >=1 ent & ==1 abbr)",
        "pred_E": lambda insts: any(i["label"] == "numeric value" for i in insts) and any(i["label"] == "human being" for i in insts),
        "pred_C": lambda insts: any(i["label"] == "location" for i in insts) and any(i["label"] == "entity" for i in insts) and sum(1 for i in insts if i["label"] == "abbreviation") == 1,
        "name_E": ">=1 num & >=1 hum", "name_C": ">=1 loc & >=1 ent & ==1 abbr",
    },
}

def parse_pairs_from_text(text):
    pairs = set()
    matches = re.findall(r"\(?\s*(\d+)\s*,\s*(\d+)\s*\)?", text)
    for u1, u2 in matches:
        pair = (min(u1, u2, key=lambda x: int(x)), max(u1, u2, key=lambda x: int(x)))
        pairs.add(pair)
    return pairs

def get_gold_pairs(user_ids, u_e, u_c):
    pairs = set()
    for u1 in user_ids:
        for u2 in user_ids:
            if int(u1) < int(u2):
                if (u1 in u_e and u2 in u_c) or (u1 in u_c and u2 in u_e):
                    pairs.add((u1, u2))
    return pairs

def analyze_task(tid, run_record, user_ids, users_map):
    tdef = HYBRID_DEFS[tid]
    u_e_gold = set(u for u in user_ids if tdef["pred_E"](users_map[u]))
    u_c_gold = set(u for u in user_ids if tdef["pred_C"](users_map[u]))
    gold_pairs = get_gold_pairs(user_ids, u_e_gold, u_c_gold)
    
    pred_pairs = parse_pairs_from_text(run_record.get("answer", ""))
    
    tp_pairs = pred_pairs & gold_pairs
    fp_pairs = pred_pairs - gold_pairs
    fn_pairs = gold_pairs - pred_pairs
    
    tp = len(tp_pairs)
    fp = len(fp_pairs)
    fn = len(fn_pairs)
    gross_error_pair = fp + fn
    net_error_pair = abs(len(pred_pairs) - len(gold_pairs))
    
    # Analyze user degrees in predicted pairs vs gold pairs
    # In bipartite graph:
    # A user u connects to other users.
    # We can determine which users were treated as being in U_E or U_C by the model!
    deg_gold = defaultdict(int)
    for u1, u2 in gold_pairs:
        deg_gold[u1] += 1
        deg_gold[u2] += 1
        
    deg_pred = defaultdict(int)
    pred_users = set()
    for u1, u2 in pred_pairs:
        deg_pred[u1] += 1
        deg_pred[u2] += 1
        pred_users.add(u1)
        pred_users.add(u2)
        
    # Decompose predicted pairs into user sets U_E_pred and U_C_pred
    # Method: for each predicted pair (u1, u2), one is from E and one from C.
    # Because |U_E| and |U_C| typically differ substantially, or we can compare against gold_E and gold_C:
    pred_E = set()
    pred_C = set()
    for u in pred_users:
        # Check connections
        nbrs = {v for (u1, v) in pred_pairs if u1 == u} | {v for (v, u2) in pred_pairs if u2 == u}
        # Connection count to gold_E vs gold_C
        conn_to_gold_E = len(nbrs & u_e_gold)
        conn_to_gold_C = len(nbrs & u_c_gold)
        
        # If u connects to almost all of gold_E, u is an exact-count user (in C)
        # If u connects to almost all of gold_C, u is an existential user (in E)
        score_as_C = conn_to_gold_E / len(u_e_gold) if u_e_gold else 0
        score_as_E = conn_to_gold_C / len(u_c_gold) if u_c_gold else 0
        
        if score_as_C > score_as_E:
            pred_C.add(u)
        else:
            pred_E.add(u)
            
    # Also check if any users are in both (overlap)
    # If a user is in both, its degree is roughly |E| + |C|
    overlap_gold = u_e_gold & u_c_gold
    
    # User-level FP and FN
    fp_E = len(pred_E - u_e_gold)
    fn_E = len(u_e_gold - pred_E)
    fp_C = len(pred_C - u_c_gold)
    fn_C = len(u_c_gold - pred_C)
    
    err_C = fp_C + fn_C
    err_E = fp_E + fn_E
    
    ratio = gross_error_pair / len(u_e_gold) if len(u_e_gold) > 0 else 0
    
    return {
        "task_id": tid,
        "title": tdef["title"],
        "len_gold_E": len(u_e_gold),
        "len_gold_C": len(u_c_gold),
        "overlap_gold": len(overlap_gold),
        "gold_pairs": len(gold_pairs),
        "pred_pairs": len(pred_pairs),
        "tp": tp,
        "fp_pair": fp,
        "fn_pair": fn,
        "gross_pair_err": gross_error_pair,
        "net_pair_err": net_error_pair,
        "fp_C": fp_C,
        "fn_C": fn_C,
        "err_C": err_C,
        "fp_E": fp_E,
        "fn_E": fn_E,
        "err_E": err_E,
        "ratio_gross_to_UE": ratio,
        "len_pred_E": len(pred_E),
        "len_pred_C": len(pred_C),
    }

def main():
    ctx32_path = REPO_ROOT / "oolong_32k_context_0.json"
    user_ids, users_map = load_data(ctx32_path)
    
    # Load 32K D1 run
    run_dir = REPO_ROOT / "results/oolong/pairs/20260914T213436Z__vertex_openai__oolong_pairs__ctx32768__d1__n20__YOUR_GCP_PROJECT_ID"
    results = {}
    with open(run_dir / "task_results.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            r = json.loads(line)
            results[r.get("task_number")] = r
            
    print("=== 32K DEPTH-1 GROSS-ERROR AUDIT (ALL 9 HYBRID TASKS) ===")
    rows = []
    for tid in sorted(HYBRID_DEFS.keys()):
        res = analyze_task(tid, results[tid], user_ids, users_map)
        rows.append(res)
        print(f"T{tid:02d}: |U_E|={res['len_gold_E']}, |U_C|={res['len_gold_C']} | "
              f"Pair Gold={res['gold_pairs']}, Pred={res['pred_pairs']}, TP={res['tp']} | "
              f"FP_pair={res['fp_pair']}, FN_pair={res['fn_pair']}, GrossErr={res['gross_pair_err']} | "
              f"User C: (FP={res['fp_C']}, FN={res['fn_C']}, Sum={res['err_C']}) | "
              f"User E: (FP={res['fp_E']}, FN={res['fn_E']}, Sum={res['err_E']}) | "
              f"Gross/|U_E| = {res['ratio_gross_to_UE']:.2f}")

if __name__ == "__main__":
    main()

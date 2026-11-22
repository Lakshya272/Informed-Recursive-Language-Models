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

HYBRID_DEFS = {
    11: {
        "title": "T11",
        "pred_E": lambda insts: any(i["label"] == "entity" for i in insts) and any(i["label"] == "abbreviation" for i in insts),
        "pred_C": lambda insts: sum(1 for i in insts if i["label"] == "entity") == 1,
    },
    13: {
        "title": "T13",
        "pred_C": lambda insts: sum(1 for i in insts if i["label"] == "description and abstract concept") == 1,
        "pred_E": lambda insts: any(i["label"] == "abbreviation" for i in insts) and any(i["label"] == "entity" for i in insts),
    },
    14: {
        "title": "T14",
        "pred_E": lambda insts: any(i["label"] == "human being" for i in insts) and any(i["label"] == "numeric value" for i in insts),
        "pred_C": lambda insts: sum(1 for i in insts if i["label"] == "location") == 2,
    },
    15: {
        "title": "T15",
        "pred_E": lambda insts: any(i["label"] == "entity" for i in insts) and any(i["label"] == "location" for i in insts) and any(i["label"] == "abbreviation" for i in insts),
        "pred_C": lambda insts: sum(1 for i in insts if i["label"] == "numeric value") == 1,
    },
    16: {
        "title": "T16",
        "pred_E": lambda insts: any(i["label"] == "description and abstract concept" for i in insts) and any(i["label"] == "human being" for i in insts),
        "pred_C": lambda insts: sum(1 for i in insts if i["label"] == "entity") >= 2 and sum(1 for i in insts if i["label"] == "abbreviation") == 1,
    },
    17: {
        "title": "T17",
        "pred_C": lambda insts: sum(1 for i in insts if i["label"] == "numeric value") == 1,
        "pred_E": lambda insts: any(i["label"] == "location" for i in insts) and any(i["label"] == "description and abstract concept" for i in insts),
    },
    18: {
        "title": "T18",
        "pred_C": lambda insts: any(i["label"] == "abbreviation" for i in insts) and sum(1 for i in insts if i["label"] == "human being") == 1,
        "pred_E": lambda insts: any(i["label"] == "entity" for i in insts) and any(i["label"] == "numeric value" for i in insts),
    },
    19: {
        "title": "T19",
        "pred_E": lambda insts: sum(1 for i in insts if i["label"] == "location") >= 2 and any(i["label"] == "entity" for i in insts),
        "pred_C": lambda insts: sum(1 for i in insts if i["label"] == "description and abstract concept") == 1 and sum(1 for i in insts if i["label"] == "abbreviation") == 1,
    },
    20: {
        "title": "T20",
        "pred_E": lambda insts: any(i["label"] == "numeric value" for i in insts) and any(i["label"] == "human being" for i in insts),
        "pred_C": lambda insts: any(i["label"] == "location" for i in insts) and any(i["label"] == "entity" for i in insts) and sum(1 for i in insts if i["label"] == "abbreviation") == 1,
    },
}

def parse_predicted_pairs(text: str):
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

def audit_setting(setting_name, run_rel_path, ctx_file, task_ids):
    user_ids, users_map = load_data(REPO_ROOT / ctx_file)
    run_dir = REPO_ROOT / run_rel_path
    traj_dir = run_dir / "trajectories"
    
    rows = []
    for tid in task_ids:
        tdef = HYBRID_DEFS[tid]
        gold_E = set(u for u in user_ids if tdef["pred_E"](users_map[u]))
        gold_C = set(u for u in user_ids if tdef["pred_C"](users_map[u]))
        gold_pairs = get_gold_pairs(user_ids, gold_E, gold_C)
        
        t_dirs = list(traj_dir.glob(f"{tid:02d}_*"))
        if not t_dirs:
            continue
        log_files = sorted(list(t_dirs[0].glob("task_*.jsonl")), key=lambda f: f.stat().st_size, reverse=True)
        if not log_files:
            continue
        with open(log_files[0], "r", encoding="utf-8") as lf:
            steps = [json.loads(l) for l in lf]
        fa = steps[-1].get("final_answer")
        if not fa:
            continue
        pred_pairs = parse_predicted_pairs(fa)
        
        tp_pair = len(pred_pairs & gold_pairs)
        fp_pair = len(pred_pairs - gold_pairs)
        fn_pair = len(gold_pairs - pred_pairs)
        gross_pair_err = fp_pair + fn_pair
        
        # Bipartite decomposition via degree distribution
        deg = defaultdict(int)
        for u1, u2 in pred_pairs:
            deg[u1] += 1
            deg[u2] += 1
        deg_groups = defaultdict(set)
        for u, d in deg.items():
            deg_groups[d].add(u)
        sorted_degs = sorted(deg_groups.keys())
        
        if len(sorted_degs) == 3:
            d_min, d_mid, d_max = sorted_degs
            set_1 = deg_groups[d_min] | deg_groups[d_max]
            set_2 = deg_groups[d_mid] | deg_groups[d_max]
        elif len(sorted_degs) == 2:
            d_min, d_max = sorted_degs
            set_1 = deg_groups[d_min]
            set_2 = deg_groups[d_max]
        else:
            # Multi-degree (approximate clustering)
            # Find which users connect heavily to gold_E vs gold_C
            set_1 = set()
            set_2 = set()
            for u in deg.keys():
                nbrs = {v for (u1, v) in pred_pairs if u1 == u} | {v for (v, u2) in pred_pairs if u2 == u}
                c_E = len(nbrs & gold_E) / len(gold_E) if gold_E else 0
                c_C = len(nbrs & gold_C) / len(gold_C) if gold_C else 0
                if c_E > c_C:
                    set_2.add(u) # connects to E -> in C
                else:
                    set_1.add(u) # connects to C -> in E
                    
        # Match set_1 and set_2 to gold_E and gold_C
        if len(set_1 & gold_E) + len(set_2 & gold_C) >= len(set_1 & gold_C) + len(set_2 & gold_E):
            pred_E, pred_C = set_1, set_2
        else:
            pred_E, pred_C = set_2, set_1
            
        fp_C = len(pred_C - gold_C)
        fn_C = len(gold_C - pred_C)
        err_C = fp_C + fn_C
        
        fp_E = len(pred_E - gold_E)
        fn_E = len(gold_E - pred_E)
        err_E = fp_E + fn_E
        
        ratio = gross_pair_err / len(gold_E) if len(gold_E) > 0 else 0
        theo_2sided = len(gold_E) * err_C + len(gold_C) * err_E
        
        rows.append({
            "task_id": tid,
            "setting": setting_name,
            "len_gold_E": len(gold_E),
            "len_gold_C": len(gold_C),
            "fp_C": fp_C,
            "fn_C": fn_C,
            "err_C": err_C,
            "fp_E": fp_E,
            "fn_E": fn_E,
            "err_E": err_E,
            "gold_pairs": len(gold_pairs),
            "pred_pairs": len(pred_pairs),
            "tp_pair": tp_pair,
            "fp_pair": fp_pair,
            "fn_pair": fn_pair,
            "gross_pair_err": gross_pair_err,
            "ratio_gross_to_UE": ratio,
            "theo_2sided": theo_2sided,
            "diff_theo": gross_pair_err - theo_2sided,
        })
    return rows

def main():
    settings = [
        ("32K Depth-1", "results/oolong/pairs/20260914T213436Z__vertex_openai__oolong_pairs__ctx32768__d1__n20__YOUR_GCP_PROJECT_ID", "oolong_32k_context_0.json", [11, 13, 14, 15, 16, 17, 18, 19, 20]),
        ("32K Depth-2", "results/oolong/pairs/20260915T050125Z__vertex_openai__oolong_pairs__ctx32768__d2__n20__pYOUR_GCP_PROJECT_ID", "oolong_32k_context_0.json", [15, 16, 17, 20]),
        ("64K Depth-1", "results/oolong/pairs/20260917T083311Z__vertex_openai__oolong_pairs__ctx65536__d1__n20__YOUR_GCP_PROJECT_ID", "oolong_64k_context_0.json", [15, 16, 17, 20]),
        ("64K Depth-2", "results/oolong/pairs/20260915T054641Z__vertex_openai__oolong_pairs__ctx65536__d2__n20__YOUR_GCP_PROJECT_ID", "oolong_64k_context_0.json", [15, 16, 17, 20]),
    ]
    
    all_results = []
    for sname, rpath, cfile, tids in settings:
        print(f"\n{'='*90}\nSETTING: {sname}\n{'='*90}")
        rows = audit_setting(sname, rpath, cfile, tids)
        all_results.extend(rows)
        print(f"Task | |U_E| | |U_C| | FP_C | FN_C | Err_C | FP_E | FN_E | Err_E | GrossPairErr | Gross/|U_E| | Theo2Sided | Diff (Overlap)")
        print("-" * 110)
        for r in rows:
            print(f"T{r['task_id']:02d}  | {r['len_gold_E']:5d} | {r['len_gold_C']:5d} | "
                  f"{r['fp_C']:4d} | {r['fn_C']:4d} | {r['err_C']:5d} | "
                  f"{r['fp_E']:4d} | {r['fn_E']:4d} | {r['err_E']:5d} | "
                  f"{r['gross_pair_err']:12d} | {r['ratio_gross_to_UE']:11.2f} | {r['theo_2sided']:10d} | {r['diff_theo']:+14d}")
            
    with open("results/oolong/hybrid_gross_error_audit.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print("\nSaved full results to results/oolong/hybrid_gross_error_audit.json")

if __name__ == "__main__":
    main()

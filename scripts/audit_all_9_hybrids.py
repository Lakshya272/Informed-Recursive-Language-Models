import json
import re
from pathlib import Path
from collections import defaultdict

REPO_ROOT = Path(r"C:\path\to\project\Downloads\Recursive language models\rlm-main-openai-vertex")
PAIRS_32K_RESULTS = REPO_ROOT / "results" / "oolong" / "pairs" / "20260914T213436Z__vertex_openai__oolong_pairs__ctx32768__d1__n20__YOUR_GCP_PROJECT_ID" / "task_results.jsonl"
PAIRS_64K_RESULTS = REPO_ROOT / "results" / "oolong" / "pairs" / "20260917T083311Z__vertex_openai__oolong_pairs__ctx65536__d1__n20__YOUR_GCP_PROJECT_ID" / "task_results.jsonl"

def load_data_and_predicates(ctx_file):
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

# Define predicates for the 9 hybrid tasks:
# Returns (pred_a, pred_b, a_is_existential, b_is_exact)
HYBRID_CONFIGS = {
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

def analyze_hybrid_suite(ctx_name, ctx_file, results_file):
    user_ids, users_map = load_data_and_predicates(ctx_file)
    
    # Load run results
    run_records = {}
    with open(results_file, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            rec = json.loads(line)
            tid_num = int(str(rec.get("task_id")).replace("pairs_task_", "").replace("task_", "").lstrip("0"))
            run_records[tid_num] = rec
            
    print(f"\n==========================================================================================================")
    print(f"HYBRID TASKS SCALING ANALYSIS: {ctx_name} ({len(user_ids)} users)")
    print(f"==========================================================================================================")
    print(f"{'Task':<4} | {'|U_E|':<6} | {'|U_C|':<6} | {'Gold':<6} | {'Pred':<6} | {'TP':<6} | {'FP':<6} | {'FN':<6} | {'F1':<7} | {'Net Pair Diff':<14} | {'Scaling Ratio (|Diff| / |U_E|)':<30}")
    print("-" * 120)
    
    for tid in sorted(HYBRID_CONFIGS.keys()):
        cfg = HYBRID_CONFIGS[tid]
        side_E = cfg["side_E"]
        side_C = cfg["side_C"]
        
        users_a = set(u for u in user_ids if cfg["pred_a"](users_map[u]))
        users_b = set(u for u in user_ids if cfg["pred_b"](users_map[u]))
        
        u_E = users_a if side_E == "A" else users_b
        u_C = users_b if side_C == "B" else users_a
        
        rec = run_records.get(tid, {})
        gold_cnt = rec.get("gold_count", 0)
        pred_cnt = rec.get("pred_count", 0)
        tp = rec.get("true_positives", 0)
        fp = pred_cnt - tp
        fn = gold_cnt - tp
        f1 = rec.get("f1", 0) * 100
        
        net_diff = pred_cnt - gold_cnt
        ratio = abs(net_diff) / len(u_E) if len(u_E) > 0 else 0
        
        print(f"T{tid:<3} | {len(u_E):<6} | {len(u_C):<6} | {gold_cnt:<6} | {pred_cnt:<6} | {int(tp):<6} | {int(fp):<6} | {int(fn):<6} | {f1:5.1f}%  | {net_diff:+6d}         | {ratio:6.2f} (approx {round(ratio)} exact-side errors)")

analyze_hybrid_suite("32K Context", "oolong_32k_context_0.json", PAIRS_32K_RESULTS)
analyze_hybrid_suite("64K Context", "oolong_64k_context_0.json", PAIRS_64K_RESULTS)

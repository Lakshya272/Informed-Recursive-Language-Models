import json
from pathlib import Path

REPO_ROOT = Path(r"C:\path\to\project\Downloads\Recursive language models\rlm-main-openai-vertex")
PAIRS_DIR = REPO_ROOT / "results" / "oolong" / "pairs"

RUNS = {
    "d1_32k": PAIRS_DIR / "20260914T213436Z__vertex_openai__oolong_pairs__ctx32768__d1__n20__YOUR_GCP_PROJECT_ID",
    "d2_32k": PAIRS_DIR / "20260915T050125Z__vertex_openai__oolong_pairs__ctx32768__d2__n20__pYOUR_GCP_PROJECT_ID",
    "d1_64k": PAIRS_DIR / "20260917T083311Z__vertex_openai__oolong_pairs__ctx65536__d1__n20__YOUR_GCP_PROJECT_ID",
    "d2_64k": PAIRS_DIR / "20260915T054641Z__vertex_openai__oolong_pairs__ctx65536__d2__n20__YOUR_GCP_PROJECT_ID",
    "base_64k": PAIRS_DIR / "base_pairs_64k",
}

def clean_tid(t):
    s = str(t).replace("pairs_task_", "").replace("task_", "").lstrip("0")
    return int(s) if s.isdigit() else s

def load_run(p):
    fp = p / "task_results.jsonl"
    if not fp.exists():
        return {}
    res = {}
    with open(fp, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            tid = clean_tid(rec.get("task_id", rec.get("id")))
            metrics = rec.get("metrics", rec)
            res[tid] = {
                "f1": metrics.get("f1", rec.get("f1", rec.get("score", 0.0))),
                "precision": metrics.get("precision", rec.get("precision", 0.0)),
                "recall": metrics.get("recall", rec.get("recall", 0.0)),
                "tp": rec.get("true_positives", 0),
                "pred_cnt": rec.get("pred_count", 0),
                "gold_cnt": rec.get("gold_count", 0),
            }
    return res

runs_data = {k: load_run(v) for k, v in RUNS.items()}

# Task Structural Categorization
TASK_METADATA = {
    1:  ("Symmetric", "Pure Existential", ">=1 ent, >=1 loc"),
    2:  ("Symmetric", "Pure Existential", ">=1 num, >=1 hum"),
    3:  ("Symmetric", "Pure Existential", ">=1 desc, >=1 abbr"),
    4:  ("Symmetric", "Temporal Existential", ">=1 ent, all(date > Jan 1)"),
    5:  ("Symmetric", "Temporal Existential", ">=1 loc, all(date < Mar 15)"),
    6:  ("Symmetric", "Pure Existential", ">=1 (loc or abbr)"),
    7:  ("Symmetric", "Temporal Existential", ">=1 (desc or num), num all(date > Feb 1)"),
    8:  ("Symmetric", "Pure Existential", ">=1 (hum or desc)"),
    9:  ("Symmetric", "Temporal Existential", ">=1 (ent or loc), loc all(date > Apr 10)"),
    10: ("Symmetric", "Temporal Existential", ">=1 (num or abbr), abbr all(date < May 20)"),
    11: ("Asymmetric", "Hybrid (Existential + Exact-Count)", "A: >=1 ent & >=1 abbr; B: ==1 ent"),
    12: ("Asymmetric", "Pure Existential / Threshold", "A: >=2 num; B: >=1 loc & >=1 hum"),
    13: ("Asymmetric", "Hybrid (Exact-Count + Existential)", "A: ==1 desc; B: >=1 abbr & >=1 ent"),
    14: ("Asymmetric", "Hybrid (Existential + Exact-Count)", "A: >=1 hum & >=1 num; B: ==2 loc"),
    15: ("Asymmetric", "Hybrid (Triple-Existential + Exact-Count)", "A: >=1 ent & >=1 loc & >=1 abbr; B: ==1 num"),
    16: ("Asymmetric", "Hybrid (Existential + Threshold & Exact-Count)", "A: >=1 desc & >=1 hum; B: >=2 ent & ==1 abbr"),
    17: ("Asymmetric", "Hybrid (Exact-Count + Existential)", "A: ==1 num; B: >=1 loc & >=1 desc"),
    18: ("Asymmetric", "Hybrid (Exact-Count & Existential + Existential)", "A: >=1 abbr & ==1 hum; B: >=1 ent & >=1 num"),
    19: ("Asymmetric", "Pure Exact-Count / Multi-Count", "A: >=2 loc & >=1 ent; B: ==1 desc & ==1 abbr"),
    20: ("Asymmetric", "Hybrid (Existential + Hybrid Triple)", "A: >=1 num & >=1 hum; B: >=1 loc & >=1 ent & ==1 abbr"),
}

print("=" * 120)
print(f"{'Task':<4} | {'Category':<32} | {'Formula / Constraints':<42} | {'D1 32K':<8} | {'D1 64K':<8} | {'D2 64K':<8} | {'Base 64K':<8}")
print("-" * 120)

cat_groups = {"Pure Existential": [], "Temporal Existential": [], "Hybrid / Exact-Count": []}

for t in range(1, 21):
    sym, cat, form = TASK_METADATA[t]
    d1_32 = runs_data["d1_32k"].get(t, {}).get("f1", 0) * 100
    d1_64 = runs_data["d1_64k"].get(t, {}).get("f1", 0) * 100
    d2_64 = runs_data["d2_64k"].get(t, {}).get("f1", 0) * 100
    b_64 = runs_data["base_64k"].get(t, {}).get("f1", 0) * 100
    
    macro_cat = "Pure Existential" if "Pure Existential" in cat else ("Temporal Existential" if "Temporal" in cat else "Hybrid / Exact-Count")
    cat_groups[macro_cat].append((d1_32, d1_64, d2_64))
    
    print(f"T{t:<3} | {cat:<32} | {form:<42} | {d1_32:6.2f}%  | {d1_64:6.2f}%  | {d2_64:6.2f}%  | {b_64:6.2f}%")

print("=" * 120)
print("\nCATEGORY MACRO-AVERAGES (F1 Score):")
for cat, vals in cat_groups.items():
    avg_d1_32 = sum(v[0] for v in vals) / len(vals)
    avg_d1_64 = sum(v[1] for v in vals) / len(vals)
    avg_d2_64 = sum(v[2] for v in vals) / len(vals)
    print(f"  * {cat:<22} (N={len(vals)}): D1 32K = {avg_d1_32:5.2f}% | D1 64K = {avg_d1_64:5.2f}% | D2 64K = {avg_d2_64:5.2f}%")

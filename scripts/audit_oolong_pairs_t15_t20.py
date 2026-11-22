import json
import re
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
    s = str(t)
    s = s.replace("pairs_task_", "").replace("task_", "").lstrip("0")
    return int(s) if s.isdigit() else s

def load_run_scores(run_path):
    fpath = run_path / "task_results.jsonl"
    if not fpath.exists():
        return {}
    results = {}
    with open(fpath, "r", encoding="utf-8") as fp:
        for line in fp:
            if not line.strip():
                continue
            rec = json.loads(line)
            tid = clean_tid(rec.get("task_id", rec.get("id")))
            metrics = rec.get("metrics", rec)
            f1 = metrics.get("f1", rec.get("f1", rec.get("score", 0.0)))
            prec = metrics.get("precision", rec.get("precision", 0.0))
            rec_val = metrics.get("recall", rec.get("recall", 0.0))
            results[tid] = {
                "f1": f1,
                "precision": prec,
                "recall": rec_val,
                "pred": rec.get("pred_pairs", rec.get("predicted_pairs", [])),
                "gold": rec.get("gold_pairs", []),
            }
    return results

all_scores = {name: load_run_scores(p) for name, p in RUNS.items()}

# Print summary table across runs
print("=" * 100)
print(f"{'Task':<6} | {'D1 32K F1':<10} | {'D2 32K F1':<10} | {'D1 64K F1':<10} | {'D2 64K F1':<10} | {'Base 64K F1':<12}")
print("-" * 100)

for t in range(1, 21):
    d1_32 = all_scores["d1_32k"].get(t, {}).get("f1", -1)
    d2_32 = all_scores["d2_32k"].get(t, {}).get("f1", -1)
    d1_64 = all_scores["d1_64k"].get(t, {}).get("f1", -1)
    d2_64 = all_scores["d2_64k"].get(t, {}).get("f1", -1)
    b_64 = all_scores["base_64k"].get(t, {}).get("f1", -1)
    print(f"T{t:<5} | {d1_32*100:6.2f}%    | {d2_32*100:6.2f}%    | {d1_64*100:6.2f}%    | {d2_64*100:6.2f}%    | {b_64*100:6.2f}%")

print("=" * 100)

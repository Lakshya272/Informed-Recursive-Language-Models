import json
from pathlib import Path

REPO_ROOT = Path(r"C:\path\to\project\Downloads\Recursive language models\rlm-main-openai-vertex")
PAIRS_DIR = REPO_ROOT / "results" / "oolong" / "pairs"

d1_32k_file = PAIRS_DIR / "20260914T213436Z__vertex_openai__oolong_pairs__ctx32768__d1__n20__YOUR_GCP_PROJECT_ID" / "task_results.jsonl"
d1_64k_file = PAIRS_DIR / "20260917T083311Z__vertex_openai__oolong_pairs__ctx65536__d1__n20__YOUR_GCP_PROJECT_ID" / "task_results.jsonl"

def analyze_task_errors(fpath, target_tids=[15, 20]):
    records = {}
    with open(fpath, "r", encoding="utf-8") as fp:
        for line in fp:
            if not line.strip():
                continue
            rec = json.loads(line)
            tid_raw = str(rec.get("task_id", rec.get("id")))
            tid_num = int(tid_raw.replace("pairs_task_", "").replace("task_", "").lstrip("0"))
            if tid_num in target_tids:
                records[tid_num] = rec
    return records

rec_32k = analyze_task_errors(d1_32k_file)
rec_64k = analyze_task_errors(d1_64k_file)

for tid in [15, 20]:
    print(f"\n{'='*40} TASK {tid} {'='*40}")
    for name, recs in [("32K Depth-1", rec_32k), ("64K Depth-1", rec_64k)]:
        rec = recs.get(tid, {})
        metrics = rec.get("metrics", rec)
        f1 = metrics.get("f1", rec.get("f1", 0.0))
        prec = metrics.get("precision", rec.get("precision", 0.0))
        rec_val = metrics.get("recall", rec.get("recall", 0.0))
        pred_pairs = set(tuple(p) for p in rec.get("pred_pairs", rec.get("predicted_pairs", [])))
        gold_pairs = set(tuple(p) for p in rec.get("gold_pairs", []))
        
        tp = pred_pairs & gold_pairs
        fp = pred_pairs - gold_pairs
        fn = gold_pairs - pred_pairs
        
        print(f"\n--- {name} ---")
        print(f"F1: {f1*100:.2f}% | Precision: {prec*100:.2f}% | Recall: {rec_val*100:.2f}%")
        print(f"Counts: Gold={len(gold_pairs)}, Pred={len(pred_pairs)}, TP={len(tp)}, FP={len(fp)}, FN={len(fn)}")
        
        # Check unique users in gold vs pred
        gold_u1 = set(p[0] for p in gold_pairs)
        gold_u2 = set(p[1] for p in gold_pairs)
        pred_u1 = set(p[0] for p in pred_pairs)
        pred_u2 = set(p[1] for p in pred_pairs)
        
        print(f"Gold User1 set size: {len(gold_u1)}, Gold User2 set size: {len(gold_u2)}")
        print(f"Pred User1 set size: {len(pred_u1)}, Pred User2 set size: {len(pred_u2)}")
        
        fp_u1 = pred_u1 - gold_u1
        fn_u1 = gold_u1 - pred_u1
        fp_u2 = pred_u2 - gold_u2
        fn_u2 = gold_u2 - pred_u2
        
        print(f"User 1 (Predicate A): FP users = {len(fp_u1)} {list(fp_u1)[:5]}, FN users = {len(fn_u1)} {list(fn_u1)[:5]}")
        print(f"User 2 (Predicate B): FP users = {len(fp_u2)} {list(fp_u2)[:5]}, FN users = {len(fn_u2)} {list(fn_u2)[:5]}")
        
        # Check Cartesian product size
        expected_pred_cartesian = len(pred_u1) * len(pred_u2)
        expected_gold_cartesian = len(gold_u1) * len(gold_u2)
        print(f"Cartesian product check: Pred pairs == |u1|*|u2|? {len(pred_pairs)} vs {expected_pred_cartesian}; Gold: {len(gold_pairs)} vs {expected_gold_cartesian}")

import json
from pathlib import Path

def analyze():
    print("=" * 80)
    print("PHASE B FULL BENCHMARK RESULTS AUDIT")
    print("=" * 80)

    # 1. LongCoT-mini
    lc_path = Path("results/phase_b_longcot/task_results.jsonl")
    lc_records = []
    if lc_path.exists():
        for line in lc_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                lc_records.append(json.loads(line))

    print(f"\n1. LongCoT-mini (N={len(lc_records)}):")
    lc_correct = sum(1 for r in lc_records if r.get("is_correct"))
    if lc_records:
        acc = lc_correct / len(lc_records) * 100
        print(f"   Overall Accuracy: {lc_correct}/{len(lc_records)} ({acc:.2f}%)")
        domain_stats = {}
        for r in lc_records:
            d = r.get("domain")
            domain_stats.setdefault(d, {"total": 0, "correct": 0})
            domain_stats[d]["total"] += 1
            if r.get("is_correct"):
                domain_stats[d]["correct"] += 1
        for d, s in domain_stats.items():
            d_acc = s["correct"] / s["total"] * 100 if s["total"] else 0
            print(f"     - {d:10s}: {s['correct']:2d}/{s['total']:2d} ({d_acc:5.1f}%)")

    # 2. OOLONG-Pairs 64K
    oo_path = Path("results/phase_b_oolong_pairs/paired_eval_results.jsonl")
    oo_records = []
    if oo_path.exists():
        for line in oo_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                oo_records.append(json.loads(line))

    print(f"\n2. OOLONG-Pairs 64K (N={len(oo_records)}):")
    if oo_records:
        base_f1s = [r["baseline"]["score"] for r in oo_records]
        treat_f1s = [r["treatment"]["score"] for r in oo_records]
        base_macro = sum(base_f1s) / len(base_f1s)
        treat_macro = sum(treat_f1s) / len(treat_f1s)
        lift = treat_macro - base_macro
        print(f"   Baseline Macro F1:  {base_macro:.4f} ({base_macro*100:.2f}%)")
        print(f"   Treatment Macro F1: {treat_macro:.4f} ({treat_macro*100:.2f}%)")
        print(f"   Net Macro Lift:     {lift:+.4f} ({lift*100:+.2f}%)")

        # Contingency table (F1 > 0.95)
        a_preserved = sum(1 for r in oo_records if r["baseline"]["score"] >= 0.95 and r["treatment"]["score"] >= 0.95)
        b_regressed = sum(1 for r in oo_records if r["baseline"]["score"] >= 0.95 and r["treatment"]["score"] < 0.95)
        c_recovered = sum(1 for r in oo_records if r["baseline"]["score"] < 0.95 and r["treatment"]["score"] >= 0.95)
        d_both_fail = sum(1 for r in oo_records if r["baseline"]["score"] < 0.95 and r["treatment"]["score"] < 0.95)
        print(f"   Contingency Matrix (Threshold F1 >= 0.95):")
        print(f"     - Preserved (Base+ / Treat+): {a_preserved}")
        print(f"     - Regressed (Base+ / Treat-): {b_regressed}")
        print(f"     - Recovered (Base- / Treat+): {c_recovered}")
        print(f"     - Unrecovered (Base- / Treat-): {d_both_fail}")

    # 3. LongBench-v2 CodeQA
    cq_path = Path("results/phase_b_codeqa/task_results.jsonl")
    cq_records = []
    if cq_path.exists():
        for line in cq_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                cq_records.append(json.loads(line))

    print(f"\n3. LongBench-v2 CodeQA (N={len(cq_records)}):")
    if cq_records:
        cq_correct = sum(1 for r in cq_records if r.get("is_correct"))
        acc = cq_correct / len(cq_records) * 100
        print(f"   Accuracy: {cq_correct}/{len(cq_records)} ({acc:.2f}%)")

    # Update summary.json for LongCoT to reflect all 50 questions
    if lc_records and len(lc_records) == 50:
        lc_summary_path = Path("results/phase_b_longcot/summary.json")
        lc_summary = {
            "total_evaluated": len(lc_records),
            "total_correct": lc_correct,
            "accuracy": lc_correct / len(lc_records),
            "domain_accuracy": {d: (domain_stats[d]["correct"] / domain_stats[d]["total"]) for d in domain_stats}
        }
        with open(lc_summary_path, "w", encoding="utf-8") as f:
            json.dump(lc_summary, f, indent=2)
        print(f"\nUpdated {lc_summary_path} with complete 50-task results.")

if __name__ == "__main__":
    analyze()

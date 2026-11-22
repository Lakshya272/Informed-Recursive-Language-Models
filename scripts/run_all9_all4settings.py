import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.audit_gross_error_multicondition import audit_setting

all_9 = [11, 13, 14, 15, 16, 17, 18, 19, 20]
settings = [
    ("32K Depth-1", "results/oolong/pairs/20260914T213436Z__vertex_openai__oolong_pairs__ctx32768__d1__n20__YOUR_GCP_PROJECT_ID", "oolong_32k_context_0.json"),
    ("32K Depth-2", "results/oolong/pairs/20260915T050125Z__vertex_openai__oolong_pairs__ctx32768__d2__n20__pYOUR_GCP_PROJECT_ID", "oolong_32k_context_0.json"),
    ("64K Depth-1", "results/oolong/pairs/20260917T083311Z__vertex_openai__oolong_pairs__ctx65536__d1__n20__YOUR_GCP_PROJECT_ID", "oolong_64k_context_0.json"),
    ("64K Depth-2", "results/oolong/pairs/20260915T054641Z__vertex_openai__oolong_pairs__ctx65536__d2__n20__YOUR_GCP_PROJECT_ID", "oolong_64k_context_0.json"),
]

full_data = {}
for sname, rpath, cfile in settings:
    rows = audit_setting(sname, rpath, cfile, all_9)
    full_data[sname] = rows
    print(f"\n=== {sname} ({len(rows)} tasks) ===")
    print("Task | |U_E| | |U_C| | FP_C | FN_C | Err_C | FP_E | FN_E | Err_E | GrossPairErr | Gross/|U_E| | Theo2Sided | Diff")
    print("-" * 115)
    for r in rows:
        print(f"T{r['task_id']:02d}  | {r['len_gold_E']:5d} | {r['len_gold_C']:5d} | "
              f"{r['fp_C']:4d} | {r['fn_C']:4d} | {r['err_C']:5d} | "
              f"{r['fp_E']:4d} | {r['fn_E']:4d} | {r['err_E']:5d} | "
              f"{r['gross_pair_err']:12d} | {r['ratio_gross_to_UE']:11.2f} | {r['theo_2sided']:10d} | {r['diff_theo']:+6d}")

with open("results/oolong/hybrid_gross_error_all9_all4settings.json", "w", encoding="utf-8") as f:
    json.dump(full_data, f, indent=2)
print("\nSaved to results/oolong/hybrid_gross_error_all9_all4settings.json")

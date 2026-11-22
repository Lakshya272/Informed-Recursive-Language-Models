import json
import glob

rates = {"input": 0.20 / 1e6, "output": 1.20 / 1e6}

def get_task_full_cost(jsonl_path):
    root_in, root_out, sub_in, sub_out, n_subs = 0, 0, 0, 0, 0
    with open(jsonl_path, "r", encoding="utf-8", errors="ignore") as f:
        for l in f:
            if not l.strip():
                continue
            try:
                ev = json.loads(l)
            except:
                continue
            if ev.get("type") == "iteration":
                root_in += int(len(str(ev.get("prompt", ""))) / 3.8)
                root_out += int(len(str(ev.get("response", ""))) / 3.8)
                for cb in ev.get("code_blocks", []):
                    res = cb.get("result", {})
                    for call in res.get("rlm_calls", []):
                        n_subs += 1
                        u = call.get("usage_summary", {})
                        sub_in += u.get("total_input_tokens", 0)
                        sub_out += u.get("total_output_tokens", 0)
    t_in = root_in + sub_in
    t_out = root_out + sub_out
    cost = t_in * rates["input"] + t_out * rates["output"]
    return t_in, t_out, cost, n_subs

runs = [
    ("Vanilla D1 (A1)", "results/luna_eval/oolong_pairs_depth1_vanilla/task_01/task_01.jsonl_*.jsonl"),
    ("Vanilla D2 (A0)", "results/luna_eval/oolong_pairs_depth2_vanilla/task_01/task_01.jsonl_*.jsonl"),
    ("Routing Only (A2)", "results/luna_eval/oolong_pairs_depth_auto_m1/task_01/task_01.jsonl_*.jsonl"),
    ("Verification Only (A3)", "results/luna_eval/oolong_pairs_depth1_m2/task_01/task_01.jsonl_*.jsonl"),
    ("Full System (A4)", "results/luna_eval/oolong_pairs_full_m1_m2/task_01/task_01.jsonl_*.jsonl"),
    ("Depth-0 REPL Only", "results/luna_eval/oolong_pairs_depth0_vanilla/task_01/task_01.jsonl_*.jsonl"),
    ("SRLM Traj 1 (K=5)", "results/luna_eval/srlm_oolong_pairs_recursive_k5/task_1/traj_01.jsonl_2026-09-24_18-33-16_*.jsonl"),
    ("SRLM Traj 2 (K=5)", "results/luna_eval/srlm_oolong_pairs_recursive_k5/task_1/traj_02.jsonl_*.jsonl"),
    ("SRLM Traj 3 (K=5)", "results/luna_eval/srlm_oolong_pairs_recursive_k5/task_1/traj_03.jsonl_*.jsonl"),
    ("SRLM Traj 4 (K=5)", "results/luna_eval/srlm_oolong_pairs_recursive_k5/task_1/traj_04.jsonl_*.jsonl"),
    ("SRLM Traj 5 (K=5)", "results/luna_eval/srlm_oolong_pairs_recursive_k5/task_1/traj_05.jsonl_*.jsonl"),
]

print("=== TASK 1 EXACT TOTAL COST COMPARISON (ROOT + ALL SUBCALLS) ===")
srlm_5_cost = 0
srlm_5_in = 0
srlm_5_out = 0
for name, pat in runs:
    matched = glob.glob(pat)
    if matched:
        tin, tout, c, n_s = get_task_full_cost(matched[0])
        print(f"{name:<24} | In: {tin:>10,} | Out: {tout:>7,} | Subcalls: {n_s:>2} | Cost: USD ${c:.4f} (INR {c*83.5:.2f})")
        if "SRLM Traj" in name:
            srlm_5_cost += c
            srlm_5_in += tin
            srlm_5_out += tout

print("-" * 90)
print(f"{'SRLM TOTAL (ALL 5 ROLLOUTS)':<24} | In: {srlm_5_in:>10,} | Out: {srlm_5_out:>7,} |           | Cost: USD ${srlm_5_cost:.4f} (INR {srlm_5_cost*83.5:.2f})")

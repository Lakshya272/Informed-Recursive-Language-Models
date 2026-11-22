import glob
import json
import os
import numpy as np

path_pat = 'results/luna_eval/oolong_pairs_depth0_vanilla/task_*/task_*.jsonl_*.jsonl'
files = glob.glob(path_pat)

rates = {'input': 0.20 / 1e6, 'output': 1.20 / 1e6}

total_in = 0
total_out = 0
task_costs = []
task_data = []

for f in sorted(files):
    t_name = os.path.basename(os.path.dirname(f))
    tin, tout = 0, 0
    with open(f, 'r', encoding='utf-8', errors='ignore') as fp:
        for l in fp:
            if not l.strip():
                continue
            try:
                ev = json.loads(l)
            except Exception:
                continue
            if ev.get('type') == 'iteration':
                tin += int(len(str(ev.get('prompt', ''))) / 3.8)
                tout += int(len(str(ev.get('response', ''))) / 3.8)
                for cb in ev.get('code_blocks', []):
                    res = cb.get('result', {})
                    for call in res.get('rlm_calls', []):
                        u = call.get('usage_summary', {})
                        tin += u.get('total_input_tokens', 0)
                        tout += u.get('total_output_tokens', 0)
    c = tin * rates['input'] + tout * rates['output']
    task_costs.append(c)
    total_in += tin
    total_out += tout
    task_data.append((t_name, tin, tout, c))

print(f"=== DEPTH-0 BASELINE (REPL ONLY) COST BREAKDOWN ({len(task_data)} tasks) ===")
print(f"{'Task':<10} | {'Input Tok':<12} | {'Output Tok':<12} | {'Cost (USD)':<12} | {'Cost (INR)':<10}")
print("-" * 65)
for t_name, tin, tout, c in task_data:
    print(f"{t_name:<10} | {tin:<12,} | {tout:<12,} | ${c:<11.4f} | Rs {c*83.5:<8.2f}")

total_cost = total_in * rates['input'] + total_out * rates['output']
mean_c = np.mean(task_costs) if task_costs else 0.0
std_c = np.std(task_costs) if task_costs else 0.0
mean_in = np.mean([d[1] for d in task_data]) if task_data else 0.0
mean_out = np.mean([d[2] for d in task_data]) if task_data else 0.0

print("=" * 65)
print(f"Total Completed Tasks: {len(task_data)} / 20")
print(f"Total Input Tokens:    {total_in:,}")
print(f"Total Output Tokens:   {total_out:,}")
print(f"Total Cost:            ${total_cost:.4f} USD (Rs {total_cost*83.5:.2f} INR)")
print(f"Mean Cost per Task:    ${mean_c:.4f} +/- ${std_c:.4f} USD (Rs {mean_c*83.5:.2f} +/- Rs {std_c*83.5:.2f} INR)")
print(f"Mean Input / Task:     {mean_in:,.0f} tokens")
print(f"Mean Output / Task:    {mean_out:,.0f} tokens")

# Also check F1 scores from paired_eval_results.jsonl
results_file = "results/luna_eval/oolong_pairs_depth0_vanilla/paired_eval_results.jsonl"
if os.path.exists(results_file):
    f1s = []
    with open(results_file, "r", encoding="utf-8") as fp:
        for line in fp:
            d = json.loads(line)
            f1 = d.get("treatment", {}).get("score")
            if f1 is not None:
                f1s.append(f1)
    if f1s:
        print(f"\nMean F1 across {len(f1s)} tasks: {np.mean(f1s)*100:.2f}%")
        print(f"Existential (T1-T10) F1:  {np.mean(f1s[:10])*100:.2f}% (if len >= 10: {len(f1s[:10])} tasks)")
        if len(f1s) > 10:
            print(f"Hybrid (T11-T20) F1:       {np.mean(f1s[10:])*100:.2f}% ({len(f1s[10:])} tasks)")

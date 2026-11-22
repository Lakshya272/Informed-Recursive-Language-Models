import json
import glob
from pathlib import Path
import numpy as np

# Azure Pricing for gpt-5.6-luna
# Short context (<= 128k): $0.20 / 1M input, $1.20 / 1M output
# Long context (> 128k): $0.40 / 1M input, $1.80 / 1M output
RATES = {
    'input': 0.20 / 1e6,
    'output': 1.20 / 1e6,
}

def analyze_directory(dir_name):
    d = Path('results/luna_eval', dir_name)
    if not d.exists():
        return None
    task_files = sorted(list(d.rglob('task_*.jsonl')))
    task_files = [f for f in task_files if f.name not in ['task_results.jsonl', 'paired_eval_results.jsonl']]
    if not task_files:
        return None

    task_costs = []
    task_in_toks = []
    task_out_toks = []
    total_calls = 0

    for f in task_files:
        in_tok = 0
        out_tok = 0
        calls = 0
        try:
            with open(f, 'r', encoding='utf-8', errors='ignore') as fp:
                for line in fp:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        ev = json.loads(line)
                    except Exception:
                        continue
                    if ev.get('type') == 'iteration':
                        calls += 1
                        # Estimate tokens using standard character ratio (3.8 chars/tok) or token counts if available
                        p_len = len(str(ev.get('prompt', '')))
                        r_len = len(str(ev.get('response', '')))
                        in_tok += p_len / 3.8
                        out_tok += r_len / 3.8
        except Exception as e:
            continue

        cost = in_tok * RATES['input'] + out_tok * RATES['output']
        task_costs.append(cost)
        task_in_toks.append(in_tok)
        task_out_toks.append(out_tok)
        total_calls += calls

    if not task_costs:
        return None

    n = len(task_costs)
    c_m = float(np.mean(task_costs))
    c_s = float(np.std(task_costs))
    in_m = float(np.mean(task_in_toks))
    in_s = float(np.std(task_in_toks))
    out_m = float(np.mean(task_out_toks))
    out_s = float(np.std(task_out_toks))

    return {
        'n': n,
        'cost_mean': c_m,
        'cost_std': c_s,
        'in_tok_mean': in_m,
        'in_tok_std': in_s,
        'out_tok_mean': out_m,
        'out_tok_std': out_s,
        'total_calls': total_calls,
    }

if __name__ == '__main__':
    names = [
        'codeqa_depth1_vanilla',
        'codeqa_depth2_vanilla',
        'codeqa_m1_only',
        'codeqa_m2_only',
        'codeqa_full_m1_m2',
        'oolong_pairs_depth1_vanilla',
        'oolong_pairs_depth2_vanilla',
        'oolong_pairs_depth_auto_m1',
        'oolong_pairs_depth1_m2',
        'oolong_pairs_depth2_m2',
        'oolong_pairs_full_m1_m2',
    ]
    print(f"{'Condition':<30} | {'Tasks':<5} | {'Cost Mean +/- Std':<24} | {'INR Mean +/- Std':<22} | {'Input Toks (k)':<20} | {'Output Toks (k)':<20}", flush=True)
    print("-" * 130, flush=True)
    for name in names:
        stats = analyze_directory(name)
        if stats:
            c_str = f"${stats['cost_mean']:.4f} +/- ${stats['cost_std']:.4f}"
            inr_str = f"INR {stats['cost_mean']*83.5:.2f} +/- {stats['cost_std']*83.5:.2f}"
            in_str = f"{stats['in_tok_mean']/1000:.1f}k +/- {stats['in_tok_std']/1000:.1f}k"
            out_str = f"{stats['out_tok_mean']/1000:.1f}k +/- {stats['out_tok_std']/1000:.1f}k"
            print(f"{name:<30} | {stats['n']:<5} | {c_str:<24} | {inr_str:<22} | {in_str:<20} | {out_str:<20}", flush=True)

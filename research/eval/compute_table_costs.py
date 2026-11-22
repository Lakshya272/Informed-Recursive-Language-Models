import glob
import json
import os
import numpy as np

rates = {'input': 0.20 / 1e6, 'output': 1.20 / 1e6}

def parse_trajectory_tokens_and_cost(jsonl_path):
    tin, tout, n_subs = 0, 0, 0
    with open(jsonl_path, 'r', encoding='utf-8', errors='ignore') as fp:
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
                    if isinstance(res, dict):
                        for call in res.get('rlm_calls', []):
                            n_subs += 1
                            u = call.get('usage_summary', {}) if isinstance(call, dict) else {}
                            tin += u.get('total_input_tokens', 0)
                            tout += u.get('total_output_tokens', 0)
    c = tin * rates['input'] + tout * rates['output']
    return tin, tout, c, n_subs

def audit_suite(dir_path):
    # Find all trajectory jsonl files
    files = sorted(glob.glob(f"{dir_path}/**/*.jsonl*", recursive=True))
    traj_files = [f for f in files if 'paired_eval' not in f and 'task_results' not in f and 'summary' not in f and 'metadata' not in f]

    task_trajs = {}
    for f in traj_files:
        parent = os.path.basename(os.path.dirname(f))
        if parent.startswith('task_') or parent.startswith('0'):
            if parent not in task_trajs:
                task_trajs[parent] = []
            task_trajs[parent].append(f)
        else:
            fname = os.path.basename(f)
            t_id = fname.split('.')[0]
            if t_id not in task_trajs:
                task_trajs[t_id] = []
            task_trajs[t_id].append(f)

    task_costs = []
    task_in_tokens = []
    task_out_tokens = []
    for tid, tfiles in sorted(task_trajs.items()):
        latest_file = sorted(tfiles, key=lambda p: os.path.getmtime(p))[-1]
        tin, tout, c, n_subs = parse_trajectory_tokens_and_cost(latest_file)
        task_costs.append(c)
        task_in_tokens.append(tin)
        task_out_tokens.append(tout)

    if task_costs:
        return np.mean(task_costs), np.std(task_costs), len(task_costs), task_costs
    return 0.0, 0.0, 0, []

runs = [
    # OOLONG-Pairs
    ('OOLONG-Pairs Depth-0 (REPL Only)', 'results/luna_eval/oolong_pairs_depth0_vanilla'),
    ('OOLONG-Pairs Vanilla D1 (A1)', 'results/luna_eval/oolong_pairs_depth1_vanilla'),
    ('OOLONG-Pairs Vanilla D2 (A0)', 'results/luna_eval/oolong_pairs_depth2_vanilla'),
    ('OOLONG-Pairs Routing (A2)', 'results/luna_eval/oolong_pairs_depth_auto_m1'),
    ('OOLONG-Pairs Verification (A3)', 'results/luna_eval/oolong_pairs_depth1_m2'),
    ('OOLONG-Pairs Full System (A4)', 'results/luna_eval/oolong_pairs_full_m1_m2'),
    # CodeQA
    ('CodeQA Depth-0 (REPL Only)', 'results/luna_eval/codeqa_depth0_vanilla'),
    ('CodeQA Vanilla D1 (A1)', 'results/luna_eval/codeqa_depth1_vanilla'),
    ('CodeQA Vanilla D2 (A0)', 'results/luna_eval/codeqa_depth2_vanilla'),
    ('CodeQA Routing (A2)', 'results/luna_eval/codeqa_m1_only'),
    ('CodeQA Verification (A3)', 'results/luna_eval/codeqa_m2_only'),
    ('CodeQA Full System (A4)', 'results/luna_eval/codeqa_full_m1_m2'),
]

print(f"{'Condition':<35} | {'Tasks':<6} | {'Mean Cost +/- Std':<25}", flush=True)
print("-" * 75, flush=True)
results_dict = {}
for name, path in runs:
    m, s, n, c_list = audit_suite(path)
    results_dict[name] = (m, s, n, c_list)
    print(f"{name:<35} | {n:<6} | ${m:.4f} +/- ${s:.4f}", flush=True)

# Also check existential (tasks 1-10) and hybrid (tasks 11-20) for OOLONG-Pairs
print("\n=== OOLONG-PAIRS SUBSET COSTS (EXISTENTIAL vs HYBRID) ===", flush=True)
for name in ['OOLONG-Pairs Depth-0 (REPL Only)', 'OOLONG-Pairs Vanilla D1 (A1)', 'OOLONG-Pairs Vanilla D2 (A0)', 'OOLONG-Pairs Routing (A2)', 'OOLONG-Pairs Verification (A3)', 'OOLONG-Pairs Full System (A4)']:
    m, s, n, c_list = results_dict[name]
    if len(c_list) >= 20:
        ex_m, ex_s = np.mean(c_list[:10]), np.std(c_list[:10])
        hy_m, hy_s = np.mean(c_list[10:]), np.std(c_list[10:])
        print(f"{name}:", flush=True)
        print(f"  Existential (T01-T10): ${ex_m:.4f} +/- ${ex_s:.4f}", flush=True)
        print(f"  Hybrid (T11-T20):      ${hy_m:.4f} +/- ${hy_s:.4f}", flush=True)

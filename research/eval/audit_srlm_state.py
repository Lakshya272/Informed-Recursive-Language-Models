import glob
import json
import os

suites = [
    ('OOLONG-Pairs Recursive (Variant A)', 'results/luna_eval/srlm_oolong_pairs_recursive_k8', 'results/luna_eval/srlm_oolong_pairs_recursive_k5'),
    ('OOLONG-Pairs No-Subcall (Variant B)', 'results/luna_eval/srlm_oolong_pairs_no_subcall_k8', 'results/luna_eval/srlm_oolong_pairs_no_subcall_k5'),
    ('CodeQA Recursive (Variant A)', 'results/luna_eval/srlm_codeqa_recursive_k8', 'results/luna_eval/srlm_codeqa_recursive_k5'),
    ('CodeQA No-Subcall (Variant B)', 'results/luna_eval/srlm_codeqa_no_subcall_k8', 'results/luna_eval/srlm_codeqa_no_subcall_k5'),
]

print("=== EXACT SRLM EXPERIMENTAL AUDIT (TASK BY TASK) ===\n")

for name, path_k8, path_k5 in suites:
    print(f"Suite: {name}")
    active_path = path_k8 if os.path.exists(path_k8) else path_k5
    if not os.path.exists(active_path):
        print("  Status: NOT STARTED YET (Pending queue)\n")
        continue

    meta_file = os.path.join(active_path, 'per_trajectory_metadata.jsonl')
    task_rollouts = {}
    if os.path.exists(meta_file):
        with open(meta_file, 'r', encoding='utf-8') as f:
            for l in f:
                if l.strip():
                    try:
                        d = json.loads(l)
                        tid = str(d.get('task_id'))
                        if tid not in task_rollouts:
                            task_rollouts[tid] = []
                        task_rollouts[tid].append(d)
                    except Exception:
                        pass

    res_file = os.path.join(active_path, 'task_results.jsonl')
    completed_summaries = {}
    if os.path.exists(res_file):
        with open(res_file, 'r', encoding='utf-8') as f:
            for l in f:
                if l.strip():
                    try:
                        d = json.loads(l)
                        completed_summaries[str(d.get('task_id'))] = d
                    except Exception:
                        pass

    print(f"  Active Directory: {active_path}")
    print(f"  Total Tasks Encountered: {len(task_rollouts)}")
    for tid in sorted(task_rollouts.keys(), key=lambda x: (len(x), x)):
        rollouts = task_rollouts[tid]
        n_rollouts = len(rollouts)
        summary = completed_summaries.get(tid)
        if summary and len(summary.get('all_candidate_scores', [])) == 8:
            status = f"Completed at K=8 (Winner: Traj {summary.get('selected_trajectory_id')}, Score: {summary.get('final_task_score'):.4f})"
        elif summary and len(summary.get('all_candidate_scores', [])) == 5:
            status = f"Completed at K=5 (Pending +3 rollouts to reach K=8)"
        else:
            status = f"In Progress ({n_rollouts} rollouts generated so far)"
        print(f"    Task {tid:<20}: {n_rollouts} rollouts on disk | {status}")
    print()

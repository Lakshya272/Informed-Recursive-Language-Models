import glob
import json
import os

files = sorted(glob.glob('results/luna_eval/srlm_oolong_pairs_recursive_k5/task_1/*.jsonl'))
print(f"Found {len(files)} trajectory files in task_1 directory:")
for f in files:
    print(f"  {os.path.basename(f)} ({os.path.getsize(f):,} bytes)")

meta_file = 'results/luna_eval/srlm_oolong_pairs_recursive_k5/per_trajectory_metadata.jsonl'
if os.path.exists(meta_file):
    print("\nPer-trajectory metadata records for Task 1 in current run:")
    with open(meta_file, 'r', encoding='utf-8') as fp:
        for line in fp:
            d = json.loads(line)
            tid = str(d.get('task_id'))
            if tid in ['1', 'task_1', 'pairs_task_01']:
                traj_id = d.get('trajectory_id')
                score = d.get('benchmark_score', 0.0)
                tin = d.get('input_tokens', 0)
                tout = d.get('output_tokens', 0)
                cost = d.get('API_cost', 0.0)
                ans = str(d.get('final_answer', ''))[:40]
                print(f"  Trajectory {traj_id}: Score = {score:.4f} | In = {tin:,} | Out = {tout:,} | Cost = ${cost:.4f} | Pred = '{ans}'")

task_res_file = 'results/luna_eval/srlm_oolong_pairs_recursive_k5/task_results.jsonl'
if os.path.exists(task_res_file):
    print("\nTask 1 Selection Result:")
    with open(task_res_file, 'r', encoding='utf-8') as fp:
        for line in fp:
            d = json.loads(line)
            tid = str(d.get('task_id'))
            if tid in ['1', 'task_1', 'pairs_task_01']:
                print(f"  Selected Trajectory ID: {d.get('selected_trajectory_id')}")
                print(f"  Final Task Score:       {d.get('final_task_score'):.4f}")
                print(f"  Total Cost (all 5):     ${d.get('total_cost_across_all_5'):.4f} USD (Rs {d.get('total_cost_across_all_5')*83.5:.2f} INR)")
                print(f"  Total Tokens (all 5):   {d.get('total_tokens'):,}")
                print(f"  Candidate Scores:       {d.get('all_candidate_scores')}")

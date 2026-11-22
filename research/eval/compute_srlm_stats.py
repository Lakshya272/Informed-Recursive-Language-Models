import json, os, statistics

base = 'results/luna_eval'
for d in ['srlm_codeqa_recursive_k5', 'srlm_codeqa_no_subcall_k5', 'srlm_oolong_pairs_recursive_k5', 'srlm_oolong_pairs_no_subcall_k5']:
    fp = os.path.join(base, d, 'task_results.jsonl')
    if not os.path.exists(fp):
        print(f'{d}: no results')
        continue
    lines = [json.loads(l) for l in open(fp)]
    n = len(lines)
    scores = [l.get('final_task_score', 0) for l in lines]
    costs = [l.get('total_cost_across_all_5', 0) for l in lines]
    mean_score = sum(scores)/n if n else 0
    mean_cost = sum(costs)/n if n else 0
    std_cost = statistics.stdev(costs) if n > 1 else 0
    correct = sum(1 for l in lines if l.get('is_correct', False))
    print(f'{d}: {n} tasks, mean_score={mean_score:.4f}, correct={correct}/{n}={correct/n*100:.1f}%, cost=${mean_cost:.4f} +/- {std_cost:.4f}')

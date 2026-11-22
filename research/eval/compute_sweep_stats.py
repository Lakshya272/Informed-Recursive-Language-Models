import json, os, statistics

base = 'results/luna_eval/sweep'
for d in sorted(os.listdir(base)):
    fp = os.path.join(base, d, 'task_results.jsonl')
    if not os.path.exists(fp):
        print(f'{d}: no results')
        continue
    lines = [json.loads(l) for l in open(fp)]
    scores = [l.get('score', l.get('accuracy', 0)) for l in lines]
    costs = [l.get('cost_usd', l.get('cost', 0)) for l in lines]
    n = len(lines)
    mean_score = sum(scores)/n if n else 0
    mean_cost = sum(costs)/n if n else 0
    std_cost = statistics.stdev(costs) if n > 1 else 0
    print(f'{d}: {n} tasks, score={mean_score:.4f}, cost=${mean_cost:.4f} +/- {std_cost:.4f}')

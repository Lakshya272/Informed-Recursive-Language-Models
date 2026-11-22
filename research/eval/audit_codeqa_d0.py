import glob
import json
import os
import numpy as np

files = glob.glob('results/luna_eval/codeqa_depth0_vanilla/trajectories/*/*.jsonl*')
rates = {'input': 0.20 / 1e6, 'output': 1.20 / 1e6}

total_in, total_out = 0, 0
costs = []

for f in files:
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
    c = tin * rates['input'] + tout * rates['output']
    costs.append(c)
    total_in += tin
    total_out += tout

total_cost = total_in * rates['input'] + total_out * rates['output']
print(f"CodeQA Depth-0 (N={len(files)} tasks evaluated):")
print(f"Total Input Tokens:  {total_in:,}")
print(f"Total Output Tokens: {total_out:,}")
print(f"Total Cost:          ${total_cost:.4f} USD (Rs {total_cost*83.5:.2f} INR)")
print(f"Mean Cost / Task:    ${np.mean(costs):.4f} +/- ${np.std(costs):.4f} USD (Rs {np.mean(costs)*83.5:.2f} +/- Rs {np.std(costs)*83.5:.2f})")

summary_file = 'results/luna_eval/codeqa_depth0_vanilla/summary.json'
if os.path.exists(summary_file):
    with open(summary_file, 'r', encoding='utf-8') as fp:
        s = json.load(fp)
        print("\nSummary Results:")
        print(f"Total Evaluated: {s.get('total_evaluated')}")
        print(f"Total Correct:   {s.get('correct')}")
        print(f"Accuracy:        {s.get('accuracy')*100:.2f}%")

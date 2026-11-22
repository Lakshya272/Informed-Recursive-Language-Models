import glob, json, os, numpy as np

rates = {'input': 0.20 / 1e6, 'output': 1.20 / 1e6}

def parse_fast(path):
    tin, tout = 0, 0
    with open(path, 'r', encoding='utf-8', errors='ignore') as fp:
        for line in fp:
            if '"iteration"' not in line:
                continue
            try:
                ev = json.loads(line)
            except Exception:
                continue
            p = ev.get('prompt', '')
            r = ev.get('response', '')
            tin += int(len(str(p)) / 3.8)
            tout += int(len(str(r)) / 3.8)
            for cb in ev.get('code_blocks', []):
                res = cb.get('result', {})
                if isinstance(res, dict):
                    for call in res.get('rlm_calls', []):
                        u = call.get('usage_summary', {}) if isinstance(call, dict) else {}
                        tin += u.get('total_input_tokens', 0)
                        tout += u.get('total_output_tokens', 0)
    return tin * rates['input'] + tout * rates['output']

if __name__ == '__main__':
    for c in ['codeqa_depth1_vanilla', 'codeqa_depth2_vanilla', 'codeqa_m1_only', 'codeqa_m2_only', 'codeqa_full_m1_m2']:
        p = f'results/luna_eval/{c}'
        files = sorted(glob.glob(f'{p}/trajectories/**/*.jsonl*', recursive=True))
        task_trajs = {}
        for f in files:
            task_trajs.setdefault(os.path.basename(os.path.dirname(f)), []).append(f)
        costs = [parse_fast(sorted(fs, key=os.path.getmtime)[-1]) for t, fs in sorted(task_trajs.items())]
        print(f'{c}: n={len(costs)}, mean=${np.mean(costs):.4f} +/- ${np.std(costs):.4f}', flush=True)

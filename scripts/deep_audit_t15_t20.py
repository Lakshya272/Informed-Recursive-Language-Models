import json
import re
from pathlib import Path

REPO_ROOT = Path(r"C:\path\to\project\Downloads\Recursive language models\rlm-main-openai-vertex")
PAIRS_32K = REPO_ROOT / "results" / "oolong" / "pairs" / "20260914T213436Z__vertex_openai__oolong_pairs__ctx32768__d1__n20__YOUR_GCP_PROJECT_ID"
PAIRS_64K = REPO_ROOT / "results" / "oolong" / "pairs" / "20260917T083311Z__vertex_openai__oolong_pairs__ctx65536__d1__n20__YOUR_GCP_PROJECT_ID"

def extract_repl_blocks_from_md(md_path):
    if not md_path.exists():
        return "File not found"
    content = md_path.read_text(encoding="utf-8", errors="ignore")
    # find python/repl code blocks
    code_blocks = re.findall(r"```(?:python|repl)?\n(.*?)```", content, re.DOTALL)
    return code_blocks

def inspect_task(task_num, run_dir, label="32K"):
    traj_dir = run_dir / "trajectories" / f"{task_num:02d}_pairs_task_{task_num:02d}"
    md_file = traj_dir / "trajectory.md"
    calls_file = traj_dir / "calls.jsonl"
    events_file = traj_dir / "events.jsonl"
    
    print(f"\n{'='*30} TASK {task_num} ({label}) {'='*30}")
    if md_file.exists():
        blocks = extract_repl_blocks_from_md(md_file)
        print(f"Total REPL code blocks: {len(blocks)}")
        for i, b in enumerate(blocks[:6]):
            print(f"\n--- Code Block {i+1} ---")
            print(b[:1200])
            if len(b) > 1200:
                print("... [truncated]")
    else:
        print("trajectory.md not found at", md_file)

    if calls_file.exists():
        subcalls = []
        with open(calls_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    subcalls.append(json.loads(line))
        print(f"\nTotal sub-LLM calls: {len(subcalls)}")
        if subcalls:
            print("Sample sub-call prompt preview:")
            sample = subcalls[0]
            prompt = sample.get("prompt", "")
            print(str(prompt)[:500])
            print("Sample response:")
            print(str(sample.get("response", ""))[:300])

for tid in [15, 20]:
    inspect_task(tid, PAIRS_32K, "32K Depth-1")
    inspect_task(tid, PAIRS_64K, "64K Depth-1")

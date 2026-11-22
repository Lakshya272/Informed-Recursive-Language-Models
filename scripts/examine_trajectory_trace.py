import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

def summarize_traj(path):
    print(f"\n--- Reading: {path.name} ---")
    with open(path, "r", encoding="utf-8", errors="ignore") as fp:
        lines = [l for l in fp if l.strip()]
    print(f"Total steps: {len(lines)}")
    
    for idx, l in enumerate(lines[1:], 1):
        try:
            s = json.loads(l)
            resp = s.get("response", "")
            # print snippet of model response
            print(f"[Iter {idx}] Model Response: {resp[:180]}...")
            for cb in s.get("code_blocks", []):
                code = cb.get("code", "") if isinstance(cb, dict) else str(cb)
                res = cb.get("result", {}) if isinstance(cb, dict) else {}
                stdout = res.get("stdout", "") if isinstance(res, dict) else ""
                print(f"   Code executed:\n{code[:150]}...")
                if stdout:
                    print(f"   Output:\n{stdout[:150]}...")
            if s.get("final_answer"):
                print(f"   -> FINAL ANSWER: {s.get('final_answer')}")
        except Exception as e:
            pass

print("================================================================")
print("TASK: 66f39ac5821e116aacb2da81 (AMReX External Solvers)")
print("Gold: 1 (B) [PETSc Krylov subspace solvers]")
print("================================================================")
summarize_traj(REPO_ROOT / "results/codeqa/depth-1/trajectories/rlm_2026-09-19_16-20-49_cd411686.jsonl")
summarize_traj(REPO_ROOT / "results/codeqa/depth-2/trajectories/rlm_2026-09-19_16-40-21_5f09b7de.jsonl")

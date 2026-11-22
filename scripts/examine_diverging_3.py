import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

def summarize_task(title, p1, p2):
    print("=" * 80)
    print(title)
    print("=" * 80)
    for name, path in [("DEPTH-1", p1), ("DEPTH-2", p2)]:
        print(f"\n--- {name} ({path.name}) ---")
        with open(path, "r", encoding="utf-8", errors="ignore") as fp:
            lines = [l for l in fp if l.strip()]
        for idx, l in enumerate(lines[1:], 1):
            try:
                s = json.loads(l)
                fa = s.get("final_answer")
                resp = s.get("response", "")
                cbs = s.get("code_blocks", [])
                code_snippet = ""
                out_snippet = ""
                if cbs:
                    cb = cbs[0]
                    if isinstance(cb, dict):
                        code_snippet = cb.get("code", "")[:120].replace("\n", " ")
                        out_snippet = cb.get("result", {}).get("stdout", "")[:120].replace("\n", " ")
                print(f"[{idx}] Resp: {resp[:100]}... | Code: {code_snippet} | Out: {out_snippet}")
                if fa:
                    print(f"   -> FINAL ANSWER: {fa}")
            except Exception:
                pass

t1_p1 = REPO_ROOT / "results/codeqa/depth-1/trajectories/rlm_2026-09-19_16-07-01_aae159d6.jsonl"
t1_p2 = REPO_ROOT / "results/codeqa/depth-2/trajectories/rlm_2026-09-19_16-18-37_13fcffd6.jsonl"
summarize_task("TASK 1: 66fa700bbb02136c067c6c06 (Advantages of code base)", t1_p1, t1_p2)

t2_p1 = REPO_ROOT / "results/codeqa/depth-1/trajectories/rlm_2026-09-19_16-09-37_507ab4b4.jsonl"
t2_p2 = REPO_ROOT / "results/codeqa/depth-2/trajectories/rlm_2026-09-19_16-20-49_b1eef4b8.jsonl"
summarize_task("TASK 2: 66ecf139821e116aacb1e0e1 (Coarse structure of website: NOT implemented)", t2_p1, t2_p2)

t3_p1 = REPO_ROOT / "results/codeqa/depth-1/trajectories/rlm_2026-09-19_17-05-58_02c31085.jsonl"
t3_p2 = REPO_ROOT / "results/codeqa/depth-2/trajectories/rlm_2026-09-19_21-00-18_5dbbc848.jsonl"
summarize_task("TASK 3: 670cb73fbb02136c067d2502 (Pandas.eval TestEval complex comparison)", t3_p1, t3_p2)

import glob
import json
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CODEQA_DIR = REPO_ROOT / "results" / "codeqa"

queries = [
    ("66fa700bbb02136c067c6c06", b"advantages of this code base"),
    ("66f39ac5821e116aacb2da81", b"external solvers can be used in AMReX"),
    ("66ecf139821e116aacb1e0e1", b"coarse structure of a website"),
    ("670cb73fbb02136c067d2502", b"pandas.eval() in the TestEval class"),
]

def find_trajs_for_query(cond, pattern):
    traj_dir = CODEQA_DIR / cond / "trajectories"
    matches = []
    for tf in traj_dir.glob("*.jsonl"):
        if tf.stat().st_size < 1000:
            continue
        with open(tf, "rb") as fp:
            head = fp.read(131072)
            if pattern.lower() in head.lower():
                matches.append(tf)
    return matches

for tid, pat in queries:
    m1 = find_trajs_for_query("depth-1", pat)
    m2 = find_trajs_for_query("depth-2", pat)
    print(f"Task ID {tid} ({pat.decode()}):")
    print(f"  Depth-1 trajectory: {[m.name for m in m1]}")
    print(f"  Depth-2 trajectory: {[m.name for m in m2]}")

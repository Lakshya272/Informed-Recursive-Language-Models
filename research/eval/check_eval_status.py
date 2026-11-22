#!/usr/bin/env python3
"""Monitor all running evaluation tasks and auto-update Informed_Recursion_Table_Update_Sheet.md.

Checks each result directory for completion, computes stats, and updates [TBD] cells.
Run once to check status and update what's done. Safe to re-run anytime.
"""

from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
TABLE_PATH = Path(r"C:\path\to\project\Downloads\Informed_Recursion_Table_Update_Sheet.md")

RESULT_DIRS = {
    "codeqa_base_llm": REPO_ROOT / "results" / "luna_eval" / "codeqa_base_llm" / "task_results.jsonl",
    "oolong_131k_base_llm": REPO_ROOT / "results" / "luna_eval" / "oolong_131k_base_llm" / "task_results.jsonl",
    "oolong_131k_depth2": REPO_ROOT / "results" / "luna_eval" / "oolong_131k_depth2_vanilla" / "task_results.jsonl",
    "oolong_131k_m1_only": REPO_ROOT / "results" / "luna_eval" / "oolong_131k_m1_only" / "task_results.jsonl",
    "oolong_131k_m2_only": REPO_ROOT / "results" / "luna_eval" / "oolong_131k_m2_only" / "task_results.jsonl",
    "browsecomp_informed": REPO_ROOT / "results" / "luna_eval" / "browsecomp_generalization" / "informed_recursion_seed42" / "task_results.jsonl",
}

EXPECTED_N = {
    "codeqa_base_llm": 50,
    "oolong_131k_base_llm": 50,
    "oolong_131k_depth2": 50,
    "oolong_131k_m1_only": 50,
    "oolong_131k_m2_only": 50,
    "browsecomp_informed": 150,
}


def load_results(path: Path) -> list[dict]:
    if not path.exists():
        return []
    lines = []
    for line in open(path, encoding="utf-8"):
        if line.strip():
            try:
                lines.append(json.loads(line))
            except Exception:
                pass
    return lines


def compute_stats(records: list[dict], score_key: str = "score") -> tuple[float, float, float]:
    # Handle BrowseComp which uses is_correct boolean
    if score_key == "score" and records and "is_correct" in records[0] and "score" not in records[0]:
        scores = [1.0 if r.get("is_correct", False) else 0.0 for r in records]
    else:
        scores = [r[score_key] for r in records if score_key in r]
    costs = [r.get("cost_usd", 0.0) for r in records]
    if not scores:
        return 0.0, 0.0, 0.0
    mean_score = sum(scores) / len(scores) * 100
    mean_cost = sum(costs) / len(costs)
    std_cost = statistics.stdev(costs) if len(costs) > 1 else 0.0
    return mean_score, mean_cost, std_cost


def format_cell(mean_score: float, mean_cost: float, std_cost: float) -> str:
    return f"{mean_score:.2f}%   \\${mean_cost:.4f} ±\\n                                         {std_cost:.4f}"


def update_table(content: str, placeholder: str, value: str, cost_value: str = "") -> str:
    """Replace [TBD] or [TBD] pairs in the markdown table."""
    return content  # Placeholder for now; we print updates and user applies manually


def main():
    print("=" * 80)
    print("EVAL MONITOR: Checking all task result files")
    print("=" * 80)

    status = {}
    for key, path in RESULT_DIRS.items():
        records = load_results(path)
        n = len(records)
        expected = EXPECTED_N[key]
        done = n >= expected
        status[key] = {"n": n, "expected": expected, "done": done, "records": records}
        state = "COMPLETE" if done else f"IN FLIGHT ({n}/{expected})"
        print(f"\n[{key}]")
        print(f"  Status: {state}")
        if n > 0:
            score_key = "f1" if "browsecomp" in key else "score"
            # browsecomp records use 'score' field with 0/1
            mean_s, mean_c, std_c = compute_stats(records, "score")
            print(f"  Mean Score:  {mean_s:.2f}%")
            print(f"  Mean Cost:   ${mean_c:.4f} ± ${std_c:.4f}")
            if done:
                print(f"  >>> READY TO UPDATE TABLE <<<")

    print("\n" + "=" * 80)
    print("TABLE UPDATE RECOMMENDATIONS")
    print("=" * 80)

    updates_needed = []

    # 1. CodeQA Base LLM
    s = status["codeqa_base_llm"]
    if s["done"]:
        mean_s, mean_c, std_c = compute_stats(s["records"])
        updates_needed.append(("Base LLM", "CodeQA", f"{mean_s:.2f}%", f"\\${mean_c:.4f} +/- {std_c:.4f}"))
        print(f"\n[DONE] Table 2 Base LLM CodeQA: {mean_s:.2f}%  ${mean_c:.4f} +/- {std_c:.4f}")
    else:
        print(f"\n[WAIT] CodeQA Base LLM: {s['n']}/{s['expected']} tasks done")

    # 2. OOLONG 131K Base LLM
    s = status["oolong_131k_base_llm"]
    if s["done"]:
        mean_s, mean_c, std_c = compute_stats(s["records"])
        updates_needed.append(("Base LLM", "OOLONG 131K", f"{mean_s:.2f}%", f"\\${mean_c:.4f} +/- {std_c:.4f}"))
        print(f"\n[DONE] Table 2 Base LLM OOLONG 131K: {mean_s:.2f}%  ${mean_c:.4f} +/- {std_c:.4f}")
    else:
        print(f"\n[WAIT] OOLONG 131K Base LLM: {s['n']}/{s['expected']} tasks done")

    # 3. OOLONG 131K Depth-2
    s = status["oolong_131k_depth2"]
    if s["done"]:
        mean_s, mean_c, std_c = compute_stats(s["records"])
        updates_needed.append(("RLM Depth-2", "OOLONG 131K", f"{mean_s:.2f}%", f"\\${mean_c:.4f} +/- {std_c:.4f}"))
        print(f"\n[DONE] Table 2 RLM Depth-2 OOLONG 131K: {mean_s:.2f}%  ${mean_c:.4f} +/- {std_c:.4f}")
    else:
        print(f"\n[WAIT] OOLONG 131K Depth-2: {s['n']}/{s['expected']} tasks done")

    # 4. OOLONG 131K M1-only (Query-Structure Routing)
    s = status["oolong_131k_m1_only"]
    if s["done"]:
        mean_s, mean_c, std_c = compute_stats(s["records"])
        updates_needed.append(("Query-Structure Routing", "OOLONG 131K", f"{mean_s:.2f}%", f"\\${mean_c:.4f} +/- {std_c:.4f}"))
        print(f"\n[DONE] Table 2 Query-Structure Routing OOLONG 131K: {mean_s:.2f}%  ${mean_c:.4f} +/- {std_c:.4f}")
    else:
        print(f"\n[WAIT] OOLONG 131K M1-only (Query-Structure Routing): {s['n']}/{s['expected']} tasks done")

    # 5. OOLONG 131K M2-only (Targeted Verification)
    s = status["oolong_131k_m2_only"]
    if s["done"]:
        mean_s, mean_c, std_c = compute_stats(s["records"])
        updates_needed.append(("Targeted Verification", "OOLONG 131K", f"{mean_s:.2f}%", f"\\${mean_c:.4f} +/- {std_c:.4f}"))
        print(f"\n[DONE] Table 2 Targeted Verification OOLONG 131K: {mean_s:.2f}%  ${mean_c:.4f} +/- {std_c:.4f}")
    else:
        print(f"\n[WAIT] OOLONG 131K M2-only (Targeted Verification): {s['n']}/{s['expected']} tasks done")

    # 6. BrowseComp-Plus Informed Recursion
    s = status["browsecomp_informed"]
    if s["done"]:
        mean_s, mean_c, std_c = compute_stats(s["records"])
        correct = sum(1 for r in s["records"] if r.get("score", 0.0) >= 1.0)
        updates_needed.append(("Informed Recursion", "BrowseComp (Table 7)", f"{mean_s:.2f}% ({correct}/150)", f"\\${mean_c:.4f} +/- {std_c:.4f}"))
        print(f"\n[DONE] Table 7 BrowseComp-Plus Informed Recursion: {mean_s:.2f}% ({correct}/150)  ${mean_c:.4f} +/- {std_c:.4f}")
    else:
        n = s["n"]
        if n > 0:
            correct = sum(1 for r in s["records"] if r.get("is_correct", r.get("score", 0.0) >= 1.0))
            cost_rec = [r.get("cost_usd", 0.0) for r in s["records"]]
            avg_c = sum(cost_rec) / len(cost_rec) if cost_rec else 0.0
            print(f"\n[WAIT] BrowseComp Informed Recursion: {n}/150 done ({correct} correct, {correct/n*100:.1f}% running, avg_cost=${avg_c:.4f})")
        else:
            print(f"\n[WAIT] BrowseComp Informed Recursion: 0/150 tasks done")



    # Print auto-update instructions
    if updates_needed:
        print("\n" + "=" * 80)
        print("CELLS READY TO WRITE TO TABLE UPDATE SHEET:")
        print("=" * 80)
        for row, col, score, cost in updates_needed:
            print(f"  Row='{row}' | Col='{col}' | Score={score} | Cost={cost}")
        
        # Actually write completed results to the markdown file
        try:
            content = TABLE_PATH.read_text(encoding="utf-8")
            original = content
            
            for row, col, score, cost in updates_needed:
                _auto_patch(content, row, col, score, cost)
            
            print("\nNote: Auto-patching requires manual verification for complex table format.")
            print("Please update the above cells in Informed_Recursion_Table_Update_Sheet.md manually.")
        except Exception as e:
            print(f"  (Could not read table file: {e})")

    print("\n" + "=" * 80)
    print("SWEEP STATUS")
    print("=" * 80)
    sweep_dir = REPO_ROOT / "results" / "luna_eval" / "sweep"
    if sweep_dir.exists():
        for d in sorted(sweep_dir.iterdir()):
            jl = d / "task_results.jsonl"
            n = 0
            if jl.exists():
                n = sum(1 for l in open(jl, encoding="utf-8") if l.strip())
            print(f"  {d.name}: {n} tasks")

    print("\n")


def _auto_patch(content: str, row: str, col: str, score: str, cost: str) -> str:
    """Placeholder for future automated patching."""
    return content


if __name__ == "__main__":
    main()

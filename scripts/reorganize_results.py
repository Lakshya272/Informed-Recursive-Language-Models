#!/usr/bin/env python3
"""Reorganize results directories into clean, intuitive, human-readable hierarchy.

Hierarchy:
results/
├── oolong/
│   ├── baseline/                (Zero-shot base model, 131k, 50 tasks)
│   ├── depth-0/                 (REPL scratchpad, 131k, 50 tasks)
│   ├── depth-1/                 (RLM sub-query decomposition, 131k, 50 tasks)
│   ├── depth-2/                 (RLM recursive sub-queries, 131k, 50 tasks)
│   ├── depth-2_524k/            (RLM recursive sub-queries, 524k, 50 tasks)
│   ├── pairs/                   (oolong_pairs 32k and 64k)
│   └── archive/                 (early pilots and smoke tests)
│
├── longcot/
│   ├── baseline/                (Zero-shot base model, 50 tasks)
│   ├── depth-1_nohints/         (RLM Depth-1 without hints, 50 tasks)
│   ├── depth-1_hints/           (RLM Depth-1 with decomposition hints, 50 tasks)
│   ├── depth-2_nohints/         (RLM Depth-2 without hints, 50 tasks)
│   ├── depth-2_hints/           (RLM Depth-2 with decomposition hints, 50 tasks)
│   ├── depth-1/                 (junctions to nohints & hints)
│   ├── depth-2/                 (junctions to nohints & hints)
│   └── archive/                 (early 1-task pilot runs)
│
└── by_condition/ (and top-level baseline/, depth-1/, depth-2/, depth-0/ junctions)
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"


def make_junction(link: Path, target: Path) -> None:
    """Create Windows directory junction if not exists."""
    if link.exists():
        return
    link.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["cmd", "/c", "mklink", "/J", str(link.resolve()), str(target.resolve())]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"Warning: Failed to create junction {link} -> {target}: {res.stderr.strip()}")
    else:
        print(f"Created junction: {link.name} -> {target.name}")


def move_dir(src: Path, dst: Path) -> None:
    """Move directory if src exists."""
    if not src.exists():
        print(f"Source does not exist: {src}")
        return
    if dst.exists():
        print(f"Destination already exists: {dst}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
    print(f"Moved: {src.relative_to(REPO_ROOT)} -> {dst.relative_to(REPO_ROOT)}")


def generate_longcot_readme(dir_path: Path, title: str, extra_info: str = "") -> None:
    results_file = dir_path / "task_results.jsonl"
    if not results_file.exists():
        return
    lines = [json.loads(l) for l in results_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not lines:
        return
        
    by_domain = {}
    costs = []
    times = []
    for r in lines:
        dom = r.get("domain", "unknown")
        if dom not in by_domain:
            by_domain[dom] = []
        is_corr = r.get("is_correct") is True or r.get("score", 0) == 1.0
        by_domain[dom].append(is_corr)
        costs.append(float(r.get("total_cost_usd", 0.0)))
        times.append(float(r.get("execution_time_s", 0.0)))

    total_corr = sum(sum(v) for v in by_domain.values())
    total_q = len(lines)
    pct = (total_corr / total_q * 100) if total_q else 0
    tot_cost = sum(costs)
    avg_time = sum(times) / len(times) if times else 0

    md = f"""# {title}

**Overall Accuracy**: **{total_corr}/{total_q} ({pct:.1f}%)**  
**Total Cost**: ${tot_cost:.2f} USD  
**Avg Execution Time**: {avg_time:.1f}s / task  
{extra_info}

## Domain Breakdown

| Domain | Accuracy | Fraction |
| :--- | :---: | :---: |
"""
    for dom, vals in sorted(by_domain.items()):
        c = sum(vals)
        t = len(vals)
        md += f"| **{dom.title()}** | {c/t*100:.1f}% | {c}/{t} |\n"

    md += """
## Files
- `task_results.jsonl`: Complete records of each task with score, model answers, gold answers, time, and tokens.
- `summary.json`: Aggregated metrics.
"""
    (dir_path / "README.md").write_text(md, encoding="utf-8")


def generate_oolong_readme(dir_path: Path, title: str, extra_info: str = "") -> None:
    results_file = dir_path / "task_results.jsonl"
    metrics_file = dir_path / "metrics.json"
    if not results_file.exists() and not metrics_file.exists():
        return
        
    score_str = "N/A"
    cost_str = "N/A"
    if metrics_file.exists():
        m = json.loads(metrics_file.read_text(encoding="utf-8"))
        score = m.get("mean_score")
        if score is not None:
            score_str = f"{float(score)*100:.2f}%"
        cost = m.get("total_cost_usd")
        if cost is not None:
            cost_str = f"${float(cost):.2f} USD"
    elif results_file.exists():
        lines = [json.loads(l) for l in results_file.read_text(encoding="utf-8").splitlines() if l.strip()]
        if lines:
            scores = [float(l.get("score", 0.0)) for l in lines]
            score_str = f"{sum(scores)/len(scores)*100:.2f}%"
            costs = [float(l.get("total_cost_usd", 0.0)) for l in lines]
            cost_str = f"${sum(costs):.2f} USD"

    md = f"""# {title}

**Benchmark**: OOLONG `trec_coarse`  
**Score**: **{score_str}**  
**Total Cost**: {cost_str}  
{extra_info}

## Files
- `task_results.jsonl`: Output and scores per task.
- `metrics.json`: Evaluator summary metrics.
- `index.html`: Interactive web visualization (if generated).
"""
    (dir_path / "README.md").write_text(md, encoding="utf-8")


def main() -> None:
    print("Starting results reorganization...")
    
    # 1. LongCoT Moves
    longcot_base = RESULTS_DIR / "vertex_paper_gemini_longcot"
    longcot_target = RESULTS_DIR / "longcot"
    longcot_archive = longcot_target / "archive"
    
    if longcot_base.exists():
        # Canonical final 50-task runs
        move_dir(
            longcot_base / "20260918T180209Z__vertex_openai__longcot_mini__base_model__npd10__seed42",
            longcot_target / "baseline",
        )
        move_dir(
            longcot_base / "20260918T175828Z__vertex_openai__longcot_mini__d1__npd10__nohints__seed42",
            longcot_target / "depth-1_nohints",
        )
        move_dir(
            longcot_base / "20260918T175906Z__vertex_openai__longcot_mini__d1__npd10__hints__seed42",
            longcot_target / "depth-1_hints",
        )
        move_dir(
            longcot_base / "20260918T175846Z__vertex_openai__longcot_mini__d2__npd10__nohints__seed42",
            longcot_target / "depth-2_nohints",
        )
        move_dir(
            longcot_base / "20260918T175921Z__vertex_openai__longcot_mini__d2__npd10__hints__seed42",
            longcot_target / "depth-2_hints",
        )
        
        # Move remaining runs in longcot_base to archive
        for item in list(longcot_base.iterdir()):
            if item.is_dir():
                move_dir(item, longcot_archive / item.name)

    # 2. OOLONG trec_coarse Moves
    oolong_target = RESULTS_DIR / "oolong"
    oolong_archive = oolong_target / "archive"

    # Baseline
    oolong_base_src = RESULTS_DIR / "vertex_paper_gemini_oolong_base"
    if oolong_base_src.exists():
        move_dir(
            oolong_base_src / "20260918T180250Z__vertex_openai__trec_coarse__ctx131072__base_model__n50__seed42",
            oolong_target / "baseline",
        )
        for item in list(oolong_base_src.iterdir()):
            if item.is_dir():
                move_dir(item, oolong_archive / f"oolong_base_{item.name}")
        # Clean up empty directory
        try:
            oolong_base_src.rmdir()
        except OSError:
            pass

    # Depth-0
    d0_src = RESULTS_DIR / "vertex_paper_gemini_depth0"
    if d0_src.exists():
        move_dir(
            d0_src / "20260914T165152Z__vertex_openai__trec_coarse__ctx131072__d0__n50__seed42",
            oolong_target / "depth-0",
        )
        for item in list(d0_src.iterdir()):
            if item.is_dir():
                move_dir(item, oolong_archive / item.name)
        try:
            d0_src.rmdir()
        except OSError:
            pass

    # Depth-1
    d1_src = RESULTS_DIR / "vertex_paper_gemini_depth1"
    if d1_src.exists():
        move_dir(
            d1_src / "20260914T132242Z__vertex_openai__trec_coarse__ctx131072__d1__n50__seed42",
            oolong_target / "depth-1",
        )
        for item in list(d1_src.iterdir()):
            if item.is_dir():
                move_dir(item, oolong_archive / item.name)
        try:
            d1_src.rmdir()
        except OSError:
            pass

    # Depth-2 (131k and 524k)
    d2_src = RESULTS_DIR / "vertex_paper_gemini_depth2"
    if d2_src.exists():
        move_dir(
            d2_src / "20260914T081132Z__vertex_openai__trec_coarse__ctx131072__d2__n50__seed42",
            oolong_target / "depth-2",
        )
        move_dir(
            d2_src / "20260914T062527Z__vertex_openai__trec_coarse__ctx524288__d2__n50__seed42",
            oolong_target / "depth-2_524k",
        )
        for item in list(d2_src.iterdir()):
            if item.is_dir():
                move_dir(item, oolong_archive / item.name)
        try:
            d2_src.rmdir()
        except OSError:
            pass

    # Pairs
    pairs_src = RESULTS_DIR / "vertex_paper_gemini_pairs"
    pairs_target = oolong_target / "pairs"
    if pairs_src.exists():
        move_dir(pairs_src, pairs_target)
        
    pilot_src = RESULTS_DIR / "base_pairs_pilot_32k"
    if pilot_src.exists():
        move_dir(pilot_src, pairs_target / "base_pairs_pilot_32k")

    cov_sanity = RESULTS_DIR / "coverage_gate_sanity"
    if cov_sanity.exists():
        move_dir(cov_sanity, oolong_archive / "coverage_gate_sanity")

    # 3. Generate READMEs in each destination
    generate_longcot_readme(longcot_target / "baseline", "LongCoT-mini: Direct Base Model (Zero-Shot CoT)")
    generate_longcot_readme(longcot_target / "depth-1_nohints", "LongCoT-mini: RLM Depth-1 (Without Decomposition Hints)")
    generate_longcot_readme(longcot_target / "depth-1_hints", "LongCoT-mini: RLM Depth-1 (With Appendix C.3 Decomposition Hints)")
    generate_longcot_readme(longcot_target / "depth-2_nohints", "LongCoT-mini: RLM Depth-2 (Without Decomposition Hints)")
    generate_longcot_readme(longcot_target / "depth-2_hints", "LongCoT-mini: RLM Depth-2 (With Appendix C.3 Decomposition Hints)")

    generate_oolong_readme(oolong_target / "baseline", "OOLONG trec_coarse (131k): Direct Base Model")
    generate_oolong_readme(oolong_target / "depth-0", "OOLONG trec_coarse (131k): RLM Depth-0 (REPL Scratchpad)")
    generate_oolong_readme(oolong_target / "depth-1", "OOLONG trec_coarse (131k): RLM Depth-1 (Sub-query Decomposition)")
    generate_oolong_readme(oolong_target / "depth-2", "OOLONG trec_coarse (131k): RLM Depth-2 (Recursive Sub-queries)")
    generate_oolong_readme(oolong_target / "depth-2_524k", "OOLONG trec_coarse (524k): RLM Depth-2 (Recursive Sub-queries)")

    # 4. LongCoT nested folder junctions: longcot/depth-1/ and longcot/depth-2/
    (longcot_target / "depth-1").mkdir(parents=True, exist_ok=True)
    make_junction(longcot_target / "depth-1" / "no_hints", longcot_target / "depth-1_nohints")
    make_junction(longcot_target / "depth-1" / "with_hints", longcot_target / "depth-1_hints")

    (longcot_target / "depth-2").mkdir(parents=True, exist_ok=True)
    make_junction(longcot_target / "depth-2" / "no_hints", longcot_target / "depth-2_nohints")
    make_junction(longcot_target / "depth-2" / "with_hints", longcot_target / "depth-2_hints")

    # 5. Cross-reference Condition Views at results/ root:
    # results/baseline/
    (RESULTS_DIR / "baseline").mkdir(parents=True, exist_ok=True)
    make_junction(RESULTS_DIR / "baseline" / "oolong", oolong_target / "baseline")
    make_junction(RESULTS_DIR / "baseline" / "longcot", longcot_target / "baseline")

    # results/depth-0/
    (RESULTS_DIR / "depth-0").mkdir(parents=True, exist_ok=True)
    make_junction(RESULTS_DIR / "depth-0" / "oolong", oolong_target / "depth-0")

    # results/depth-1/
    (RESULTS_DIR / "depth-1").mkdir(parents=True, exist_ok=True)
    make_junction(RESULTS_DIR / "depth-1" / "oolong", oolong_target / "depth-1")
    make_junction(RESULTS_DIR / "depth-1" / "longcot_nohints", longcot_target / "depth-1_nohints")
    make_junction(RESULTS_DIR / "depth-1" / "longcot_hints", longcot_target / "depth-1_hints")

    # results/depth-2/
    (RESULTS_DIR / "depth-2").mkdir(parents=True, exist_ok=True)
    make_junction(RESULTS_DIR / "depth-2" / "oolong", oolong_target / "depth-2")
    make_junction(RESULTS_DIR / "depth-2" / "longcot_nohints", longcot_target / "depth-2_nohints")
    make_junction(RESULTS_DIR / "depth-2" / "longcot_hints", longcot_target / "depth-2_hints")

    # 6. Backward Compatibility for old results paths
    make_junction(RESULTS_DIR / "vertex_paper_gemini_depth0", oolong_archive)
    make_junction(RESULTS_DIR / "vertex_paper_gemini_depth1", oolong_archive)
    make_junction(RESULTS_DIR / "vertex_paper_gemini_depth2", oolong_archive)
    make_junction(RESULTS_DIR / "vertex_paper_gemini_oolong_base", oolong_archive)
    make_junction(RESULTS_DIR / "vertex_paper_gemini_longcot", longcot_archive)

    # 7. Create Master README.md at results/ root
    master_md = """# RLM & Baseline Benchmark Evaluation Results

Unified experimental results for Recursive Language Models (RLM) vs. Direct Base Model (`google/gemini-3.8-flash`) on Vertex AI.

---

## Benchmark Directory Structure

```
results/
├── oolong/                      # OOLONG Long-Context Benchmark
│   ├── baseline/                # Direct Base Model (Zero-Shot CoT @ 131k context) -> Score: 58.00%
│   ├── depth-0/                 # RLM Depth-0 (REPL Single-Context Scratchpad)       -> Score: 73.92%
│   ├── depth-1/                 # RLM Depth-1 (Sub-query Decomposition @ 131k)       -> Score: 70.12%
│   ├── depth-2/                 # RLM Depth-2 (Recursive Sub-queries @ 131k)         -> Score: 72.43%
│   ├── depth-2_524k/            # RLM Depth-2 (Recursive Sub-queries @ 524k)         -> Score: 72.40%
│   ├── pairs/                   # OOLONG Pairs evaluations (32k and 64k)
│   └── archive/                 # Prior test and pilot runs
│
├── longcot/                     # LongCoT-mini Stratified Benchmark (50 tasks across 5 domains)
│   ├── baseline/                # Direct Base Model (Zero-Shot CoT)                  -> Score: 36.00%
│   ├── depth-1_nohints/         # RLM Depth-1 without hints                          -> Score: 80.00%
│   ├── depth-1_hints/           # RLM Depth-1 with decomposition hints (App. C.3)     -> Score: 84.00%
│   ├── depth-2_nohints/         # RLM Depth-2 without hints                          -> Score: 74.00%
│   ├── depth-2_hints/           # RLM Depth-2 with decomposition hints (App. C.3)     -> Score: 72.00%
│   ├── depth-1/                 # Navigable subfolder (no_hints, with_hints)
│   ├── depth-2/                 # Navigable subfolder (no_hints, with_hints)
│   └── archive/                 # 1-question smoke test pilots
│
└── By Condition Navigation:
    ├── baseline/                # [Junction] Contains oolong/ and longcot/
    ├── depth-0/                 # [Junction] Contains oolong/
    ├── depth-1/                 # [Junction] Contains oolong/, longcot_nohints/, longcot_hints/
    └── depth-2/                 # [Junction] Contains oolong/, longcot_nohints/, longcot_hints/
```

---

## Master Comparison Summary

### 1. LongCoT-mini (50 Stratified Tasks)
| Condition | Accuracy | Logic | CS | Math | Chemistry | Chess | Total Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base Model (Direct Zero-Shot CoT)** | **36.0% (18/50)** | 0% | 30% | 60% | 50% | 40% | $0.05 |
| **RLM Depth-1 (Without Hints)** | **80.0% (40/50)** | 100% | 80% | 40% | 80% | 100% | $5.77 |
| **RLM Depth-1 (With Hints)** 🥇 | **84.0% (42/50)** | 100% | 70% | 70% | 80% | 100% | $6.95 |
| **RLM Depth-2 (Without Hints)** | **74.0% (37/50)** | 100% | 60% | 40% | 70% | 100% | $6.48 |
| **RLM Depth-2 (With Hints)** | **72.0% (36/50)** | 100% | 50% | 40% | 70% | 100% | $7.08 |

### 2. OOLONG `trec_coarse` (131k Context, 50 Tasks)
| Method | Accuracy | Total API Cost |
| :--- | :---: | :---: |
| **Direct Base Model (Zero-Shot CoT, No REPL)** | **58.00%** | **$0.40** |
| **RLM Depth-1 (Sub-query Decomposition)** | **70.12%** | **$4.51** |
| **RLM Depth-2 (Recursive Sub-queries)** | **72.43%** | **$4.16** |
| **RLM Depth-0 (REPL Scratchpad)** | **73.92%** | **$105.06** |
"""
    (RESULTS_DIR / "README.md").write_text(master_md, encoding="utf-8")
    print("Reorganization complete! Master README.md created.")


if __name__ == "__main__":
    main()

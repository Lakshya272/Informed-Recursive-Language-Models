"""Script to run retroactive coverage and redundancy analysis across all benchmark runs."""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
from typing import Any

from research.eval.analyze_coverage_redundancy import analyze_task_trajectory
from research.eval.oolong import load_tasks
from research.eval.oolong_pairs import load_pairs_tasks


def main():
    print("="*80)
    print("RETROACTIVE COVERAGE AND REDUNDANCY ANALYSIS (STEPS 1-6)")
    print("="*80)

    # 1. Preload contexts
    print("\nLoading ground-truth contexts for benchmarks...")
    
    # TREC 131K
    trec_131k_tasks = {t.source_id: t for t in load_tasks(dataset_name="trec_coarse", context_len=131072, num_examples=50)}
    print(f"Loaded {len(trec_131k_tasks)} tasks for TREC 131K")
    
    # TREC 524K
    trec_524k_tasks = {t.source_id: t for t in load_tasks(dataset_name="trec_coarse", context_len=524288, num_examples=50)}
    print(f"Loaded {len(trec_524k_tasks)} tasks for TREC 524K")
    
    # Pairs 32K
    pairs_32k_tasks = {t.source_id: t for t in load_pairs_tasks(Path("oolong_32k_context_0.json"), task_indices=list(range(1, 21)))}
    print(f"Loaded {len(pairs_32k_tasks)} tasks for Pairs 32K")
    
    # Pairs 64K
    pairs_64k_tasks = {t.source_id: t for t in load_pairs_tasks(Path("oolong_64k_context_0.json"), task_indices=list(range(1, 21)))}
    print(f"Loaded {len(pairs_64k_tasks)} tasks for Pairs 64K")

    # Target runs to analyze
    target_runs = [
        # OOLONG TREC runs
        {
            "name": "TREC 131K Depth-0",
            "benchmark": "trec_131k",
            "dir": "results/vertex_paper_gemini_depth0/20260914T165152Z__vertex_openai__trec_coarse__ctx131072__d0__n50__seed42",
            "tasks": trec_131k_tasks,
        },
        {
            "name": "TREC 131K Depth-1",
            "benchmark": "trec_131k",
            "dir": "results/vertex_paper_gemini_depth1/20260914T132242Z__vertex_openai__trec_coarse__ctx131072__d1__n50__seed42",
            "tasks": trec_131k_tasks,
        },
        {
            "name": "TREC 131K Depth-2",
            "benchmark": "trec_131k",
            "dir": "results/vertex_paper_gemini_depth2/20260914T081132Z__vertex_openai__trec_coarse__ctx131072__d2__n50__seed42",
            "tasks": trec_131k_tasks,
        },
        {
            "name": "TREC 524K Depth-2",
            "benchmark": "trec_524k",
            "dir": "results/vertex_paper_gemini_depth2/20260914T062527Z__vertex_openai__trec_coarse__ctx524288__d2__n50__seed42",
            "tasks": trec_524k_tasks,
        },
        # OOLONG Pairs runs
        {
            "name": "Pairs 32K Depth-1",
            "benchmark": "pairs_32k",
            "dir": "results/vertex_paper_gemini_pairs/20260914T213436Z__vertex_openai__oolong_pairs__ctx32768__d1__n20__YOUR_GCP_PROJECT_ID",
            "tasks": pairs_32k_tasks,
        },
        {
            "name": "Pairs 32K Depth-2",
            "benchmark": "pairs_32k",
            "dir": "results/vertex_paper_gemini_pairs/20260915T050125Z__vertex_openai__oolong_pairs__ctx32768__d2__n20__pYOUR_GCP_PROJECT_ID",
            "tasks": pairs_32k_tasks,
        },
        {
            "name": "Pairs 64K Depth-1",
            "benchmark": "pairs_64k",
            "dir": "results/vertex_paper_gemini_pairs/20260917T083311Z__vertex_openai__oolong_pairs__ctx65536__d1__n20__YOUR_GCP_PROJECT_ID",
            "tasks": pairs_64k_tasks,
        },
        {
            "name": "Pairs 64K Depth-2",
            "benchmark": "pairs_64k",
            "dir": "results/vertex_paper_gemini_pairs/20260915T054641Z__vertex_openai__oolong_pairs__ctx65536__d2__n20__YOUR_GCP_PROJECT_ID",
            "tasks": pairs_64k_tasks,
        },
    ]

    all_summaries = []

    for run_info in target_runs:
        run_name = run_info["name"]
        run_dir = Path(run_info["dir"])
        task_dict = run_info["tasks"]
        is_trec = "trec" in run_info["benchmark"]
        
        if not run_dir.exists():
            print(f"Skipping {run_name} (dir not found)")
            continue
            
        print(f"\nProcessing {run_name} at {run_dir}...")
        
        readables = glob.glob(str(run_dir / "trajectories" / "*" / "readable.json"))
        print(f"Found {len(readables)} readable.json trajectory files")
        
        task_metrics_list = []
        
        # Category groups for split analysis
        # Group 1: comparison / symmetric
        # Group 2: exact count / numeric / asymmetric
        group_stats = {
            "comparison_or_symmetric": {"cov": [], "red": [], "scores": []},
            "count_or_asymmetric": {"cov": [], "red": [], "scores": []},
        }

        for rf in readables:
            try:
                with open(rf, "r", encoding="utf-8", errors="ignore") as f:
                    rdata = json.load(f)
                tid = str(rdata.get("task_id", ""))
                score = rdata.get("score", rdata.get("f1", 0.0))
                
                # Match task instance to ground truth context
                task_obj = None
                if tid in task_dict:
                    task_obj = task_dict[tid]
                else:
                    # try formatting e.g. pairs_task_01 or number
                    for k, v in task_dict.items():
                        if k == tid or k.endswith(f"_{tid}") or tid.endswith(f"_{k}"):
                            task_obj = v
                            break
                            
                if task_obj is None:
                    # fallback to first available or match by index
                    continue
                    
                metrics = analyze_task_trajectory(Path(rf), task_obj.context)
                metrics["task_id"] = tid
                metrics["score"] = score
                
                # Categorization
                if is_trec:
                    ans_type = getattr(task_obj, "answer_type", "")
                    if "COMPARISON" in ans_type:
                        category = "comparison_or_symmetric"
                    elif "NUMERIC" in ans_type:
                        category = "count_or_asymmetric"
                    else:
                        category = "comparison_or_symmetric"
                else:
                    # OOLONG Pairs
                    task_num = getattr(task_obj, "task_id", 0)
                    if task_num <= 10:
                        category = "comparison_or_symmetric"
                    else:
                        category = "count_or_asymmetric"
                        
                metrics["category"] = category
                task_metrics_list.append(metrics)
                
                group_stats[category]["cov"].append(metrics["coverage_rate"])
                group_stats[category]["red"].append(metrics["redundancy_rate"])
                group_stats[category]["scores"].append(score if score is not None else 0.0)

            except Exception as e:
                print(f"Error analyzing {rf}: {e}")

        if not task_metrics_list:
            continue

        # Compute averages for this run
        mean_cov = sum(m["coverage_rate"] for m in task_metrics_list) / len(task_metrics_list)
        mean_cov_final = sum(m["coverage_at_final"] for m in task_metrics_list) / len(task_metrics_list)
        mean_red = sum(m["redundancy_rate"] for m in task_metrics_list) / len(task_metrics_list)
        
        # Save coverage_metrics.json into the run directory
        run_output = {
            "total_tasks_analyzed": len(task_metrics_list),
            "mean_coverage_rate": round(mean_cov, 4),
            "mean_coverage_at_final": round(mean_cov_final, 4),
            "mean_redundancy_rate": round(mean_red, 4),
            "category_split": {
                "comparison_or_symmetric": {
                    "count": len(group_stats["comparison_or_symmetric"]["cov"]),
                    "mean_coverage_rate": round(sum(group_stats["comparison_or_symmetric"]["cov"]) / len(group_stats["comparison_or_symmetric"]["cov"]), 4) if group_stats["comparison_or_symmetric"]["cov"] else 0.0,
                    "mean_redundancy_rate": round(sum(group_stats["comparison_or_symmetric"]["red"]) / len(group_stats["comparison_or_symmetric"]["red"]), 4) if group_stats["comparison_or_symmetric"]["red"] else 0.0,
                    "mean_score": round(sum(group_stats["comparison_or_symmetric"]["scores"]) / len(group_stats["comparison_or_symmetric"]["scores"]), 4) if group_stats["comparison_or_symmetric"]["scores"] else 0.0,
                },
                "count_or_asymmetric": {
                    "count": len(group_stats["count_or_asymmetric"]["cov"]),
                    "mean_coverage_rate": round(sum(group_stats["count_or_asymmetric"]["cov"]) / len(group_stats["count_or_asymmetric"]["cov"]), 4) if group_stats["count_or_asymmetric"]["cov"] else 0.0,
                    "mean_redundancy_rate": round(sum(group_stats["count_or_asymmetric"]["red"]) / len(group_stats["count_or_asymmetric"]["red"]), 4) if group_stats["count_or_asymmetric"]["red"] else 0.0,
                    "mean_score": round(sum(group_stats["count_or_asymmetric"]["scores"]) / len(group_stats["count_or_asymmetric"]["scores"]), 4) if group_stats["count_or_asymmetric"]["scores"] else 0.0,
                }
            },
            "per_task_metrics": task_metrics_list,
        }
        
        out_path = run_dir / "coverage_redundancy_metrics.json"
        with open(out_path, "w", encoding="utf-8") as out_f:
            json.dump(run_output, out_f, indent=2)
            
        print(f"Saved run metrics to {out_path}")
        
        all_summaries.append({
            "Run Name": run_name,
            "Tasks": len(task_metrics_list),
            "Overall Coverage": f"{mean_cov*100:.1f}%",
            "Overall Redundancy": f"{mean_red*100:.1f}%",
            "Comparison/Sym Cov": f"{run_output['category_split']['comparison_or_symmetric']['mean_coverage_rate']*100:.1f}%",
            "Comparison/Sym Red": f"{run_output['category_split']['comparison_or_symmetric']['mean_redundancy_rate']*100:.1f}%",
            "Comparison/Sym Score": f"{run_output['category_split']['comparison_or_symmetric']['mean_score']*100:.1f}%",
            "Count/Asym Cov": f"{run_output['category_split']['count_or_asymmetric']['mean_coverage_rate']*100:.1f}%",
            "Count/Asym Red": f"{run_output['category_split']['count_or_asymmetric']['mean_redundancy_rate']*100:.1f}%",
            "Count/Asym Score": f"{run_output['category_split']['count_or_asymmetric']['mean_score']*100:.1f}%",
        })

    # Print Summary Table
    print("\n" + "="*120)
    print("SUMMARY TABLE: COVERAGE & REDUNDANCY BY TASK CATEGORY (STEP 6)")
    print("="*120)
    
    header = f"{'Run Name':<22} | {'Tasks':<5} | {'Overall Cov':<11} | {'Overall Red':<11} | {'Comp/Sym Cov':<12} | {'Comp/Sym Red':<12} | {'Comp/Sym Sc':<11} | {'Count/Asy Cov':<13} | {'Count/Asy Red':<13} | {'Count/Asy Sc':<12}"
    print(header)
    print("-" * len(header))
    for s in all_summaries:
        print(f"{s['Run Name']:<22} | {s['Tasks']:<5} | {s['Overall Coverage']:<11} | {s['Overall Redundancy']:<11} | {s['Comparison/Sym Cov']:<12} | {s['Comparison/Sym Red']:<12} | {s['Comparison/Sym Score']:<11} | {s['Count/Asym Cov']:<13} | {s['Count/Asym Red']:<13} | {s['Count/Asym Score']:<12}")
    print("="*120)

if __name__ == "__main__":
    main()

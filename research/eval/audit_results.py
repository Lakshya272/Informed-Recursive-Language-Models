#!/usr/bin/env python3
"""Audit all evaluation results on disk to verify models, scores, and exact costs."""

import glob
import json
import os
import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]

def audit():
    eval_dirs = sorted(glob.glob(str(REPO_ROOT / "results" / "luna_eval" / "*")))
    records = []
    
    for d in eval_dirs:
        p = Path(d)
        if not p.is_dir():
            continue
            
        models = set()
        scores = []
        costs = []
        
        # Check all jsonl files in the dir
        for jfile in p.glob("**/*.jsonl"):
            for line in open(jfile, encoding="utf-8", errors="ignore"):
                try:
                    obj = json.loads(line)
                    s_obj = str(obj)
                    if "gpt-5.6-luna" in s_obj:
                        models.add("gpt-5.6-luna")
                    if "gpt-5.6-luna-2" in s_obj:
                        models.add("gpt-5.6-luna-2")
                    if "gemini" in s_obj:
                        models.add("GEMINI_FOUND")
                        
                    # Extract score and cost if task result
                    if "task_id" in obj and ("score" in obj or "f1" in obj):
                        scores.append(obj.get("f1", obj.get("score", 0.0)))
                        if "cost_usd" in obj:
                            costs.append(obj.get("cost_usd", 0.0))
                    elif "treatment" in obj and isinstance(obj["treatment"], dict):
                        t_score = obj["treatment"].get("score")
                        if t_score is not None:
                            scores.append(t_score)
                except:
                    pass
                    
        # Check summary.json if available
        summary_file = p / "summary.json"
        summary_data = {}
        if summary_file.exists():
            try:
                summary_data = json.load(open(summary_file, encoding="utf-8"))
            except:
                pass
                
        # Also check sweep directories under results/luna_eval/sweep
        records.append({
            "name": p.name,
            "models": list(models),
            "n_tasks": len(scores),
            "mean_score": float(np.mean(scores)) if scores else summary_data.get("mean_score"),
            "mean_cost": float(np.mean(costs)) if costs else summary_data.get("mean_cost_usd"),
            "std_cost": float(np.std(costs)) if costs else summary_data.get("std_cost_usd"),
            "total_cost": float(np.sum(costs)) if costs else summary_data.get("total_cost_usd"),
        })
        
    print("=" * 100)
    print(f"{'Directory Name':<35} | {'N':<4} | {'Score':<9} | {'Mean Cost':<12} | {'Models Found'}")
    print("=" * 100)
    for r in records:
        sc = f"{r['mean_score']*100:.2f}%" if r['mean_score'] is not None else "N/A"
        mc = f"${r['mean_cost']:.4f}" if r['mean_cost'] is not None else "N/A"
        st = f"+/-${r['std_cost']:.4f}" if r['std_cost'] is not None else ""
        cost_str = f"{mc} {st}".strip()
        models_str = ", ".join(r['models']) if r['models'] else "No metadata in jsonl"
        print(f"{r['name']:<35} | {r['n_tasks']:<4} | {sc:<9} | {cost_str:<18} | {models_str}")
    print("=" * 100)

if __name__ == "__main__":
    audit()

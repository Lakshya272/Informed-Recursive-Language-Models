#!/usr/bin/env python3
"""Fast, rigorous audit of all evaluation benchmarks in results/luna_eval and sweep."""

import glob
import json
import os
import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]

def get_model_from_dir(p: Path) -> str:
    # Check first traj file
    for traj in p.glob("**/traj_*.jsonl"):
        try:
            with open(traj, "r", encoding="utf-8") as f:
                for _ in range(5):
                    line = f.readline()
                    if not line:
                        break
                    d = json.loads(line)
                    if "root_model" in d:
                        return d["root_model"]
                    if "backend_kwargs" in d and "model_name" in d["backend_kwargs"]:
                        return d["backend_kwargs"]["model_name"]
        except:
            pass
        break
    for any_j in p.glob("**/*.jsonl"):
        try:
            with open(any_j, "r", encoding="utf-8") as f:
                line = f.readline()
                if "gpt-5.6-luna-2" in line:
                    return "gpt-5.6-luna-2"
                if "gpt-5.6-luna" in line:
                    return "gpt-5.6-luna"
                if "gemini" in line:
                    return "GEMINI_FOUND"
        except:
            pass
        break
    return "unknown"

def audit_dir(p: Path):
    model = get_model_from_dir(p)
    scores, costs = [], []
    
    # 1. Check summary.json
    summary_path = p / "summary.json"
    summary = {}
    if summary_path.exists():
        try:
            summary = json.load(open(summary_path, encoding="utf-8"))
        except:
            pass
            
    # 2. Check task_results.jsonl
    res_path = p / "task_results.jsonl"
    if res_path.exists():
        for line in open(res_path, encoding="utf-8"):
            line = line.strip()
            if not line: continue
            try:
                d = json.loads(line)
                sc = d.get("f1", d.get("score"))
                if sc is not None:
                    scores.append(float(sc))
                if "cost_usd" in d:
                    costs.append(float(d["cost_usd"]))
            except: pass
            
    # 3. Check paired_eval_results.jsonl
    paired_path = p / "paired_eval_results.jsonl"
    if paired_path.exists() and not scores:
        for line in open(paired_path, encoding="utf-8"):
            line = line.strip()
            if not line: continue
            try:
                d = json.loads(line)
                t_score = d.get("treatment", {}).get("score")
                if t_score is not None:
                    scores.append(float(t_score))
            except: pass

    count = len(scores) if scores else summary.get("total_tasks", 0)
    mean_s = float(np.mean(scores)) if scores else summary.get("mean_score", summary.get("treatment_accuracy", summary.get("final_accuracy")))
    mean_c = float(np.mean(costs)) if costs else summary.get("mean_cost_usd")
    std_c = float(np.std(costs)) if costs else summary.get("std_cost_usd")
    total_c = float(np.sum(costs)) if costs else summary.get("total_cost_usd")
    
    return {
        "dir": p.name,
        "model": model,
        "n": count,
        "score": mean_s,
        "cost": mean_c,
        "std_cost": std_c,
        "total_cost": total_c,
    }

def main():
    base_dirs = sorted(list((REPO_ROOT / "results" / "luna_eval").glob("*")))
    sweep_dirs = sorted(list((REPO_ROOT / "results" / "luna_eval" / "sweep").glob("*")))
    all_dirs = [d for d in base_dirs if d.is_dir() and d.name != "sweep"] + [d for d in sweep_dirs if d.is_dir()]
    
    print("=" * 115)
    print(f"{'Directory Name':<38} | {'Model Verified':<18} | {'N':<4} | {'Score (%)':<10} | {'Mean Cost ($)':<16} | {'Total Cost ($)':<12}")
    print("=" * 115)
    
    for d in all_dirs:
        info = audit_dir(d)
        if info["n"] > 0 or info["score"] is not None:
            sc_str = f"{info['score']*100:.2f}%" if info['score'] is not None else "N/A"
            c_str = f"${info['cost']:.4f} +/- {info['std_cost']:.4f}" if info['cost'] is not None else "N/A"
            tc_str = f"${info['total_cost']:.4f}" if info['total_cost'] is not None else "N/A"
            print(f"{info['dir']:<38} | {info['model']:<18} | {info['n']:<4} | {sc_str:<10} | {c_str:<16} | {tc_str:<12}")
            
    print("=" * 115)

if __name__ == "__main__":
    main()

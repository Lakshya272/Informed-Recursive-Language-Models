import json
import glob
import os

print("=== OOLONG PAIRS DEPTH-0 RESULTS SO FAR ===")
jsonl = "results/luna_eval/oolong_pairs_depth0_vanilla/paired_eval_results.jsonl"
if os.path.exists(jsonl):
    scores = []
    with open(jsonl, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f, 1):
            d = json.loads(line)
            f1 = d.get("treatment", {}).get("score")
            scores.append(f1)
            print(f"Task {idx:02d}: F1 = {f1:.4f}")
    if scores:
        print(f"Mean F1 ({len(scores)} tasks): {sum(scores)/len(scores):.4f}")

print("\n=== LONGCOT (TASK-2287) STATUS ===")
log_2287 = r"C:\path\to\project\.gemini\antigravity-cli\brain\de818fbc-749d-4d75-88d0-8ca4e6353448\.system_generated\tasks\task-2287.log"
if os.path.exists(log_2287):
    lines = open(log_2287, "r", encoding="utf-8", errors="ignore").readlines()
    print("".join(lines[-15:]))

print("\n=== SRLM RECURSIVE K=5 (TASK-2713) STATUS ===")
log_2713 = r"C:\path\to\project\.gemini\antigravity-cli\brain\de818fbc-749d-4d75-88d0-8ca4e6353448\.system_generated\tasks\task-2713.log"
if os.path.exists(log_2713):
    lines = open(log_2713, "r", encoding="utf-8", errors="ignore").readlines()
    print("".join(lines[-15:]))

#!/usr/bin/env python3
"""Rerun single failed task HM_easy_6 for LongCoT-mini Depth-1 No Hints.

Fixes the transient HTTP 429 quota exhaustion error from Sept 18.
Updates task_results.jsonl and summary.json upon completion.
"""

import datetime
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

LONGCOT_SRC = Path(r"C:\path\to\project\.gemini\antigravity-cli\brain\47517954-c08d-45c2-a270-ac163de0661f\scratch\longcot")
sys.path.insert(0, str(LONGCOT_SRC))

from src._types import Question
from src._verifier import verify
from src._parsing import extract_solution

from rlm.core.rlm import RLM
from rlm.logger.rlm_logger import RLMLogger
from rlm.utils.prompts import PAPER_RLM_DEPTH1_PROMPT
from research.eval.trajectory import summarize_trajectory

GEMINI_HARDENED_SUFFIX = """
Output-format constraint:
Respond only with plain text. If continuing the RLM, emit exactly one fenced
```repl``` Python block. Do not emit JSON, structured calls, API actions, or
special tool-call objects. The names llm_query, rlm_query, and llm_batch are ordinary
Python functions used only inside the REPL.

Execution constraint:
You must not attempt to make external network requests or search the host filesystem for cached datasets. All calculations and text processing must be performed strictly in-memory on the provided `context` variable and through `llm_query` / `rlm_query` / `llm_batch`.
""".strip()


def main():
    print("=" * 80)
    print("RERUNNING HM_easy_6 (CS Domain) FOR LongCoT-mini Depth-1 No Hints")
    print("=" * 80, flush=True)

    # 1. Load HM_easy_6 question
    cs_data_path = LONGCOT_SRC / "src" / "data" / "cs" / "easy.json"
    with open(cs_data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    target_q = None
    for item in data["questions"]:
        if item["question_id"] == "HM_easy_6":
            target_q = Question(
                question_id=item["question_id"],
                domain="cs",
                difficulty="easy",
                prompt=item["prompt"],
                problem=item.get("problem"),
                answer=item.get("answer"),
            )
            break

    if target_q is None:
        raise ValueError("HM_easy_6 not found in cs/easy.json!")

    print(f"Loaded Question: {target_q.question_id} (Domain: {target_q.domain})")

    # 2. Setup trajectory logging
    target_dir = REPO_ROOT / "results" / "longcot" / "depth-1_nohints"
    traj_dir = target_dir / "trajectories" / "026_HM_easy_6"
    traj_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
    log_file = traj_dir / f"task_026_HM_easy_6_rerun_{timestamp}.jsonl"
    logger = RLMLogger(log_dir=traj_dir, file_name=log_file.name)

    # 3. Initialize RLM Depth-1 No Hints
    system_prompt = PAPER_RLM_DEPTH1_PROMPT + "\n\n" + GEMINI_HARDENED_SUFFIX

    root_backend_kwargs = {
        "model_name": "google/gemini-3.8-flash",
        "project_id": "YOUR_GCP_PROJECT_ID",
        "location": "global",
        "thinking_level": "medium",
        "malformed_retries": 2,
        "malformed_retry_delay": 0.5,
    }
    sub_backend_kwargs = {
        "model_name": "google/gemini-3.8-flash",
        "project_id": "YOUR_GCP_PROJECT_ID",
        "location": "global",
        "thinking_level": "low",
        "malformed_retries": 2,
        "malformed_retry_delay": 0.5,
    }

    rlm = RLM(
        backend="vertex",
        backend_kwargs=root_backend_kwargs,
        other_backends=["vertex"],
        other_backend_kwargs=[sub_backend_kwargs],
        max_depth=1,
        max_iterations=30,
        custom_system_prompt=system_prompt,
        orchestrator=False,
        paper_mode=True,
        logger=logger,
        verbose=False,
    )

    root_instruction = (
        f"You are given a problem from the '{target_q.domain}' domain in the `context` variable.\n"
        "Analyze it carefully using the REPL environment, and submit your final answer inside a repl block by setting:\n"
        'answer["content"] = <final_solution>\n'
        'answer["ready"] = True\n'
        f"Question ID: {target_q.question_id}"
    )

    print("Starting RLM execution for HM_easy_6...", flush=True)
    t0 = time.time()
    completion = rlm.completion(target_q.prompt, root_prompt=root_instruction)
    elapsed = time.time() - t0

    pred_ans = completion.response.strip()
    print(f"\nExecution finished in {elapsed:.1f}s")
    print(f"Raw Prediction: {pred_ans[:300]}...")

    # 4. Verification
    is_correct = False
    try:
        is_correct = verify(target_q, pred_ans)
    except Exception as e:
        print(f"Verify pass 1 error: {e}")

    if not is_correct:
        sol_clean = extract_solution(pred_ans)
        if sol_clean:
            try:
                is_correct = verify(target_q, sol_clean)
            except Exception as e:
                print(f"Verify pass 2 error: {e}")
        if not is_correct and not pred_ans.startswith("solution ="):
            try:
                is_correct = verify(target_q, f"solution = {pred_ans}")
            except Exception as e:
                print(f"Verify pass 3 error: {e}")

    score = 1.0 if is_correct else 0.0
    _, traj_summary = summarize_trajectory(completion.metadata)
    cost = getattr(completion.usage_summary, "total_cost", None) or 0.0

    res_str = "CORRECT [PASS]" if is_correct else "INCORRECT [FAIL]"
    print(f"\n=== HM_easy_6 RESULT: {res_str} | Score: {score} | Cost: ${cost:.4f} ===")

    new_record = {
        "question_id": target_q.question_id,
        "domain": target_q.domain,
        "difficulty": target_q.difficulty,
        "status": "completed",
        "score": score,
        "is_correct": is_correct,
        "prediction": pred_ans[:1000],
        "gold": str(target_q.answer),
        "execution_time_s": elapsed,
        "total_cost_usd": cost,
        "trajectory": traj_summary,
        "trajectory_log": str(log_file.relative_to(REPO_ROOT)),
    }

    # 5. Update task_results.jsonl in depth-1_nohints and depth-1/no_hints
    for res_dir in [target_dir, REPO_ROOT / "results" / "longcot" / "depth-1" / "no_hints"]:
        if not res_dir.exists():
            continue
        res_file = res_dir / "task_results.jsonl"
        if not res_file.exists():
            continue
        lines = [json.loads(l) for l in res_file.read_text(encoding="utf-8").splitlines() if l.strip()]
        updated_lines = []
        replaced = False
        for l in lines:
            if l.get("question_id") == "HM_easy_6":
                updated_lines.append(new_record)
                replaced = True
            else:
                updated_lines.append(l)
        if not replaced:
            updated_lines.append(new_record)

        with open(res_file, "w", encoding="utf-8") as f:
            for rec in updated_lines:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"Updated: {res_file}")

        # 6. Recompute summary.json
        domain_counts = {}
        for r in updated_lines:
            dom = r.get("domain", "unknown")
            if dom not in domain_counts:
                domain_counts[dom] = {"correct": 0, "total": 0}
            domain_counts[dom]["total"] += 1
            if r.get("is_correct") or r.get("score") == 1.0:
                domain_counts[dom]["correct"] += 1

        domain_accs = {
            dom: (c["correct"] / c["total"] if c["total"] > 0 else 0.0)
            for dom, c in domain_counts.items()
        }
        total_correct = sum(c["correct"] for c in domain_counts.values())
        total_all = sum(c["total"] for c in domain_counts.values())
        overall_acc = total_correct / total_all if total_all > 0 else 0.0

        summary = {
            "run_id": "20260918T175828Z__vertex_openai__longcot_mini__d1__npd10__nohints__seed42",
            "max_depth": 1,
            "total_questions": total_all,
            "overall_accuracy": overall_acc,
            "domain_accuracies": domain_accs,
            "domain_counts": domain_counts,
            "total_correct": total_correct,
        }
        with open(res_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"Updated: {res_dir / 'summary.json'}")

    print("\nALL RECORDS UPDATED SUCCESSFULLY!")


if __name__ == "__main__":
    main()

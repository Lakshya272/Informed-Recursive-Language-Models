#!/usr/bin/env python3
"""Pilot 2: Format / Completeness Check (M2 format_check) on LongCoT-mini.

Evaluates the 6 format-mismatch tasks identified in the trajectory audit:
- backtracking_easy_2 (MATH: LaTeX exponent format)
- backtracking_easy_4 (MATH: \\sqrt vs sqrt)
- backtracking_easy_8 (MATH: \\frac vs plain text)
- easy1_10 (CHEMISTRY: SMILES aromatic prefix)
- easy1_16 (CHEMISTRY: SMILES canonicalization)
- easy1_17 (CHEMISTRY: SMILES notation)

Compares baseline (from prior run) vs treatment (M2 active).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Register longcot package
LONGCOT_SRC = Path(os.environ.get("LONGCOT_ROOT", str(REPO_ROOT / "third_party" / "longcot")))

sys.path.insert(0, str(LONGCOT_SRC))
from src._verifier import verify
from research.eval.run_longcot import load_longcot_questions

from rlm import RLM
from rlm.clients.vertex_gemini import DEFAULT_VERTEX_MODEL, DEFAULT_VERTEX_PROJECT_ID
from rlm.guardrails.paired_runner import PairedHarnessLogger, PairedTaskComparison, TaskRunRecord
from rlm.guardrails.m1_classifier import classify_task_rules
from rlm.logger import RLMLogger

TARGET_QIDS = [
    "backtracking_easy_2",
    "backtracking_easy_4",
    "backtracking_easy_8",
    "easy1_10",
    "easy1_16",
    "easy1_17",
]

OUTPUT_DIR = REPO_ROOT / "results" / "pilot_m2_format"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load baseline records from prior runs
BASELINE_DIR = REPO_ROOT / "results" / "longcot" / "depth-2_nohints"
baseline_records: dict[str, dict[str, Any]] = {}
if (BASELINE_DIR / "task_results.jsonl").exists():
    with open(BASELINE_DIR / "task_results.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                qid = rec.get("question_id")
                if qid in TARGET_QIDS:
                    baseline_records[qid] = rec


def run_pilot():
    project_id = os.getenv("VERTEX_PROJECT_ID", DEFAULT_VERTEX_PROJECT_ID)
    print(f"=== STARTING PILOT 2: M2 FORMAT_CHECK ON LONGCOT (6 TASKS) ===")
    print(f"Project: {project_id} | Model: {DEFAULT_VERTEX_MODEL}")

    # Load questions
    all_qs = load_longcot_questions(["math", "chemistry"], -1)
    qs_map = {q.question_id: q for q in all_qs if q.question_id in TARGET_QIDS}
    print(f"Loaded {len(qs_map)} / {len(TARGET_QIDS)} target questions.")

    paired_logger = PairedHarnessLogger(output_dir=OUTPUT_DIR)
    results = []

    for idx, qid in enumerate(TARGET_QIDS, 1):
        q = qs_map.get(qid)
        if not q:
            print(f"[{idx}/{len(TARGET_QIDS)}] Task {qid} not found in questions dataset. Skipping.")
            continue

        base_rec = baseline_records.get(qid, {})
        base_pred = base_rec.get("prediction", "")
        base_correct = base_rec.get("is_correct", False)

        print(f"\n[{idx}/{len(TARGET_QIDS)}] Running {qid} ({q.domain}) with M1/M2 enabled...")
        print(f"  Baseline Answer:  {base_pred[:80]}")
        print(f"  Baseline Correct: {base_correct}")

        task_log_dir = OUTPUT_DIR / f"{idx:02d}_{qid}"
        task_log_dir.mkdir(parents=True, exist_ok=True)
        logger = RLMLogger(log_dir=str(task_log_dir), file_name=f"task_{qid}.jsonl")

        root_instruction = (
            f"You are given a problem from the '{q.domain}' domain in the `context` variable.\n"
            "Analyze it carefully using the REPL environment, and submit your final answer inside a repl block by setting:\n"
            "answer[\"content\"] = <final_solution>\n"
            "answer[\"ready\"] = True\n"
            f"Question ID: {q.question_id}"
        )

        start_t = time.perf_counter()
        rlm = RLM(
            backend="vertex",
            backend_kwargs={
                "model_name": DEFAULT_VERTEX_MODEL,
                "project_id": project_id,
                "thinking_level": "medium",
                "malformed_retries": 2,
                "malformed_retry_delay": 0.5,
            },
            other_backends=["vertex"],
            other_backend_kwargs=[{
                "model_name": DEFAULT_VERTEX_MODEL,
                "project_id": project_id,
                "thinking_level": "low",
                "malformed_retries": 2,
                "malformed_retry_delay": 0.5,
            }],
            environment="local",
            max_depth=1,
            max_iterations=15,
            enable_m1_m2=True,
            m1_mode="rules",
            m1_m2_context_metadata={"context_type": "longcot", "domain": q.domain},
            paper_mode=True,
            logger=logger,
            verbose=False,
        )

        try:
            comp = rlm.completion(q.prompt, root_prompt=root_instruction)
            final_ans = comp.response.strip()
            exec_time = time.perf_counter() - start_t
            m1_m2_meta = comp.metadata.get("m1_m2", {}) if comp.metadata else {}
        except Exception as e:
            print(f"  Execution error: {e}")
            final_ans = ""
            exec_time = time.perf_counter() - start_t
            m1_m2_meta = {}

        # Canonical verification using longcot verifier
        is_correct = False
        try:
            is_correct = verify(q, final_ans)
        except Exception as err:
            print(f"  Verifier exception: {err}")

        print(f"  Treatment Answer: {final_ans[:80]}")
        print(f"  Treatment Correct:{is_correct}")
        print(f"  M1 Category:      {m1_m2_meta.get('m1_classification', {}).get('category')}")
        print(f"  M2 Fired:         {m1_m2_meta.get('m2_fired')}")
        print(f"  Answer Changed:   {final_ans.strip() != base_pred.strip()}")

        m1_cls = classify_task_rules(q.prompt, {"context_type": "longcot"})
        b_run = TaskRunRecord(
            condition="baseline",
            final_answer=base_pred,
            is_correct=base_correct,
            score=1.0 if base_correct else 0.0,
        )
        t_run = TaskRunRecord(
            condition="treatment",
            final_answer=final_ans,
            is_correct=is_correct,
            score=1.0 if is_correct else 0.0,
            execution_time_s=exec_time,
            m1_category=m1_m2_meta.get("m1_classification", {}).get("category", "none"),
            m2_fired=m1_m2_meta.get("m2_fired", False),
            m2_check_type=m1_m2_meta.get("m2_check_type"),
            m2_changes_made=m1_m2_meta.get("m2_changes_made", False),
            draft_answer_before_m2=m1_m2_meta.get("draft_answer_before_m2"),
        )
        pair = PairedTaskComparison(
            task_id=qid,
            query_text=q.prompt[:200],
            context_metadata={"length": len(q.prompt), "domain": q.domain},
            m1_classification=m1_cls,
            baseline_run=b_run,
            treatment_run=t_run,
        )
        paired_logger.record_pair(pair)
        results.append(pair)

    summary_file = paired_logger.save_summary()
    print(f"\n=== PILOT 2 COMPLETE ===")
    print(f"Summary saved to: {summary_file}")
    print(json.dumps(paired_logger.get_summary(), indent=2))


if __name__ == "__main__":
    run_pilot()

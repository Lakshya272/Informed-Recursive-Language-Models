#!/usr/bin/env python3
"""Pilot 3: Evidence Preference (M2 evidence_preference) on CodeQA (11 tasks).

Evaluates the 11 failure tasks identified in the trajectory audit:
- 66f39ac5821e116aacb2da81 (AMReX prior hallucination: HYPRE vs PETSc)
- 66fa700bbb02136c067c6c06
- 66ecf139821e116aacb1e0e1
- 670cb73fbb02136c067d2502
- 66f40c5e821e116aacb30ad2
- 66f57379821e116aacb33b7a
- 66fa788abb02136c067c6d75
- 66ebdd1c5a08c7b9b35e113b
- 66ec3644821e116aacb1c312
- 66ebd3ba5a08c7b9b35e0446
- 66fa6702bb02136c067c6abb

Compares baseline (from prior run) vs treatment (M2 evidence_preference active).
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

from research.eval.codeqa import CodeQATask, load_tasks, score_answer
from rlm import RLM
from rlm.clients.vertex_gemini import DEFAULT_VERTEX_MODEL, DEFAULT_VERTEX_PROJECT_ID
from rlm.guardrails.paired_runner import PairedHarnessLogger, PairedTaskComparison, TaskRunRecord
from rlm.guardrails.m1_classifier import classify_task_rules
from rlm.logger import RLMLogger

TARGET_TASK_IDS = [
    "66f39ac5821e116aacb2da81",
    "66fa700bbb02136c067c6c06",
    "66ecf139821e116aacb1e0e1",
    "670cb73fbb02136c067d2502",
    "66f40c5e821e116aacb30ad2",
    "66f57379821e116aacb33b7a",
    "66fa788abb02136c067c6d75",
    "66ebdd1c5a08c7b9b35e113b",
    "66ec3644821e116aacb1c312",
    "66ebd3ba5a08c7b9b35e0446",
    "66fa6702bb02136c067c6abb",
]

OUTPUT_DIR = REPO_ROOT / "results" / "pilot_m2_evidence"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load baseline records from prior runs
BASELINE_DIR = REPO_ROOT / "results" / "codeqa" / "depth-2"
baseline_records: dict[str, dict[str, Any]] = {}
if (BASELINE_DIR / "task_results.jsonl").exists():
    with open(BASELINE_DIR / "task_results.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                tid = rec.get("task_id")
                if tid in TARGET_TASK_IDS:
                    baseline_records[tid] = rec


def run_pilot():
    project_id = os.getenv("VERTEX_PROJECT_ID", DEFAULT_VERTEX_PROJECT_ID)
    print(f"=== STARTING PILOT 3: M2 EVIDENCE_PREFERENCE ON CODEQA (11 TASKS) ===")
    print(f"Project: {project_id} | Model: {DEFAULT_VERTEX_MODEL}")

    all_tasks = load_tasks()
    tasks_map = {t.task_id: t for t in all_tasks if t.task_id in TARGET_TASK_IDS}
    print(f"Loaded {len(tasks_map)} / {len(TARGET_TASK_IDS)} target tasks.")

    paired_logger = PairedHarnessLogger(output_dir=OUTPUT_DIR)
    results = []

    for idx, tid in enumerate(TARGET_TASK_IDS, 1):
        task = tasks_map.get(tid)
        if not task:
            print(f"[{idx}/{len(TARGET_TASK_IDS)}] Task {tid} not found. Skipping.")
            continue

        base_rec = baseline_records.get(tid, {})
        base_pred = base_rec.get("pred_answer", "")
        base_correct = base_rec.get("is_correct", False)

        print(f"\n[{idx}/{len(TARGET_TASK_IDS)}] Running {tid} with M1/M2 enabled...")
        print(f"  Baseline Answer:  {base_pred}")
        print(f"  Baseline Correct: {base_correct} | Gold: {task.gold_letter} (Index: {task.gold_index})")

        task_log_dir = OUTPUT_DIR / f"{idx:02d}_{tid}"
        task_log_dir.mkdir(parents=True, exist_ok=True)
        logger = RLMLogger(log_dir=str(task_log_dir), file_name=f"task_{tid}.jsonl")

        start_t = time.perf_counter()
        rlm = RLM(
            backend="vertex",
            backend_kwargs={
                "model_name": DEFAULT_VERTEX_MODEL,
                "project_id": project_id,
                "thinking_level": "medium",
                "malformed_retries": 5,
                "malformed_retry_delay": 1.0,
            },
            other_backends=["vertex"],
            other_backend_kwargs=[{
                "model_name": DEFAULT_VERTEX_MODEL,
                "project_id": project_id,
                "thinking_level": "low",
                "malformed_retries": 5,
                "malformed_retry_delay": 1.0,
            }],
            environment="local",
            max_depth=1,
            max_iterations=20,
            enable_m1_m2=True,
            m1_mode="rules",
            m1_m2_context_metadata={"context_type": "codebase"},
            paper_mode=True,
            logger=logger,
            verbose=False,
        )

        try:
            comp = rlm.completion(task.context, root_prompt=task.prompt)
            final_ans = comp.response.strip()
            exec_time = time.perf_counter() - start_t
            m1_m2_meta = comp.metadata.get("m1_m2", {}) if comp.metadata else {}
        except Exception as e:
            print(f"  Execution error: {e}")
            final_ans = ""
            exec_time = time.perf_counter() - start_t
            m1_m2_meta = {}

        score = score_answer(task, final_ans)
        is_correct = (score > 0.0)

        print(f"  Treatment Answer: {final_ans[:60]}")
        print(f"  Treatment Correct:{is_correct} (Score: {score})")
        print(f"  M1 Category:      {m1_m2_meta.get('m1_classification', {}).get('category')}")
        print(f"  M2 Fired:         {m1_m2_meta.get('m2_fired')}")
        print(f"  Answer Changed:   {final_ans.strip() != base_pred.strip()}")

        m1_cls = classify_task_rules(task.question, {"context_type": "codebase"})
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
            score=score,
            execution_time_s=exec_time,
            m1_category=m1_m2_meta.get("m1_classification", {}).get("category", "none"),
            m2_fired=m1_m2_meta.get("m2_fired", False),
            m2_check_type=m1_m2_meta.get("m2_check_type"),
            m2_changes_made=m1_m2_meta.get("m2_changes_made", False),
            draft_answer_before_m2=m1_m2_meta.get("draft_answer_before_m2"),
        )
        pair = PairedTaskComparison(
            task_id=tid,
            query_text=task.question[:200],
            context_metadata={"length": len(task.context), "domain": "codeqa"},
            m1_classification=m1_cls,
            baseline_run=b_run,
            treatment_run=t_run,
        )
        paired_logger.record_pair(pair)
        results.append(pair)

    summary_file = paired_logger.save_summary()
    print(f"\n=== PILOT 3 COMPLETE ===")
    print(f"Summary saved to: {summary_file}")
    print(json.dumps(paired_logger.get_summary(), indent=2))


if __name__ == "__main__":
    run_pilot()

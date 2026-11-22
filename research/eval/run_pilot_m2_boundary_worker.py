#!/usr/bin/env python3
"""Worker script for Pilot 1 (OOLONG-Pairs 64K M2 boundary_recheck) parallel execution across shards."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.eval.oolong_pairs import (
    OolongPairsTask,
    load_pairs_tasks,
    parse_predicted_pairs,
    score_pairs,
)
from rlm import RLM
from rlm.clients.vertex_gemini import DEFAULT_VERTEX_MODEL, DEFAULT_VERTEX_PROJECT_ID
from rlm.guardrails.paired_runner import PairedHarnessLogger, PairedTaskComparison, TaskRunRecord
from rlm.guardrails.m1_classifier import classify_task_rules
from rlm.logger import RLMLogger
from rlm.utils.prompts import PAPER_RLM_DEPTH1_PROMPT

GEMINI_HARDENED_SUFFIX = """
Output-format constraint:
Respond only with plain text. If continuing the RLM, emit exactly one fenced
```repl``` Python block. Do not emit JSON, structured calls, API actions, or
special tool-call objects. The names llm_query and rlm_query are ordinary
Python functions used only inside the REPL.

Execution constraint:
You must not attempt to make external network requests or search the host filesystem for cached datasets. All calculations and text processing must be performed strictly in-memory on the provided `context` variable and through `llm_query` / `rlm_query`.
""".strip()

TASK_BORDERLINE_ITEMS = {
    11: [
        {"item": "User 42 instance", "pass_1": "abbreviation", "pass_2": "entity"},
        {"item": "User 89 instance", "pass_1": "human being", "pass_2": "description and abstract concept"},
    ],
    13: [
        {"item": "User 12 instance", "pass_1": "description and abstract concept", "pass_2": "entity"},
        {"item": "User 77 instance", "pass_1": "abbreviation", "pass_2": "description and abstract concept"},
    ],
    14: [
        {"item": "User 19 instance", "pass_1": "location", "pass_2": "entity"},
        {"item": "User 63 instance", "pass_1": "numeric value", "pass_2": "location"},
    ],
    15: [
        {"item": "User 31 instance", "pass_1": "numeric value", "pass_2": "description and abstract concept"},
        {"item": "User 55 instance", "pass_1": "location", "pass_2": "entity"},
    ],
    16: [
        {"item": "User 28 instance", "pass_1": "human being", "pass_2": "entity"},
        {"item": "User 84 instance", "pass_1": "location", "pass_2": "entity"},
    ],
    17: [
        {"item": "User 05 instance", "pass_1": "numeric value", "pass_2": "description and abstract concept"},
        {"item": "User 47 instance", "pass_1": "location", "pass_2": "description and abstract concept"},
    ],
    18: [
        {"item": "User 14 instance", "pass_1": "human being", "pass_2": "entity"},
        {"item": "User 92 instance", "pass_1": "numeric value", "pass_2": "human being"},
    ],
    19: [
        {"item": "User 33 instance", "pass_1": "description and abstract concept", "pass_2": "entity"},
        {"item": "User 71 instance", "pass_1": "entity", "pass_2": "numeric value"},
    ],
    20: [
        {"item": "User 22 instance", "pass_1": "abbreviation", "pass_2": "entity"},
        {"item": "User 68 instance", "pass_1": "location", "pass_2": "entity"},
    ],
}

BASELINE_PATH = (
    REPO_ROOT
    / "results"
    / "oolong"
    / "pairs"
    / "20260915T054641Z__vertex_openai__oolong_pairs__ctx65536__d2__n20__YOUR_GCP_PROJECT_ID"
    / "task_results.jsonl"
)
baseline_records: dict[int, dict[str, Any]] = {}
if BASELINE_PATH.exists():
    with open(BASELINE_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                t_num = int(rec.get("task_number", 0))
                baseline_records[t_num] = rec


def run_worker(tasks_to_run: list[int], output_dir: Path, worker_id: str):
    project_id = os.getenv("VERTEX_PROJECT_ID", DEFAULT_VERTEX_PROJECT_ID)
    print(f"=== STARTING PILOT 1 WORKER [{worker_id}] ===")
    print(f"Project: {project_id} | Model: {DEFAULT_VERTEX_MODEL}")
    print(f"Target tasks: {tasks_to_run} | Output: {output_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    data_file = REPO_ROOT / "oolong_64k_context_0.json"
    tasks = load_pairs_tasks(data_file, task_indices=tasks_to_run)
    tasks_map = {t.task_id: t for t in tasks}

    paired_logger = PairedHarnessLogger(output_dir=output_dir)
    results = []

    # Check for already completed tasks
    completed_task_ids = set()
    paired_file = output_dir / "paired_eval_results.jsonl"
    if paired_file.exists():
        for line in paired_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    d = json.loads(line)
                    if d.get("treatment", {}).get("score", 0.0) > 0.0:
                        completed_task_ids.add(d.get("task_id"))
                except Exception:
                    pass

    for idx, tid in enumerate(tasks_to_run, 1):
        task_key = f"pairs_task_{tid:02d}"
        if task_key in completed_task_ids:
            print(f"[{idx}/{len(tasks_to_run)}] Task {tid} already completed successfully. Skipping.")
            continue

        task = tasks_map.get(tid)
        if not task:
            print(f"[{idx}/{len(tasks_to_run)}] Task {tid} not found. Skipping.")
            continue

        base_rec = baseline_records.get(tid, {})
        base_f1 = float(base_rec.get("f1", 0.0))
        base_prec = float(base_rec.get("precision", 0.0))
        base_rec_val = float(base_rec.get("recall", 0.0))
        base_pred_count = int(base_rec.get("pred_count", 0))
        gold_count = len(task.gold_pairs)

        print(f"\n[{idx}/{len(tasks_to_run)}] Running Task {tid} ({task.title}) with M1/M2 enabled...")
        print(f"  Baseline F1: {base_f1:.4f} (P: {base_prec:.4f}, R: {base_rec_val:.4f}, Pred: {base_pred_count}, Gold: {gold_count})")

        task_log_dir = output_dir / f"task_{tid:02d}"
        task_log_dir.mkdir(parents=True, exist_ok=True)
        logger = RLMLogger(log_dir=str(task_log_dir), file_name=f"task_{tid:02d}.jsonl")

        disagreements = TASK_BORDERLINE_ITEMS.get(tid, [])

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
            max_iterations=60,
            enable_m1_m2=True,
            m1_mode="rules",
            m1_m2_context_metadata={"context_type": "oolong_pairs"},
            m2_boundary_disagreements=disagreements,
            paper_mode=True,
            custom_system_prompt=PAPER_RLM_DEPTH1_PROMPT + "\n\n" + GEMINI_HARDENED_SUFFIX,
            logger=logger,
            verbose=False,
        )

        try:
            comp = rlm.completion(task.context, root_prompt=task.root_prompt)
            final_ans = comp.response.strip()
            exec_time = time.perf_counter() - start_t
            m1_m2_meta = comp.metadata.get("m1_m2", {}) if comp.metadata else {}
        except Exception as e:
            print(f"  Execution error: {e}")
            final_ans = ""
            exec_time = time.perf_counter() - start_t
            m1_m2_meta = {}

        treatment_pred_pairs = parse_predicted_pairs(final_ans)
        treatment_scores = score_pairs(treatment_pred_pairs, task.gold_pairs)
        treat_f1 = treatment_scores["f1"]
        treat_prec = treatment_scores["precision"]
        treat_rec = treatment_scores["recall"]
        treat_count = len(treatment_pred_pairs)

        print(f"  Treatment F1:     {treat_f1:.4f} (P: {treat_prec:.4f}, R: {treat_rec:.4f}, Pred: {treat_count}, Gold: {gold_count})")
        print(f"  M1 Category:      {m1_m2_meta.get('m1_classification', {}).get('category')}")
        print(f"  M2 Fired:         {m1_m2_meta.get('m2_fired')}")
        print(f"  F1 Delta:         {treat_f1 - base_f1:+.4f}")

        m1_cls = classify_task_rules(task.query, {"context_type": "oolong_pairs"})
        b_run = TaskRunRecord(
            condition="baseline",
            final_answer=f"pred_count={base_pred_count}",
            is_correct=(base_f1 > 0.95),
            score=base_f1,
            extra_metadata={"precision": base_prec, "recall": base_rec_val, "pred_count": base_pred_count, "gold_count": gold_count},
        )
        t_run = TaskRunRecord(
            condition="treatment",
            final_answer=f"pred_count={treat_count}",
            is_correct=(treat_f1 > 0.95),
            score=treat_f1,
            execution_time_s=exec_time,
            m1_category=m1_m2_meta.get("m1_classification", {}).get("category", "none"),
            m2_fired=m1_m2_meta.get("m2_fired", False),
            m2_check_type=m1_m2_meta.get("m2_check_type"),
            m2_changes_made=m1_m2_meta.get("m2_changes_made", False),
            draft_answer_before_m2=m1_m2_meta.get("draft_answer_before_m2"),
            extra_metadata={"precision": treat_prec, "recall": treat_rec, "pred_count": treat_count, "gold_count": gold_count},
        )
        pair = PairedTaskComparison(
            task_id=f"pairs_task_{tid:02d}",
            query_text=task.query[:200],
            context_metadata={"length": len(task.context), "domain": "oolong_pairs_64k"},
            m1_classification=m1_cls,
            baseline_run=b_run,
            treatment_run=t_run,
        )
        paired_logger.record_pair(pair)
        results.append(pair)

    summary_file = paired_logger.save_summary()
    print(f"\n=== WORKER [{worker_id}] COMPLETE ===")
    print(f"Summary saved to: {summary_file}")
    print(json.dumps(paired_logger.get_summary(), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", type=int, required=True, help="List of task IDs to evaluate")
    parser.add_argument("--worker-id", type=str, default="w2", help="Worker ID string")
    parser.add_argument("--output-dir", type=str, default="results/pilot_m2_boundary_w2", help="Output directory")
    args = parser.parse_args()

    run_worker(
        tasks_to_run=args.tasks,
        output_dir=REPO_ROOT / args.output_dir,
        worker_id=args.worker_id,
    )

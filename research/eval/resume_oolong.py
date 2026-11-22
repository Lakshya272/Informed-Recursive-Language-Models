"""Resume interrupted or failed tasks in an OOLONG evaluation run."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rlm import RLM
from rlm.logger import RLMLogger
from rlm.utils.prompts import (
    PAPER_RLM_DEPTH0_PROMPT,
    PAPER_RLM_DEPTH1_PROMPT,
    PAPER_RLM_DEPTH2_PROMPT,
    RLM_SYSTEM_PROMPT,
)

from research.eval.oolong import load_tasks, score_answer
from research.eval.readable import write_run_index, write_task_readable
from research.eval.run_oolong import (
    GEMINI_HARDENED_DEPTH0_SUFFIX,
    GEMINI_HARDENED_SUFFIX,
    _append_jsonl,
    _safe_fragment,
    _sum_usage_field,
    _terminal_recursive_usage,
    _usage_to_dict,
    _usage_value,
    _write_json,
)
from research.eval.trajectory import summarize_trajectory


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Path to the interrupted run directory to resume.",
    )
    parser.add_argument(
        "--max-retries-per-task",
        type=int,
        default=5,
        help="Max retries for transient 429 or network errors before marking task failed.",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    if sys.platform == "win32":
        try:
            import ctypes
            # ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001 | 0x00000040)
        except Exception:
            pass
    args = parse_args()
    run_dir = args.run_dir.resolve()
    config_path = run_dir / "config.json"
    if not config_path.exists():
        raise SystemExit(f"config.json not found in {run_dir}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    dataset_cfg = config["dataset"]
    models_cfg = config["models"]
    runtime_cfg = config["runtime"]
    recovery_cfg = config.get("provider_recovery") or {}
    prompt_variant = config.get("prompt_variant", "paper_gemini")

    tasks = load_tasks(
        dataset_name=dataset_cfg["dataset_name"],
        context_len=dataset_cfg["context_len"],
        num_examples=dataset_cfg["n_instances"],
        seed=dataset_cfg["selection_seed"],
    )

    results_path = run_dir / "task_results.jsonl"
    existing_records: list[dict[str, Any]] = []
    if results_path.exists():
        with results_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    existing_records.append(json.loads(line))

    # Map existing records by task_id
    results_by_id = {r["task_id"]: r for r in existing_records}

    # Identify tasks that need to be run
    to_run: list[tuple[int, Any]] = []
    for index, task in enumerate(tasks, start=1):
        rec = results_by_id.get(task.source_id)
        if rec is None or rec.get("status") != "completed":
            to_run.append((index, task))

    print(f"Total tasks in dataset: {len(tasks)}")
    print(f"Already successfully completed: {len(tasks) - len(to_run)}")
    print(f"Tasks to resume / re-evaluate: {len(to_run)}")
    for idx, t in to_run:
        old_err = results_by_id.get(t.source_id, {}).get("error", "Not run")
        print(f"  - [{idx:02d}/{len(tasks)}] Task ID: {t.source_id} (Reason: {old_err[:60]})")

    if not to_run:
        print("All tasks are already completed! Recalculating metrics and exiting.")
        return 0

    # Build RLM kwargs
    backend = models_cfg["backend"]
    if backend == "vertex":
        shared = {
            "project_id": models_cfg["project_id"],
            "location": models_cfg["location"],
        }
        rlm_kwargs = {
            "backend": "vertex",
            "backend_kwargs": {
                **shared,
                "model_name": models_cfg["root"],
                "thinking_level": models_cfg["root_thinking_level"],
                "api_version": models_cfg.get("vertex_api_version", "v1"),
                "malformed_retries": recovery_cfg.get("malformed_function_call_retries", 2),
                "malformed_retry_delay": recovery_cfg.get("malformed_function_call_initial_delay_s", 0.5),
            },
            "other_backends": ["vertex"],
            "other_backend_kwargs": [
                {
                    **shared,
                    "model_name": models_cfg["sub"],
                    "thinking_level": models_cfg["sub_thinking_level"],
                    "api_version": models_cfg.get("vertex_api_version", "v1"),
                    "malformed_retries": recovery_cfg.get("malformed_function_call_retries", 2),
                    "malformed_retry_delay": recovery_cfg.get("malformed_function_call_initial_delay_s", 0.5),
                }
            ],
        }
    else:
        rlm_kwargs = {
            "backend": "openai",
            "backend_kwargs": {"model_name": models_cfg["root"], "base_url": models_cfg["base_url"]},
            "other_backends": ["openai"],
            "other_backend_kwargs": [{"model_name": models_cfg["sub"], "base_url": models_cfg["base_url"]}],
        }

    trajectory_dir = run_dir / "trajectories"
    trajectory_dir.mkdir(parents=True, exist_ok=True)

    _write_json(run_dir / "status.json", {"status": "resuming", "run_id": config["run_id"]})

    for index, task in to_run:
        task_dir = trajectory_dir / f"{index:03d}_{_safe_fragment(task.source_id)}"
        task_dir.mkdir(parents=True, exist_ok=True)
        logger = RLMLogger(log_dir=str(task_dir), file_name=f"task_{index:03d}")

        print(f"\n[{index}/{len(tasks)}] Resuming OOLONG task {task.source_id}...", flush=True)

        record: dict[str, Any] | None = None
        for attempt in range(1, args.max_retries_per_task + 1):
            rlm = None
            try:
                rlm = RLM(
                    **rlm_kwargs,
                    environment="local",
                    max_depth=runtime_cfg["max_depth"],
                    max_iterations=runtime_cfg["max_iterations"],
                    custom_system_prompt=(
                        (
                            PAPER_RLM_DEPTH2_PROMPT
                            if runtime_cfg["max_depth"] > 1 and prompt_variant.startswith("paper")
                            else PAPER_RLM_DEPTH1_PROMPT
                            if runtime_cfg["max_depth"] == 1 and prompt_variant.startswith("paper")
                            else PAPER_RLM_DEPTH0_PROMPT
                            if runtime_cfg["max_depth"] == 0 and prompt_variant.startswith("paper")
                            else RLM_SYSTEM_PROMPT
                        )
                        + (
                            (
                                "\n\n" + GEMINI_HARDENED_DEPTH0_SUFFIX
                                if runtime_cfg["max_depth"] == 0
                                else "\n\n" + GEMINI_HARDENED_SUFFIX
                            )
                            if prompt_variant in ("paper_gemini", "gemini_hardened")
                            else ""
                        )
                    ),
                    orchestrator=False,
                    paper_mode=prompt_variant.startswith("paper"),
                    logger=logger,
                    verbose=args.verbose,
                )

                completion = rlm.completion(task.context, root_prompt=task.root_prompt)
                events, trajectory_summary = summarize_trajectory(completion.metadata)
                for event in events:
                    _append_jsonl(task_dir / "calls.jsonl", event)

                reported_usage = _usage_to_dict(completion.usage_summary)
                recursive_input, recursive_output, recursive_thoughts, recursive_cost = _terminal_recursive_usage(
                    events
                )
                reported_input = int(_usage_value(reported_usage, "total_input_tokens") or 0)
                reported_output = int(_usage_value(reported_usage, "total_output_tokens") or 0)
                reported_thoughts = _sum_usage_field(reported_usage, "total_thought_tokens")
                reported_cost = _usage_value(reported_usage, "total_cost")
                total_cost = None
                if reported_cost is not None and recursive_cost is not None:
                    total_cost = float(reported_cost) + recursive_cost
                elif trajectory_summary["call_type_counts"].get("rlm_query", 0) == 0:
                    total_cost = reported_cost

                score = score_answer(task, completion.response)
                print(f"Task {index} completed successfully! Score: {score}, Answer: {completion.response[:60]}", flush=True)

                record = {
                    "task_id": task.source_id,
                    "status": "completed",
                    "score": score,
                    "answer": completion.response,
                    "gold": task.answer,
                    "execution_time_s": completion.execution_time,
                    "reported_usage": reported_usage,
                    "total_input_tokens": reported_input + recursive_input,
                    "total_output_tokens": reported_output + recursive_output,
                    "total_thought_tokens": reported_thoughts + recursive_thoughts,
                    "total_cost_usd": total_cost,
                    "trajectory": trajectory_summary,
                    "trajectory_log": logger.log_file_path,
                }
                break
            except Exception as exc:
                err_str = str(exc)
                print(f"Attempt {attempt}/{args.max_retries_per_task} failed with error: {err_str[:120]}", flush=True)
                if attempt < args.max_retries_per_task and any(k in err_str.lower() for k in ("429", "resource_exhausted", "connection", "nameresolution", "oauth2", "getaddrinfo", "token")):
                    sleep_s = 5 * (2 ** (attempt - 1))
                    print(f"Transient error detected; waiting {sleep_s}s before retry...", flush=True)
                    time.sleep(sleep_s)
                else:
                    record = {
                        "task_id": task.source_id,
                        "status": "failed",
                        "error": err_str,
                        "score": 0.0,
                        "trajectory_log": logger.log_file_path,
                    }
                    break
            finally:
                if rlm is not None:
                    rlm.close()

        write_task_readable(task_dir, record=record, raw_log_path=record.get("trajectory_log"))
        results_by_id[task.source_id] = record

        # Re-write task_results.jsonl in clean sequential task order
        ordered_results = [results_by_id.get(t.source_id) for t in tasks if t.source_id in results_by_id]
        temp_results = run_dir / "task_results.jsonl.tmp"
        with temp_results.open("w", encoding="utf-8") as tf:
            for r in ordered_results:
                tf.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
        temp_results.replace(results_path)

        write_run_index(run_dir, ordered_results)

    # Final summary and metrics
    all_results = [results_by_id.get(t.source_id) for t in tasks if t.source_id in results_by_id]
    completed = [record for record in all_results if record["status"] == "completed"]
    scores = [float(record.get("score", 0.0) or 0.0) for record in all_results]
    total_subcalls = sum(record.get("trajectory", {}).get("total_subcalls", 0) for record in all_results)
    repeated_subcalls = sum(record.get("trajectory", {}).get("repeated_subcalls", 0) for record in all_results)

    metrics = {
        "run_id": config["run_id"],
        "n_requested": len(tasks),
        "n_completed": len(completed),
        "mean_score": sum(scores) / len(all_results) if all_results else 0.0,
        "total_subcalls": total_subcalls,
        "repeated_subcalls": repeated_subcalls,
        "redundancy_rate_micro": repeated_subcalls / total_subcalls if total_subcalls else 0.0,
        "redundancy_rate_macro": (
            sum(record["trajectory"]["redundancy_rate"] for record in completed) / len(completed)
            if completed
            else 0.0
        ),
        "call_type_counts": dict(
            Counter(
                call_type
                for record in completed
                for call_type, count in record["trajectory"]["call_type_counts"].items()
                for _ in range(count)
            )
        ),
        "total_execution_time_s": sum(record.get("execution_time_s", 0.0) for record in completed),
        "total_input_tokens": sum(record.get("total_input_tokens", 0) or 0 for record in completed),
        "total_output_tokens": sum(record.get("total_output_tokens", 0) or 0 for record in completed),
        "total_thought_tokens": sum(record.get("total_thought_tokens", 0) or 0 for record in completed),
        "total_cost_usd": sum(
            float(record["total_cost_usd"])
            for record in completed
            if record.get("total_cost_usd") is not None
        ),
        "results_file": str(results_path),
        "readable_index": str(run_dir / "index.html"),
    }
    _write_json(run_dir / "metrics.json", metrics)
    write_run_index(run_dir, all_results)
    _write_json(
        run_dir / "status.json",
        {"status": "completed", "run_id": config["run_id"], "completed_at": datetime.now(UTC).isoformat()},
    )
    print("\n=== RESUME COMPLETED SUCCESSFULLY ===")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

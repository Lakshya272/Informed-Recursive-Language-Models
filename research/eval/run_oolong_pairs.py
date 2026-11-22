"""Official runner for OOLONG-Pairs 32K benchmark with tool-restricted prompting.

Evaluates RLM on all 20 quadratic aggregation tasks from Appendix D.1 of the RLM paper.
Supports:
  --max-depth 0 (REPL code execution, 0 sub-calls)
  --max-depth 1 (Single-level sub-calls via llm_query)
  --max-depth 2 (Full 2-level recursion with rlm_query and child REPLs)

Prompt and context restrictions:
  - Model only receives raw unlabelled user instance strings in REPL `context` variable.
  - Prompt instructions discourage accessing labels, the network, or external files.
  - Prompt restrictions are not operating-system isolation.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rlm import RLM
from rlm.clients.vertex_gemini import DEFAULT_VERTEX_MODEL, DEFAULT_VERTEX_PROJECT_ID
from rlm.logger import RLMLogger
from rlm.utils.prompts import (
    PAPER_RLM_DEPTH0_PROMPT,
    PAPER_RLM_DEPTH1_PROMPT,
    PAPER_RLM_DEPTH2_PROMPT,
    RLM_SYSTEM_PROMPT,
)

GEMINI_HARDENED_SUFFIX = """
Output-format constraint:
Respond only with plain text. If continuing the RLM, emit exactly one fenced
```repl``` Python block. Do not emit JSON, structured calls, API actions, or
special tool-call objects. The names llm_query and rlm_query are ordinary
Python functions used only inside the REPL.

Execution constraint:
You must not attempt to make external network requests or search the host filesystem for cached datasets. All calculations and text processing must be performed strictly in-memory on the provided `context` variable and through `llm_query` / `rlm_query`.
""".strip()

GEMINI_HARDENED_DEPTH0_SUFFIX = """
Output-format constraint:
Respond only with plain text. If continuing the RLM, emit exactly one fenced
```repl``` Python block. Do not emit JSON, structured calls, API actions, or
special tool-call objects. All interactions with the context must happen through Python code in the REPL.

Execution constraint:
You must not attempt to make external network requests or search the host filesystem for cached datasets. All calculations and text processing must be performed strictly in-memory on the provided `context` variable.
""".strip()
from research.eval.oolong_pairs import (
    DEFAULT_DATA_PATH,
    OolongPairsTask,
    load_pairs_tasks,
    parse_predicted_pairs,
    score_pairs,
)
from research.eval.readable import write_run_index, write_task_readable
from research.eval.trajectory import summarize_trajectory

DEFAULT_VERTEX_MODEL = "google/gemini-3.8-flash"
DEFAULT_VERTEX_PROJECT_ID = os.getenv("VERTEX_PROJECT_ID", "YOUR_GCP_PROJECT_ID")


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def _append_jsonl(path: Path, payload: Any) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")


def _safe_fragment(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)[:80]


def _usage_to_dict(usage: Any) -> dict[str, Any]:
    return usage.to_dict() if usage is not None else {}


def _usage_value(usage: dict[str, Any], key: str) -> int | float | None:
    return usage.get(key)


def _sum_usage_field(summary: dict[str, Any], key: str) -> int:
    model_summaries = summary.get("model_usage_summaries", {}) or {}
    return sum(int(item.get(key, 0) or 0) for item in model_summaries.values())


def _terminal_recursive_usage(
    events: list[dict[str, Any]],
) -> tuple[int, int, int, float | None]:
    recursive_events = [event for event in events if event["call_type"] == "rlm_query"]
    inputs: list[int] = []
    outputs: list[int] = []
    thoughts: list[int] = []
    costs: list[float] = []
    for event in recursive_events:
        summary = event.get("usage_summary", {}) or {}
        inputs.append(_sum_usage_field(summary, "total_input_tokens"))
        outputs.append(_sum_usage_field(summary, "total_output_tokens"))
        thoughts.append(_sum_usage_field(summary, "total_thought_tokens"))
        event_cost = summary.get("total_cost")
        if event_cost is not None:
            costs.append(float(event_cost))
    return (
        sum(inputs),
        sum(outputs),
        sum(thoughts),
        sum(costs) if recursive_events and len(costs) == len(recursive_events) else None,
    )


def _require_api_key() -> None:
    if os.environ.get("VERTEX_ACCESS_TOKEN") or os.environ.get("VERTEX_OPENAI_API_KEY"):
        return
    try:
        import google.auth
        google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    except Exception as exc:
        raise SystemExit(
            "Vertex OpenAI-compatible runs need Google ADC or VERTEX_ACCESS_TOKEN. "
            "Run `gcloud auth application-default login` before starting."
        ) from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-depth", type=int, default=1, choices=(0, 1, 2), help="0=REPL only, 1=single sub-calls, 2=full 2-level recursion.")
    parser.add_argument("--project-id", default=DEFAULT_VERTEX_PROJECT_ID, help="GCP project ID for Vertex AI.")
    parser.add_argument("--location", default="global")
    parser.add_argument("--vertex-api-version", default="v1", choices=("v1", "v1beta1"))
    parser.add_argument("--root-model", default=DEFAULT_VERTEX_MODEL)
    parser.add_argument("--sub-model", default=DEFAULT_VERTEX_MODEL)
    parser.add_argument("--root-thinking-level", default="medium", choices=("low", "medium", "high"))
    parser.add_argument("--sub-thinking-level", default="low", choices=("low", "medium", "high"))
    parser.add_argument("--max-iterations", type=int, default=1000)
    parser.add_argument("--prompt-variant", choices=("paper", "paper_gemini"), default="paper_gemini")
    parser.add_argument("--results-root", type=Path, default=Path("results/vertex_paper_gemini_pairs"))
    parser.add_argument("--task-ids", type=int, nargs="+", default=None, help="Subset of task IDs to run (1-20). Default is all.")
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--max-retries-per-task", type=int, default=5)
    parser.add_argument("--resume-dir", type=Path, default=None, help="Existing run directory to resume.")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def _rlm_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    shared = {
        "project_id": args.project_id,
        "location": args.location,
    }
    return {
        "backend": "vertex",
        "backend_kwargs": {
            **shared,
            "model_name": args.root_model,
            "thinking_level": args.root_thinking_level,
            "api_version": args.vertex_api_version,
            "malformed_retries": 2,
            "malformed_retry_delay": 0.5,
        },
        "other_backends": ["vertex"],
        "other_backend_kwargs": [
            {
                **shared,
                "model_name": args.sub_model,
                "thinking_level": args.sub_thinking_level,
                "api_version": args.vertex_api_version,
                "malformed_retries": 2,
                "malformed_retry_delay": 0.5,
            }
        ],
    }


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001 | 0x00000040)
        except Exception:
            pass

    args = parse_args()
    _require_api_key()


    tasks = load_pairs_tasks(data_path=args.data_path, task_indices=args.task_ids)
    print(f"Loaded {len(tasks)} OOLONG-Pairs tasks (Context: 32K, Max Depth: {args.max_depth})")

    if args.resume_dir and args.resume_dir.exists():
        run_dir = args.resume_dir
        config_path = run_dir / "config.json"
        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as cf:
                config = json.load(cf)
            run_id = config.get("run_id", run_dir.name)
        else:
            run_id = run_dir.name
            config = {"run_id": run_id}
    else:
        ctx_len = 65536 if ("64k" in str(args.data_path).lower() or "65536" in str(args.data_path)) else 32768
        run_id = (
            f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
            f"__vertex_openai__oolong_pairs__ctx{ctx_len}"
            f"__d{args.max_depth}__n{len(tasks)}__p{_safe_fragment(args.project_id)}"
        )
        run_dir = args.results_root / run_id
        run_dir.mkdir(parents=True, exist_ok=False)

        config = {
            "run_id": run_id,
            "status": "running",
            "benchmark": "OOLONG-Pairs",
            "context_len": ctx_len,
            "n_tasks": len(tasks),
            "max_depth": args.max_depth,
            "root_model": args.root_model,
            "sub_model": args.sub_model,
            "project_id": args.project_id,
            "root_thinking_level": args.root_thinking_level,
            "sub_thinking_level": args.sub_thinking_level,
            "prompt_variant": args.prompt_variant,
            "paper_mode": True,
            "started_at": datetime.now(UTC).isoformat(),
        }
        _write_json(run_dir / "config.json", config)

    trajectory_dir = run_dir / "trajectories"
    trajectory_dir.mkdir(parents=True, exist_ok=True)
    results_path = run_dir / "task_results.jsonl"

    # Read already completed results if resuming
    existing_results: dict[str, dict[str, Any]] = {}
    if results_path.exists():
        with results_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    existing_results[rec["task_id"]] = rec

    _write_json(run_dir / "status.json", {"status": "running", "run_id": run_id})

    all_results: list[dict[str, Any]] = []

    for index, task in enumerate(tasks, start=1):
        task_id_str = task.source_id
        if task_id_str in existing_results and existing_results[task_id_str].get("status") == "completed":
            print(f"[{index:02d}/{len(tasks):02d}] Task {task_id_str} already completed. Score: {existing_results[task_id_str].get('score'):.4f}. Skipping.")
            all_results.append(existing_results[task_id_str])
            continue

        task_dir = trajectory_dir / f"{task.task_id:02d}_{_safe_fragment(task_id_str)}"
        task_dir.mkdir(parents=True, exist_ok=True)
        logger = RLMLogger(log_dir=str(task_dir), file_name=f"task_{task.task_id:02d}")

        print(f"\n{'='*70}")
        print(f"[{index:02d}/{len(tasks):02d}] Running {task.title}...")
        print(f"   Task ID: {task_id_str} | Gold pairs count: {len(task.gold_pairs)}")
        print(f"   Project: {args.project_id} | Max Depth: {args.max_depth} | Paper Mode: True")
        print(f"{'='*70}\n")

        system_prompt = (
            (
                PAPER_RLM_DEPTH2_PROMPT
                if args.max_depth > 1
                else PAPER_RLM_DEPTH1_PROMPT
                if args.max_depth == 1
                else PAPER_RLM_DEPTH0_PROMPT
            )
            + (
                (
                    "\n\n" + GEMINI_HARDENED_DEPTH0_SUFFIX
                    if args.max_depth == 0
                    else "\n\n" + GEMINI_HARDENED_SUFFIX
                )
                if args.prompt_variant == "paper_gemini"
                else ""
            )
        )

        record: dict[str, Any] | None = None
        for attempt in range(1, args.max_retries_per_task + 1):
            rlm = None
            try:
                rlm = RLM(
                    **_rlm_kwargs(args),
                    environment="local",
                    max_depth=args.max_depth,
                    max_iterations=args.max_iterations,
                    custom_system_prompt=system_prompt,
                    orchestrator=False,
                    paper_mode=True,
                    logger=logger,
                    verbose=args.verbose,
                )

                # The REPL receives task.context as an unlabelled string.
                completion = rlm.completion(task.context, root_prompt=task.root_prompt)
                events, trajectory_summary = summarize_trajectory(completion.metadata)
                trajectory_summary["coverage_at_final"] = completion.coverage_at_final
                trajectory_summary["bounce_triggered"] = completion.bounce_triggered
                trajectory_summary["bounce_resulted_in_more_processing"] = completion.bounce_resulted_in_more_processing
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

                pred_pairs = parse_predicted_pairs(completion.response)
                scores = score_pairs(pred_pairs, task.gold_pairs)

                print(f"Task {task.task_id} completed!")
                print(f"   -> Precision: {scores['precision']:.4f} | Recall: {scores['recall']:.4f} | F1: {scores['f1']:.4f}")
                print(f"   -> Pred pairs: {len(pred_pairs)} | Gold pairs: {len(task.gold_pairs)} | TP: {int(scores['true_positives'])}")
                print(f"   -> Execution time: {completion.execution_time:.1f}s | Cost: ${total_cost or 0.0:.4f}")

                record = {
                    "task_id": task_id_str,
                    "task_number": task.task_id,
                    "title": task.title,
                    "status": "completed",
                    "score": scores["f1"],
                    "f1": scores["f1"],
                    "precision": scores["precision"],
                    "recall": scores["recall"],
                    "true_positives": scores["true_positives"],
                    "pred_count": len(pred_pairs),
                    "gold_count": len(task.gold_pairs),
                    "answer": completion.response[:1000],
                    "gold": f"{len(task.gold_pairs)} pairs",
                    "execution_time_s": completion.execution_time,
                    "reported_usage": reported_usage,
                    "total_input_tokens": reported_input + recursive_input,
                    "total_output_tokens": reported_output + recursive_output,
                    "total_thought_tokens": reported_thoughts + recursive_thoughts,
                    "total_cost_usd": total_cost,
                    "coverage_at_final": completion.coverage_at_final,
                    "bounce_triggered": completion.bounce_triggered,
                    "bounce_resulted_in_more_processing": completion.bounce_resulted_in_more_processing,
                    "trajectory": trajectory_summary,
                    "trajectory_log": logger.log_file_path,
                }
                break
            except Exception as exc:
                err_str = str(exc)
                print(f"Attempt {attempt}/{args.max_retries_per_task} failed with error: {err_str[:120]}", flush=True)
                if any(
                    k in err_str.lower()
                    for k in ("429", "resource_exhausted", "connection", "nameresolution", "oauth2", "getaddrinfo", "token", "timed out")
                ):
                    # For network / DNS / auth drops, check and wait until connectivity is restored
                    sleep_s = min(300, 5 * (2 ** (attempt - 1)))
                    print(f"Transient error detected; waiting {sleep_s}s before retry...", flush=True)
                    time.sleep(sleep_s)
                    # Check if network is reachable before consuming another attempt
                    import socket
                    for _ in range(60): # wait up to 10 minutes for network recovery
                        try:
                            socket.create_connection(("oauth2.googleapis.com", 443), timeout=5).close()
                            break
                        except Exception:
                            print("Network unreachable; waiting 10s for connection to restore...", flush=True)
                            time.sleep(10)
                else:
                    record = {
                        "task_id": task_id_str,
                        "task_number": task.task_id,
                        "title": task.title,
                        "status": "failed",
                        "error": err_str,
                        "score": 0.0,
                        "f1": 0.0,
                        "precision": 0.0,
                        "recall": 0.0,
                        "true_positives": 0,
                        "pred_count": 0,
                        "gold_count": len(task.gold_pairs),
                        "gold": f"{len(task.gold_pairs)} pairs",
                        "trajectory_log": logger.log_file_path,
                    }
                    break
            finally:
                if rlm is not None:
                    rlm.close()

        write_task_readable(task_dir, record=record, raw_log_path=record.get("trajectory_log"))
        existing_results[task_id_str] = record
        all_results.append(record)

        # Re-write task_results.jsonl in clean order
        temp_results = run_dir / "task_results.jsonl.tmp"
        with temp_results.open("w", encoding="utf-8") as tf:
            for t in tasks:
                if t.source_id in existing_results:
                    tf.write(json.dumps(existing_results[t.source_id], ensure_ascii=False, default=str) + "\n")
        temp_results.replace(results_path)

        write_run_index(run_dir, all_results)

    # Final Summary
    completed = [r for r in all_results if r.get("status") == "completed"]
    f1_scores = [float(r.get("f1", 0.0) or 0.0) for r in all_results]
    precisions = [float(r.get("precision", 0.0) or 0.0) for r in all_results]
    recalls = [float(r.get("recall", 0.0) or 0.0) for r in all_results]

    total_subcalls = sum(r.get("trajectory", {}).get("total_subcalls", 0) for r in all_results)
    repeated_subcalls = sum(r.get("trajectory", {}).get("repeated_subcalls", 0) for r in all_results)

    metrics = {
        "run_id": config["run_id"],
        "n_requested": len(tasks),
        "n_completed": len(completed),
        "mean_f1": sum(f1_scores) / len(all_results) if all_results else 0.0,
        "mean_precision": sum(precisions) / len(all_results) if all_results else 0.0,
        "mean_recall": sum(recalls) / len(all_results) if all_results else 0.0,
        "total_subcalls": total_subcalls,
        "repeated_subcalls": repeated_subcalls,
        "redundancy_rate_micro": repeated_subcalls / total_subcalls if total_subcalls else 0.0,
        "total_execution_time_s": sum(r.get("execution_time_s", 0.0) for r in completed),
        "total_input_tokens": sum(r.get("total_input_tokens", 0) or 0 for r in completed),
        "total_output_tokens": sum(r.get("total_output_tokens", 0) or 0 for r in completed),
        "total_thought_tokens": sum(r.get("total_thought_tokens", 0) or 0 for r in completed),
        "total_cost_usd": sum(
            float(r["total_cost_usd"]) for r in completed if r.get("total_cost_usd") is not None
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

    print("\n" + "=" * 70)
    print(f"OOLONG-PAIRS RUN COMPLETED! Mean F1: {metrics['mean_f1']:.4f} ({metrics['mean_f1']*100:.2f}%)")
    print(json.dumps(metrics, indent=2))
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

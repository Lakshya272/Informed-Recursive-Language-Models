"""Run a recorded, paper-aligned RLM baseline on OOLONG trec_coarse."""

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

from research.eval.oolong import PAPER_CONTEXT_LEN, PAPER_DATASET_NAME, load_tasks, manifest_entry, score_answer
from research.eval.readable import write_run_index, write_task_readable
from research.eval.trajectory import summarize_trajectory

LIGHTNING_BASE_URL = "https://lightning.ai/api/v1/"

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


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def _append_jsonl(path: Path, payload: Any) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")


def _git_revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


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
    """Add direct rlm_query fallback calls omitted from the root usage at max_depth=1."""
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


def _require_api_key(backend: str) -> None:
    if backend == "vertex":
        if os.environ.get("VERTEX_ACCESS_TOKEN") or os.environ.get("VERTEX_OPENAI_API_KEY"):
            return
        try:
            import google.auth

            google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
        except Exception as exc:
            raise SystemExit(
                "Vertex OpenAI-compatible runs need VERTEX_ACCESS_TOKEN / "
                "VERTEX_OPENAI_API_KEY or Google ADC. Run `gcloud auth "
                "application-default login` before starting."
            ) from exc
        return
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set. Export your Lightning/OpenAI key before starting.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-examples", type=int, default=1, help="Use 1 for smoke, 5 for pilot, 50 for full.")
    parser.add_argument("--dataset-name", default=PAPER_DATASET_NAME)
    parser.add_argument("--context-len", type=int, default=PAPER_CONTEXT_LEN)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backend", choices=("vertex", "openai"), default="vertex")
    parser.add_argument("--root-model", default=DEFAULT_VERTEX_MODEL)
    parser.add_argument("--sub-model", default=DEFAULT_VERTEX_MODEL)
    parser.add_argument("--project-id", default=DEFAULT_VERTEX_PROJECT_ID)
    parser.add_argument("--location", default="global")
    parser.add_argument("--vertex-api-version", default="v1", choices=("v1", "v1beta1"))
    parser.add_argument("--root-thinking-level", default="medium", choices=("low", "medium", "high"))
    parser.add_argument("--sub-thinking-level", default="low", choices=("low", "medium", "high"))
    parser.add_argument(
        "--vertex-malformed-retries",
        type=int,
        default=2,
        help="Vertex-only retries for MALFORMED_FUNCTION_CALL before marking a task failed.",
    )
    parser.add_argument(
        "--vertex-malformed-retry-delay",
        type=float,
        default=0.5,
        help="Initial Vertex malformed-call retry delay in seconds; doubles per retry.",
    )
    parser.add_argument("--base-url", default=LIGHTNING_BASE_URL, help="Only used with --backend openai.")
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=1000,
        help="Large practical safety ceiling; the paper itself describes running until finalization.",
    )
    parser.add_argument("--max-depth", type=int, default=1, choices=(0, 1, 2), help="Maximum RLM depth; 0 is REPL without sub-calls (ablation), 1 is single-level sub-calls, 2 gives the child RLM its own REPL.")
    parser.add_argument(
        "--prompt-variant",
        choices=("paper", "paper_gemini", "vanilla", "gemini_hardened"),
        default="vanilla",
        help="Prompt condition; paper is unaugmented, paper_gemini adds only the Gemini compatibility suffix, and gemini_hardened is the existing hardened condition.",
    )
    parser.add_argument(
        "--task-indices",
        type=int,
        nargs="+",
        default=None,
        help="1-based task indices to evaluate (e.g. --task-indices 21).",
    )
    parser.add_argument("--results-root", type=Path, default=Path("results/vertex_openai_baseline"))
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def _rlm_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    if args.backend == "vertex":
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
                "malformed_retries": args.vertex_malformed_retries,
                "malformed_retry_delay": args.vertex_malformed_retry_delay,
            },
            "other_backends": ["vertex"],
            "other_backend_kwargs": [
                {
                    **shared,
                    "model_name": args.sub_model,
                    "thinking_level": args.sub_thinking_level,
                    "api_version": args.vertex_api_version,
                    "malformed_retries": args.vertex_malformed_retries,
                    "malformed_retry_delay": args.vertex_malformed_retry_delay,
                }
            ],
        }
    return {
        "backend": "openai",
        "backend_kwargs": {"model_name": args.root_model, "base_url": args.base_url},
        "other_backends": ["openai"],
        "other_backend_kwargs": [{"model_name": args.sub_model, "base_url": args.base_url}],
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
            # ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001 | 0x00000040)
        except Exception:
            pass
    args = parse_args()
    _require_api_key(args.backend)

    tasks = load_tasks(
        dataset_name=args.dataset_name,
        context_len=args.context_len,
        num_examples=args.num_examples,
        seed=args.seed,
    )
    if args.task_indices is not None:
        target_indices = set(args.task_indices)
        tasks_to_run = [(idx, t) for idx, t in enumerate(tasks, start=1) if idx in target_indices]
    else:
        tasks_to_run = [(idx, t) for idx, t in enumerate(tasks, start=1)]

    provider = "vertex_openai" if args.backend == "vertex" else "lightning"
    run_id = (
        f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
        f"__{provider}__{args.dataset_name}__ctx{args.context_len}"
        f"__d{args.max_depth}__n{len(tasks_to_run)}__seed{args.seed}"
    )
    run_dir = args.results_root / run_id
    trajectory_dir = run_dir / "trajectories"
    trajectory_dir.mkdir(parents=True, exist_ok=False)

    config = {
        "run_id": run_id,
        "status": "running",
        "baseline_type": (
            "vertex-gemini via OpenAI-compatible Chat Completions (not a GPT-5 paper reproduction)"
            if args.backend == "vertex"
            else "paper-aligned current-repository baseline"
        ),
        "paper_alignment": {
            "benchmark": "OOLONG trec_coarse",
            "context_len": args.context_len,
            "root_model": args.root_model,
            "sub_model": args.sub_model,
            "max_depth": args.max_depth,
            "note": (
                "Same OOLONG slice and REPL protocol as the paper-aligned runner. "
                "Vertex Gemini is a different model condition, not Table 1 GPT-5 reproduction. "
                "The model client uses Vertex's official OpenAI-compatible Chat Completions endpoint."
                if args.backend == "vertex"
                else (
                    "Uses the current repository's answer[ready] completion protocol, not the paper's older FINAL()/FINAL_VAR protocol. "
                    "This is model/data-aligned but not a byte-for-byte historical reproduction."
                )
            ),
        },
        "models": {
            "backend": args.backend,
            "root": args.root_model,
            "sub": args.sub_model,
            "endpoint_mode": "openai_chat_completions" if args.backend == "vertex" else None,
            "vertex_api_version": args.vertex_api_version if args.backend == "vertex" else None,
            "project_id": args.project_id if args.backend == "vertex" else None,
            "location": args.location if args.backend == "vertex" else None,
            "root_thinking_level": args.root_thinking_level if args.backend == "vertex" else None,
            "sub_thinking_level": args.sub_thinking_level if args.backend == "vertex" else None,
            "base_url": args.base_url if args.backend == "openai" else None,
            "pricing_usd_per_million": (
                {"input": 0.75, "output": 3.75, "thoughts_billed_as": "output"}
                if args.backend == "vertex"
                else None
            ),
        },
        "runtime": {"environment": "local", "max_depth": args.max_depth, "max_iterations": args.max_iterations},
        "provider_recovery": (
            {
                "malformed_function_call_retries": args.vertex_malformed_retries,
                "malformed_function_call_initial_delay_s": args.vertex_malformed_retry_delay,
                "counts_retry_attempts_in_usage": True,
                "note": "Provider-boundary recovery only; no RLM loop, depth, or prompt protocol change.",
            }
            if args.backend == "vertex"
            else None
        ),
        "dataset": {
            "source": "oolongbench/oolong-synth",
            "split": "validation",
            "dataset_name": args.dataset_name,
            "context_len": args.context_len,
            "selection_seed": args.seed,
            "n_instances": len(tasks),
        },
        "source_revision": _git_revision(),
        "python": sys.version,
        "prompt_variant": args.prompt_variant,
    }
    _write_json(run_dir / "config.json", config)
    for _, task in tasks_to_run:
        _append_jsonl(run_dir / "dataset_manifest.jsonl", manifest_entry(task))

    _write_json(run_dir / "status.json", {"status": "running", "run_id": run_id})
    results_path = run_dir / "task_results.jsonl"
    all_results: list[dict[str, Any]] = []

    for index, task in tasks_to_run:
        task_dir = trajectory_dir / f"{index:03d}_{_safe_fragment(task.source_id)}"
        logger = RLMLogger(log_dir=str(task_dir), file_name=f"task_{index:03d}")
        record: dict[str, Any] | None = None
        for attempt in range(1, 6):
            rlm = None
            try:
                rlm = RLM(
                    **_rlm_kwargs(args),
                    environment="local",
                    max_depth=args.max_depth,
                    max_iterations=args.max_iterations,
                    custom_system_prompt=(
                        (
                            PAPER_RLM_DEPTH2_PROMPT
                            if args.max_depth > 1 and args.prompt_variant.startswith("paper")
                            else PAPER_RLM_DEPTH1_PROMPT
                            if args.max_depth == 1 and args.prompt_variant.startswith("paper")
                            else PAPER_RLM_DEPTH0_PROMPT
                            if args.max_depth == 0 and args.prompt_variant.startswith("paper")
                            else RLM_SYSTEM_PROMPT
                        )
                        + (
                            (
                                "\n\n" + GEMINI_HARDENED_DEPTH0_SUFFIX
                                if args.max_depth == 0
                                else "\n\n" + GEMINI_HARDENED_SUFFIX
                            )
                            if args.prompt_variant in ("paper_gemini", "gemini_hardened")
                            else ""
                        )
                    ),
                    orchestrator=False,
                    paper_mode=args.prompt_variant.startswith("paper"),
                    logger=logger,
                    verbose=args.verbose,
                )
                # Context remains in the REPL; root_prompt contains only the instruction and question.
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

                record = {
                    "task_id": task.source_id,
                    "status": "completed",
                    "score": score_answer(task, completion.response),
                    "answer": completion.response,
                    "gold": task.answer,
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
                if any(k in err_str.lower() for k in ("429", "resource_exhausted", "connection", "nameresolution", "oauth2", "getaddrinfo", "token", "timed out")):
                    sleep_s = min(300, 5 * (2 ** (attempt - 1)))
                    print(f"Task {index} transient error: {err_str[:80]}; retrying in {sleep_s}s (attempt {attempt}/5)...", flush=True)
                    time.sleep(sleep_s)
                    import socket
                    for _ in range(60):
                        try:
                            socket.create_connection(("oauth2.googleapis.com", 443), timeout=5).close()
                            break
                        except Exception:
                            print("Network unreachable; waiting 10s for connection to restore...", flush=True)
                            time.sleep(10)
                    continue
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
        all_results.append(record)
        _append_jsonl(results_path, record)
        write_run_index(run_dir, all_results)

    completed = [record for record in all_results if record["status"] == "completed"]
    scores = [float(record.get("score", 0.0) or 0.0) for record in all_results]
    total_subcalls = sum(record.get("trajectory", {}).get("total_subcalls", 0) for record in all_results)
    repeated_subcalls = sum(record.get("trajectory", {}).get("repeated_subcalls", 0) for record in all_results)
    metrics = {
        "run_id": run_id,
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
        {"status": "completed", "run_id": run_id, "completed_at": datetime.now(UTC).isoformat()},
    )
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Single-factor ablation runner for informed recursion.

One command runs one (benchmark, condition, model, repeat) cell and writes:

    <output-dir>/<benchmark>/<model>/<condition>/rep<k>/
        config.json        full configuration, git commit, prompt hashes
        results.jsonl      one record per task (answer, draft answer, scores,
                           routing, verification, call counts, usage, latency)
        trajectories/      per-task RLM logs (unless --no-trajectories)

Rules this runner enforces:
- Every condition uses the same prompt family, output suffix, iteration budget,
  and scorer; presets differ in the factors listed in ``conditions.py``.
- Resuming skips finished tasks whatever their score. Only exceptions are
  retried (``--max-attempts``), and the attempt count is recorded.
- A run directory refuses to mix configurations (see ``fingerprint``).
- When the verifier sends an answer back, both the draft and the final answer
  are scored, so the verifier's effect is measured within the same run.

Examples:
    python -m research.eval.run_ablation --benchmark synthetic --condition full --dry-run
    python -m research.eval.run_ablation --benchmark oolong_pairs --condition rlm_d1 \\
        --backend openai --model-name gpt-5-mini --root-reasoning medium --sub-reasoning low
    python -m research.eval.run_ablation --benchmark codeqa --condition router_eval ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.eval.benchmarks import BENCHMARKS, Benchmark, Task, get_benchmark  # noqa: E402
from research.eval.conditions import (  # noqa: E402
    PRESETS,
    Condition,
    condition_label,
    resolve_condition,
)

SCHEMA_VERSION = 1

# One output-format suffix for every backend, so prompts do not differ by provider.
_SUFFIX = (
    "Output-format constraint: respond in plain text with at most one fenced ```repl``` "
    "Python block per turn. Do not emit JSON tool calls or function-call objects. "
    "The context is already loaded in the REPL variable `context`; {tools}"
)
_SUFFIX_TOOLS = {
    0: "there are no LM functions in this REPL.",
    1: "`llm_query` is an ordinary Python function available inside the REPL.",
    2: "`llm_query` and `rlm_query` are ordinary Python functions available inside the REPL.",
}


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--benchmark", required=True, choices=sorted(BENCHMARKS))
    p.add_argument("--condition", required=True, choices=sorted(PRESETS) + ["custom"])
    p.add_argument("--depth", choices=["0", "1", "2", "routed"], help="custom condition factor")
    p.add_argument("--router", choices=["none", "llm", "rules"], help="custom condition factor")
    p.add_argument(
        "--advisory",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="custom condition factor",
    )
    p.add_argument(
        "--verifier", choices=["none", "targeted", "all"], help="custom condition factor"
    )

    m = p.add_argument_group("model")
    m.add_argument("--backend", default="openai")
    m.add_argument("--model-name", default=os.getenv("RLM_MODEL", "gpt-5-mini"))
    m.add_argument("--sub-model-name", default=None, help="sub-call model (default: --model-name)")
    m.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL"))
    m.add_argument("--api-key", default=None, help="default: provider env var")
    m.add_argument("--project-id", default=os.getenv("VERTEX_PROJECT_ID"), help="vertex only")
    m.add_argument("--location", default=os.getenv("VERTEX_LOCATION"), help="vertex only")
    m.add_argument(
        "--root-reasoning", default=None, help="reasoning effort / thinking level for the root"
    )
    m.add_argument(
        "--sub-reasoning", default=None, help="reasoning effort / thinking level for sub-calls"
    )
    m.add_argument("--sampling-seed", type=int, default=None, help="passed as sampling arg `seed`")
    m.add_argument("--price-input", type=float, default=None, help="USD per 1M input tokens")
    m.add_argument("--price-output", type=float, default=None, help="USD per 1M output tokens")

    r = p.add_argument_group("RLM")
    r.add_argument("--prompt-family", choices=["paper", "contract"], default="paper")
    r.add_argument("--suffix", choices=["hardened", "none"], default="hardened")
    r.add_argument("--orchestrator", action="store_true", help="append ORCHESTRATOR_ADDENDUM")
    r.add_argument("--max-iterations", type=int, default=30)
    r.add_argument("--execution-timeout", type=float, default=120.0, help="seconds per REPL cell")
    r.add_argument(
        "--task-timeout", type=float, default=None, help="seconds per task (RLM max_timeout)"
    )
    r.add_argument("--max-task-tokens", type=int, default=None)
    r.add_argument("--depth-policy", default=None, help='e.g. "nonmonotonic_predicate=2,none=1"')
    r.add_argument("--router-min-confidence", default="medium", choices=["low", "medium", "high"])
    r.add_argument("--router-preview-chars", type=int, default=0)
    r.add_argument(
        "--guardrail-client",
        choices=["sub", "root"],
        default="sub",
        help="which model runs the router and verifier",
    )
    r.add_argument(
        "--no-verifier-llm", action="store_true", help="verifier: deterministic stages only"
    )

    d = p.add_argument_group("benchmark data")
    d.add_argument(
        "--num-examples", type=int, default=None, help="oolong/codeqa/synthetic task count"
    )
    d.add_argument("--task-seed", type=int, default=42, help="task selection seed")
    d.add_argument("--task-ids", default=None, help="comma-separated task IDs to run")
    d.add_argument("--limit", type=int, default=None, help="run only the first N selected tasks")
    d.add_argument("--oolong-dataset", default="trec_coarse")
    d.add_argument("--context-len", type=int, default=131072)
    d.add_argument("--pairs-data", default="oolong_64k_context_0.json")
    d.add_argument("--pairs-solve-threshold", type=float, default=0.95)
    d.add_argument("--codeqa-data", default=str(REPO_ROOT / "data" / "longbench_v2" / "data.json"))
    d.add_argument("--longcot-domains", default="all")
    d.add_argument("--longcot-per-domain", type=int, default=10)
    d.add_argument(
        "--longcot-llm-fallback",
        action="store_true",
        help="allow the LongCoT verifier's LLM judge (non-deterministic)",
    )

    o = p.add_argument_group("execution")
    o.add_argument("--output-dir", default=str(REPO_ROOT / "results" / "ablation"))
    o.add_argument("--repeat", type=int, default=0, help="repeat index (separate run directory)")
    o.add_argument("--workers", type=int, default=1, help="parallel task processes")
    o.add_argument("--max-attempts", type=int, default=3, help="attempts per task on exceptions")
    o.add_argument(
        "--retry-errors", action="store_true", help="on resume, re-run tasks that errored"
    )
    o.add_argument("--no-trajectories", action="store_true")
    o.add_argument("--dry-run", action="store_true", help="offline scripted LM; no API calls")
    return p


def resolve_num_examples(args: argparse.Namespace) -> None:
    if args.num_examples is None:
        args.num_examples = {"oolong": 50, "codeqa": 50, "synthetic": 8}.get(args.benchmark)


def model_slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "model"


def run_dir(args: argparse.Namespace, condition: Condition) -> Path:
    model = "dry-run" if args.dry_run else model_slug(args.model_name)
    return (
        Path(args.output_dir)
        / args.benchmark
        / model
        / condition_label(condition)
        / f"rep{args.repeat}"
    )


def _backend_kwargs(args: argparse.Namespace, role: str) -> dict[str, Any]:
    model = args.model_name if role == "root" else (args.sub_model_name or args.model_name)
    reasoning = args.root_reasoning if role == "root" else args.sub_reasoning
    kwargs: dict[str, Any] = {"model_name": model}
    sampling: dict[str, Any] = {}
    if args.sampling_seed is not None:
        sampling["seed"] = args.sampling_seed
    if args.backend == "vertex":
        kwargs["project_id"] = args.project_id
        if args.location:
            kwargs["location"] = args.location
        if reasoning:
            kwargs["thinking_level"] = reasoning
        if args.api_key:
            kwargs["api_key"] = args.api_key
    else:
        if args.api_key:
            kwargs["api_key"] = args.api_key
        if args.base_url and args.backend in ("openai", "vllm", "openrouter", "vercel"):
            kwargs["base_url"] = args.base_url
        if reasoning:
            sampling["reasoning_effort"] = reasoning
    if sampling:
        kwargs["sampling_args"] = sampling
    return kwargs


def system_prompts(args: argparse.Namespace) -> dict[int, str]:
    from rlm.utils import prompts as P

    family = {
        "paper": {
            0: P.PAPER_RLM_DEPTH0_PROMPT,
            1: P.PAPER_RLM_DEPTH1_PROMPT,
            2: P.PAPER_RLM_DEPTH2_PROMPT,
        },
        "contract": {
            0: P.CONTRACT_RLM_DEPTH0_PROMPT,
            1: P.CONTRACT_RLM_DEPTH1_PROMPT,
            2: P.CONTRACT_RLM_DEPTH2_PROMPT,
        },
    }[args.prompt_family]
    out = {}
    for depth, text in family.items():
        if args.suffix == "hardened":
            # Escape braces: build_rlm_system_prompt calls str.format on the prompt.
            suffix = (
                _SUFFIX.format(tools=_SUFFIX_TOOLS[depth]).replace("{", "{{").replace("}", "}}")
            )
            text = f"{text}\n\n{suffix}"
        out[depth] = text
    return out


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _git_info() -> dict[str, Any]:
    def run(*cmd: str) -> str:
        try:
            return subprocess.run(
                cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=10
            ).stdout.strip()
        except Exception:
            return ""

    return {
        "commit": run("git", "rev-parse", "HEAD") or None,
        "dirty": bool(run("git", "status", "--porcelain")),
    }


def build_config(
    args: argparse.Namespace, condition: Condition, benchmark: Benchmark
) -> dict[str, Any]:
    prompts = system_prompts(args)
    return {
        "schema_version": SCHEMA_VERSION,
        "benchmark": args.benchmark,
        "benchmark_config": benchmark.describe(args),
        "condition": condition.to_dict(),
        "model": {
            "backend": "dry-run" if args.dry_run else args.backend,
            "root": args.model_name,
            "sub": args.sub_model_name or args.model_name,
            "root_reasoning": args.root_reasoning,
            "sub_reasoning": args.sub_reasoning,
            "sampling_seed": args.sampling_seed,
            "base_url": args.base_url,
        },
        "rlm": {
            "prompt_family": args.prompt_family,
            "suffix": args.suffix,
            "orchestrator": args.orchestrator,
            "paper_mode": True,
            "max_iterations": args.max_iterations,
            "execution_timeout": args.execution_timeout,
            "task_timeout": args.task_timeout,
            "max_task_tokens": args.max_task_tokens,
            "prompt_sha256": {str(d): _sha(t) for d, t in prompts.items()},
        },
        "router": {
            "depth_policy": args.depth_policy,
            "min_confidence": args.router_min_confidence,
            "preview_chars": args.router_preview_chars,
            "client": args.guardrail_client,
        },
        "verifier": {"llm_check": not args.no_verifier_llm, "client": args.guardrail_client},
        "repeat": args.repeat,
        "max_attempts": args.max_attempts,
    }


def fingerprint(config: dict[str, Any]) -> str:
    """Hash of everything that changes results (not provenance like git or time)."""
    keys = (
        "schema_version",
        "benchmark",
        "benchmark_config",
        "condition",
        "model",
        "rlm",
        "router",
        "verifier",
        "repeat",
    )
    return _sha(json.dumps({k: config.get(k) for k in keys}, sort_keys=True, default=str))


# ---------------------------------------------------------------------------
# Running one task
# ---------------------------------------------------------------------------


def make_router(args: argparse.Namespace, condition: Condition):
    from rlm.guardrails import QueryRouter

    if condition.router == "none":
        return None
    return QueryRouter(
        mode=condition.router,
        depth_policy=args.depth_policy,
        min_confidence=args.router_min_confidence,
        apply_depth=condition.depth == "routed",
        apply_advisory=condition.advisory,
        preview_chars=args.router_preview_chars,
        client=args.guardrail_client,
    )


def make_verifier(args: argparse.Namespace, condition: Condition):
    from rlm.guardrails import TargetedVerifier

    if condition.verifier == "none":
        return None
    categories = (
        "all"
        if condition.verifier == "all"
        else ("nonmonotonic_predicate", "format_completeness", "evidence_grounded")
    )
    return TargetedVerifier(
        categories=categories, llm_check=not args.no_verifier_llm, client=args.guardrail_client
    )


def _usage_dict(usage: Any, args: argparse.Namespace) -> dict[str, Any]:
    if usage is None:
        return {}
    by_model = {m: s.to_dict() for m, s in usage.model_usage_summaries.items()}
    out = {
        "input_tokens": usage.total_input_tokens,
        "output_tokens": usage.total_output_tokens,
        "calls": usage.total_calls,
        "cost_usd_reported": usage.total_cost,
        "by_model": by_model,
    }
    if args.price_input is not None and args.price_output is not None:
        out["cost_usd_estimated"] = (
            usage.total_input_tokens * args.price_input
            + usage.total_output_tokens * args.price_output
        ) / 1e6
    return out


def _run_rlm(
    args, condition, benchmark: Benchmark, task: Task, traj_dir: Path | None
) -> dict[str, Any]:
    from rlm import RLM
    from rlm.logger import RLMLogger

    prompts = system_prompts(args)
    fixed_depth = condition.depth if condition.depth != "routed" else 1
    logger = RLMLogger(log_dir=str(traj_dir), file_name=task.task_id) if traj_dir else None
    rlm = RLM(
        backend=args.backend,
        backend_kwargs=_backend_kwargs(args, "root"),
        other_backends=[args.backend],
        other_backend_kwargs=[_backend_kwargs(args, "sub")],
        environment="local",
        environment_kwargs={"execution_timeout": args.execution_timeout},
        max_depth=fixed_depth,
        max_iterations=args.max_iterations,
        max_timeout=args.task_timeout,
        max_tokens=args.max_task_tokens,
        custom_system_prompt=prompts[fixed_depth],
        system_prompt_by_depth=prompts,
        orchestrator=args.orchestrator,
        paper_mode=True,
        router=make_router(args, condition),
        verifier=make_verifier(args, condition),
        logger=logger,
        verbose=False,
    )
    result = rlm.completion(task.context, root_prompt=task.question)
    answer = result.response or ""
    final = benchmark.score(task, answer)
    verification = result.verification
    draft_answer = verification.get("draft_answer") if verification else None
    if verification and verification.get("bounced"):
        draft = benchmark.score(task, draft_answer)
    else:
        draft = final  # the first submission was accepted unchanged
    return {
        "answer": answer,
        "draft_answer": draft_answer if verification and verification.get("bounced") else None,
        "score": final.score,
        "solved": final.solved,
        "score_details": final.details,
        "draft_score": draft.score,
        "draft_solved": draft.solved,
        "routing": result.routing,
        "verification": verification,
        "depth_used": result.max_depth_used,
        "call_counts": result.call_counts,
        "iterations": result.iterations,
        "usage": _usage_dict(result.usage_summary, args),
    }


def _run_base_llm(args, benchmark: Benchmark, task: Task) -> dict[str, Any]:
    from rlm.clients import get_client

    client = get_client(args.backend, _backend_kwargs(args, "root"))
    answer = client.completion(benchmark.base_llm_prompt(task)) or ""
    final = benchmark.score(task, answer)
    return {
        "answer": answer,
        "score": final.score,
        "solved": final.solved,
        "score_details": final.details,
        "draft_score": final.score,
        "draft_solved": final.solved,
        "depth_used": None,
        "usage": _usage_dict(client.get_usage_summary(), args),
    }


def _run_router_eval(args, condition, task: Task) -> dict[str, Any]:
    from rlm.clients import get_client

    router = make_router(args, condition)
    client = get_client(
        args.backend, _backend_kwargs(args, "sub" if args.guardrail_client == "sub" else "root")
    )
    decision = router.route(task.question, task.context, completion_fn=client.completion)
    return {"routing": decision.to_dict(), "usage": _usage_dict(client.get_usage_summary(), args)}


def run_task(
    args: argparse.Namespace, condition: Condition, benchmark: Benchmark, task: Task, out_dir: Path
) -> dict[str, Any]:
    """Run one task with retries on exceptions. Never retries because of a low score."""
    from rlm.utils.exceptions import TimeoutExceededError, TokenLimitExceededError

    traj_dir = None if args.no_trajectories or condition.kind != "rlm" else out_dir / "trajectories"
    base = {"task_id": task.task_id, "meta": task.meta, "status": "ok", "error": None, "errors": []}
    start = time.perf_counter()
    for attempt in range(1, args.max_attempts + 1):
        try:
            if condition.kind == "base_llm":
                body = _run_base_llm(args, benchmark, task)
            elif condition.kind == "router_eval":
                body = _run_router_eval(args, condition, task)
            else:
                body = _run_rlm(args, condition, benchmark, task, traj_dir)
            return {**base, **body, "attempts": attempt, "latency_s": time.perf_counter() - start}
        except (TimeoutExceededError, TokenLimitExceededError) as exc:
            # Budget limits are deterministic: record, score 0, do not retry.
            status = "timeout" if isinstance(exc, TimeoutExceededError) else "token_limit"
            return {
                **base,
                "status": status,
                "error": str(exc),
                "score": 0.0,
                "solved": False,
                "draft_score": 0.0,
                "draft_solved": False,
                "answer": None,
                "attempts": attempt,
                "latency_s": time.perf_counter() - start,
            }
        except Exception as exc:
            base["errors"].append(f"attempt {attempt}: {type(exc).__name__}: {exc}")
            if attempt < args.max_attempts:
                time.sleep(min(60, 5 * 2 ** (attempt - 1)) if not args.dry_run else 0)
                continue
            return {
                **base,
                "status": "error",
                "error": "".join(traceback.format_exception_only(exc)).strip(),
                "score": 0.0,
                "solved": False,
                "draft_score": 0.0,
                "draft_solved": False,
                "answer": None,
                "attempts": attempt,
                "latency_s": time.perf_counter() - start,
            }
    raise AssertionError("unreachable")


# ---------------------------------------------------------------------------
# Worker processes
# ---------------------------------------------------------------------------

_WORKER: dict[str, Any] = {}


def _worker_init(args_dict: dict[str, Any], condition_dict: dict[str, Any]) -> None:
    args = argparse.Namespace(**args_dict)
    if args.dry_run:
        from research.eval.fake_lm import install_dry_run

        install_dry_run()
    benchmark = get_benchmark(args.benchmark)
    tasks = {t.task_id: t for t in benchmark.load(args)}
    _WORKER.update(
        args=args, condition=Condition(**condition_dict), benchmark=benchmark, tasks=tasks
    )


def _worker_run(task_id: str, out_dir: str) -> dict[str, Any]:
    w = _WORKER
    return run_task(w["args"], w["condition"], w["benchmark"], w["tasks"][task_id], Path(out_dir))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def select_tasks(args: argparse.Namespace, tasks: list[Task]) -> list[Task]:
    if args.task_ids:
        wanted = [t.strip() for t in args.task_ids.split(",") if t.strip()]
        by_id = {t.task_id: t for t in tasks}
        missing = [t for t in wanted if t not in by_id]
        if missing:
            raise SystemExit(
                f"unknown task ids: {missing[:5]} (first ids: {[t.task_id for t in tasks[:5]]})"
            )
        tasks = [by_id[t] for t in wanted]
    if args.limit is not None:
        tasks = tasks[: args.limit]
    return tasks


def load_done(results_path: Path, retry_errors: bool) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not results_path.exists():
        return done
    for line in results_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if retry_errors and rec.get("status") == "error":
            done.pop(rec["task_id"], None)
            continue
        done[rec["task_id"]] = rec
    return done


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    resolve_num_examples(args)
    condition = resolve_condition(
        args.condition, args.depth, args.router, args.advisory, args.verifier
    )
    if args.dry_run:
        from research.eval.fake_lm import install_dry_run

        install_dry_run()

    benchmark = get_benchmark(args.benchmark)
    tasks = select_tasks(args, benchmark.load(args))
    out_dir = run_dir(args, condition)
    out_dir.mkdir(parents=True, exist_ok=True)

    config = build_config(args, condition, benchmark)
    config["fingerprint"] = fingerprint(config)
    config_path = out_dir / "config.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if previous.get("fingerprint") != config["fingerprint"]:
            raise SystemExit(
                f"{out_dir} holds results from a different configuration "
                f"(fingerprint {previous.get('fingerprint')} != {config['fingerprint']}). "
                "Use another --output-dir or --repeat."
            )
        config["created_at"] = previous.get("created_at")
    config.setdefault("created_at", datetime.now(UTC).isoformat())
    config["updated_at"] = datetime.now(UTC).isoformat()
    config["git"] = _git_info()
    config["python"] = platform.python_version()
    config["task_ids"] = [t.task_id for t in tasks]
    config_path.write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")

    results_path = out_dir / "results.jsonl"
    done = load_done(results_path, args.retry_errors)
    pending = [t for t in tasks if t.task_id not in done]
    print(
        f"[{args.benchmark} / {condition_label(condition)}] {len(tasks)} tasks, "
        f"{len(tasks) - len(pending)} done, {len(pending)} to run -> {out_dir}"
    )

    def write(record: dict[str, Any]) -> None:
        record = {
            "benchmark": args.benchmark,
            "condition": condition_label(condition),
            "repeat": args.repeat,
            "fingerprint": config["fingerprint"],
            **record,
        }
        with open(results_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")
        score = record.get("score")
        extra = f" score={score:.3f}" if isinstance(score, (int, float)) else ""
        route = (record.get("routing") or {}).get("effective_category")
        extra += f" route={route}" if route else ""
        if (record.get("verification") or {}).get("bounced"):
            extra += f" verifier: draft={record.get('draft_score', 0):.3f}"
        print(f"  {record['task_id']}: {record['status']}{extra}")

    if args.workers <= 1 or len(pending) <= 1:
        for task in pending:
            write(run_task(args, condition, benchmark, task, out_dir))
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_worker_init,
            initargs=(vars(args), condition.to_dict()),
        ) as pool:
            futures = {
                pool.submit(_worker_run, t.task_id, str(out_dir)): t.task_id for t in pending
            }
            for future in as_completed(futures):
                try:
                    write(future.result())
                except Exception as exc:  # worker crashed outside run_task
                    write(
                        {
                            "task_id": futures[future],
                            "status": "error",
                            "error": repr(exc),
                            "score": 0.0,
                            "solved": False,
                            "draft_score": 0.0,
                            "draft_solved": False,
                        }
                    )

    final = load_done(results_path, retry_errors=False)
    records = [final[t.task_id] for t in tasks if t.task_id in final]
    scored = [r["score"] for r in records if isinstance(r.get("score"), (int, float))]
    errors = sum(1 for r in records if r.get("status") != "ok")
    if scored:
        print(
            f"mean score {sum(scored) / len(scored):.4f} over {len(scored)} tasks ({errors} not ok)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

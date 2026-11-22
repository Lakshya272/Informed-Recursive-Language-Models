#!/usr/bin/env python3
"""Cost Watchdog and Safety Abort Sentinel.

Monitors cumulative API cost across all active evaluation tasks.
Enforces strict budget limit: kills all python runners if incremental spend exceeds $200.00 from launch.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = REPO_ROOT / "results"
CHECK_INTERVAL_SECONDS = 10

# Pricing for Gemini 3.8 Flash on Vertex AI
PRICE_INPUT_UNDER_128K = 0.075 / 1_000_000
PRICE_INPUT_OVER_128K = 0.150 / 1_000_000
PRICE_OUTPUT = 0.600 / 1_000_000

# User Budget Limit
MAX_INCREMENTAL_BUDGET_USD = 200.0
STARTING_BASELINE_SPEND_USD = 36.4218


def calculate_cost(input_tokens: int, output_tokens: int, thought_tokens: int = 0) -> float:
    inp_price = PRICE_INPUT_OVER_128K if input_tokens > 128_000 else PRICE_INPUT_UNDER_128K
    return (input_tokens * inp_price) + ((output_tokens + thought_tokens) * PRICE_OUTPUT)


def scan_cumulative_cost() -> tuple[float, dict[str, float]]:
    """Scan all task_results.jsonl, paired_eval_results.jsonl, and calls.jsonl."""
    costs_per_run: dict[str, float] = {}
    if not RESULTS_DIR.exists():
        return 0.0, costs_per_run

    seen_files = set()
    for results_file in RESULTS_DIR.glob("**/*results*.jsonl"):
        resolved = results_file.resolve()
        if resolved in seen_files:
            continue
        seen_files.add(resolved)

        try:
            rel_name = str(resolved.relative_to(RESULTS_DIR.resolve()).parent)
        except Exception:
            rel_name = str(results_file.parent.name)

        run_cost = 0.0
        try:
            with open(results_file, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                        if record.get("total_cost_usd") is not None:
                            run_cost += float(record["total_cost_usd"])
                        elif "reported_usage" in record:
                            u = record["reported_usage"]
                            run_cost += calculate_cost(
                                u.get("total_input_tokens", 0),
                                u.get("total_output_tokens", 0),
                                u.get("total_thought_tokens", 0),
                            )
                        elif "treatment" in record and "extra_metadata" in record["treatment"]:
                            u = record["treatment"].get("usage", {})
                            run_cost += calculate_cost(
                                u.get("total_input_tokens", 0),
                                u.get("total_output_tokens", 0),
                                u.get("total_thought_tokens", 0),
                            )
                    except Exception:
                        pass
        except Exception:
            pass
        if run_cost > 0:
            costs_per_run[rel_name] = run_cost

    total = sum(costs_per_run.values())
    return total, costs_per_run


def abort_all_runs(total_spent: float, incremental_spent: float, breakdown: dict[str, float]) -> None:
    print("\n" + "!" * 90)
    print(f"CRITICAL SAFETY ABORT TRIGGERED: Incremental spend (${incremental_spent:.4f}) reached $200.00 budget limit!")
    print(f"Total Cumulative Spend: ${total_spent:.4f}")
    print("!" * 90)

    abort_payload = {
        "aborted_at": datetime.now(timezone.utc).isoformat(),
        "total_spent_usd": total_spent,
        "incremental_spent_usd": incremental_spent,
        "max_budget_limit_usd": MAX_INCREMENTAL_BUDGET_USD,
        "run_breakdown": breakdown,
    }
    abort_file = RESULTS_DIR / "ABORT_BUDGET_EXCEEDED.json"
    with open(abort_file, "w", encoding="utf-8") as f:
        json.dump(abort_payload, f, indent=2)

    if sys.platform == "win32":
        try:
            subprocess.run(["taskkill", "/F", "/IM", "python.exe"], capture_output=True)
        except Exception as e:
            print(f"Error terminating processes: {e}")

    sys.exit(1)


def main() -> None:
    start_total, _ = scan_cumulative_cost()
    baseline_spend = max(start_total, STARTING_BASELINE_SPEND_USD)
    status_file = RESULTS_DIR / "cost_watchdog_status.json"

    print("=" * 90)
    print("SAFETY WATCHDOG ACTIVE: $200.00 STRICT HARD CAP")
    print(f"Baseline Spend: ${baseline_spend:.4f} USD")
    print(f"Max Incremental Spend Allowed: ${MAX_INCREMENTAL_BUDGET_USD:.2f} USD")
    print(f"Absolute Spend Threshold: ${baseline_spend + MAX_INCREMENTAL_BUDGET_USD:.4f} USD")
    print(f"Check Interval: {CHECK_INTERVAL_SECONDS}s")
    print("=" * 90)

    while True:
        try:
            total, breakdown = scan_cumulative_cost()
            incremental = max(0.0, total - baseline_spend)
            remaining = max(0.0, MAX_INCREMENTAL_BUDGET_USD - incremental)

            status = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "baseline_spend_usd": baseline_spend,
                "total_cumulative_cost_usd": total,
                "incremental_cost_usd": incremental,
                "budget_limit_usd": MAX_INCREMENTAL_BUDGET_USD,
                "remaining_budget_usd": remaining,
                "percentage_of_budget_used": (incremental / MAX_INCREMENTAL_BUDGET_USD) * 100.0,
                "runs": breakdown,
            }
            with open(status_file, "w", encoding="utf-8") as f:
                json.dump(status, f, indent=2)

            if incremental >= MAX_INCREMENTAL_BUDGET_USD:
                abort_all_runs(total, incremental, breakdown)

        except Exception as e:
            print(f"Watchdog error: {e}")

        time.sleep(CHECK_INTERVAL_SECONDS)


if __name__ == "__main__":
    main()

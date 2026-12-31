#!/usr/bin/env python3
"""Paired analysis of ablation runs written by ``run_ablation.py``.

    python -m research.eval.analyze_ablation results/ablation --reference rlm_d1 --out report.md

For every (benchmark, model) it reports, per condition:
- mean score with a 95% bootstrap CI, solve rate, non-ok tasks, cost, latency;
- the paired difference against ``--reference`` on shared tasks: mean
  difference with a paired-bootstrap 95% CI, wins/ties/losses, and an exact
  two-sided sign test;
- recursion actually used (share of tasks with at least one rlm_query);
- routing: category and depth distribution, fallback rate, and accuracy
  against ``--expected-category`` if given;
- verification within the run: how often it sent an answer back, and for
  those tasks the draft -> final contingency (recovered / regressed /
  preserved / still wrong) and the mean score change.

Repeats of the same condition are averaged per task before comparison. For
each task the last record wins, matching the runner's resume rule. Tasks that
ended in an error count as 0 unless ``--exclude-errors`` is given; the "not ok"
column always shows them.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def bootstrap_ci(
    values: list[float], n_boot: int = 10000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float]:
    if not values:
        return (math.nan, math.nan)
    if len(values) == 1:
        return (values[0], values[0])
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = means[int((alpha / 2) * n_boot)]
    hi = means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return (lo, hi)


def sign_test(wins: int, losses: int) -> float:
    """Exact two-sided binomial sign test on non-tied pairs."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_runs(root: Path, exclude_errors: bool = False) -> list[dict[str, Any]]:
    """Load every run under ``root``. ``exclude_errors`` drops records with status
    ``error`` (exceptions after all retries); timeouts and token limits are kept."""
    runs = []
    for config_path in sorted(root.rglob("config.json")):
        results_path = config_path.parent / "results.jsonl"
        if not results_path.exists():
            continue
        config = json.loads(config_path.read_text(encoding="utf-8"))
        latest: dict[str, dict[str, Any]] = {}
        for line in results_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                latest[rec["task_id"]] = rec
        if exclude_errors:
            latest = {k: v for k, v in latest.items() if v.get("status") != "error"}
        runs.append({"dir": config_path.parent, "config": config, "records": latest})
    return runs


def group_runs(runs: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, list[dict]]]:
    """(benchmark, model) -> condition label -> list of runs (repeats)."""
    groups: dict[tuple[str, str], dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for run in runs:
        cfg = run["config"]
        label = run["dir"].parent.name  # directory name encodes the condition label
        model = f"{cfg['model']['backend']}:{cfg['model']['root']}"
        groups[(cfg["benchmark"], model)][label].append(run)
    return groups


def per_task(runs: list[dict[str, Any]], field: str) -> dict[str, float]:
    """Average ``field`` per task over repeats (records without a number are skipped)."""
    acc: dict[str, list[float]] = defaultdict(list)
    for run in runs:
        for task_id, rec in run["records"].items():
            value = rec.get(field)
            if isinstance(value, bool):
                value = float(value)
            if isinstance(value, (int, float)):
                acc[task_id].append(float(value))
    return {t: sum(v) / len(v) for t, v in acc.items()}


def _cost(rec: dict[str, Any]) -> float | None:
    usage = rec.get("usage") or {}
    for key in ("cost_usd_reported", "cost_usd_estimated"):
        if isinstance(usage.get(key), (int, float)):
            return float(usage[key])
    return None


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------


def summarize_condition(runs: list[dict[str, Any]], n_boot: int) -> dict[str, Any]:
    records = [rec for run in runs for rec in run["records"].values()]
    scores = per_task(runs, "score")
    solved = per_task(runs, "solved")
    values = list(scores.values())
    lo, hi = bootstrap_ci(values, n_boot)
    costs = [c for c in (_cost(r) for r in records) if c is not None]
    latencies = [r["latency_s"] for r in records if isinstance(r.get("latency_s"), (int, float))]
    statuses = Counter(r.get("status", "ok") for r in records)
    rlm_records = [r for r in records if r.get("call_counts") is not None]
    recursed = sum(1 for r in rlm_records if (r["call_counts"] or {}).get("rlm_query", 0) > 0)
    return {
        "repeats": len(runs),
        "n_tasks": len(scores),
        "mean": sum(values) / len(values) if values else math.nan,
        "ci": (lo, hi),
        "solve_rate": sum(solved.values()) / len(solved) if solved else math.nan,
        "not_ok": {k: v for k, v in statuses.items() if k != "ok"},
        "mean_cost": sum(costs) / len(costs) if costs else None,
        "mean_latency": sum(latencies) / len(latencies) if latencies else None,
        "recursion_share": (recursed / len(rlm_records)) if rlm_records else None,
        "depths": Counter(r.get("depth_used") for r in rlm_records),
    }


def paired(cond_runs: list[dict], ref_runs: list[dict], n_boot: int) -> dict[str, Any]:
    a, b = per_task(cond_runs, "score"), per_task(ref_runs, "score")
    shared = sorted(set(a) & set(b))
    diffs = [a[t] - b[t] for t in shared]
    wins = sum(1 for d in diffs if d > 1e-12)
    losses = sum(1 for d in diffs if d < -1e-12)
    lo, hi = bootstrap_ci(diffs, n_boot)
    return {
        "n": len(shared),
        "diff": sum(diffs) / len(diffs) if diffs else math.nan,
        "ci": (lo, hi),
        "wins": wins,
        "ties": len(diffs) - wins - losses,
        "losses": losses,
        "p_sign": sign_test(wins, losses),
    }


def routing_summary(runs: list[dict], expected: str | None) -> dict[str, Any] | None:
    decisions = [
        rec["routing"] for run in runs for rec in run["records"].values() if rec.get("routing")
    ]
    if not decisions:
        return None
    out = {
        "n": len(decisions),
        "categories": Counter(d["effective_category"] for d in decisions),
        "depths": Counter(d["depth"] for d in decisions),
        "sources": Counter(d["source"] for d in decisions),
    }
    if expected:
        out["accuracy"] = sum(d["effective_category"] == expected for d in decisions) / len(
            decisions
        )
    return out


def verification_summary(runs: list[dict], n_boot: int) -> dict[str, Any] | None:
    records = [rec for run in runs for rec in run["records"].values() if rec.get("verification")]
    if not records:
        return None
    bounced = [r for r in records if r["verification"].get("bounced")]
    stages = Counter(r["verification"].get("stage") for r in bounced)
    verdicts = Counter(r["verification"].get("verdict") for r in records)
    table = Counter()
    deltas = []
    for r in bounced:
        d, f = bool(r.get("draft_solved")), bool(r.get("solved"))
        table[
            ("recovered" if f else "still_wrong") if not d else ("preserved" if f else "regressed")
        ] += 1
        if isinstance(r.get("score"), (int, float)) and isinstance(
            r.get("draft_score"), (int, float)
        ):
            deltas.append(r["score"] - r["draft_score"])
    changed = sum(1 for r in bounced if r["verification"].get("answer_changed"))
    return {
        "verified": len(records),
        "bounced": len(bounced),
        "changed": changed,
        "stages": stages,
        "verdicts": verdicts,
        "contingency": table,
        "mean_delta": sum(deltas) / len(deltas) if deltas else None,
        "delta_ci": bootstrap_ci(deltas, n_boot) if deltas else None,
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _f(x: Any, digits: int = 3) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    return f"{x:.{digits}f}"


def build_report(
    root: Path, reference: str, expected: dict[str, str], n_boot: int, exclude_errors: bool = False
) -> tuple[str, dict]:
    groups = group_runs(load_runs(root, exclude_errors))
    lines: list[str] = [f"# Ablation report ({root})", ""]
    payload: dict[str, Any] = {}
    for (benchmark, model), conditions in sorted(groups.items()):
        lines += [f"## {benchmark} — {model}", ""]
        ref_runs = conditions.get(reference)
        lines += [
            f"| condition | tasks | reps | mean [95% CI] | solved | not ok | Δ vs {reference} [95% CI] | W/T/L | sign p | depth used | rlm_query share | cost/task | latency/task |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        bench_payload: dict[str, Any] = {}
        for label in sorted(conditions):
            runs = conditions[label]
            s = summarize_condition(runs, n_boot)
            row = {"summary": s}
            row["routing"] = routing_summary(runs, expected.get(benchmark))
            row["verification"] = verification_summary(runs, n_boot)
            bench_payload[label] = row
            if not s["n_tasks"]:
                continue  # e.g. router_eval: routing only, no scores
            delta = "-"
            wtl = "-"
            p = "-"
            if ref_runs is not None and label != reference and s["n_tasks"]:
                cmp = paired(runs, ref_runs, n_boot)
                row["paired"] = cmp
                if cmp["n"]:
                    delta = f"{cmp['diff']:+.3f} [{cmp['ci'][0]:+.3f}, {cmp['ci'][1]:+.3f}] (n={cmp['n']})"
                    wtl = f"{cmp['wins']}/{cmp['ties']}/{cmp['losses']}"
                    p = _f(cmp["p_sign"])
            not_ok = ", ".join(f"{k}:{v}" for k, v in s["not_ok"].items()) or "0"
            depths = (
                ", ".join(
                    f"d{k}:{v}"
                    for k, v in sorted(s["depths"].items(), key=lambda kv: str(kv[0]))
                    if k is not None
                )
                or "-"
            )
            lines.append(
                f"| {label} | {s['n_tasks']} | {s['repeats']} | {_f(s['mean'])} [{_f(s['ci'][0])}, {_f(s['ci'][1])}] "
                f"| {_f(s['solve_rate'])} | {not_ok} | {delta} | {wtl} | {p} | {depths} | {_f(s['recursion_share'], 2)} "
                f"| {_f(s['mean_cost'], 4)} | {_f(s['mean_latency'], 1)} |"
            )
        lines.append("")

        routed = {k: v["routing"] for k, v in bench_payload.items() if v["routing"]}
        if routed:
            lines += [
                "**Routing** (policy depth is what the route maps to; conditions with a fixed depth record it without applying it)",
                "",
                "| condition | n | categories | policy depth | sources | accuracy |",
                "|---|---|---|---|---|---|",
            ]
            for label, r in routed.items():
                lines.append(
                    f"| {label} | {r['n']} | {dict(r['categories'])} | {dict(r['depths'])} | {dict(r['sources'])} "
                    f"| {_f(r.get('accuracy'))} |"
                )
            lines.append("")

        verified = {k: v["verification"] for k, v in bench_payload.items() if v["verification"]}
        if verified:
            lines += [
                "**Verification (draft vs final, same run)**",
                "",
                "| condition | verified | sent back | answer changed | recovered | regressed | preserved | still wrong | mean Δ score [95% CI] | stages |",
                "|---|---|---|---|---|---|---|---|---|---|",
            ]
            for label, v in verified.items():
                c = v["contingency"]
                ci = v["delta_ci"]
                delta = f"{_f(v['mean_delta'])} [{_f(ci[0])}, {_f(ci[1])}]" if ci else "-"
                lines.append(
                    f"| {label} | {v['verified']} | {v['bounced']} | {v['changed']} | {c.get('recovered', 0)} "
                    f"| {c.get('regressed', 0)} | {c.get('preserved', 0)} | {c.get('still_wrong', 0)} | {delta} "
                    f"| {dict(v['stages'])} |"
                )
            lines.append("")
        payload[f"{benchmark}|{model}"] = bench_payload
    if not groups:
        lines.append("No runs found.")
    return "\n".join(lines), payload


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("root", type=Path)
    p.add_argument("--reference", default="rlm_d1")
    p.add_argument(
        "--expected-category",
        action="append",
        default=[],
        help="benchmark=category, e.g. oolong_pairs=nonmonotonic_predicate (repeatable)",
    )
    p.add_argument("--bootstrap", type=int, default=10000)
    p.add_argument(
        "--exclude-errors",
        action="store_true",
        help="drop tasks whose status is 'error' (by default they count as score 0)",
    )
    p.add_argument("--out", type=Path, default=None, help="write the markdown report here")
    p.add_argument("--json", type=Path, default=None, help="write the raw summary here")
    args = p.parse_args(argv)
    expected = dict(item.split("=", 1) for item in args.expected_category)
    report, payload = build_report(
        args.root, args.reference, expected, args.bootstrap, args.exclude_errors
    )
    print(report)
    if args.out:
        args.out.write_text(report + "\n", encoding="utf-8")
    if args.json:
        args.json.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

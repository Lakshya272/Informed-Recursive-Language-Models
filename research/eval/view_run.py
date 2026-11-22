"""Open or print a saved RLM run in a readable TUI / browser.

Examples:
  python -m research.eval.view_run results/vertex_gemini_baseline/<run_id>
  python -m research.eval.view_run results/... --task 17000206
  python -m research.eval.view_run results/... --no-browser
"""

from __future__ import annotations

import argparse
import json
import webbrowser
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table

from research.eval.readable import write_run_index, write_task_readable


def _latest_run(root: Path) -> Path | None:
    if not root.exists():
        return None
    runs = [p for p in root.iterdir() if p.is_dir()]
    if not runs:
        return None
    return max(runs, key=lambda p: p.stat().st_mtime)


def _load_results(run_dir: Path) -> list[dict]:
    path = run_dir / "task_results.jsonl"
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run_dir",
        nargs="?",
        type=Path,
        help="Run directory (contains config.json). Defaults to newest under results/.",
    )
    parser.add_argument("--task", help="Task id to print in the terminal")
    parser.add_argument("--no-browser", action="store_true", help="Do not open index.html")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    console = Console()
    run_dir = args.run_dir
    if run_dir is None:
        for candidate in (Path("results/vertex_gemini_baseline"), Path("results/paper_aligned_baseline")):
            found = _latest_run(candidate)
            if found:
                run_dir = found
                break
    if run_dir is None or not run_dir.exists():
        raise SystemExit("No run directory found. Pass the results/<run_id> path.")

    records = _load_results(run_dir)
    traj_root = run_dir / "trajectories"
    if traj_root.exists():
        for rec in records:
            for child in traj_root.iterdir():
                if child.is_dir() and str(rec.get("task_id")) in child.name:
                    raw = rec.get("trajectory_log")
                    write_task_readable(child, record=rec, raw_log_path=raw)
                    break
    index = write_run_index(run_dir, records)

    table = Table(title=str(run_dir))
    table.add_column("Task")
    table.add_column("Status")
    table.add_column("Score")
    table.add_column("Cost")
    table.add_column("In")
    table.add_column("Out")
    for rec in records:
        table.add_row(
            str(rec.get("task_id")),
            str(rec.get("status")),
            str(rec.get("score")),
            "n/a" if rec.get("total_cost_usd") is None else f"{rec.get('total_cost_usd'):.6f}",
            str(rec.get("total_input_tokens")),
            str(rec.get("total_output_tokens")),
        )
    console.print(table)
    console.print(f"HTML index: {index}")

    if args.task:
        for rec in records:
            if str(rec.get("task_id")) == str(args.task):
                for child in traj_root.iterdir() if traj_root.exists() else []:
                    md = child / "trajectory.md"
                    if child.is_dir() and str(args.task) in child.name and md.exists():
                        console.print(Markdown(md.read_text(encoding="utf-8")))
                        break
                break

    if not args.no_browser:
        webbrowser.open(index.resolve().as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

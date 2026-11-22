"""Turn raw RLM JSONL trajectories into a readable record you can open later."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from research.eval.trajectory import write_event_log


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _truncate(text: Any, limit: int = 4000) -> str:
    value = "" if text is None else str(text)
    if len(value) <= limit:
        return value
    return value[:limit] + f"\n… [{len(value) - limit} more characters]"


def _thoughts_source(payload: dict[str, Any]) -> str:
    usage = payload.get("reported_usage") or {}
    if usage.get("thoughts_source"):
        return str(usage["thoughts_source"])
    summaries = usage.get("model_usage_summaries") or {}
    for item in summaries.values():
        if isinstance(item, dict) and item.get("thoughts_source"):
            return str(item["thoughts_source"])
    return "n/a"


def _usd(value: Any) -> str:
    if value is None:
        return "n/a"
    try:
        return f"${float(value):.6f}"
    except (TypeError, ValueError):
        return "n/a"


def write_task_readable(
    task_dir: Path,
    *,
    record: dict[str, Any],
    raw_log_path: str | None,
) -> Path:
    """Write trajectory.md + trajectory.html for one task directory."""
    raw_path = Path(raw_log_path) if raw_log_path else None
    iterations: list[dict[str, Any]] = []
    metadata: dict[str, Any] = {}
    if raw_path and raw_path.exists():
        for row in _load_jsonl(raw_path):
            if row.get("type") == "metadata":
                metadata = row
            elif row.get("type") == "iteration":
                iterations.append(row)

    # Keep the existing raw trajectory untouched, but also emit a flat event
    # tree that external TUI viewers can consume without guessing parents.
    write_event_log(
        task_dir / "events.jsonl",
        {"run_metadata": metadata, "iterations": iterations},
        task_id=str(record.get("task_id")) if record.get("task_id") is not None else None,
        result=record,
    )

    calls = _load_jsonl(task_dir / "calls.jsonl")
    payload = {
        "task_id": record.get("task_id"),
        "status": record.get("status"),
        "score": record.get("score"),
        "answer": record.get("answer"),
        "gold": record.get("gold"),
        "error": record.get("error"),
        "execution_time_s": record.get("execution_time_s"),
        "total_input_tokens": record.get("total_input_tokens"),
        "total_output_tokens": record.get("total_output_tokens"),
        "total_thought_tokens": record.get("total_thought_tokens", 0),
        "reported_usage": record.get("reported_usage") or {},
        "total_cost_usd": record.get("total_cost_usd"),
        "coverage_at_final": record.get("coverage_at_final"),
        "bounce_triggered": record.get("bounce_triggered", False),
        "bounce_resulted_in_more_processing": record.get("bounce_resulted_in_more_processing", False),
        "trajectory": record.get("trajectory") or {},
        "metadata": {
            k: metadata.get(k)
            for k in ("root_model", "backend", "environment", "max_depth", "max_iterations")
            if k in metadata
        },
        "iterations": iterations,
        "calls": calls,
    }
    (task_dir / "readable.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    md = render_markdown(payload)
    (task_dir / "trajectory.md").write_text(md, encoding="utf-8")
    (task_dir / "trajectory.html").write_text(render_html(payload, md), encoding="utf-8")
    return task_dir / "trajectory.html"


def render_markdown(payload: dict[str, Any]) -> str:
    traj = payload.get("trajectory") or {}
    lines = [
        f"# Task {payload.get('task_id')}",
        "",
        f"- Status: **{payload.get('status')}**",
        f"- Score: `{payload.get('score')}`",
        f"- Wall time: `{payload.get('execution_time_s')}` s",
        f"- Input tokens: `{payload.get('total_input_tokens')}`",
        f"- Output tokens (includes thoughts): `{payload.get('total_output_tokens')}`",
        f"- Thought tokens: `{payload.get('total_thought_tokens', 0)}`",
        f"- Thought-token source: `{_thoughts_source(payload)}`",
        f"- Cost: {_usd(payload.get('total_cost_usd'))}",
        f"- Coverage at final: `{payload.get('coverage_at_final')}`",
        f"- Soft bounce triggered: `{payload.get('bounce_triggered')}`",
        f"- Bounce resulted in more processing: `{payload.get('bounce_resulted_in_more_processing')}`",
        f"- Subcalls: `{traj.get('total_subcalls', 0)}` (repeated `{traj.get('repeated_subcalls', 0)}`)",
        f"- Redundancy: `{traj.get('redundancy_rate')}`",
        f"- Finalization turn: `{traj.get('finalization_turn')}`",
        "- Event tree: `events.jsonl`",
        "",
        "## Gold",
        "",
        f"```\n{_truncate(payload.get('gold'), 2000)}\n```",
        "",
        "## Model answer",
        "",
        f"```\n{_truncate(payload.get('answer'), 4000)}\n```",
        "",
    ]
    if payload.get("error"):
        lines += ["## Error", "", f"```\n{_truncate(payload.get('error'))}\n```", ""]

    iterations = payload.get("iterations") or []
    if iterations:
        lines += ["## Iterations", ""]
        for item in iterations:
            n = item.get("iteration")
            lines.append(f"### Iteration {n}")
            prompt = item.get("prompt") or item.get("lm_response") or ""
            # Common fields on RLMIteration.to_dict()
            response = item.get("response") or item.get("lm_output") or item.get("assistant")
            code_blocks = item.get("code_blocks") or []
            final = item.get("final_answer")
            if prompt:
                lines += ["**Root prompt / turn**", "", f"```\n{_truncate(prompt, 2500)}\n```", ""]
            if response:
                lines += ["**Root LM text**", "", f"```\n{_truncate(response, 2500)}\n```", ""]
            for bi, block in enumerate(code_blocks, start=1):
                code = block.get("code") or block.get("source") or ""
                result = block.get("result") or {}
                stdout = result.get("stdout") or result.get("output") or block.get("output") or ""
                lines += [f"**Code block {bi}**", "", f"```python\n{_truncate(code, 3000)}\n```", ""]
                if stdout:
                    lines += ["**REPL output**", "", f"```\n{_truncate(stdout, 2000)}\n```", ""]
            if final is not None:
                lines += ["**Final answer this turn**", "", f"```\n{_truncate(final, 1500)}\n```", ""]
            lines.append("")

    calls = payload.get("calls") or []
    if calls:
        lines += ["## Sub-LM calls", ""]
        for call in calls:
            usage = call.get("usage_summary") or {}
            lines.append(
                f"- `{call.get('event_id')}` · {call.get('call_type')} · "
                f"model `{call.get('model')}` · {call.get('execution_time_s')}s · "
                f"repeat={call.get('is_repeated_prompt')}"
            )
            if usage:
                lines.append(f"  usage: `{json.dumps(usage, default=str)[:400]}`")
        lines.append("")
    return "\n".join(lines)


def render_html(payload: dict[str, Any], markdown_body: str) -> str:
    """Render a compact, interactive trajectory viewer without changing the log format.

    The raw JSONL and readable.json remain the source of truth.  This page is a
    presentation-only view over the same payload: iterations are selectable in
    the left rail, while prompts, model text, code, REPL output, and nested
    sub-LM calls are shown in the detail pane.
    """
    title = html.escape(str(payload.get("task_id") or "trajectory"))
    status = html.escape(str(payload.get("status") or "unknown"))
    metadata = payload.get("metadata") or {}
    model = html.escape(str(metadata.get("root_model") or "unknown"))
    backend = html.escape(str(metadata.get("backend") or "unknown"))
    traj = payload.get("trajectory") or {}
    iterations = payload.get("iterations") or []

    def _record_total(field: str, usage_field: str) -> int | float:
        """Use the recorded top-level total, with a nested-usage fallback."""
        direct = payload.get(field)
        if direct not in (None, 0, "0"):
            return direct
        usage = payload.get("reported_usage") or {}
        summaries = usage.get("model_usage_summaries") or {}
        return sum(
            (summary.get(usage_field, 0) or 0)
            for summary in summaries.values()
            if isinstance(summary, dict)
        )

    iteration_count = len(iterations)
    subcalls = int(traj.get("total_subcalls", 0) or 0)
    score = html.escape(str(payload.get("score") if payload.get("score") is not None else "n/a"))
    wall_time = html.escape(str(payload.get("execution_time_s") or "n/a"))
    input_tokens = html.escape(str(_record_total("total_input_tokens", "total_input_tokens")))
    output_tokens = html.escape(str(_record_total("total_output_tokens", "total_output_tokens")))
    thought_tokens = html.escape(str(_record_total("total_thought_tokens", "total_thought_tokens")))
    cost = _usd(payload.get("total_cost_usd"))
    cost = html.escape(cost)

    # Keep the JSON in a non-executable script element and escape characters
    # that could terminate it if a model response contains HTML/script text.
    script_data = json.dumps(payload, ensure_ascii=False, default=str)
    script_data = (
        script_data.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\\u2028", "\\u2028")
        .replace("\\u2029", "\\u2029")
    )

    return (
        f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>RLM trajectory {title}</title>
  <style>
    :root {{
      color-scheme: dark;
      --tv-sidebar-width: 320px;
      --tv-bg: #0b1b2d;
      --tv-panel: #10263b;
      --tv-panel-2: #16334d;
      --tv-border: #31536c;
      --tv-text: #c0d8c6;
      --tv-muted: #91abb0;
      --tv-cyan: #82b8c4;
      --tv-green: #9acda6;
      --tv-purple: #b2a4c4;
      --tv-yellow: #cfbc7a;
      --tv-red: #d08f98;
      --tv-code: #0a2035;
    }}
    [data-theme="light"] {{
      color-scheme: light;
      --tv-bg: #f4f7fa;
      --tv-panel: #ffffff;
      --tv-panel-2: #edf2f6;
      --tv-border: #ccd6e0;
      --tv-text: #27313a;
      --tv-muted: #687681;
      --tv-cyan: #496d79;
      --tv-green: #4e6d5a;
      --tv-purple: #6b5c72;
      --tv-yellow: #796d4b;
      --tv-red: #7b4d55;
      --tv-code: #edf2f6;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      min-height: 100vh;
      background: var(--tv-bg);
      color: var(--tv-text);
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 13px;
    }}
    button, a {{ font: inherit; }}
    a {{ color: var(--tv-cyan); text-decoration: none; }}
    button {{ color: inherit; }}
    .tv-shell {{ min-height: 100vh; display: flex; flex-direction: column; }}
    .tv-header {{
      display: flex; align-items: center; gap: 14px; padding: 10px 16px;
      border-bottom: 1px solid var(--tv-border); background: var(--tv-panel);
    }}
    .tv-header h1 {{ margin: 0; font-size: 14px; font-weight: 600; flex: 1; }}
    .tv-back {{ color: var(--tv-muted); }}
    .tv-back:hover {{ color: var(--tv-text); }}
    .tv-chip {{ padding: 3px 8px; border: 1px solid var(--tv-border); color: var(--tv-muted); }}
    .tv-chip.ok {{ color: var(--tv-green); border-color: var(--tv-green); }}
    .tv-chip.bad {{ color: var(--tv-red); border-color: var(--tv-red); }}
    .tv-theme {{ border: 0; background: transparent; cursor: pointer; color: var(--tv-muted); }}
    .tv-theme:hover {{ color: var(--tv-text); }}
    .tv-info {{ padding: 12px 16px; border-bottom: 1px solid var(--tv-border); }}
    .tv-info-grid {{ display: grid; grid-template-columns: minmax(260px, 1.5fr) repeat(7, minmax(80px, 1fr)); gap: 8px; }}
    .tv-card {{ min-width: 0; padding: 9px 10px; border: 1px solid var(--tv-border); background: var(--tv-panel); }}
    .tv-card-label {{ color: var(--tv-muted); font-size: 11px; text-transform: uppercase; letter-spacing: .04em; }}
    .tv-card-value {{ margin-top: 6px; color: var(--tv-cyan); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
    .tv-card.answer {{ grid-column: span 2; }}
    .tv-card.answer .tv-card-value {{ color: var(--tv-green); white-space: normal; }}
    .tv-workspace {{ flex: 1; min-height: 0; display: grid; grid-template-columns: minmax(230px, var(--tv-sidebar-width)) 10px minmax(0, 1fr); }}
    .tv-sidebar {{ border-right: 1px solid var(--tv-border); background: var(--tv-panel); overflow: auto; }}
    .tv-sidebar-title {{ padding: 12px 14px 8px; color: var(--tv-muted); text-transform: uppercase; font-size: 11px; letter-spacing: .04em; }}
    .tv-sidebar-title.tv-sidebar-steps {{ padding-top: 18px; }}
    .tv-sidebar-hint {{ display: block; margin-top: 6px; color: var(--tv-muted); text-transform: none; letter-spacing: 0; font-size: 10px; }}
    .tv-run-root {{ padding: 8px 14px; color: var(--tv-cyan); border-top: 1px solid var(--tv-border); border-bottom: 1px solid var(--tv-border); }}
    .tv-run-root-depth {{ color: var(--tv-muted); }}
    .tv-resizer {{ position: relative; cursor: col-resize; background: var(--tv-bg); touch-action: none; }}
    .tv-resizer::after {{ content: ''; position: absolute; inset: 0 3px; border-left: 1px solid transparent; border-right: 1px solid transparent; }}
    .tv-resizer:hover::after, .tv-resizer:focus-visible::after {{ border-color: var(--tv-cyan); background: color-mix(in srgb, var(--tv-cyan) 12%, transparent); }}
    body.tv-resizing {{ cursor: col-resize; user-select: none; }}
    .tv-step {{
      width: 100%; display: grid; grid-template-columns: 36px 1fr; gap: 8px; align-items: center;
      border: 0; border-left: 3px solid transparent; padding: 10px 10px 10px 8px;
      background: transparent; text-align: left; cursor: pointer;
    }}
    .tv-step:hover {{ background: var(--tv-panel-2); }}
    .tv-step.selected {{ background: var(--tv-panel-2); border-left-color: var(--tv-cyan); }}
    .tv-step.error {{ border-left-color: var(--tv-red); }}
    .tv-step-num {{ color: var(--tv-cyan); }}
    .tv-step.error .tv-step-num {{ color: var(--tv-red); }}
    .tv-step-copy {{ min-width: 0; }}
    .tv-step-kind {{ display: block; color: var(--tv-cyan); font-size: 12px; letter-spacing: .02em; }}
    .tv-step-title {{ overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
    .tv-step-meta {{ color: var(--tv-muted); font-size: 11px; margin-top: 4px; }}
    .tv-tree-call {{ width: 100%; display: grid; grid-template-columns: 18px auto minmax(0, 1fr); gap: 6px; align-items: center; padding: 6px 10px 6px 28px; border: 0; border-top: 1px solid color-mix(in srgb, var(--tv-border) 45%, transparent); background: transparent; color: var(--tv-muted); text-align: left; cursor: pointer; }}
    .tv-tree-call:hover {{ background: var(--tv-panel-2); color: var(--tv-text); }}
    .tv-tree-call.selected {{ background: var(--tv-panel-2); box-shadow: inset 3px 0 0 var(--tv-purple); color: var(--tv-text); }}
    .tv-tree-branch {{ color: var(--tv-purple); }}
    .tv-tree-call .tv-origin {{ font-size: 9px; padding: 1px 4px; }}
    .tv-tree-call-label {{ color: var(--tv-text); font-size: 11px; }}
    .tv-tree-call-parent {{ overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-size: 10px; color: var(--tv-muted); }}
    .tv-detail {{ min-width: 0; overflow: auto; padding: 14px 16px 30px; }}
    .tv-detail-inner {{ max-width: 1250px; margin: 0 auto; }}
    .tv-section {{ margin-bottom: 14px; border: 1px solid var(--tv-border); background: var(--tv-panel); }}
    .tv-section-head {{ display: flex; justify-content: space-between; gap: 10px; padding: 10px 12px; border-bottom: 1px solid var(--tv-border); }}
    .tv-section-head h2 {{ margin: 0; font-size: 13px; font-weight: 600; }}
    .tv-section-head span {{ color: var(--tv-muted); font-size: 11px; }}
    .tv-block {{ padding: 12px; border-bottom: 1px solid var(--tv-border); }}
    .tv-block:last-child {{ border-bottom: 0; }}
    .tv-label {{ margin-bottom: 6px; color: var(--tv-muted); font-size: 11px; text-transform: uppercase; }}
    pre {{ margin: 0; padding: 11px; max-height: 440px; overflow: auto; white-space: pre-wrap; overflow-wrap: anywhere; line-height: 1.45; background: var(--tv-code); border: 1px solid var(--tv-border); }}
    .tv-history {{ margin: 0 12px 12px; border: 1px solid var(--tv-border); background: var(--tv-panel-2); }}
    .tv-history summary {{ cursor: pointer; padding: 8px 10px; color: var(--tv-muted); list-style: none; }}
    .tv-history summary::-webkit-details-marker {{ display: none; }}
    .tv-history summary::before {{ content: '▶'; display: inline-block; margin-right: 7px; color: var(--tv-cyan); font-size: 10px; }}
    .tv-history[open] summary::before {{ content: '▼'; }}
    .tv-history pre {{ margin: 0 10px 10px; }}
    .tv-code pre {{ color: var(--tv-green); }}
    .tv-output pre {{ color: var(--tv-text); }}
    .tv-error pre {{ color: var(--tv-red); }}
    .tv-two-col {{ display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 10px; }}
    .tv-subcalls {{ margin-top: 12px; }}
    .tv-subcalls-head {{ display: flex; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 7px; }}
    .tv-subcalls-parent {{ color: var(--tv-muted); font-size: 11px; }}
    .tv-inline-calls {{ margin-top: 12px; border-top: 1px solid var(--tv-border); }}
    .tv-inline-calls summary {{ cursor: pointer; padding: 9px 0 2px; list-style: none; color: var(--tv-muted); }}
    .tv-inline-calls summary::-webkit-details-marker {{ display: none; }}
    .tv-inline-calls summary::before {{ content: '▶'; display: inline-block; margin-right: 7px; color: var(--tv-purple); font-size: 10px; }}
    .tv-inline-calls[open] summary::before {{ content: '▼'; }}
    .tv-origin {{ display: inline-block; padding: 2px 6px; border: 1px solid currentColor; font-size: 10px; font-weight: 700; letter-spacing: .05em; white-space: nowrap; }}
    .tv-origin.root {{ color: var(--tv-cyan); }}
    .tv-origin.sub {{ color: var(--tv-purple); }}
    details.tv-call {{ border: 1px solid var(--tv-border); background: var(--tv-panel-2); margin-top: 7px; }}
    details.tv-call summary {{ cursor: pointer; padding: 8px 10px; list-style: none; }}
    details.tv-call summary::-webkit-details-marker {{ display: none; }}
    details.tv-call summary::before {{ content: '▶'; display: inline-block; margin-right: 7px; color: var(--tv-purple); font-size: 10px; }}
    details.tv-call[open] summary::before {{ content: '▼'; }}
    .tv-call-summary {{ display: flex; justify-content: space-between; gap: 8px; }}
    .tv-call-identity {{ display: flex; align-items: center; flex-wrap: wrap; gap: 7px; min-width: 0; }}
    .tv-call-path {{ overflow-wrap: anywhere; }}
    .tv-call-meta {{ color: var(--tv-muted); font-size: 11px; white-space: nowrap; }}
    .tv-call-body {{ padding: 0 10px 10px; }}
    .tv-call-body .tv-block {{ padding: 10px 0 0; border-bottom: 0; }}
    .tv-nested-calls {{ margin: 12px 0 0 14px; padding-left: 14px; border-left: 2px solid color-mix(in srgb, var(--tv-purple) 45%, var(--tv-border)); }}
    .tv-empty {{ padding: 20px; color: var(--tv-muted); border: 1px dashed var(--tv-border); }}
    @media (max-width: 980px) {{
      .tv-info-grid {{ grid-template-columns: repeat(4, minmax(100px, 1fr)); }}
      .tv-card.answer {{ grid-column: span 2; }}
    }}
    @media (max-width: 700px) {{
      .tv-header {{ flex-wrap: wrap; }}
      .tv-header h1 {{ order: 3; flex-basis: 100%; }}
      .tv-workspace {{ grid-template-columns: 1fr; }}
      .tv-sidebar {{ max-height: 220px; border-right: 0; border-bottom: 1px solid var(--tv-border); }}
      .tv-resizer {{ display: none; }}
      .tv-info-grid {{ grid-template-columns: repeat(2, minmax(100px, 1fr)); }}
      .tv-card.answer {{ grid-column: span 2; }}
      .tv-two-col {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <div class="tv-shell" id="trajectory-viewer">
    <header class="tv-header">
      <a class="tv-back" href="../../index.html">← all tasks</a>
      <h1>RLM trajectory · {title} <span style="color:var(--tv-muted)">({model} · {backend})</span></h1>
      <span class="tv-chip {"bad" if payload.get("error") else "ok"}">{status}</span>
      <button class="tv-theme" id="theme-toggle" type="button" aria-label="Toggle theme">◐</button>
    </header>
    <section class="tv-info" aria-label="Trajectory summary">
      <div class="tv-info-grid">
        <div class="tv-card answer"><div class="tv-card-label">Final answer</div><div class="tv-card-value">{html.escape(str(payload.get("answer") or payload.get("error") or "n/a"))}</div></div>
        <div class="tv-card"><div class="tv-card-label">Score</div><div class="tv-card-value">{score}</div></div>
        <div class="tv-card"><div class="tv-card-label">Wall time</div><div class="tv-card-value">{wall_time}s</div></div>
        <div class="tv-card"><div class="tv-card-label">Iterations</div><div class="tv-card-value">{iteration_count}</div></div>
        <div class="tv-card"><div class="tv-card-label">Sub-LM calls</div><div class="tv-card-value">{subcalls}</div></div>
        <div class="tv-card"><div class="tv-card-label">Input tokens</div><div class="tv-card-value">{input_tokens}</div></div>
        <div class="tv-card"><div class="tv-card-label">Output tokens</div><div class="tv-card-value">{output_tokens}</div></div>
        <div class="tv-card"><div class="tv-card-label">Thinking</div><div class="tv-card-value">{thought_tokens}</div></div>
        <div class="tv-card"><div class="tv-card-label">Cost</div><div class="tv-card-value">{cost}</div></div>
      </div>
    </section>
    <div class="tv-workspace">
      <aside class="tv-sidebar" aria-label="Trajectory steps">
        <div class="tv-sidebar-title">RUNS</div>
        <div class="tv-run-root">▸ RLM <span class="tv-run-root-depth">(d0)</span></div>
        <div class="tv-sidebar-title tv-sidebar-steps">STEPS · {iteration_count} TOTAL<span class="tv-sidebar-hint">Drag the divider to resize</span></div>
        <div id="step-list"></div>
      </aside>
      <div class="tv-resizer" id="sidebar-resizer" role="separator" aria-label="Resize root steps sidebar" aria-orientation="vertical" aria-valuemin="230" aria-valuemax="520" aria-valuenow="320" tabindex="0"></div>
      <main class="tv-detail" id="detail-pane" tabindex="-1"></main>
    </div>
  </div>
  <script id="trajectory-data" type="application/json">"""
        + script_data
        + """</script>
  <script>
    (() => {
      const payload = JSON.parse(document.getElementById('trajectory-data').textContent || '{}');
      const iterations = payload.iterations || [];
      const stepList = document.getElementById('step-list');
      const detailPane = document.getElementById('detail-pane');
      let selected = { type: 'root', step: 0, path: [] };

      const esc = (value) => String(value ?? '').replace(/[&<>\"']/g, (ch) => ({
        '&': '&amp;', '<': '&lt;', '>': '&gt;', '\"': '&quot;', "'": '&#39;'
      }[ch]));
      const pretty = (value) => {
        if (value === null || value === undefined) return '';
        if (typeof value === 'string') return value;
        try { return JSON.stringify(value, null, 2); } catch { return String(value); }
      };
      const messageText = (content) => {
        if (content === null || content === undefined) return '';
        if (typeof content === 'string') return content;
        if (Array.isArray(content)) return content.map((part) => typeof part === 'string' ? part : part.text || pretty(part)).join('\\n');
        return pretty(content);
      };
      const messagesFor = (prompt) => Array.isArray(prompt) ? prompt : [];
      const stepInput = (prompt) => {
        const messages = messagesFor(prompt);
        const latestUser = [...messages].reverse().find((message) => message && message.role === 'user');
        return latestUser ? messageText(latestUser.content) : pretty(prompt);
      };
      const fullConversation = (prompt) => messagesFor(prompt).map((message) => `[${message.role || 'message'}]\\n${messageText(message.content)}`).join('\\n\\n');
      const nestedCallsFor = (call) => {
        const nested = call && call.metadata && call.metadata.iterations ? call.metadata.iterations : [];
        return nested.flatMap((item) => (item.code_blocks || []).flatMap((block) => (block.result || {}).rlm_calls || []));
      };
      const callsFor = (item) => (item.code_blocks || []).flatMap((block) => (block.result || {}).rlm_calls || []);
      const callCount = (call) => 1 + nestedCallsFor(call).reduce((total, child) => total + callCount(child), 0);
      const callsIn = (item) => callsFor(item).reduce((total, call) => total + callCount(call), 0);
      const samePath = (left, right) => Array.isArray(left) && Array.isArray(right) && left.length === right.length && left.every((value, i) => value === right[i]);
      const callPathLabel = (stepIndex, path) => {
        if (!path.length) return `ROOT MODEL · Step ${stepIndex + 1}`;
        let label = `ROOT MODEL · Step ${stepIndex + 1} · Code ${path[0] + 1}`;
        for (let i = 1; i < path.length; i += 1) label += ` → SUB-LM #${path[i] + 1}`;
        return label;
      };
      const sidebarCallRows = (calls, stepIndex, blockIndex, parentPath = [], depth = 0) => calls.flatMap((call, index) => {
        const path = [blockIndex, ...parentPath, index];
        const key = path.join('.');
        const nested = nestedCallsFor(call);
        const selectedClass = selected.type === 'sub' && selected.step === stepIndex && samePath(selected.path, path) ? ' selected' : '';
        const indent = 28 + (depth * 18);
        const parentLabel = depth === 0 ? `Code ${blockIndex + 1}` : `child of SUB-LM #${parentPath[parentPath.length - 1] + 1}`;
        const durationText = duration(call.execution_time);
        const row = `<button class="tv-tree-call${selectedClass}" type="button" data-node="sub" data-step="${stepIndex}" data-call-path="${key}" aria-label="Open ${esc(callPathLabel(stepIndex, path))}" style="padding-left:${indent}px"><span class="tv-tree-branch">${depth ? '└─' : '↳'}</span><span class="tv-origin sub">SUB-LM</span><span class="tv-tree-call-label">#${index + 1}<span class="tv-tree-call-parent"> · ${esc(parentLabel)}${durationText ? ` · ${esc(durationText)}` : ''}</span></span></button>`;
        return [row, sidebarCallRows(nested, stepIndex, blockIndex, [...parentPath, index], depth + 1)];
      }).join('');
      const sidebarCallTree = (item, stepIndex) => (item.code_blocks || []).map((block, blockIndex) => sidebarCallRows((block.result || {}).rlm_calls || [], stepIndex, blockIndex)).join('');
      const usageText = (usage) => {
        if (!usage || typeof usage !== 'object') return '';
        const sums = usage.model_usage_summaries || {};
        return Object.entries(sums).map(([name, u]) => {
          const out = u.total_output_tokens ?? 0;
          const thought = u.total_thought_tokens ?? 0;
          const cost = u.total_cost === undefined ? '' : ` · $${Number(u.total_cost).toFixed(6)}`;
          return `${name}: ${u.total_input_tokens ?? 0} in · ${out} out · ${thought} thinking${cost}`;
        }).join(' | ');
      };
      const duration = (value) => value === null || value === undefined ? '' : `${Number(value).toFixed(2)}s`;

      function renderCall(call, index, depth = 0, parentPath = 'ROOT MODEL') {
        const nestedCalls = nestedCallsFor(call);
        const callPath = `${parentPath} → SUB-LM #${index + 1}`;
        const meta = [call.root_model || 'unknown', duration(call.execution_time), usageText(call.usage_summary)].filter(Boolean).join(' · ');
        let body = `<div class="tv-call-body">`;
        body += `<div class="tv-block"><div class="tv-label">Input / prompt</div><pre>${esc(pretty(call.prompt))}</pre></div>`;
        body += `<div class="tv-block tv-output"><div class="tv-label">Output</div><pre>${esc(pretty(call.response || call.error || ''))}</pre></div>`;
        if (call.error) body += `<div class="tv-block tv-error"><div class="tv-label">Error</div><pre>${esc(call.error)}</pre></div>`;
        if (nestedCalls.length) body += `<div class="tv-nested-calls"><div class="tv-label">Children of ${esc(callPath)}</div>${nestedCalls.map((child, i) => renderCall(child, i, depth + 1, callPath)).join('')}</div>`;
        body += `</div>`;
        return `<details class="tv-call" data-depth="${depth}" ${depth === 0 && index === 0 ? 'open' : ''}><summary><span class="tv-call-summary"><span class="tv-call-identity"><span class="tv-origin sub">SUB-LM</span><span class="tv-call-path">${esc(callPath)}</span></span><span class="tv-call-meta">${esc(meta)}</span></span></summary>${body}</details>`;
      }

      function renderBlock(block, index, stepIndex) {
        const result = block.result || {};
        const calls = result.rlm_calls || [];
        const code = block.code || block.source || '';
        const stdout = result.stdout || result.output || block.output || '';
        const stderr = result.stderr || '';
        let out = `<section class="tv-block"><div class="tv-section-head"><h2><span class="tv-origin root">ROOT REPL</span> · Code block ${index + 1}</h2><span>${esc(duration(result.execution_time))}</span></div>`;
        out += `<div class="tv-two-col"><div class="tv-code"><div class="tv-label">REPL code</div><pre>${esc(code)}</pre></div><div class="tv-output"><div class="tv-label">Output</div><pre>${esc(stdout || '(no stdout)')}</pre></div></div>`;
        if (stderr) out += `<div class="tv-error" style="margin-top:10px"><div class="tv-label">Error</div><pre>${esc(stderr)}</pre></div>`;
        if (result.final_answer !== null && result.final_answer !== undefined) out += `<div class="tv-output" style="margin-top:10px"><div class="tv-label">Answer set in REPL</div><pre>${esc(pretty(result.final_answer))}</pre></div>`;
        if (calls.length) out += `<details class="tv-inline-calls"><summary><span class="tv-origin sub">SUB-LM CALLS · ${calls.length}</span> from this ROOT REPL block</summary><div class="tv-subcalls-parent" style="margin-top:8px">Parent: ROOT MODEL · Step ${stepIndex + 1} · Code ${index + 1}</div>${calls.map((call, i) => renderCall(call, i, 0, `ROOT · Step ${stepIndex + 1} · Code ${index + 1}`)).join('')}</details>`;
        return out + `</section>`;
      }

      function renderStep(index) {
        const item = iterations[index] || {};
        const blocks = item.code_blocks || [];
        const response = item.response || '';
        const prompt = item.prompt || '';
        const messages = messagesFor(prompt);
        let out = `<div class="tv-detail-inner">`;
        out += `<section class="tv-section"><div class="tv-section-head"><h2><span class="tv-origin root">ROOT MODEL</span> · Step ${index + 1}</h2><span>${esc(duration(item.iteration_time))}</span></div>`;
        out += `<details class="tv-history tv-step-input"><summary>STEP INPUT · turn ${item.iteration ?? index + 1}</summary><div class="tv-block"><pre>${esc(stepInput(prompt))}</pre><div class="tv-subcalls-parent" style="margin-top:8px">The root model retained ${messages.length || 'the recorded'} message${messages.length === 1 ? '' : 's'} in conversation history.</div></div></details>`;
        if (messages.length > 1) out += `<details class="tv-history"><summary>FULL ROOT CONVERSATION · ${messages.length} messages</summary><pre>${esc(fullConversation(prompt))}</pre></details>`;
        out += `</section>`;
        if (blocks.length) out += `<section class="tv-section"><div class="tv-section-head"><h2>Code / Output</h2><span>${blocks.length} block${blocks.length === 1 ? '' : 's'} · ${callsIn(item)} SUB-LM</span></div>${blocks.map((block, blockIndex) => renderBlock(block, blockIndex, index)).join('')}</section>`;
        if (!blocks.length) out += `<div class="tv-empty">This step has no executable REPL code.</div>`;
        out += `<details class="tv-history"><summary>ROOT MODEL RESPONSE · ${response ? 'show' : 'empty'} (collapsed)</summary><pre>${esc(response || '(no root response recorded)')}</pre></details>`;
        if (item.final_answer !== null && item.final_answer !== undefined) out += `<section class="tv-section"><div class="tv-section-head"><h2><span class="tv-origin root">FINAL RESULT</span></h2></div><div class="tv-block tv-output"><pre>${esc(pretty(item.final_answer))}</pre></div></section>`;
        return out + `</div>`;
      }

      function getCall(stepIndex, path) {
        if (!Array.isArray(path) || path.length < 2) return null;
        const block = (iterations[stepIndex] || {}).code_blocks?.[path[0]];
        let call = (block?.result?.rlm_calls || [])[path[1]];
        for (let i = 2; i < path.length && call; i += 1) call = nestedCallsFor(call)[path[i]];
        return call || null;
      }

      function renderSubLm(stepIndex, path) {
        const call = getCall(stepIndex, path);
        if (!call) return `<div class="tv-detail-inner tv-empty">Sub-LM call not found in this trajectory.</div>`;
        const nestedCalls = nestedCallsFor(call);
        const meta = [call.root_model || 'unknown', duration(call.execution_time), usageText(call.usage_summary)].filter(Boolean).join(' · ');
        const parentPath = callPathLabel(stepIndex, path.slice(0, -1));
        let out = `<div class="tv-detail-inner"><section class="tv-section"><div class="tv-section-head"><h2><span class="tv-origin sub">SUB-LM</span> · Step ${stepIndex + 1} · Call ${path[path.length - 1] + 1}</h2><span>${esc(meta)}</span></div>`;
        out += `<div class="tv-subcalls-parent" style="padding:10px 12px 0">Parent: ${esc(parentPath)}</div>`;
        out += `<div class="tv-block"><div class="tv-label">SUB-LM INPUT / PROMPT</div><pre>${esc(pretty(call.prompt))}</pre></div>`;
        out += `<div class="tv-block tv-output"><div class="tv-label">SUB-LM OUTPUT</div><pre>${esc(pretty(call.response || call.error || '(no output recorded)'))}</pre></div>`;
        if (call.error) out += `<div class="tv-block tv-error"><div class="tv-label">ERROR</div><pre>${esc(call.error)}</pre></div>`;
        out += `</section>`;
        if (nestedCalls.length) out += `<section class="tv-section"><div class="tv-section-head"><h2>Child SUB-LM calls</h2><span>${nestedCalls.length}</span></div><div class="tv-block">${nestedCalls.map((child, i) => renderCall(child, i, 0, callPathLabel(stepIndex, path))).join('')}</div></section>`;
        return out + `</div>`;
      }

      function renderSelected() {
        detailPane.innerHTML = selected.type === 'sub' ? renderSubLm(selected.step, selected.path) : renderStep(selected.step);
        detailPane.focus({ preventScroll: true });
      }

      function drawList() {
        if (!iterations.length) {
          stepList.innerHTML = `<div class="tv-empty">No completed iterations were recorded.</div>`;
          return;
        }
        stepList.innerHTML = iterations.map((item, index) => {
          const resultError = (item.code_blocks || []).some((block) => (block.result || {}).stderr);
          const classes = ['tv-step', selected.type === 'root' && index === selected.step ? 'selected' : '', resultError ? 'error' : ''].filter(Boolean).join(' ');
          const callTotal = callsIn(item);
          const rootSelected = selected.type === 'root' && index === selected.step;
          const meta = `${(item.code_blocks || []).length} code block${(item.code_blocks || []).length === 1 ? '' : 's'}${callTotal ? ` · ${callTotal} SUB-LM` : ''}`;
          return `<button class="${classes}" type="button" data-node="root" data-step="${index}" aria-label="Open root model step ${index + 1}" aria-pressed="${rootSelected}"><span class="tv-step-num">${resultError ? '[!]' : rootSelected ? '[●]' : '[ ]'}</span><span class="tv-step-copy"><span class="tv-step-kind">ROOT MODEL · Step ${index + 1}</span><span class="tv-step-meta">${meta}</span></span></button>${sidebarCallTree(item, index)}`;
        }).join('');
        stepList.querySelectorAll('[data-node="root"]').forEach((button) => button.addEventListener('click', () => {
          selected = { type: 'root', step: Number(button.dataset.step || 0), path: [] };
          drawList();
          renderSelected();
        }));
        stepList.querySelectorAll('[data-node="sub"]').forEach((button) => button.addEventListener('click', () => {
          selected = { type: 'sub', step: Number(button.dataset.step || 0), path: String(button.dataset.callPath || '').split('.').filter(Boolean).map(Number) };
          drawList();
          renderSelected();
        }));
      }

      drawList();
      detailPane.innerHTML = iterations.length ? renderStep(0) : `<div class="tv-detail-inner tv-empty">${esc(payload.error || 'No trajectory data was recorded.')}</div>`;
      document.getElementById('theme-toggle').addEventListener('click', () => {
        const shell = document.getElementById('trajectory-viewer');
        shell.dataset.theme = shell.dataset.theme === 'light' ? 'dark' : 'light';
      });
      const resizer = document.getElementById('sidebar-resizer');
      const MIN_SIDEBAR = 230;
      const MAX_SIDEBAR = 520;
      const setSidebarWidth = (width) => {
        const next = Math.max(MIN_SIDEBAR, Math.min(MAX_SIDEBAR, Math.round(width)));
        shell.style.setProperty('--tv-sidebar-width', `${next}px`);
        resizer.setAttribute('aria-valuenow', String(next));
        try { localStorage.setItem('rlm-trajectory-sidebar-width', String(next)); } catch { /* file:// storage may be unavailable */ }
      };
      const shell = document.getElementById('trajectory-viewer');
      try {
        const saved = Number(localStorage.getItem('rlm-trajectory-sidebar-width'));
        if (Number.isFinite(saved)) setSidebarWidth(saved);
      } catch { /* file:// storage may be unavailable */ }
      let resizing = false;
      resizer.addEventListener('pointerdown', (event) => {
        resizing = true;
        resizer.setPointerCapture(event.pointerId);
        document.body.classList.add('tv-resizing');
        event.preventDefault();
      });
      resizer.addEventListener('pointermove', (event) => {
        if (!resizing) return;
        setSidebarWidth(event.clientX - shell.getBoundingClientRect().left);
      });
      const stopResizing = (event) => {
        if (!resizing) return;
        resizing = false;
        if (event && resizer.hasPointerCapture(event.pointerId)) resizer.releasePointerCapture(event.pointerId);
        document.body.classList.remove('tv-resizing');
      };
      resizer.addEventListener('pointerup', stopResizing);
      resizer.addEventListener('pointercancel', stopResizing);
      resizer.addEventListener('keydown', (event) => {
        const current = Number(resizer.getAttribute('aria-valuenow') || 320);
        if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
          event.preventDefault();
          setSidebarWidth(current + (event.key === 'ArrowRight' ? 20 : -20));
        } else if (event.key === 'Home') {
          event.preventDefault();
          setSidebarWidth(MIN_SIDEBAR);
        } else if (event.key === 'End') {
          event.preventDefault();
          setSidebarWidth(MAX_SIDEBAR);
        }
      });
      document.addEventListener('keydown', (event) => {
        if (!iterations.length || event.target && ['INPUT', 'TEXTAREA', 'SELECT'].includes(event.target.tagName)) return;
        if (event.key === 'ArrowDown') { event.preventDefault(); selected = { type: 'root', step: Math.min(iterations.length - 1, selected.step + 1), path: [] }; drawList(); renderSelected(); }
        if (event.key === 'ArrowUp') { event.preventDefault(); selected = { type: 'root', step: Math.max(0, selected.step - 1), path: [] }; drawList(); renderSelected(); }
      });
    })();
  </script>
</body>
</html>
"""
    )


def write_run_index(run_dir: Path, records: list[dict[str, Any]]) -> Path:
    rows = []
    for rec in records:
        tid = rec.get("task_id")
        href = ""
        for child in sorted((run_dir / "trajectories").glob(f"*_{tid}")) if tid else []:
            html_path = child / "trajectory.html"
            if html_path.exists():
                href = html_path.relative_to(run_dir).as_posix()
                break
        if not href:
            # fallback glob by prefix search
            for child in sorted((run_dir / "trajectories").iterdir()) if (run_dir / "trajectories").exists() else []:
                if child.is_dir() and str(tid) in child.name:
                    html_path = child / "trajectory.html"
                    if html_path.exists():
                        href = html_path.relative_to(run_dir).as_posix()
                        break
        score = rec.get("score")
        cost = _usd(rec.get("total_cost_usd"))
        status = rec.get("status")
        link = f'<a href="{html.escape(href)}">{html.escape(str(tid))}</a>' if href else html.escape(str(tid))
        rows.append(
            f"<tr><td>{link}</td><td>{html.escape(str(status))}</td>"
            f"<td>{html.escape(str(score))}</td><td>{html.escape(cost)}</td>"
            f"<td>{html.escape(str(rec.get('total_input_tokens')))}</td>"
            f"<td>{html.escape(str(rec.get('total_output_tokens')))}</td></tr>"
        )
    body = "\n".join(rows)
    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>RLM run {html.escape(run_dir.name)}</title>
  <style>
    body {{ font-family: ui-sans-serif, system-ui, sans-serif; margin: 24px; background: #0f1115; color: #e8eaed; }}
    table {{ border-collapse: collapse; width: 100%; }}
    th, td {{ border-bottom: 1px solid #2a2f3a; text-align: left; padding: 8px; }}
    a {{ color: #8ab4f8; }}
  </style>
</head>
<body>
  <h1>{html.escape(run_dir.name)}</h1>
  <p>Open a row to read the full RLM interaction (iterations, REPL, sub-calls, cost).</p>
  <table>
    <thead><tr><th>Task</th><th>Status</th><th>Score</th><th>Cost</th><th>Input tok</th><th>Output tok</th></tr></thead>
    <tbody>
    {body}
    </tbody>
  </table>
</body>
</html>
"""
    path = run_dir / "index.html"
    path.write_text(html_doc, encoding="utf-8")
    return path

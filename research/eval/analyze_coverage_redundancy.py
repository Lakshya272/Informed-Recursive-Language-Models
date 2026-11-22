"""Analyze coverage and redundancy metrics retroactively across RLM trajectories."""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

# Tokenizer for token-overlap fallback
TOKEN_RE = re.compile(r"\w+|[^\w\s]")


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


def extract_atomic_units(raw_context: str) -> list[dict[str, Any]]:
    """Extract atomic units (lines) from raw context.
    
    Each unit contains:
      - 'raw_line': verbatim line string
      - 'clean_line': stripped line string
      - 'content_part': the distinctive instance text (e.g. question following 'Instance:')
      - 'tokens': set of lower-cased tokens
    """
    lines = [l.strip() for l in raw_context.strip().split("\n") if l.strip()]
    atomic_units = []
    
    for idx, l in enumerate(lines):
        # Determine content part
        if "Instance:" in l:
            content = l.split("Instance:", 1)[1].strip()
        else:
            content = l
            
        atomic_units.append({
            "index": idx,
            "raw_line": l,
            "content": content,
            "content_lower": content.lower(),
            "tokens": set(tokenize(content)),
        })
        
    return atomic_units


def match_prompt_against_units(
    prompt: str,
    units: list[dict[str, Any]],
) -> set[int]:
    """Determine which atomic unit indices are present in prompt.
    
    Uses substring matching first; falls back to token-overlap matching (>=90%).
    """
    matched = set()
    prompt_lower = prompt.lower()
    prompt_tokens = set(tokenize(prompt))
    
    # Heuristic optimization: if prompt is small and doesn't contain any question words/digits, skip
    if len(prompt) < 20:
        return matched

    for u in units:
        idx = u["index"]
        c_lower = u["content_lower"]
        
        # 1. Substring matching of content part
        if len(c_lower) >= 10 and c_lower in prompt_lower:
            matched.add(idx)
            continue
            
        # 2. Token overlap fallback (>= 90% of unit's tokens present in prompt)
        u_tokens = u["tokens"]
        if not u_tokens:
            continue
        overlap = len(u_tokens & prompt_tokens)
        if overlap / len(u_tokens) >= 0.90:
            matched.add(idx)
            
    return matched


def walk_trajectory_calls(readable_dict: dict[str, Any]):
    """Walk iterations in order and yield:
      (turn_num, is_before_or_at_final, prompt, call_type)
    """
    iters = readable_dict.get("iterations", [])
    
    # Determine the turn where answer["ready"] = True was flipped (final_answer is not None)
    final_turn = None
    for it in iters:
        if it.get("final_answer") is not None:
            final_turn = it.get("iteration")
            break
            
    # Default to last iteration if not explicitly captured
    if final_turn is None and iters:
        final_turn = iters[-1].get("iteration", len(iters))
        
    def _walk_nested_calls(calls: list[dict[str, Any]], turn_num: int, is_final: bool):
        for c in calls:
            prompt = c.get("prompt", "")
            if isinstance(prompt, (dict, list)):
                prompt = json.dumps(prompt)
            yield turn_num, is_final, str(prompt), c.get("call_type")
            
            # Recursive child calls (e.g. rlm_query in Depth-2)
            child_meta = c.get("metadata")
            if isinstance(child_meta, dict):
                for cit in child_meta.get("iterations", []):
                    c_turn = cit.get("iteration", turn_num)
                    for cb in cit.get("code_blocks", []):
                        child_calls = cb.get("result", {}).get("rlm_calls", [])
                        yield from _walk_nested_calls(child_calls, c_turn, is_final)

    for it in iters:
        turn_num = it.get("iteration", 0)
        is_before_or_at_final = (final_turn is None) or (turn_num <= final_turn)
        
        for b in it.get("code_blocks", []):
            calls = b.get("result", {}).get("rlm_calls", [])
            yield from _walk_nested_calls(calls, turn_num, is_before_or_at_final)


def analyze_task_trajectory(
    readable_path: Path,
    raw_context: str,
) -> dict[str, Any]:
    """Compute coverage and redundancy metrics for a single task."""
    units = extract_atomic_units(raw_context)
    N = len(units)
    
    with open(readable_path, "r", encoding="utf-8", errors="ignore") as f:
        data = json.load(f)
        
    covered_all: set[int] = set()
    covered_at_final: set[int] = set()
    
    running_seen_indices: set[int] = set()
    total_index_hits = 0
    redundant_index_hits = 0
    
    for turn_num, is_final_phase, prompt, call_type in walk_trajectory_calls(data):
        matched_indices = match_prompt_against_units(prompt, units)
        
        for idx in matched_indices:
            covered_all.add(idx)
            if is_final_phase:
                covered_at_final.add(idx)
                
            total_index_hits += 1
            if idx in running_seen_indices:
                redundant_index_hits += 1
            else:
                running_seen_indices.add(idx)
                
    coverage_rate = len(covered_all) / N if N > 0 else 0.0
    coverage_at_final = len(covered_at_final) / N if N > 0 else 0.0
    redundancy_rate = redundant_index_hits / total_index_hits if total_index_hits > 0 else 0.0
    
    return {
        "total_context_lines": N,
        "lines_covered": len(covered_all),
        "coverage_rate": round(coverage_rate, 4),
        "coverage_at_final": round(coverage_at_final, 4),
        "total_index_hits": total_index_hits,
        "redundant_index_hits": redundant_index_hits,
        "redundancy_rate": round(redundancy_rate, 4),
    }

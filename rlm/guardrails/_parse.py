"""Helpers for parsing structured (JSON) replies from LMs."""

from __future__ import annotations

import json
import re
from typing import Any

_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)


def extract_json_object(text: str) -> dict[str, Any]:
    """Return the first JSON object in ``text``.

    Accepts a bare object, an object inside a ```json fence, or an object
    surrounded by prose. Raises ValueError when no object parses.
    """
    if not text or not text.strip():
        raise ValueError("empty reply")
    candidates: list[str] = [m.group(1) for m in _FENCE.finditer(text)]
    candidates.append(text)
    last_error: Exception | None = None
    for candidate in candidates:
        for start in [i for i, ch in enumerate(candidate) if ch == "{"]:
            depth = 0
            in_string = False
            escaped = False
            for end in range(start, len(candidate)):
                ch = candidate[end]
                if in_string:
                    if escaped:
                        escaped = False
                    elif ch == "\\":
                        escaped = True
                    elif ch == '"':
                        in_string = False
                    continue
                if ch == '"':
                    in_string = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            obj = json.loads(candidate[start : end + 1])
                        except json.JSONDecodeError as exc:
                            last_error = exc
                            break
                        if isinstance(obj, dict):
                            return obj
                        break
    raise ValueError(
        f"no JSON object found ({last_error})" if last_error else "no JSON object found"
    )


def truncate_middle(text: str, limit: int) -> str:
    """Keep the start and end of ``text`` within ``limit`` characters."""
    if limit <= 0 or len(text) <= limit:
        return text
    marker = "\n[... truncated ...]\n"
    keep = max(0, limit - len(marker))
    head = keep // 2
    tail = keep - head
    return text[:head] + marker + (text[-tail:] if tail else "")

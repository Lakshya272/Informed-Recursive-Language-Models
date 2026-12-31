"""Query-structure routing.

The router runs once per task, before the RLM loop, and sees only the question
plus size/type facts about the context. It returns a category, and a fixed
policy maps the category to a recursion depth and an optional strategy
advisory.

Modes:
- ``"llm"``: one structured LM call (the method). Invalid replies are retried
  once; if the call still fails the decision is a recorded ``fallback`` to the
  default depth. It never silently switches to the regex rules.
- ``"rules"``: regexes over the question text only (a zero-cost baseline).
  Benchmark names and other dataset metadata are never used.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from rlm.core.types import QueryMetadata
from rlm.guardrails._parse import extract_json_object, truncate_middle
from rlm.guardrails.prompts import (
    ADVISORY_EVIDENCE,
    ADVISORY_FORMAT,
    ADVISORY_NONMONOTONIC,
    ROUTER_REPAIR_MESSAGE,
    ROUTER_SYSTEM_PROMPT,
    ROUTER_USER_TEMPLATE,
)

CATEGORIES: tuple[str, ...] = (
    "nonmonotonic_predicate",
    "format_completeness",
    "evidence_grounded",
    "none",
)
CONFIDENCES: tuple[str, ...] = ("low", "medium", "high")
_CONFIDENCE_RANK = {c: i for i, c in enumerate(CONFIDENCES)}
_CATEGORY_ALIASES = {
    "nonmonotonic": "nonmonotonic_predicate",
    "non_monotonic_predicate": "nonmonotonic_predicate",
    "format": "format_completeness",
    "evidence": "evidence_grounded",
}

# The paper's policy: combinatorial/exact-count questions get recursion; grounded
# lookups and format-sensitive derivations stay at depth 1.
DEFAULT_DEPTH_POLICY: dict[str, int] = {
    "nonmonotonic_predicate": 2,
    "format_completeness": 1,
    "evidence_grounded": 1,
    "none": 1,
}

RouterMode = Literal["llm", "rules"]
CompletionFn = Callable[[list[dict[str, str]]], str]


@dataclass
class RoutingDecision:
    """Outcome of routing one query. ``effective_category`` drives everything downstream."""

    category: str
    confidence: str
    effective_category: str
    depth: int
    rationale: str
    source: str  # "llm" | "rules" | "fallback"
    advisory: str = ""
    attempts: int = 0
    raw_response: str = ""
    error: str | None = None
    latency_s: float = 0.0
    usage: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_depth_policy(spec: str | Mapping[str, int] | None) -> dict[str, int]:
    """Build a depth policy from a mapping or a ``"category=depth,..."`` string."""
    policy = dict(DEFAULT_DEPTH_POLICY)
    if spec is None:
        return policy
    items = (
        spec.items()
        if isinstance(spec, Mapping)
        else (part.split("=", 1) for part in str(spec).split(",") if part.strip())
    )
    for key, value in items:
        key = _CATEGORY_ALIASES.get(str(key).strip(), str(key).strip())
        if key not in CATEGORIES:
            raise ValueError(f"unknown category in depth policy: {key!r}")
        depth = int(value)
        if depth < 0:
            raise ValueError(f"depth must be >= 0, got {depth} for {key}")
        policy[key] = depth
    return policy


def normalize_category(value: Any) -> str | None:
    text = str(value or "").strip().lower()
    text = _CATEGORY_ALIASES.get(text, text)
    return text if text in CATEGORIES else None


def build_advisory(category: str, depth: int) -> str:
    """Task-agnostic strategy note for a routed category at a given depth."""
    if category == "nonmonotonic_predicate":
        labeling_hint = (
            " (use llm_query on chunks for semantic labels)" if depth >= 1 else " in code"
        )
        recursion_hint = (
            " rlm_query is available when a sub-task itself needs multi-step analysis of a large "
            "slice; for labeling chunks, llm_query is usually enough."
            if depth >= 2
            else ""
        )
        return ADVISORY_NONMONOTONIC.format(
            labeling_hint=labeling_hint, recursion_hint=recursion_hint
        )
    if category == "format_completeness":
        return ADVISORY_FORMAT
    if category == "evidence_grounded":
        return ADVISORY_EVIDENCE
    return ""


def describe_context(context: Any) -> dict[str, Any]:
    """Size/type facts the router may see. Never includes benchmark identity."""
    try:
        meta = QueryMetadata(context)
        context_type = meta.context_type
        total = meta.context_total_length
        num_items = len(meta.context_lengths)
    except Exception:
        context_type, total, num_items = type(context).__name__, len(str(context)), 1
    if isinstance(context, str):
        num_items = context.count("\n") + 1 if context else 0
    return {"context_type": context_type, "total_chars": total, "num_items": num_items}


# -------------------------------------------------------------------------
# Rules baseline
# -------------------------------------------------------------------------

_EVIDENCE_PATTERNS = [
    r"\bcode\s*base\b",
    r"\bcodebase\b",
    r"\bcode repositor(?:y|ies)\b",
    r"\brepo(?:sitory)?\b",
    r"\baccording to the (?:provided )?(?:documents?|codebase|repository|material)\b",
    r"\bin this (?:codebase|repo(?:sitory)?|project|library)\b",
    r"\bwhich (?:class|classes|function|functions|module|modules|file|files)\b",
    r"\b(?:implemented|defined) in\b",
]
_FORMAT_PATTERNS = [
    r"\bin the form\b",
    r"\bsolution\s*=",
    r"\bsmiles\b",
    r"\bjson\b",
    r"\bexpress (?:it |the answer )?as a fraction\b",
    r"\bsimplif(?:y|ied)\b",
    r"\bscientific notation\b",
    r"\brounded to \d+ decimal\b",
    r"\bcomma-separated\b",
    r"\boutput format\b",
]
_NONMONOTONIC_PATTERNS = [
    r"\bhow many\b",
    r"\bexactly (?:one|two|three|\d+)\b",
    r"\bat least (?:one|two|three|\d+)\b",
    r"\bnumber of\b",
    r"\bcount\b",
    r"\blist all\b",
    r"\bpairs?\b",
    r"\bpairwise\b",
    r"\bmost (?:common|frequent)\b",
    r"\bleast (?:common|frequent)\b",
    r"\b(?:more|less) common than\b",
]


def classify_query_rules(query: str) -> tuple[str, str, str]:
    """Regex baseline over the question text. Returns (category, confidence, rationale)."""
    q = (query or "").lower()
    if not q.strip():
        return "none", "low", "empty question"
    hits = {
        "evidence_grounded": [p for p in _EVIDENCE_PATTERNS if re.search(p, q)],
        "format_completeness": [p for p in _FORMAT_PATTERNS if re.search(p, q)],
        "nonmonotonic_predicate": [p for p in _NONMONOTONIC_PATTERNS if re.search(p, q)],
    }
    # Fixed precedence: grounding, then exact counting, then format.
    for category in ("evidence_grounded", "nonmonotonic_predicate", "format_completeness"):
        matched = hits[category]
        if matched:
            confidence = "high" if len(matched) >= 2 else "medium"
            return category, confidence, f"matched {len(matched)} pattern(s): {matched[:3]}"
    return "none", "medium", "no pattern matched"


# -------------------------------------------------------------------------
# Router
# -------------------------------------------------------------------------


class QueryRouter:
    """Routes a query to a category, a depth, and an advisory.

    Args:
        mode: ``"llm"`` (one structured LM call) or ``"rules"`` (regex baseline).
        depth_policy: category -> depth. Defaults to ``DEFAULT_DEPTH_POLICY``.
        default_depth: depth for the ``none`` route, low-confidence decisions, and
            fallbacks. Shorthand for ``depth_policy["none"]``.
        min_confidence: decisions below this confidence are treated as ``none``.
        apply_depth: if False the RLM keeps its configured ``max_depth``
            (classification only, e.g. for a verifier-only condition).
        apply_advisory: if False no advisory message is injected.
        max_attempts: LM attempts before falling back (>= 1).
        max_query_chars: the question is middle-truncated to this length.
        preview_chars: characters of the context shown to the router (0 = none,
            which keeps routing independent of the payload).
        client: which LM handler client makes the call: ``"sub"`` (the sub-call
            model, the default) or ``"root"``.
    """

    def __init__(
        self,
        mode: RouterMode = "llm",
        depth_policy: Mapping[str, int] | str | None = None,
        default_depth: int | None = None,
        min_confidence: str = "medium",
        apply_depth: bool = True,
        apply_advisory: bool = True,
        max_attempts: int = 2,
        max_query_chars: int = 6000,
        preview_chars: int = 0,
        client: Literal["sub", "root"] = "sub",
    ):
        if mode not in ("llm", "rules"):
            raise ValueError(f"router mode must be 'llm' or 'rules', got {mode!r}")
        if min_confidence not in CONFIDENCES:
            raise ValueError(f"min_confidence must be one of {CONFIDENCES}")
        if client not in ("sub", "root"):
            raise ValueError("client must be 'sub' or 'root'")
        self.mode = mode
        self.depth_policy = parse_depth_policy(depth_policy)
        if default_depth is not None:
            self.depth_policy["none"] = int(default_depth)
        self.min_confidence = min_confidence
        self.apply_depth = apply_depth
        self.apply_advisory = apply_advisory
        self.max_attempts = max(1, int(max_attempts))
        self.max_query_chars = max_query_chars
        self.preview_chars = max(0, int(preview_chars))
        self.client = client

    def config(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "depth_policy": dict(self.depth_policy),
            "min_confidence": self.min_confidence,
            "apply_depth": self.apply_depth,
            "apply_advisory": self.apply_advisory,
            "max_attempts": self.max_attempts,
            "preview_chars": self.preview_chars,
            "client": self.client,
        }

    def build_messages(self, query: str, context: Any) -> list[dict[str, str]]:
        facts = describe_context(context)
        preview_block = ""
        if self.preview_chars and context is not None:
            text = context if isinstance(context, str) else str(context)
            preview_block = (
                f"\n- first {self.preview_chars} characters:\n{text[: self.preview_chars]}"
            )
        user = ROUTER_USER_TEMPLATE.format(
            query=truncate_middle(query or "", self.max_query_chars),
            preview_block=preview_block,
            **facts,
        )
        return [
            {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ]

    def _decide(
        self, category: str, confidence: str, rationale: str, source: str, **extra: Any
    ) -> RoutingDecision:
        below = _CONFIDENCE_RANK[confidence] < _CONFIDENCE_RANK[self.min_confidence]
        effective = "none" if below else category
        depth = self.depth_policy[effective]
        advisory = build_advisory(effective, depth) if self.apply_advisory else ""
        return RoutingDecision(
            category=category,
            confidence=confidence,
            effective_category=effective,
            depth=depth,
            rationale=rationale,
            source=source,
            advisory=advisory,
            **extra,
        )

    def route(
        self,
        query: str,
        context: Any = None,
        completion_fn: CompletionFn | None = None,
        usage_fn: Callable[[], dict[str, Any]] | None = None,
    ) -> RoutingDecision:
        """Route one query. ``completion_fn(messages) -> str`` is required in llm mode.

        ``usage_fn`` (optional) returns token/cost usage of the most recent call.
        """
        start = time.perf_counter()
        if self.mode == "rules":
            category, confidence, rationale = classify_query_rules(query)
            return self._decide(
                category, confidence, rationale, "rules", latency_s=time.perf_counter() - start
            )

        if completion_fn is None:
            raise ValueError("llm routing needs a completion_fn")

        messages = self.build_messages(query, context)
        raw = ""
        error: str | None = None
        usage_total: dict[str, Any] = {}
        for attempt in range(1, self.max_attempts + 1):
            try:
                raw = str(completion_fn(messages) or "")
                if usage_fn is not None:
                    _accumulate_usage(usage_total, usage_fn())
                data = extract_json_object(raw)
                category = normalize_category(data.get("category"))
                confidence = str(data.get("confidence", "")).strip().lower()
                if category is None or confidence not in CONFIDENCES:
                    raise ValueError(
                        f"invalid category/confidence: {data.get('category')!r}/{data.get('confidence')!r}"
                    )
                return self._decide(
                    category,
                    confidence,
                    str(data.get("rationale") or data.get("reasoning") or "").strip(),
                    "llm",
                    attempts=attempt,
                    raw_response=raw,
                    latency_s=time.perf_counter() - start,
                    usage=usage_total,
                )
            except Exception as exc:  # API failure or invalid reply
                error = f"{type(exc).__name__}: {exc}"
                if raw:
                    messages = messages[:2] + [
                        {"role": "assistant", "content": raw},
                        {"role": "user", "content": ROUTER_REPAIR_MESSAGE},
                    ]
        return self._decide(
            "none",
            "low",
            "routing failed; using the default depth",
            "fallback",
            attempts=self.max_attempts,
            raw_response=raw,
            error=error,
            latency_s=time.perf_counter() - start,
            usage=usage_total,
        )


def _accumulate_usage(total: dict[str, Any], usage: dict[str, Any] | None) -> None:
    for key, value in (usage or {}).items():
        if isinstance(value, (int, float)) and value is not None:
            total[key] = total.get(key, 0) + value

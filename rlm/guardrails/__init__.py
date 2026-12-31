"""Informed recursion: query-structure routing and targeted verification.

- ``QueryRouter`` classifies the question (LLM call or regex baseline) and maps
  the category to a recursion depth and a strategy advisory.
- ``TargetedVerifier`` checks the first submitted answer once and may send it
  back with concrete problems.

Pass them to ``RLM(router=..., verifier=...)``.
"""

from rlm.guardrails.router import (
    CATEGORIES,
    CONFIDENCES,
    DEFAULT_DEPTH_POLICY,
    QueryRouter,
    RoutingDecision,
    build_advisory,
    classify_query_rules,
    describe_context,
    parse_depth_policy,
)
from rlm.guardrails.verifier import (
    TARGETED_CATEGORIES,
    TargetedVerifier,
    VerificationRecord,
    VerificationResult,
)

__all__ = [
    "CATEGORIES",
    "CONFIDENCES",
    "DEFAULT_DEPTH_POLICY",
    "QueryRouter",
    "RoutingDecision",
    "build_advisory",
    "classify_query_rules",
    "describe_context",
    "parse_depth_policy",
    "TARGETED_CATEGORIES",
    "TargetedVerifier",
    "VerificationRecord",
    "VerificationResult",
]

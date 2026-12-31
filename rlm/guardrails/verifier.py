"""Targeted verification at the finalization boundary.

When the root model first submits an answer, the verifier may send it back
once with a list of concrete problems. Whatever is submitted next is accepted.

Checks run in stages and the first stage that finds problems decides:
1. Sanity checks (every category): empty answer, an error message or traceback
   instead of an answer, an unevaluated template such as ``{pairs}`` where
   ``pairs`` is a live REPL variable.
2. Targeted deterministic checks (routed categories only): JSON that does not
   parse when the question asks for JSON; SMILES that RDKit rejects when the
   question asks for SMILES and RDKit is installed.
3. Targeted LLM check (routed categories only): one structured call with a
   category-specific checklist, the draft, and the recent REPL cells.

A failing verifier never bounces: an LM error or an unparseable verdict is
recorded and the draft is accepted. Every outcome is recorded so the draft and
the final answer can both be scored, which measures the verifier's effect
within a single run.
"""

from __future__ import annotations

import ast
import json
import re
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from typing import Any

from rlm.guardrails._parse import extract_json_object, truncate_middle
from rlm.guardrails.prompts import (
    VERIFIER_BOUNCE_TEMPLATE,
    VERIFIER_CHECKLISTS,
    VERIFIER_SYSTEM_PROMPT,
    VERIFIER_USER_TEMPLATE,
)
from rlm.guardrails.router import CATEGORIES

TARGETED_CATEGORIES: tuple[str, ...] = (
    "nonmonotonic_predicate",
    "format_completeness",
    "evidence_grounded",
)
CompletionFn = Callable[[list[dict[str, str]]], str]

_SOLUTION_PREFIX = re.compile(r"^\s*solution\s*=\s*", re.IGNORECASE)
_PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)(?:[.\[(][^{}]*)?\}")


@dataclass
class VerificationRecord:
    """Everything needed to audit one verification decision."""

    category: str | None
    targeted: bool
    verdict: str  # "accept" | "revise" | "skipped" | "error"
    stage: str | None  # "sanity" | "deterministic" | "llm" | None
    issues: list[str] = field(default_factory=list)
    bounced: bool = False
    bounce_turn: int | None = None
    draft_answer: str = ""
    final_answer: str | None = None
    answer_changed: bool | None = None
    turns_after_bounce: int | None = None
    subcalls_after_bounce: int | None = None
    llm_raw_response: str = ""
    error: str | None = None
    latency_s: float = 0.0
    usage: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VerificationResult:
    should_bounce: bool
    message: str | None
    record: VerificationRecord


def _payload(answer: str) -> str:
    """Answer text without a leading ``solution =`` and code fences."""
    text = answer.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text.split("\n", 1)[1] if "\n" in text else text
    return _SOLUTION_PREFIX.sub("", text).strip()


def sanity_issues(answer: str, namespace_names: Iterable[str] = ()) -> list[str]:
    """Category-independent problems that are unambiguous."""
    text = (answer or "").strip()
    if not text:
        return ["The submitted answer is empty."]
    issues: list[str] = []
    if text.startswith("Error:") or "Traceback (most recent call last)" in text:
        issues.append("The submitted answer is an error message or traceback, not an answer.")
    names = set(namespace_names)
    placeholders = sorted({m.group(1) for m in _PLACEHOLDER.finditer(text)} & names)
    if placeholders:
        shown = ", ".join("{" + p + "}" for p in placeholders[:5])
        issues.append(
            f"The answer contains unevaluated template text ({shown}); these are REPL variable "
            "names, so the value was never substituted (use an f-string or str())."
        )
    return issues


def _query_requires_json(query: str) -> bool:
    return bool(re.search(r"\bjson\b", query, re.IGNORECASE))


def _query_requires_smiles(query: str) -> bool:
    return bool(re.search(r"\bsmiles\b", query, re.IGNORECASE))


def _literal(text: str) -> Any:
    try:
        return json.loads(text)
    except Exception:
        return ast.literal_eval(text)


def json_issues(query: str, answer: str) -> list[str]:
    if not _query_requires_json(query):
        return []
    payload = _payload(answer)
    if not payload.startswith(("{", "[")):
        return ["The question asks for JSON, but the answer is not a JSON object or array."]
    try:
        _literal(payload)
    except Exception as exc:
        return [f"The answer looks like JSON but does not parse: {type(exc).__name__}: {exc}"]
    return []


def smiles_issues(query: str, answer: str) -> list[str]:
    """Validate SMILES with RDKit. Returns [] when RDKit is unavailable."""
    if not _query_requires_smiles(query):
        return []
    try:
        from rdkit import Chem, RDLogger  # type: ignore[import-not-found]
    except Exception:
        return []
    RDLogger.DisableLog("rdApp.*")
    payload = _payload(answer).strip("'\"` ")
    try:
        parsed = _literal(payload)
        candidates = (
            [str(x) for x in parsed] if isinstance(parsed, (list, tuple)) else [str(parsed)]
        )
    except Exception:
        candidates = [payload]
    issues = []
    for smi in candidates:
        smi = smi.strip().strip("'\"` ")
        if not smi or " " in smi:
            continue  # not a single SMILES token; leave it to the LLM check
        mol = Chem.MolFromSmiles(smi, sanitize=False)
        if mol is None:
            issues.append(f"RDKit cannot parse the SMILES {smi!r} (syntax error).")
            continue
        problems = Chem.DetectChemistryProblems(mol)
        if problems:
            detail = "; ".join(p.Message() for p in problems[:3])
            issues.append(f"RDKit rejects the SMILES {smi!r}: {detail}")
    return issues


def format_trace(cells: list[dict[str, Any]], max_chars: int, per_field_chars: int = 2000) -> str:
    """Render the most recent REPL cells within a character budget (oldest first)."""
    rendered: list[str] = []
    used = 0
    for cell in reversed(cells):
        block = (
            f"--- turn {cell.get('turn', '?')} ---\n"
            f"code:\n{truncate_middle(str(cell.get('code', '')), per_field_chars)}\n"
            f"stdout:\n{truncate_middle(str(cell.get('stdout', '')).strip() or '(none)', per_field_chars)}"
        )
        stderr = str(cell.get("stderr", "")).strip()
        if stderr:
            block += f"\nstderr:\n{truncate_middle(stderr, per_field_chars // 2)}"
        if used + len(block) > max_chars and rendered:
            break
        rendered.append(block)
        used += len(block)
    if len(rendered) < len(cells):
        rendered.append(f"[{len(cells) - len(rendered)} earlier cell(s) omitted]")
    return "\n\n".join(reversed(rendered)) if rendered else "(no REPL cells)"


class TargetedVerifier:
    """One-shot verification of the first submitted answer.

    Args:
        categories: routed categories that get targeted checks; ``"all"`` also
            targets ``none`` (an untargeted-verification ablation).
        sanity_checks: run the category-independent sanity checks.
        deterministic_checks: run JSON/SMILES checks for targeted categories.
        llm_check: run the LLM checklist for targeted categories.
        max_trace_chars: budget for REPL cells shown to the LLM check.
        max_answer_chars: the draft is middle-truncated to this length.
        client: LM handler client for the LLM check: ``"sub"`` (default) or ``"root"``.
    """

    def __init__(
        self,
        categories: Iterable[str] | str = TARGETED_CATEGORIES,
        sanity_checks: bool = True,
        deterministic_checks: bool = True,
        llm_check: bool = True,
        max_trace_chars: int = 16000,
        max_answer_chars: int = 6000,
        client: str = "sub",
    ):
        if categories == "all":
            categories = CATEGORIES
        self.categories = tuple(categories)
        unknown = set(self.categories) - set(CATEGORIES)
        if unknown:
            raise ValueError(f"unknown verifier categories: {sorted(unknown)}")
        if client not in ("sub", "root"):
            raise ValueError("client must be 'sub' or 'root'")
        self.sanity_checks = sanity_checks
        self.deterministic_checks = deterministic_checks
        self.llm_check = llm_check
        self.max_trace_chars = max_trace_chars
        self.max_answer_chars = max_answer_chars
        self.client = client

    def config(self) -> dict[str, Any]:
        return {
            "categories": list(self.categories),
            "sanity_checks": self.sanity_checks,
            "deterministic_checks": self.deterministic_checks,
            "llm_check": self.llm_check,
            "max_trace_chars": self.max_trace_chars,
            "client": self.client,
        }

    def build_messages(
        self, query: str, draft_answer: str, category: str | None, cells: list[dict[str, Any]]
    ) -> list[dict[str, str]]:
        checklist = VERIFIER_CHECKLISTS.get(category or "none", VERIFIER_CHECKLISTS["none"])
        user = VERIFIER_USER_TEMPLATE.format(
            query=truncate_middle(query or "", 6000),
            draft=truncate_middle(draft_answer, self.max_answer_chars),
            checklist=checklist,
            trace=format_trace(cells, self.max_trace_chars),
        )
        return [
            {"role": "system", "content": VERIFIER_SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ]

    def verify(
        self,
        query: str,
        draft_answer: str,
        category: str | None,
        cells: list[dict[str, Any]] | None = None,
        namespace_names: Iterable[str] = (),
        completion_fn: CompletionFn | None = None,
        usage_fn: Callable[[], dict[str, Any]] | None = None,
    ) -> VerificationResult:
        start = time.perf_counter()
        cells = cells or []
        targeted = (category or "none") in self.categories
        record = VerificationRecord(
            category=category,
            targeted=targeted,
            verdict="accept",
            stage=None,
            draft_answer=draft_answer,
        )

        def finish(issues: list[str], stage: str | None) -> VerificationResult:
            record.latency_s = time.perf_counter() - start
            record.stage = stage
            if issues:
                record.verdict = "revise"
                record.issues = issues
                message = VERIFIER_BOUNCE_TEMPLATE.format(
                    issues="\n".join(f"{i}. {text}" for i, text in enumerate(issues, 1))
                )
                return VerificationResult(True, message, record)
            return VerificationResult(False, None, record)

        if self.sanity_checks:
            issues = sanity_issues(draft_answer, namespace_names)
            if issues:
                return finish(issues, "sanity")

        if not targeted:
            record.verdict = "skipped"
            return finish([], None)

        if self.deterministic_checks:
            issues = json_issues(query, draft_answer) + smiles_issues(query, draft_answer)
            if issues:
                return finish(issues, "deterministic")

        if not self.llm_check:
            return finish([], None)
        if completion_fn is None:
            record.verdict = "error"
            record.error = "llm_check enabled but no completion_fn"
            return finish([], None)

        try:
            raw = str(
                completion_fn(self.build_messages(query, draft_answer, category, cells)) or ""
            )
            record.llm_raw_response = raw
            if usage_fn is not None:
                record.usage = dict(usage_fn() or {})
            data = extract_json_object(raw)
            verdict = str(data.get("verdict", "")).strip().lower()
            raw_issues = data.get("issues") or []
            if isinstance(raw_issues, str):
                raw_issues = [raw_issues]
            issues = [str(x).strip() for x in raw_issues if str(x).strip()]
            if verdict not in ("accept", "revise"):
                raise ValueError(f"invalid verdict {data.get('verdict')!r}")
        except Exception as exc:
            record.verdict = "error"
            record.error = f"{type(exc).__name__}: {exc}"
            return finish([], None)

        if verdict == "accept" or not issues:
            return finish([], "llm")
        return finish(issues[:6], "llm")

"""LongCoT-mini loading and deterministic scoring.

Scoring applies one normalization to every condition: LongCoT verifiers read the
text after ``solution =``, and an RLM answer is often the bare value, so a
response without that marker is scored as ``"solution = " + response``. Nothing
else is tried. (The old Phase-B runner re-scored a wrong answer up to five
different ways, including RDKit canonicalization, which raised its accuracy
relative to runners that scored once.)

The upstream verifier can call an LLM judge for math and chemistry equivalence.
That makes scores depend on a second model and on API availability, so it is
off unless ``llm_fallback=True``.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
LONGCOT_ROOT = Path(os.environ.get("LONGCOT_ROOT", str(REPO_ROOT / "third_party" / "longcot")))
DOMAINS = ("logic", "math", "cs", "chemistry", "chess")


def _longcot_modules() -> dict[str, Any]:
    """Import the LongCoT verifier, from the installed package or the vendored source."""
    try:
        from longcot._parsing import extract_solution  # type: ignore[import-not-found]
        from longcot._types import (  # type: ignore[import-not-found]
            ChemistryVerifyOptions,
            MathVerifyOptions,
            Question,
            VerifyOptions,
        )
        from longcot._verifier import verify  # type: ignore[import-not-found]
    except ImportError:
        if str(LONGCOT_ROOT) not in sys.path:
            sys.path.insert(0, str(LONGCOT_ROOT))
        from src._parsing import extract_solution  # type: ignore[import-not-found]
        from src._types import (  # type: ignore[import-not-found]
            ChemistryVerifyOptions,
            MathVerifyOptions,
            Question,
            VerifyOptions,
        )
        from src._verifier import verify  # type: ignore[import-not-found]
    return {
        "extract_solution": extract_solution,
        "Question": Question,
        "VerifyOptions": VerifyOptions,
        "MathVerifyOptions": MathVerifyOptions,
        "ChemistryVerifyOptions": ChemistryVerifyOptions,
        "verify": verify,
    }


def load_questions(
    domains: tuple[str, ...] | list[str] = ("all",),
    per_domain: int = 10,
    data_root: Path | None = None,
) -> list[Any]:
    """Load LongCoT questions from ``<root>/src/data/<domain>/easy.json``."""
    mods = _longcot_modules()
    question_cls = mods["Question"]
    root = data_root or (LONGCOT_ROOT / "src" / "data")
    targets = DOMAINS if "all" in domains else tuple(d for d in domains if d in DOMAINS)
    questions = []
    for domain in targets:
        path = root / domain / "easy.json"
        if not path.exists():
            raise FileNotFoundError(
                f"LongCoT data not found at {path}. See README: 'LongCoT-mini'."
            )
        data = json.loads(path.read_text(encoding="utf-8"))
        items = data.get("questions", [])
        if per_domain > 0:
            items = items[:per_domain]
        for q in items:
            questions.append(
                question_cls(
                    question_id=str(q["question_id"]),
                    domain=domain,
                    difficulty="easy",
                    prompt=q["prompt"],
                    problem=q.get("problem"),
                    answer=q.get("answer"),
                )
            )
    return questions


def normalize_response(response: str | None) -> str:
    """The single normalization applied before verification."""
    text = (response or "").strip()
    if not text:
        return ""
    if _longcot_modules()["extract_solution"](text) is not None:
        return text
    return f"solution = {text}"


def score_response(question: Any, response: str | None, llm_fallback: bool = False) -> float:
    """Return 1.0 if the LongCoT verifier accepts the normalized response, else 0.0."""
    mods = _longcot_modules()
    candidate = normalize_response(response)
    if not candidate:
        return 0.0
    options = mods["VerifyOptions"](
        math=mods["MathVerifyOptions"](enable_fallback=llm_fallback),
        chemistry=mods["ChemistryVerifyOptions"](enable_fallback=llm_fallback),
    )
    try:
        return 1.0 if mods["verify"](question, candidate, options) else 0.0
    except Exception:
        return 0.0

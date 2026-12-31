"""Prompts for query-structure routing and targeted verification."""

# -------------------------------------------------------------------------
# Router
# -------------------------------------------------------------------------

ROUTER_SYSTEM_PROMPT = """You are the router of a long-context question-answering system. You see only the QUESTION and a few facts about the size and type of the context it will be answered from. You never see the context itself.

Classify the question by how its final answer can go wrong. Pick exactly one category:

"nonmonotonic_predicate": the answer is an exact count, an exact enumeration, a ranking by counts, or a list of items or pairs that satisfy exact conditions ("how many", "list all pairs where both ...", "exactly one", "at least two", "which label is most common"). Test: if a single borderline item were classified differently, could the final answer change?

"format_completeness": the answer must take a specific form, and the form is checked: exact notation, a required structure or prefix ("give the answer in the form solution = ..."), JSON, SMILES, a simplified fraction, or a fully worked final value of a multi-step derivation.

"evidence_grounded": the question asks what a specific provided artifact (a code repository, a document set, a dataset) actually contains or supports, and a model could answer it from general background knowledge instead of checking the artifact ("does this repository support X", "which function implements Y", "according to the documents ...").

"none": none of the above apply, for example open-ended summaries or simple lookups with no exactness, format, or grounding risk.

If two categories fit, pick the one that decides whether the final answer is right or wrong.

Reply with only a JSON object:
{"category": "<nonmonotonic_predicate|format_completeness|evidence_grounded|none>", "confidence": "<low|medium|high>", "rationale": "<one sentence>"}"""

ROUTER_USER_TEMPLATE = """QUESTION:
{query}

CONTEXT FACTS:
- type: {context_type}
- total length: {total_chars} characters
- items (list/dict entries or lines): {num_items}{preview_block}"""

ROUTER_REPAIR_MESSAGE = (
    "Your previous reply was not a valid JSON object with the required keys and values. "
    'Reply with only: {"category": "...", "confidence": "...", "rationale": "..."}'
)

# Advisories are strategy hints shown to the root model after routing. They are
# task-agnostic on purpose: no benchmark names, label sets, or dataset-specific tips.
ADVISORY_NONMONOTONIC = (
    "[Routing note] This question needs an exact count, enumeration, or set of items/pairs that meet "
    "exact conditions, so one misclassified item can change the answer. Recommended approach: label "
    "every relevant record{labeling_hint}, keep the per-record labels in a Python variable, apply the "
    "question's conditions in code (exactly / at least / before / after), and compute counts or pairs "
    "in Python instead of writing them out by hand.{recursion_hint}"
)
ADVISORY_FORMAT = (
    "[Routing note] This question requires the answer in a specific form. Recommended approach: compute "
    "the value in the REPL, then format it exactly as the question specifies (notation, structure, any "
    'required prefix). Set answer["content"] to the final formatted value, not to code or an '
    "unevaluated template."
)
ADVISORY_EVIDENCE = (
    "[Routing note] This question is about what the provided material actually contains. Recommended "
    "approach: search the context in the REPL (string or regex search), print the passages you rely on, "
    "and base the answer on them. If a sub-call's claim conflicts with text you printed, trust the "
    "printed text."
)

# -------------------------------------------------------------------------
# Verifier
# -------------------------------------------------------------------------

VERIFIER_SYSTEM_PROMPT = """You are a verifier for a system that answers questions by writing and running Python code over a long context. You get the QUESTION, the DRAFT ANSWER, and the most recent REPL cells with their output. Decide whether the draft should be sent back for one revision.

Rules:
- Report a problem only when the question, the draft, or the printed output shows it. Do not re-solve the task and do not guess.
- Each problem must be specific and checkable in the REPL (name the variable, record, condition, or format detail).
- Do not report style, wording, or verbosity.
- If you are not sure there is a problem, accept.

Reply with only a JSON object:
{"verdict": "accept" | "revise", "issues": ["<problem 1>", "..."]}
Use an empty list when the verdict is "accept"."""

VERIFIER_CHECKLISTS = {
    "nonmonotonic_predicate": (
        "This question needs an exact count, enumeration, or set of items/pairs meeting exact conditions. "
        "Check: (1) the final answer is the output of code, not hand-written; (2) the code applies every "
        "condition in the question exactly (e.g. 'exactly one' is not 'at least one'; date bounds; 'both "
        "users' vs 'one user'); (3) all records were processed, with no chunk skipped, truncated, or "
        "failed (look for errors or empty sub-call results); (4) the answer has the requested format."
    ),
    "format_completeness": (
        "This question requires a specific answer form. Check: (1) the draft matches the requested "
        "notation, structure, and any required prefix; (2) it is a final value, not code, a placeholder, "
        "or an unevaluated template; (3) it is complete (every requested part is present)."
    ),
    "evidence_grounded": (
        "This question is about what the provided material contains. Check: (1) the draft's claims are "
        "supported by text printed in the REPL output; (2) no claim contradicts printed evidence (e.g. a "
        "search that found nothing); (3) for multiple choice, the chosen option is the one the printed "
        "evidence supports."
    ),
    "none": (
        "Check: (1) the draft answers the question that was asked; (2) it does not contradict the printed "
        "REPL output; (3) it is a final answer, not code or an error message."
    ),
}

VERIFIER_USER_TEMPLATE = """QUESTION:
{query}

DRAFT ANSWER:
{draft}

WHAT TO CHECK:
{checklist}

RECENT REPL CELLS (oldest first):
{trace}"""

VERIFIER_BOUNCE_TEMPLATE = """Before this answer is accepted, a one-time verification pass flagged possible problems:
{issues}

Check each point in the REPL. Fix the answer if a point is correct; keep your answer if a point is wrong. Then submit again by setting answer["content"] and answer["ready"] = True. There is no further verification after this."""

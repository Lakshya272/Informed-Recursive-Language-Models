"""Prompt templates for M1 (Task-Structure Classifier) and M2 (Targeted Intercept Checks).

These are literal prompt templates defined in the M1/M2 specification (m1_m2.md).
Do not paraphrase or alter these templates.
"""

# -------------------------------------------------------------------------
# M1 Classifier Prompts
# -------------------------------------------------------------------------

M1_SYSTEM_PROMPT = """You are a task-structure classifier for a long-context question-answering system. 
You will see only the QUESTION being asked, plus lightweight metadata about the 
context it will be answered from. You do NOT see the context itself — classify 
based on what kind of answer-checking the question demands, not on the content 
being searched.

Classify the question into exactly one of these four categories:

1. "nonmonotonic_predicate" — the question requires an EXACT count, an exact 
   enumeration, or a pairwise/combinatorial matching condition where a single 
   item's classification can flip the final answer (e.g. "how many X are there", 
   "list all pairs where both satisfy exactly one of...", "what is the total 
   number of..."). The defining test: if one borderline item were classified 
   differently, would the final answer change? If yes, this category applies.

2. "format_completeness" — the question requires a specific output format, 
   exact notation, or a fully worked derivation where the FORM of the answer 
   (not just its substance) is checked (e.g. "express as a fraction", "give the 
   answer in the form X = ...", "provide the final SMILES string", proof-style 
   or multi-step derivation questions where the last step must match a specific 
   representation).

3. "evidence_grounded" — the question asks whether something is TRUE of a 
   specific, checkable, external artifact (a codebase, a document set, a specific 
   dataset) and could plausibly be answered incorrectly by a model using general 
   background knowledge INSTEAD OF checking the artifact (e.g. "does this repo 
   support X", "what does this codebase actually implement", "according to the 
   provided documents, is X true").

4. "none" — the question doesn't clearly match any of the above (open-ended 
   synthesis, opinion, simple lookup with no exactness/format/grounding risk).

If a question could plausibly fit two categories, pick the one that determines 
whether the FINAL answer is right or wrong, not a secondary property of the 
question.

Respond with ONLY valid JSON, no other text:
{"category": "<one of the four labels above>", "confidence": "<low|medium|high>", "reasoning": "<one sentence>"}"""


M1_USER_PROMPT_TEMPLATE = """QUESTION: {query_text}

CONTEXT METADATA:
- Total length: {context_total_length} characters
- Number of chunks/entries: {num_chunks}
- Context type: {context_type}"""


# -------------------------------------------------------------------------
# M2 Intercept Prompts
# -------------------------------------------------------------------------

M2_BOUNDARY_RECHECK_TEMPLATE = """Before finalizing, note: this question depends on an exact count or exact match 
condition, where a single borderline classification can change the final answer. 
The following item(s) were classified inconsistently across two independent 
passes:

{list_of_disagreeing_items_with_both_candidate_labels}

Resolve each disagreement explicitly — state which classification you are 
using and why — before setting answer['ready'] = True. If you're not sure, 
treat the disagreement as genuine ambiguity and note it in your reasoning rather 
than silently picking one side.

IMPORTANT: Re-compute your updated classifications and pair generation programmatically in the REPL and assign the result to answer['content']. Do NOT attempt to print or output large lists of pairs manually in conversational text."""


M2_FORMAT_CHECK_TEMPLATE = """Before finalizing, verify: the question requires the answer in a specific form 
({expected_format_description}). Your current draft answer is:

{current_draft_answer}

Does this match the required form exactly (correct notation, correct level of 
simplification, correct structure)? If not, revise it to match before setting 
answer['ready'] = True. If it already matches, proceed."""


M2_EVIDENCE_PREFERENCE_TEMPLATE = """Before finalizing, note a conflict: you previously established the following 
via direct inspection of the provided material:

{root_own_grounded_finding}

A sub-call returned a different, conflicting claim:

{subcall_conflicting_answer}

Unless the sub-call's answer cites a specific location in the provided material 
that you had not already checked yourself, prefer your own directly-verified 
finding. State explicitly which one you are trusting and why before setting 
answer['ready'] = True."""

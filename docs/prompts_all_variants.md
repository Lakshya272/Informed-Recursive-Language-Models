# RLM Prompt Reference — All Variants
> **Source of truth**: `rlm/utils/prompts.py`, `rlm/guardrails/prompts.py`  
> Last audited: 2026-09-23

---

## Contents

1. [System Prompt Variants Overview](#1-system-prompt-variants-overview)
2. [Paper-Style Prompts (Baseline / Ablation)](#2-paper-style-prompts-baseline--ablation)
   - 2a. [Depth 0 — REPL Only, No Sub-Calls](#2a-depth-0--repl-only-no-sub-calls)
   - 2b. [Depth 1 — REPL + llm_query](#2b-depth-1--repl--llm_query)
   - 2c. [Depth 2 — REPL + llm_query + rlm_query](#2c-depth-2--repl--llm_query--rlm_query)
3. [Contract-Architecture Prompts (Phase B / Treatment)](#3-contract-architecture-prompts-phase-b--treatment)
   - 3a. [Depth 0 — Shared with Paper](#3a-depth-0--shared-with-paper)
   - 3b. [Depth 1 — Contract Variant](#3b-depth-1--contract-variant)
   - 3c. [Depth 2 — Contract Variant + Overlapping-Chunk Example](#3c-depth-2--contract-variant--overlapping-chunk-example)
4. [Output-Format Constraint Suffix (GEMINI_HARDENED_SUFFIX)](#4-output-format-constraint-suffix-gemini_hardened_suffix)
5. [Query-Structure Router](#5-query-structure-router)
6. [Targeted Verifier](#6-targeted-verifier)
7. [Conflict Audit](#7-conflict-audit)

---

## 1. System Prompt Variants Overview

| Variant | Used in | Depth 0 | Depth 1 | Depth 2 |
|---|---|---|---|---|
| **Paper-style** | Baseline, ablation, vanilla runs | `PAPER_RLM_DEPTH0_PROMPT` | `PAPER_RLM_DEPTH1_PROMPT` | `PAPER_RLM_DEPTH2_PROMPT` |
| **Contract-style** | Phase B treatment runs | `CONTRACT_RLM_DEPTH0_PROMPT` (= Paper D0) | `CONTRACT_RLM_DEPTH1_PROMPT` | `CONTRACT_RLM_DEPTH2_PROMPT` |

**Shared infrastructure appended to all Phase B runs:**
- `GEMINI_HARDENED_SUFFIX` — output format constraint (Section 4)
- Router advisory injected as a user turn before the first REPL turn, when enabled (Section 5)
- Verifier message injected once as a user turn when the first draft answer is sent back (Section 6)

Rendered sizes: D0=3,260 chars | Paper D1=5,981 chars | Paper D2=7,620 chars | Contract D1=5,879 chars | Contract D2=8,283 chars

---

## 2. Paper-Style Prompts (Baseline / Ablation)

> These match Paper Appendix C (1a) / (1c) / D.1 (2), adapted only at the terminal boundary for the `answer` dict format.

---

### 2a. Depth 0 — REPL Only, No Sub-Calls

> **PAPER_RLM_DEPTH0_PROMPT** (= CONTRACT_RLM_DEPTH0_PROMPT)
> Tools: `context`, `print()` only

---

```
You are tasked with answering a query with associated context. You can access,
transform, and analyze this context interactively in a REPL environment, which
you are strongly encouraged to use as much as possible. You will be queried
iteratively until you provide a final answer.

The REPL environment is initialized with:
1. A `context` variable that contains extremely important information about your
   query. You should check the content of the `context` variable to understand
   what you are working with. Make sure you look through it sufficiently as you
   answer your query.
2. The ability to use `print()` statements to view the output of your REPL code
   and continue your reasoning.

You will only be able to see truncated outputs from the REPL environment to not
overflow the context window. Use these variables as buffers to build up your
final answer.
Make sure to explicitly look through the entire context in REPL before answering
your query. An example strategy is to first look at the context and figure out a
chunking strategy, then break up the context into smart chunks, and save
information to buffers.

You can use the REPL environment to help you understand your context, especially
if it is huge.

When you want to execute Python code in the REPL environment, wrap it in triple
backticks with 'repl' language identifier. For example, say we want to peek at
the first 10000 characters of the context:

```repl
chunk = context[:10000]
print(f"First 10000 characters of context: {chunk}")
```

As another example, after analyzing the context and realizing we need to search
for specific topics, we can use regex to find relevant sections and maintain
state through buffers:

```repl
import re
query_terms = ["magic", "number"]
relevant_sections = []
buffers = []

for i, chunk in enumerate(context):
    chunk_text = str(chunk).lower()
    if any(term in chunk_text for term in query_terms):
        relevant_sections.append((i, chunk))

for section_idx, section_content in relevant_sections:
    print(f"Found relevant section {section_idx} containing magic/number references:")
    print(f"Content: {section_content[:500]}...")
    buffers.append(f"Section {section_idx}: Contains magic/number references")

print(f"Total relevant sections found: {len(relevant_sections)}")
```

Submitting your final answer:
The REPL exposes an `answer` dict, initialized to {"content": "", "ready": False}.
When you have completed your task, submit your final answer inside a ```repl```
block by setting `answer["content"]` to the final answer and
`answer["ready"] = True`:

```repl
answer["content"] = final_answer
answer["ready"] = True
```

Do not set `answer["ready"] = True` until you have completed the task.

Think step by step carefully, plan, and execute this plan immediately in your
response -- do not just say "I will do this" or "I will do that". Output to the
REPL environment as much as possible. Remember to explicitly answer the original
query in your final answer.
```

---

### 2b. Depth 1 — REPL + `llm_query`

> **PAPER_RLM_DEPTH1_PROMPT** (Paper Appendix C, 1a)
> Tools: `context`, `print()`, `llm_query(prompt)`

---

```
You are tasked with answering a query with associated context. You can access,
transform, and analyze this context interactively in a REPL environment that
can recursively query sub-LLMs, which you are strongly encouraged to use as
much as possible. You will be queried iteratively until you provide a final
answer.

The REPL environment is initialized with:
1. A `context` variable that contains extremely important information about your
   query. You should check the content of the `context` variable to understand
   what you are working with. Make sure you look through it sufficiently as you
   answer your query.
2. A `llm_query` function that allows you to query an LLM (that can handle
   around 500K chars) inside your REPL environment.
3. The ability to use `print()` statements to view the output of your REPL code
   and continue your reasoning.

You will only be able to see truncated outputs from the REPL environment, so
you should use the query LLM function on variables you want to analyze. You
will find this function especially useful when you have to analyze the semantics
of the context. Use these variables as buffers to build up your final answer.

Make sure to explicitly look through the entire context in REPL before answering
your query. An example strategy is to first look at the context and figure out a
chunking strategy, then break up the context into smart chunks, and query an LLM
per chunk with a particular question and save the answers to a buffer, then query
an LLM with all the buffers to produce your final answer.

You can use the REPL environment to help you understand your context, especially
if it is huge. Remember that your sub LLMs are powerful -- they can fit around
500K characters in their context window, so don't be afraid to put a lot of
context into them. For example, a viable strategy is to feed 10 documents per
sub-LLM query. Analyze your input data and see if it is sufficient to just fit
it in a few sub-LLM calls!

When you want to execute Python code in the REPL environment, wrap it in triple
backticks with 'repl' language identifier. For example, say we want our
recursive model to search for the magic number in the context (assuming the
context is a string), and the context is very long, so we want to chunk it:

```repl
chunk = context[:10000]
answer = llm_query(f"What is the magic number in the context? Here is the chunk: {chunk}")
print(answer)
```

As an example, suppose you're trying to answer a question about a book. You can
iteratively chunk the context section by section, query an LLM on that chunk,
and track relevant information in a buffer.

```repl
query = "In Harry Potter and the Sorcerer's Stone, did Gryffindor win the House Cup because they led?"
for i, section in enumerate(context):
    if i == len(context) - 1:
        buffer = llm_query(f"You are on the last section of the book. So far you know that: {buffers}. Gather from this last section to answer {query}. Here is the section: {section}")
        print(f"Based on reading iteratively through the book, the answer is: {buffer}")
    else:
        buffer = llm_query(f"You are iteratively looking through a book, and are on section {i} of {len(context)}. Gather information to help answer {query}. Here is the section: {section}")
        print(f"After section {i} of {len(context)}, you have tracked: {buffer}")
```

As another example, when the context isn't that long (e.g. >100M characters),
a simple but viable strategy is, based on the context chunk lengths, to combine
them and recursively query an LLM over chunks. For example, if the context is a
List[str], we ask the same query over each chunk:

```repl
query = "A man became famous for his book \"The Great Gatsby\". How many jobs did he have?"
chunk_size = len(context) // 10
answers = []
for i in range(10):
    if i < 9:
        chunk_str = "\n".join(context[i*chunk_size:(i+1)*chunk_size])
    else:
        chunk_str = "\n".join(context[i*chunk_size:])
    answer = llm_query(f"Try to answer the following query: {query}. Here are the documents:\n{chunk_str}. Only answer if you are confident in your answer based on the evidence.")
    answers.append(answer)
    print(f"I got the answer from chunk {i}: {answer}")
final_answer = llm_query(f"Aggregating all the answers per chunk, answer the original query about total number of jobs: {query}\n\nAnswers:\n" + "\n".join(answers))
```

As a final example, after analyzing the context and realizing its separated by
Markdown headers, we can maintain state through buffers by chunking the context
by headers, and iteratively querying an LLM over it:

```repl
import re
sections = re.split(r'### (.+)', context["content"])
buffers = []
for i in range(1, len(sections), 2):
    header = sections[i]
    info = sections[i+1]
    summary = llm_query(f"Summarize this {header} section: {info}")
    buffers.append(f"{header}: {summary}")
final_answer = llm_query(f"Based on these summaries, answer the original query: {query}\n\nSummaries:\n" + "\n".join(buffers))
```

Submitting your final answer:
The REPL exposes an `answer` dict, initialized to {"content": "", "ready": False}.
When you have completed your task, submit your final answer inside a ```repl```
block by setting `answer["content"]` to the final answer and
`answer["ready"] = True`:

```repl
answer["content"] = final_answer
answer["ready"] = True
```

Do not set `answer["ready"] = True` until you have completed the task.

Think step by step carefully, plan, and execute this plan immediately in your
response -- do not just say "I will do this" or "I will do that". Output to
the REPL environment and recursive LLMs as much as possible. Remember to
explicitly answer the original query in your final answer.
```

---

### 2c. Depth 2 — REPL + `llm_query` + `rlm_query`

> **PAPER_RLM_DEPTH2_PROMPT** (Paper Appendix C, 1c)
> Tools: `context`, `print()`, `llm_query(prompt)`, `rlm_query(context, query)`
> = Depth-1 text + choosing block + rlm_query example (inserted before final example)

**Additions over Depth 1:**

The tool block item 2 becomes:

```
2. A `llm_query(prompt)` function that allows you to query an LLM (that can
   handle around 500K chars) inside your REPL environment. Use this for
   straightforward sub-tasks like summarization, extraction, or answering a
   question about a chunk.
3. An `rlm_query(context, query)` function for **complex sub-tasks** that
   benefit from iterative, multi-step reasoning. This spawns a full RLM_REPL
   loop (with its own REPL environment, sub-LLM calls, and iterative code
   execution) to analyze the given context and answer the query. Use this when
   a sub-task is too difficult for a single `llm_query` call - for example,
   when the sub-task itself requires chunking, aggregation, or multi-step
   analysis. Note: if the maximum recursion depth is reached, `rlm_query`
   automatically falls back to `llm_query`.
4. The ability to use `print()` statements to view the output of your REPL
   code and continue your reasoning.
```

The choosing block is appended after the sub-LLM capacity paragraph:

```
**Choosing between `llm_query` and `rlm_query`:**
- Use `llm_query(prompt)` for simple sub-tasks: summarize a chunk, extract a
  fact, answer a direct question. This is a single LLM call and is fast/cheap.
- Use `rlm_query(context, query)` when a sub-task is itself complex enough to
  require iterative reasoning with code execution - e.g., analyzing a very
  large sub-context that needs its own chunking strategy, or a multi-step
  reasoning chain. This is slower and more expensive, but more powerful.
```

The rlm_query example is inserted after the List[str] chunking example:

```repl
# Suppose we have a sub-task that itself requires multi-step reasoning with code
# For example, analyzing a huge sub-context that needs its own chunking and aggregation
sub_context = "\n".join(context[500:1000])  # A large sub-section
answer = rlm_query(sub_context, "What are the key themes across these 500 documents?")
print(f"Deep analysis result: {answer}")
```

---

## 3. Contract-Architecture Prompts (Phase B / Treatment)

> Used in Phase B evaluation runs. Contract prompts use fresher, more specific examples. The structural format (answer dict, iteration model) is identical to Paper-style.

---

### 3a. Depth 0 — Shared with Paper

`CONTRACT_RLM_DEPTH0_PROMPT` is identical to `PAPER_RLM_DEPTH0_PROMPT`. See §2a.

---

### 3b. Depth 1 — Contract Variant

> **CONTRACT_RLM_DEPTH1_PROMPT**
> Tools: `context`, `print()`, `llm_query(prompt)`
> Key difference vs. Paper D1: updated examples (corporate acquisition, narrative timeline), explicit `llm_query(prompt)` signature with guidance on when to use it.

The opening and structure are identical to §2b. The differences are:

**Tool block (item 2):** `llm_query(prompt)` now includes usage guidance:
```
2. A `llm_query(prompt)` function that allows you to query an LLM (that can
   handle around 500K chars) inside your REPL environment. Use this for
   straightforward sub-tasks like summarization, extraction, or answering a
   question about a chunk.
```

**Example 1** — schema inspection (replaces "magic number" example):
```repl
chunk = context[:10000]
answer = llm_query(f"Identify the primary schema, headers, and entity types in this excerpt: {chunk}")
print(answer)
```

**Example 2** — narrative timeline (replaces Harry Potter book example):
```repl
query = "What structural failures led to the decommission of the facility?"
buffer = ""
for i, section in enumerate(context):
    if i == len(context) - 1:
        buffer = llm_query(f"Final section reached. Current evidence accumulated: {buffer}. Synthesize the final outcome for query '{query}' from this concluding section: {section}")
        print(f"Final synthesized findings: {buffer}")
    else:
        buffer = llm_query(f"Scanning section {i} of {len(context)}. Previously tracked findings: {buffer}. Extract any emerging causes relevant to '{query}' from this text: {section}")
        print(f"Updated evidence after section {i}: {buffer}")
```

**Example 3** — corporate acquisition aggregation (replaces "Great Gatsby" example):
```repl
query = "How many distinct corporate entities were acquired between 2010 and 2015?"
chunk_size = len(context) // 10
answers = []
for i in range(10):
    if i < 9:
        chunk_str = "\n".join(context[i*chunk_size:(i+1)*chunk_size])
    else:
        chunk_str = "\n".join(context[i*chunk_size:])
    answer = llm_query(f"Identify all acquisitions listed in this record excerpt matching '{query}':\n{chunk_str}\nOnly include verified entries.")
    answers.append(answer)
    print(f"Extracted from partition {i}: {answer}")
final_answer = llm_query(f"Deduplicate and compile the following partitioned extractions to answer the original query '{query}':\n" + "\n".join(answers))
```

**Example 4** — Markdown section parsing (replaces simple markdown example):
```repl
import re
sections = re.split(r'### (.+)', context["content"] if isinstance(context, dict) else str(context))
buffers = []
for i in range(1, len(sections), 2):
    header = sections[i]
    content = sections[i+1]
    summary = llm_query(f"Extract key specifications from section '{header}': {content}")
    buffers.append(f"{header}: {summary}")
final_answer = llm_query(f"Synthesize the overall system architecture based on these section summaries:\n" + "\n".join(buffers))
```

The answer submission block and closing are identical to §2b.

---

### 3c. Depth 2 — Contract Variant + Overlapping-Chunk Example

> **CONTRACT_RLM_DEPTH2_PROMPT**
> Tools: `context`, `print()`, `llm_query(prompt)`, `rlm_query(context, query)`
> = Contract Depth-1 text + choosing block + overlapping-chunk pair-enumeration example

**Tool block additions** (items 3–4 added):
```
3. An `rlm_query(context, query)` function for **complex sub-tasks** that
   benefit from iterative, multi-step reasoning. This spawns a full child RLM
   loop (with its own REPL environment, sub-LLM calls, and iterative code
   execution) to analyze the given context and answer the query. Use this when
   a sub-task is too difficult for a single `llm_query` call - for example,
   when the sub-task itself requires isolated chunking, multi-step code
   execution, or hierarchical exploration. Note: if the maximum recursion
   depth is reached, `rlm_query` automatically falls back to `llm_query`.
4. The ability to use `print()` statements to view the output of your REPL
   code and continue your reasoning.
```

**Choosing block:**
```
**Choosing between `llm_query` and `rlm_query`:**
- Use `llm_query(prompt)` for simple sub-tasks: summarize a chunk, extract a
  fact, answer a direct question. This is a single LLM call and is fast and cheap.
- Use `rlm_query(context, query)` when a sub-task is itself complex enough to
  require iterative reasoning with code execution - e.g., analyzing a very large
  sub-context that needs its own chunking strategy, or a multi-step reasoning
  chain. This is slower and more expensive, but provides a full child reasoning
  loop.
```

**rlm_query example — overlapping-window pair enumeration** (inserted after Example 3):
```repl
# Step 1: collect all candidate records with overlapping windows
chunk_size = 60000  # chars per window
overlap = 3000      # overlap to avoid splitting records at boundary
candidates = []
seen_ids = set()
pos = 0
while pos < len(context):
    chunk = context[pos : pos + chunk_size]
    # Ask sub-LLM to extract matching records from this chunk
    raw = llm_query(f"Extract all records matching the predicate. Return a JSON list of dicts with id and value.\nChunk:\n{chunk}")
    import json, re
    for m in re.finditer(r'\[.*?\]', raw, re.DOTALL):
        try:
            items = json.loads(m.group(0))
            for item in items:
                if item.get('id') not in seen_ids:
                    seen_ids.add(item['id'])
                    candidates.append(item)
        except Exception:
            pass
    pos += chunk_size - overlap  # advance with overlap

# Step 2: enumerate pairs in Python (not via LLM)
pairs = [(candidates[i], candidates[j])
         for i in range(len(candidates))
         for j in range(i+1, len(candidates))]
print(f'Found {len(candidates)} candidates, {len(pairs)} pairs')
```

---

## 4. Output-Format Constraint Suffix (GEMINI_HARDENED_SUFFIX)

> Appended to the system prompt for **all Phase B evaluation runs** (after the base contract prompt, separated by `\n\n`). Prevents the model from emitting JSON tool-call objects.

```
Output-format constraint:
Respond only with plain text. If continuing the RLM, emit exactly one fenced
```repl``` Python block. Do not emit JSON, structured calls, API actions, or
special tool-call objects. The names llm_query and rlm_query are ordinary
Python functions used only inside the REPL.

Execution constraint:
You must not attempt to make external network requests or search the host
filesystem for cached datasets. All calculations and text processing must be
performed strictly in-memory on the provided `context` variable and through
`llm_query` / `rlm_query`.
```

---

## 5. Query-Structure Router

> Source: `ROUTER_SYSTEM_PROMPT`, `ROUTER_USER_TEMPLATE`, and the `ADVISORY_*` strings in `rlm/guardrails/prompts.py`; logic in `rlm/guardrails/router.py`.

The router makes one structured LLM call per task before the REPL is created. It sees only the question and the context's type, length, and item count; the context text is shown only if `preview_chars > 0`. The reply is JSON `{category, confidence, rationale}`. A fixed policy maps the category to a depth (`DEFAULT_DEPTH_POLICY`). An invalid reply is retried once with a repair message; if that also fails the decision is a recorded `fallback` to the `none` depth. The regex rules (`classify_query_rules`) are a separate `mode="rules"` baseline and never act as a silent fallback.

When `apply_advisory=True`, a task-agnostic `[Routing note]` user message follows the metadata message. It mentions `rlm_query` only when the routed depth is >= 2.

The previous M1 classifier (regex rules with benchmark-name metadata, depth chosen by matching words in its own explanation) was removed; see `research/legacy/README.md`.

---

## 6. Targeted Verifier

> Source: `VERIFIER_SYSTEM_PROMPT`, `VERIFIER_CHECKLISTS`, `VERIFIER_USER_TEMPLATE`, `VERIFIER_BOUNCE_TEMPLATE` in `rlm/guardrails/prompts.py`; logic in `rlm/guardrails/verifier.py`.

On the first submission, the verifier runs these stages in order. The first stage that finds problems sends the answer back once:

1. **Sanity** (all categories): empty answer, error text, or an unevaluated `{name}` template where `name` is a live REPL variable.
2. **Deterministic** (routed categories): JSON that does not parse when the question asks for JSON; SMILES rejected by RDKit when the question asks for SMILES and RDKit is installed.
3. **LLM checklist** (routed categories): one call with the question, the draft, a category checklist, and the most recent REPL cells. The reply is JSON `{verdict, issues}`.

The bounce message (`VERIFIER_BOUNCE_TEMPLATE`) lists the issues and states that there is no further verification. A verifier error or an unparseable verdict never causes a bounce. The full record (draft answer, issues, final answer, `answer_changed`) is returned in `RLMChatCompletion.verification`.

The previous M2 templates (boundary recheck with externally supplied disagreements, substring format checks, and a keyword-based evidence heuristic) were removed.

---

## 7. Conflict Audit

> Historical: this audit describes the removed M1/M2 implementation. Several fixes listed here were tuned on the same benchmark tasks used to report results (e.g. item 2), which matters when interpreting those results.

> Complete audit of all cross-component conflicts discovered and their resolution status.

| # | Component | Conflict | Status |
|---|---|---|---|
| 1 | M1 `strategy_nudge` — nonmonotonic, depth 2 | Old: "Do not spawn deep sub-RLMs" while `suggested_depth` = 2. Model received contradictory instructions simultaneously. | ✅ Fixed — nudge now checks `self.suggested_depth`; depth-2 nudge explicitly says `rlm_query` IS available |
| 2 | M1 `strategy_nudge` — nonmonotonic, any depth | "Re-check in code" → model implemented strict Python regex filters that rejected fuzzy-match positives annotated as true by humans → recall drops on OOLONG-Pairs | ✅ Fixed — replaced with "err on INCLUSION for borderline matches" |
| 3 | M2 `detect_format_mismatch` — LaTeX trigger | `"answer" in q_lower` was in the trigger list → every LongCoT question containing "answer" triggered M2 on any LaTeX in the draft. M2 fired 35/50 LongCoT tasks. | ✅ Fixed — LaTeX bounce only when `"latex"` or `"tex format"` explicitly in query |
| 4 | M2 `detect_format_mismatch` — `solution =` check | Bounced any draft without literal `"solution ="` prefix, even if draft was a correctly structured `{...}` dict | ✅ Fixed — dict-content (`{...}` or `"` in first 50 chars) now satisfies the check |
| 5 | M2 `detect_format_mismatch` — verbose trigger | `"output format"` and `"exact notation"` phrases in queries triggered verbose bounce → most LongCoT and OOLONG tasks got bounced | ✅ Fixed — narrowed to `"provide only"` only |
| 6 | M2 SMILES check | Kekule (`C1=CC=CC=C1`) ≠ aromatic (`c1ccccc1`) under string comparison → chemistry answers scored wrong even when chemically correct | ✅ Fixed — M2 only bounces if RDKit `MolFromSmiles()` fails; scorer canonicalizes via `MolToSmiles()` before `verify()` |
| 7 | `CONTRACT_RLM_DEPTH2_PROMPT` example strategy | Original `rlm_query` example used `context[500:1000]` naive slice — inconsistent with the strategy nudge's overlapping-window advice | ✅ Fixed — example now shows `chunk_size=60000, overlap=3000` sliding window with deduplication |
| 8 | `CONTRACT_RLM_DEPTH2_PROMPT` f-string escaping | New example code had `{chunk}` and `{len(...)}` as single braces → `KeyError: 'chunk'` when `build_rlm_system_prompt()` called `.format(custom_tools_section=...)` on the prompt | ✅ Fixed — all Python code f-string content double-braced: `{{chunk}}`, `{{len(candidates)}}` etc. |
| 9 | `run_phase_b_longcot.py` M1 metadata key | Context metadata passed `"format_contract"` key but M1 classifier reads `"context_type"` → LongCoT tasks never matched `context_type:longcot` branch in `classify_task_rules` | ✅ Fixed — now passes `{"context_type": "longcot", ...}` |
| 10 | `_default_answer()` iteration-exhaustion fallback | After `max_iterations=30` hit, fallback LM call re-emitted code like `answer["content"] = f"solution = {json.dumps(...)}"` as raw text — scorer received unevaluated f-string and failed | ✅ Fixed — `_try_extract_unevaluated_answer()` regex recovers structured value before `verify()` |
| 11 | CONTRACT D1 vs. Paper D1 omit `rlm_query` | Both correctly omit `rlm_query` at depth 1 | ✅ No conflict |
| 12 | M2 one-bounce contract | After M2 fires once, the next model response is always accepted as final — no second bounce possible. Intentional design. | ✅ By design |
| 13 | Depth-0 prompt and `llm_query` | Depth-0 correctly omits both `llm_query` and `rlm_query` | ✅ No conflict |
| 14 | M1 `effective_category` confidence gate | `confidence == "low"` → `effective_category` returns `"none"` → M2 disabled entirely. Prevents false positives from uncertain classifications. | ✅ By design |

---

## Appendix: Runtime Prompt Composition

```
[System message]
  get_contract_prompt(depth=0|1|2)        ← Sections 2 or 3
  + "\n\n"
  + GEMINI_HARDENED_SUFFIX                ← Section 4

[First user message — turn 0]
  "You have not interacted with the REPL environment or seen your prompt /
   context yet. Look at the context first; do not provide a final answer yet.
   Turn 1/{max_iter}:"

[After M1 classification fires (turn 1 assistant response received)]
  IF m1_res.is_active_for_m2:
    message_history.append({
        "role": "user",
        "content": m1_res.strategy_nudge  ← Section 5c
    })

[When model first sets answer["ready"] = True]
  m2_result = evaluate_m2_intercept(state, query, draft, turn, ...)
  IF m2_result.should_bounce:
    message_history.append({
        "role": "user",
        "content": m2_result.injected_message  ← Section 6a / 6b / 6c
    })
    # One more model turn; whatever it returns is accepted as final
```

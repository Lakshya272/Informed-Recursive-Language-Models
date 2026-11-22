# Depth-2 OOLONG: problem statement and work log

Scope: **after** the Vertex Gemini 3.8 Flash depth-1 n=50 run, through the paper-style `rlm_query(context, query)` plumbing and n=1 smoke. Depth-1 itself is only the baseline we compare against.

Work tree for this depth-2 work: `rlm-main-openai-vertex` (venv: `rlm-main\.venv`). Not a git repo.

### Why two trees (`rlm-main` vs `rlm-main-openai-vertex`)

This Grok session **did not** create `rlm-main-openai-vertex`. It was already on disk when Codex/resume picked it up.

- **`rlm-main`**: original checkout + venv. Depth-1 Lightning/paper-aligned runs and an older Vertex-native client live here. Its `run_oolong.py` still **hardcodes `max_depth=1`**. Launching depth-2 from this tree is what caused the argparse error.
- **`rlm-main-openai-vertex`**: fork/copy used for Vertex **OpenAI-compatible** Chat Completions, `gemini_hardened`, `--max-depth`, and the depth-2 results under `results/vertex_openai_baseline/`. All code changes below are **only** in this tree.

Same Python env (`rlm-main\.venv`). Do not mix: eval cwd + `PYTHONPATH` must be `rlm-main-openai-vertex` for depth-2.

---

## Baseline we started from (not redone)

Depth-1 n=50, same OOLONG `trec_coarse` slice, `max_depth=1`, `gemini_hardened`:

`results/vertex_openai_baseline/20260905T030910Z__vertex_openai__trec_coarse__ctx131072__n50__seed42`

| | |
|---|---|
| Mean score | 0.743 |
| Completed | 50/50 |
| Cost | $1.91 |
| Subcalls | 490, all `llm_query` |
| Time | ~63 min |

At `max_depth=1`, `rlm_query` is not a recursive child: `subcall_fn` is never attached, so `rlm_query` falls back to `llm_query` (one-shot LM, **no REPL**). Root still has a REPL. That run is **valid** and was **not** rerun.

---

## Problem statement

The paper’s main Table 1 is depth 1. Depth **>1** is a different condition (Appendix C **(1c)**):

- Root has a REPL.
- `llm_query(prompt)` = cheap one-shot sub-LM, **no REPL**.
- `rlm_query(context, query)` = spawn a **child RLM with its own REPL**. First argument is loaded as the child’s `context` variable; second is the question. Use when a sub-task needs iterative code / chunking. At max recursion it falls back to a single LM call.

What we needed for a real depth-2 eval:

1. `max_depth=2` so a child RLM is actually allowed.
2. A prompt that **tells the model** `rlm_query` exists and that the child gets a REPL (the (1c) diff, not just a flag).
3. An implementation of `rlm_query` that matches the paper’s **two arguments** (`context` vs `query`), not a single dumped string.

Until those three line up, “run depth=2” is not the paper’s depth>1 condition.

---

## What we did, in order

### 1. Flip `max_depth` only (Codex)

Codex added `--max-depth` / `--prompt-variant` on `research/eval/run_oolong.py`. Same short system prompt as depth 1 (`RLM_SYSTEM_PROMPT` + `gemini_hardened` + orchestrator). Orchestrator still said **“Sub-LLMs have no REPL.”**

### 2. First n=50 depth-2 attempt — never hit Gemini

`results/vertex_openai_baseline/20260911T102143Z__vertex_openai__trec_coarse__ctx131072__d2__n50__seed42`

Every task failed locally:

`'charmap' codec can't encode character '\u25c6' (◆)`

Cause: Windows console encoding + verbose Rich output. 0/50 real evals. Codex UTF-8 retry died on Codex usage limits.

### 3. Resume here, two launch mistakes then a real run

- Launch from `rlm-main` (no `--max-depth` in that tree) → argparse error. No run folder.
- Relaunch from `rlm-main-openai-vertex` with `PYTHONIOENCODING=utf-8` / `PYTHONUTF8=1`. Encoding fixed.

A Grok Build **429** (`subscription:free-usage-exhausted` on grok-4.6) showed up in **this chat**. That was **not** Vertex quota. The Python job kept running.

### 4. Depth-2 n=50 that actually finished (still not paper depth>1)

`results/vertex_openai_baseline/20260911T103812Z__vertex_openai__trec_coarse__ctx131072__d2__n50__seed42`

| | Depth 1 | This depth-2 |
|---|---|---|
| Mean score | 0.743 | **0.860** |
| Exact | — | 43/50 |
| Failed tasks | 0 | **0** (7 wrong answers, `error: null`) |
| Cost | $1.91 | $2.01 |
| Time | ~63 min | ~90 min |
| Subcalls | 490 `llm_query` | **553 `llm_query`** |
| Nested `rlm_query` / child REPL | n/a | **0** |

`events.jsonl` `depth: 1` rows are **one-shot `llm_query`**, not recursive RLMs. `rlm_query(` in jsonl is mostly the **system prompt** copied every turn, not executed code. Executed code cells containing `rlm_query(`: **0**.

So: same prompt as depth 1, only `max_depth=2`. Root *could* have spawned child REPLs; Gemini never called `rlm_query`. Score went up, but **not** because of nested RLMs. Keep this folder as the “flag only” ablation.

Imperfect tasks on that run: `17000227`, `17000237`, `17000249`, `17000230`, `17000253`, `17000222`, `17000223`.

### 5. Diagnosis: prompt + API vs the paper

- Depth-1 and that depth-2 used the **same** prompt text. Difference was only the hyperparameter.
- Paper (1c) is a **prompt diff** on (1a), not a silent flag.
- Paper API: `rlm_query(context, query)` two args. Repo was `rlm_query(prompt)` one arg → child’s REPL blob and instruction were the same string, `root_prompt=None`.
- We **do not** need to rerun depth-1 if we change `rlm_query`: at depth 1 it is unused / fallback only.

Cannot paste (1c) verbatim: paper finish protocol is `FINAL()` / `FINAL_VAR()`; this runner uses `answer["content"]` / `answer["ready"]`.

### 6. Code changes (all under `rlm-main-openai-vertex/`)

Unchanged: `llm_query`, scoring, Vertex client, `gemini_hardened`, `answer["ready"]`, existing result folders.

**Eval flag** — `research/eval/run_oolong.py` (Codex; not in `rlm-main`):

```python
parser.add_argument("--max-depth", type=int, default=1, choices=(1, 2), ...)
parser.add_argument("--prompt-variant", choices=("vanilla", "gemini_hardened"), default="vanilla", ...)
# RLM(..., max_depth=args.max_depth, custom_system_prompt=RLM_SYSTEM_PROMPT + gemini_hardened if set)
```

**New file** — `rlm/utils/rlm_query_args.py`:

```python
def stitch_query_and_context(context, query) -> str:
    # terminal LM: "query\\n\\ncontext"
    ...

def iter_context_query_pairs(items):
    # (context, query) pair, or bare string → (item, "")

def invoke_subcall_fn(fn, context, model=None, query=None):
    try:
        return fn(context, model, query)
    except TypeError:
        return fn(context, model)  # old 2-arg callbacks
```

**REPL (eval uses local)** — `rlm/environments/local_repl.py`  
Same signature in `ipython_repl.py` / `docker_repl.py`.

Before: `def _rlm_query(self, prompt, model=None)` → `subcall_fn(prompt, model)`  
After:

```python
def _rlm_query(self, context, query, model=None) -> str:
    if self.subcall_fn is not None:
        completion = invoke_subcall_fn(self.subcall_fn, context, model, query)
        completion.call_type = "rlm_query"
        ...
        return completion.response
    return self._llm_query(stitch_query_and_context(context, query), model)
```

`_rlm_query_batched(items)` takes `(context, query)` pairs.

**Child spawn** — `rlm/core/rlm.py` `_subcall`:

Before: `child.completion(prompt, root_prompt=None)`  
After:

```python
def _subcall(self, prompt, model=None, query=None) -> RLMChatCompletion:
    leaf_prompt = stitch_query_and_context(prompt, query)
    if next_depth >= self.max_depth:
        response = client.completion(leaf_prompt)  # no REPL
        ...
    child = RLM(...)
    result = child.completion(prompt, root_prompt=query or None)
```

`prompt` = child’s REPL `context`. `query` = child’s `root_prompt` (the question).

**Prompt** — `rlm/utils/prompts.py`

Bullet in `RLM_SYSTEM_PROMPT`:

```
- rlm_query(context, query, model=None) / rlm_query_batched(pairs, model=None):
  child loads context into REPL `context` and answers `query`.
```

New `PAPER_RLM_QUERY_ADDENDUM` (Appendix C (1c) choosing block). Wired in `RLM.__init__`:

```python
self.system_prompt = custom_system_prompt or RLM_SYSTEM_PROMPT
if max_depth > 1 and PAPER_RLM_QUERY_ADDENDUM not in self.system_prompt:
    self.system_prompt = f"{self.system_prompt}\n\n{PAPER_RLM_QUERY_ADDENDUM}"
```

Addendum (braces escaped for `.format`):

```
**Choosing between llm_query and rlm_query:**
- llm_query(prompt): one-shot, no REPL.
- rlm_query(context, query): child RLM with own REPL; first arg = context, second = question.
Example:
  sub_context = "\\n".join(context[500:1000])
  answer = rlm_query(sub_context, "What are the key themes across these 500 documents?")
llm_query sub-LMs have no REPL. rlm_query children do.
```

**Tests** updated for two-arg `rlm_query`. **75 passed**: `tests/test_rlm_query.py`, `test_subcall.py`, `test_depth_metadata.py`, `research/tests/test_vertex_gemini.py`.

### 7. Smoke n=1 with the new prompt + API

`results/vertex_openai_baseline/20260912T182220Z__vertex_openai__trec_coarse__ctx131072__d2__n1__seed42`

- Prompt **does** contain `rlm_query(context, query, …)` and the (1c) choosing block. `max_depth=2`.
- Task `17000206`: 4 REPL iterations, guessed `Label: abbreviation` from TREC priors.
- Score **0.0**, **0 `rlm_query`**, **0 `llm_query`**, $0.011.
- Plumbing is live. The model still did not spawn a child. n=1 is **not** a depth-2 result.

No n=50 was started after this smoke.

---

## Run index (depth-2 era only)

| Folder | n | What happened | Use? |
|---|---|---|---|
| `20260911T102143Z__…__d2__n50__seed42` | 50 | Charmap, 0 Gemini | No |
| `20260911T103812Z__…__d2__n50__seed42` | 50 | Real eval, 0 nested RLMs, score 0.860 | Ablation: flag only |
| `20260912T182220Z__…__d2__n1__seed42` | 1 | Paper API+prompt live; model still no `rlm_query` | Smoke only |

Console logs: `d2_n50_utf8_console.log`, `d2_paper_n1_console.log` under `results/vertex_openai_baseline/`.

---

## What is still open

A **paper-aligned depth-2 n=50** has not been run. The next n=50 must be a **new** run id. Do not overwrite the folders above. Depth-1 n=50 stays as-is.

Even with (1c) text and two-arg `rlm_query`, Gemini 3.8 Flash may still prefer `llm_query` or guess. Success for a real depth-2 *condition* is seeing `"call_type": "rlm_query"` in `calls.jsonl` with a child that has its own REPL iterations — not merely `max_depth=2` in `config.json`.

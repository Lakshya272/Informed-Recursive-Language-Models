# Informed Recursion: Code

This repository contains the recursive language model implementation, query-structure routing, targeted-verification code, benchmark runners, and tests. The package is a cleaned copy of the research working tree: it omits datasets, experiment outputs, logs, credentials, virtual environments, and build artifacts.

The code in this package is the research working-tree implementation. It is not the later structured Gemini implementation. It is provided for inspection and independent execution; no result files or pretrained models are included.

## Installation

Python 3.11 or later is required. From the repository root:

```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -e ".[eval]"
```

For LongCoT, install its optional verification dependencies:

```bash
python -m pip install -e ./third_party/longcot
```

Model calls incur provider charges. For an OpenAI-compatible endpoint, set `OPENAI_API_KEY` and, if using a custom endpoint, `OPENAI_BASE_URL`. Pass `--backend openai`, the deployment name, and endpoint options supported by the runner. For Vertex AI, authenticate with Google Application Default Credentials and set `VERTEX_PROJECT_ID`; also set `VERTEX_LOCATION` if not using the global endpoint:

```bash
gcloud auth application-default login
# macOS/Linux: export VERTEX_PROJECT_ID=your-project-id
# Windows PowerShell: $env:VERTEX_PROJECT_ID="your-project-id"
```

The chosen project must have Vertex AI enabled, billing configured, and permission to invoke the chosen model. No credentials or cloud project are supplied in this package.

## Obtain benchmark data

Datasets are not distributed here. Consult the upstream licenses and dataset cards before downloading.

### OOLONG and OOLONG-Pairs

The OOLONG single-document loader downloads the relevant [OOLONG-synth](https://huggingface.co/datasets/oolongbench/oolong-synth) validation shard into a local cache on first use. To reproduce a fixed dataset revision, obtain and pin the relevant upstream dataset snapshot rather than relying on a moving default.

The 64K Pairs runner expects `oolong_64k_context_0.json` at the repository root. Prepare it from the public labeled validation data:

```bash
python scripts/prepare_oolong_pairs.py
```

The preparation script streams the dataset from Hugging Face and selects `trec_coarse`, 65,536-token context, source row `16000203`, from revision `81d2f8d9349f6ff329d695f9be494051e9f05cb9`. It writes the raw and labeled contexts expected by the loader. The labeled context is used for evaluation; do not provide it to the model. Streaming the validation split can require a substantial download. The upstream [OOLONG-Pairs dataset](https://huggingface.co/datasets/mit-oasys/oolong-pairs) provides task references and official answer artifacts.

### CodeQA

Obtain the [LongBench-v2 dataset](https://huggingface.co/datasets/zai-org/LongBench-v2) separately and place `data.json` at `data/longbench_v2/data.json`. The CodeQA loader filters the appropriate tasks.

### LongCoT-mini

The package includes the MIT-licensed LongCoT verification source in `third_party/longcot`, but not its data. Obtain the five `easy.json` files from the [upstream LongCoT repository](https://github.com/LongHorizonReasoning/longcot) and place them at `third_party/longcot/src/data/{logic,math,cs,chemistry,chess}/easy.json`. Alternatively, set `LONGCOT_ROOT` to a complete compatible upstream checkout. The bundled upstream code is pinned in `third_party/longcot/UPSTREAM.md`; its equivalence to the historical experiment's external checkout has not been established.

## Informed recursion: router and verifier

`rlm/guardrails/` holds the paper's two mechanisms. Both are optional objects passed to `RLM`:

```python
from rlm import RLM
from rlm.guardrails import QueryRouter, TargetedVerifier
from rlm.utils.prompts import PAPER_RLM_DEPTH0_PROMPT, PAPER_RLM_DEPTH1_PROMPT, PAPER_RLM_DEPTH2_PROMPT

rlm = RLM(
    backend="openai",
    backend_kwargs={"model_name": "gpt-5-mini"},
    paper_mode=True,
    orchestrator=False,
    router=QueryRouter(mode="llm"),      # one LLM call: category -> depth (+ advisory)
    verifier=TargetedVerifier(),         # checks the first answer once, may send it back
    system_prompt_by_depth={0: PAPER_RLM_DEPTH0_PROMPT, 1: PAPER_RLM_DEPTH1_PROMPT, 2: PAPER_RLM_DEPTH2_PROMPT},
)
result = rlm.completion(context, root_prompt=question)
result.routing        # category, confidence, depth, source ("llm" / "rules" / "fallback"), usage
result.verification   # verdict, stage, issues, draft_answer, final_answer, answer_changed
result.call_counts    # {"llm_query": n, "rlm_query": m} issued by the root REPL
```

- **Router.** It sees only the question and the context's size and type, never benchmark names. A fixed, configurable policy maps the category to a depth (`DEFAULT_DEPTH_POLICY`: exact-count/pairwise questions get depth 2, everything else depth 1). `QueryRouter(mode="rules")` is a regex baseline. `apply_depth=False` / `apply_advisory=False` switch off either effect, so conditions can differ by exactly one factor.
- **Verifier.** It checks only the first submission: sanity checks, then deterministic JSON/SMILES checks, then a category-specific LLM checklist over the recent REPL cells. Any problem found sends the answer back once with the issues listed; the next answer is accepted. A verifier failure never causes a bounce. The record keeps both the draft and the final answer, so both can be scored. That measures what verification changed within one run, without comparing against a separate baseline run.
- Router and verifier calls go to the sub-call model by default (`client="sub"`) and count toward the completion's usage.

The Phase-B, pilot, and scaling-sweep runners that produced the paper's numbers were moved to `research/legacy/`. They no longer run. `research/legacy/README.md` lists their defects (rule-based router keyed on benchmark names, an M2 boundary check that never fired, hardcoded pilot "disagreements", cross-run baselines, and outcome-dependent re-runs).

## Running ablations

`research/eval/run_ablation.py` runs one benchmark under one condition. Every condition uses the same prompt family (paper Appendix C prompts by default), the same output suffix, the same iteration budget, and the same scorer. Check the plumbing offline first; no API calls are made:

```bash
python -m research.eval.run_ablation --benchmark synthetic --condition full --dry-run
```

A real run:

```bash
python -m research.eval.run_ablation --benchmark oolong_pairs --condition rlm_d1 \
  --backend openai --model-name gpt-5-mini --root-reasoning medium --sub-reasoning low \
  --price-input 0.25 --price-output 2.0 --output-dir results/ablation
# Vertex: --backend vertex --project-id $VERTEX_PROJECT_ID --model-name gemini-... --root-reasoning medium
```

Benchmarks: `oolong` (`--context-len`, `--num-examples`), `oolong_pairs` (`--pairs-data`), `codeqa` (`--codeqa-data`), `longcot` (`--longcot-per-domain`), `synthetic` (offline only).

| condition | depth | router | advisory | verifier | compare with |
|---|---|---|---|---|---|
| `base_llm` | no REPL | – | – | – | `rlm_d1` |
| `rlm_d0` / `rlm_d1` / `rlm_d2` | 0 / 1 / 2 | – | – | – | each other |
| `router` | routed | LLM | yes | – | `rlm_d1`, `rlm_d2` |
| `router_depth_only` | routed | LLM | no | – | `router` (isolates the advisory) |
| `router_rules` | routed | regex | yes | – | `router` (LLM vs rules) |
| `verify_d1` / `verify_d2` | 1 / 2 | LLM, classify only | no | targeted | `rlm_d1` / `rlm_d2` |
| `verify_untargeted_d1` | 1 | – | no | every task | `verify_d1` (does targeting matter) |
| `full` / `full_rules` | routed | LLM / regex | yes | targeted | `router` / `full` |
| `router_eval` | – | LLM | – | – | routing only, no RLM run |

`--condition custom --depth {0,1,2,routed} --router {none,llm,rules} --[no-]advisory --verifier {none,targeted,all}` builds any other combination. Use `--repeat k` for repeated runs; each repeat gets its own directory and the analysis averages repeats per task.

Outputs go to `<output-dir>/<benchmark>/<model>/<condition>/rep<k>/`:
- `config.json`: full configuration, prompt hashes, git commit.
- `results.jsonl`: one record per task: answer, score, `draft_answer`/`draft_score` (when the verifier sent the answer back), routing, verification, `depth_used`, `call_counts`, provider-reported usage, latency, attempts.
- `trajectories/`: per-task RLM logs.

The runner enforces these rules:
- Resuming skips finished tasks whatever their score.
- Only exceptions are retried (`--max-attempts`), and attempts are recorded. Time and token limits are recorded as `timeout` / `token_limit` and score 0.
- A directory never mixes configurations: a changed setting is refused.
- `--workers N` runs tasks in separate processes. A REPL captures `sys.stdout`, so threads would mix outputs.

Analyze everything under a results root:

```bash
python -m research.eval.analyze_ablation results/ablation --reference rlm_d1 \
  --expected-category oolong_pairs=nonmonotonic_predicate --out report.md
```

The report has a table per benchmark and model:
- **Per condition:** mean score with a 95% bootstrap CI, solve rate, non-ok tasks, and the paired difference against the reference on shared tasks (paired-bootstrap CI, wins/ties/losses, exact sign test). It also shows the depth actually used, the share of tasks that really called `rlm_query`, and cost and latency per task.
- **Routing:** category and depth distributions, fallback rate, and accuracy against `--expected-category`.
- **Verification:** the draft→final contingency within each run (recovered / regressed / preserved / still wrong) and the mean score change.

### Interpretation and known limitations

- Local REPL execution and prompt restrictions do not provide operating-system network isolation. Use an appropriately isolated environment if required by your evaluation.
- Experiment outputs are intentionally absent, and this package alone cannot reproduce historical result tables without the corresponding datasets, provider access, and execution artifacts.

### Scoring rules

- **CodeQA** (`research/eval/codeqa.py`): `score_answer` extracts one choice (bare answer, then the last `FINAL(x)`, then the last labeled choice, then a unique standalone digit) and compares it once. The earlier scorer returned correct if *any* of several patterns matched the gold choice, so an answer naming two choices, or containing the article "a" when the gold was A, could count as correct. It is kept as `score_answer_lenient` only to measure that effect on past results.
- **OOLONG-Pairs** (`research/eval/oolong_pairs.py`): only `(a, b)` / `[a, b]` pairs, or lines holding exactly two IDs, count as predictions. Numbers in prose such as "1,234 pairs" and self-pairs are ignored. `score_pairs_by_membership` scores large contexts without building the gold set and matches `score_pairs` exactly.
- **Scaling sweep** (`research/legacy/run_scaling_sweep.py`): it now uses the official task predicates. Its earlier hand-written copy had wrong predicates for Tasks 8, 15, and 17: a perfect answer scored F1 0.59, 0.18, and 0.36 on a synthetic check. It also over-counted asymmetric gold pairs when a user was in both sets.
- **LongCoT** (`research/eval/longcot.py`): one normalization (prefix `solution = ` when absent), then the official verifier. Its LLM-judge fallback is off by default so scores are deterministic.

## Local checks

```bash
python -m compileall -q rlm research tests
python -m pytest tests research/tests
```

The full offline suite passes (tests for Docker, Modal, and other optional sandboxes are skipped when those environments are unavailable). Provider access and complete benchmark executions are not covered by the tests.

### Harness behavior worth knowing

- The coverage gate (a one-time bounce when under 95% of context lines were sent to sub-calls) is opt-in via `RLM(coverage_gate=True)`. Before this was fixed it ran on every non-`paper_mode` run.
- `paper_mode=True` controls tool exposure only: `llm_query` at depth >= 1, `rlm_query` only when recursion is enabled, and no `SHOW_VARS` or batched helpers. At depth 0 no LM function is exposed.
- A REPL cell submits when `answer["ready"]` is truthy at the end of the cell; the content at that point is the submission.
- `LocalREPL(execution_timeout=...)` (default 90 s) now returns control when a cell runs too long. Pure-Python loops are interrupted; a cell blocked in a C call stops when that call returns.
- Usage accounting: `LMHandler.get_usage_summary()` sums clients that share a model name. Root and sub-calls usually use the same model with different reasoning effort. Before this fix, the root model's tokens were dropped. A completion's usage also includes `rlm_query` children (child RLMs and max-depth fallbacks), which run on separate clients.
- The OOLONG task instruction stated "3182 questions" for every context window. The ablation runner substitutes the actual line count.

## Code layout

- `rlm/`: execution core, model clients, environments, prompts, and guardrails.
- `research/eval/`: benchmark loaders and scoring, the ablation runner (`run_ablation.py`, `conditions.py`, `benchmarks.py`, `fake_lm.py`), and its analysis (`analyze_ablation.py`).
- `research/legacy/`: the runners behind the submitted paper, kept for provenance (not runnable).
- `tests/` and `research/tests/`: local tests.
- `examples/`, `docs/`, and `visualizer/`: usage examples and supporting tools.
- `third_party/longcot/`: upstream LongCoT verifier source and license; no data.

The original RLM code is distributed under the MIT license in `LICENSE`. The bundled LongCoT code retains its separate license in `third_party/longcot/LICENSE`.

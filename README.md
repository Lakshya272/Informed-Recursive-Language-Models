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

## Benchmark runners

Inspect runner arguments before launching a paid evaluation:

```bash
python -m research.eval.run_phase_b_oolong_pairs --help
python -m research.eval.run_phase_b_oolong_131k --help
python -m research.eval.run_phase_b_codeqa --help
python -m research.eval.run_phase_b_longcot --help
```

For example, after preparing OOLONG-Pairs data and authenticating, a Vertex run can be configured with:

```bash
python -m research.eval.run_phase_b_oolong_pairs --backend vertex --project-id YOUR_GCP_PROJECT_ID --model-name gemini-3.8-flash --task-indices 1,2 --output-dir results/example_pairs
```

Use a fresh output directory for each condition. The Pairs runner accepts `--depth`, `--disable-m1`, `--disable-m2`, and `--disable-m1-m2`; inspect the other runners' help for their respective arguments. The original scripts configure medium root reasoning and low subcall reasoning where supported by the selected provider.

### Interpretation and known limitations

- The existing Pairs Phase-B runner expects a separately saved baseline at a legacy path. If absent, its baseline and paired-delta fields default to zero; those fields should not be interpreted as a measured comparison. The treatment score is computed from the task's predicted and gold pairs.
- The historical M2 implementation provides a one-shot intercept; enabling M2 does not establish that any particular intermediate classification was verified or changed. Inspect the implementation and trajectories before making intervention-level claims.
- The `m2_changed_answer` field in the paired comparison is a comparison between separate baseline and treatment answers; it is not by itself evidence of a verifier correction.
- The OOLONG 131K Phase-B runner uses an OpenAI-oriented prompt suffix even if a different backend is selected. Check provider-specific prompt compatibility before using it with Vertex.
- Local REPL execution and prompt restrictions do not provide operating-system network isolation. Use an appropriately isolated environment if required by your evaluation.
- Experiment outputs are intentionally absent, and this package alone cannot reproduce historical result tables without the corresponding datasets, provider access, and execution artifacts.

### Scoring rules

- **CodeQA** (`research/eval/codeqa.py`): `score_answer` extracts one choice (bare answer, then the last `FINAL(x)`, then the last labeled choice, then a unique standalone digit) and compares it once. The earlier scorer returned correct if *any* of several patterns matched the gold choice, so an answer naming two choices, or containing the article "a" when the gold was A, could count as correct. It is kept as `score_answer_lenient` only to measure that effect on past results.
- **OOLONG-Pairs** (`research/eval/oolong_pairs.py`): only `(a, b)` / `[a, b]` pairs, or lines holding exactly two IDs, count as predictions. Numbers in prose such as "1,234 pairs" and self-pairs are ignored. `score_pairs_by_membership` scores large contexts without building the gold set and matches `score_pairs` exactly.
- **Scaling sweep** (`run_scaling_sweep.py`): it now uses the official task predicates. Its earlier hand-written copy had wrong predicates for Tasks 8, 15, and 17: a perfect answer scored F1 0.59, 0.18, and 0.36 on a synthetic check. It also over-counted asymmetric gold pairs when a user was in both sets.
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

## Code layout

- `rlm/`: execution core, model clients, environments, prompts, and guardrails.
- `research/eval/`: benchmark loaders, scoring, and experimental runners.
- `tests/` and `research/tests/`: local tests.
- `examples/`, `docs/`, and `visualizer/`: usage examples and supporting tools.
- `third_party/longcot/`: upstream LongCoT verifier source and license; no data.

The original RLM code is distributed under the MIT license in `LICENSE`. The bundled LongCoT code retains its separate license in `third_party/longcot/LICENSE`.

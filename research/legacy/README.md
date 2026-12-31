# Legacy runners (not supported)

These scripts produced the paper's pilot and Phase-B numbers. They are kept for provenance only. They no longer run: they call the removed `rlm.guardrails.m1_classifier` / `m2_intercepts` APIs. Use `research/eval/run_ablation.py` instead.

They were removed from the supported path because of the defects below. Each defect changes how past results should be read.

## Defects shared by the M1/M2 runners

- **The router was not an LLM.** Every runner called `classify_task_rules` (regexes) and passed benchmark identity as metadata (`context_type="oolong_pairs"`, `"codeqa"`, `"longcot"`). That makes "routing accuracy" a lookup on the benchmark name.
- **Depth came from string matching on the router's own explanation.** `suggested_depth` returned 2 when the reasoning text contained "pair" or "combinatorial". The rules' reasoning string for exact-count questions always contained "combinatorial", so every such question went to depth 2.
- **M2 boundary re-check never fired in Phase B.** `boundary_recheck` only fires when `m2_boundary_disagreements` is passed to the RLM, and no Phase-B or 131K runner passed it. On OOLONG and OOLONG-Pairs, "M2 only" was therefore the vanilla configuration, and "M1+M2" was M1 alone.
- **The pilot's "disagreements" were made up.** `run_pilot_m2_boundary*.py` hardcode items such as `{"item": "User 42 instance", "pass_1": "abbreviation", "pass_2": "entity"}`. They do not come from two classification passes.
- **Evidence preference was a keyword heuristic.** It treated the first REPL output containing words like `"def "`, `"class "`, `"not found"` as evidence. It flagged a conflict when any sub-call reply contained "yes", "supports", or "contains" and that evidence contained "not", "no ", or "missing".
- **The format check was substring tests.** The LaTeX/fraction checks matched substrings; no SymPy parsing ran, and RDKit ran in the harness only if it happened to be installed. RDKit and python-chess were not importable inside the REPL. The check also received the context payload as the question whenever a separate question was given; the LongCoT runners passed the question as both, so their runs were not affected by that part.
- **Baselines came from other runs.** Pilot and Phase-B "baseline" numbers were read from earlier result folders that used a different depth and prompt (for example, a depth-2 baseline against a depth-1 treatment). If the folder was missing, the baseline silently defaulted to 0.
- **Resume logic selected on outcome.** Tasks with score 0 were treated as unfinished and re-run (`if treatment.score > 0`), and `run_luna_ablations.py` re-ran tasks "until clean". Zero-score tasks thus got extra attempts.
- **Conditions differed in more than one factor.** "Vanilla D1" vs "Vanilla D2" also switched to a depth-2 prompt with an OOLONG-Pairs-specific pair-enumeration example. "Full system" (A4) forced `--depth 1`, which overrode the router's depth.

## Per-script notes

| Script | Notes |
|---|---|
| `run_phase_b_oolong_pairs.py` | Baseline read from a hardcoded legacy folder; M2 never fired; resume re-ran zero-F1 tasks. |
| `run_phase_b_codeqa.py` | Evidence-preference heuristic as above; lenient CodeQA scorer (fixed in `codeqa.py`). |
| `run_phase_b_longcot.py` | Re-scored wrong answers up to five ways (raw, extracted, regex, `solution =` prefix, RDKit canonical). Skipped `backtracking_easy_9`, so N=49. Ran each completion in a thread with a 240 s timeout and retried while the timed-out attempt kept running. |
| `run_phase_b_oolong_131k.py` | M2 never fired; OpenAI prompt suffix used for every backend. |
| `run_oolong_131k_m1_only.py`, `_m2_only.py`, `_informed_v2.py` | Same configuration problems as above; "M2 only" equals vanilla D1. |
| `run_pilot_m2_boundary*.py` | Hardcoded fake disagreements; depth-1 treatment vs depth-2 baseline. |
| `run_pilot_m2_format.py`, `run_pilot_m2_evidence.py` | Treatment-only runs on failure subsets, compared with older runs. |
| `run_scaling_sweep.py` | Switched datasets across scales (`spam` below 128K, `trec_coarse` from 128K up), used different hand-picked task subsets per scale, and used hardcoded token prices. The pair scorer had wrong predicates for Tasks 8/15/17; this is fixed here so saved answers can be re-scored. |
| `run_luna_ablations.py` | Imports `audit_luna_run`, which is not in the repository; drives `run_phase_b_oolong_pairs.py`. |

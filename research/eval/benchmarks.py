"""Benchmark adapters for the ablation runner.

Each adapter turns a benchmark into ``Task`` objects and scores answers with the
benchmark's single scoring rule. Every condition uses the same adapter, so
scoring cannot differ between conditions.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


@dataclass
class Task:
    task_id: str
    context: Any  # loaded into the REPL as `context`
    question: str  # passed as root_prompt; the only text the router/verifier see
    meta: dict[str, Any] = field(default_factory=dict)
    payload: Any = None  # benchmark-native object used for scoring


@dataclass
class Score:
    score: float  # primary metric in [0, 1]
    solved: bool
    details: dict[str, Any] = field(default_factory=dict)


class Benchmark:
    name = "base"
    primary_metric = "score"

    def load(self, args: Any) -> list[Task]:
        raise NotImplementedError

    def score(self, task: Task, answer: str | None) -> Score:
        raise NotImplementedError

    def base_llm_prompt(self, task: Task) -> str:
        """Prompt for the no-REPL baseline: full context followed by the question."""
        context = task.context if isinstance(task.context, str) else json.dumps(task.context)
        return f"{context}\n\n{task.question}"

    def describe(self, args: Any) -> dict[str, Any]:
        return {}


# ---------------------------------------------------------------------------
# OOLONG (single document)
# ---------------------------------------------------------------------------


class OolongBenchmark(Benchmark):
    name = "oolong"
    primary_metric = "score (exact = 1, numeric partial credit 0.75^|diff|)"

    def describe(self, args):
        return {
            "dataset": args.oolong_dataset,
            "context_len": args.context_len,
            "num_examples": args.num_examples,
            "task_seed": args.task_seed,
        }

    def load(self, args):
        from research.eval.oolong import QUESTION_INSTRUCTION, load_tasks

        if args.oolong_dataset != "trec_coarse":
            # The paper's instruction text lists the trec_coarse labels; using it with
            # another dataset (the old sweep used `spam` below 128K) gives wrong labels.
            raise ValueError(
                "Only oolong_dataset=trec_coarse is supported: the task instruction names the "
                "trec_coarse label set."
            )
        tasks = load_tasks(
            dataset_name=args.oolong_dataset,
            context_len=args.context_len,
            num_examples=args.num_examples,
            seed=args.task_seed,
        )
        out = []
        for t in tasks:
            # The stock instruction hardcodes "3182 ... questions", which is only right for
            # one 131K window. Use the real line count, or no number if it is unknown.
            n_lines = sum(1 for line in t.context.splitlines() if "User:" in line)
            count = f"{n_lines} " if n_lines else ""
            instruction = QUESTION_INSTRUCTION.replace("3182 ", count)
            out.append(
                Task(
                    task_id=t.source_id,
                    context=t.context,
                    question=f"{instruction}\n\nQuestion: {t.question}",
                    meta={"answer_type": t.answer_type},
                    payload=t,
                )
            )
        return out

    def score(self, task, answer):
        from research.eval.oolong import score_answer

        value = score_answer(task.payload, answer or "")
        return Score(value, value >= 1.0)


# ---------------------------------------------------------------------------
# OOLONG-Pairs
# ---------------------------------------------------------------------------


class OolongPairsBenchmark(Benchmark):
    name = "oolong_pairs"
    primary_metric = "pair F1"

    def describe(self, args):
        return {"pairs_data": str(args.pairs_data), "solve_threshold": args.pairs_solve_threshold}

    def load(self, args):
        from research.eval.oolong_pairs import (
            gold_membership,
            parse_labeled_users,
            task_definitions,
        )

        path = Path(args.pairs_data)
        if not path.is_absolute():
            path = REPO_ROOT / path
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Run `python scripts/prepare_oolong_pairs.py` (see README)."
            )
        payload = json.loads(path.read_text(encoding="utf-8"))
        users_map = parse_labeled_users(payload["context_with_labels"])
        self._threshold = args.pairs_solve_threshold
        tasks = []
        for definition in task_definitions():
            users_a, users_b = gold_membership(definition, users_map)
            tasks.append(
                Task(
                    task_id=f"pairs_{definition['id']:02d}",
                    context=payload["context"],  # unlabeled; labels are never shown
                    question=f"Question: {definition['query']}",
                    meta={"title": definition["title"], "type": definition["type"]},
                    payload=(users_a, users_b),
                )
            )
        return tasks

    def score(self, task, answer):
        from research.eval.oolong_pairs import parse_predicted_pairs, score_pairs_by_membership

        users_a, users_b = task.payload
        metrics = score_pairs_by_membership(parse_predicted_pairs(answer or ""), users_a, users_b)
        threshold = getattr(self, "_threshold", 0.95)
        return Score(metrics["f1"], metrics["f1"] >= threshold, metrics)


# ---------------------------------------------------------------------------
# LongBench-v2 CodeQA
# ---------------------------------------------------------------------------


class CodeQABenchmark(Benchmark):
    name = "codeqa"
    primary_metric = "accuracy"

    def describe(self, args):
        return {
            "codeqa_data": str(args.codeqa_data),
            "num_examples": args.num_examples,
            "task_seed": args.task_seed,
        }

    def load(self, args):
        from research.eval.codeqa import load_tasks

        tasks = load_tasks(args.codeqa_data, num_examples=args.num_examples, seed=args.task_seed)
        return [
            Task(task_id=t.task_id, context=t.context, question=t.prompt, payload=t) for t in tasks
        ]

    def score(self, task, answer):
        from research.eval.codeqa import extract_choice, score_answer

        value = score_answer(task.payload, answer or "")
        return Score(value, value >= 1.0, {"extracted_choice": extract_choice(answer or "")})


# ---------------------------------------------------------------------------
# LongCoT-mini
# ---------------------------------------------------------------------------


class LongCoTBenchmark(Benchmark):
    name = "longcot"
    primary_metric = "accuracy"

    def describe(self, args):
        return {
            "per_domain": args.longcot_per_domain,
            "domains": args.longcot_domains,
            "llm_fallback": args.longcot_llm_fallback,
        }

    def load(self, args):
        from research.eval.longcot import load_questions

        self._llm_fallback = args.longcot_llm_fallback
        questions = load_questions(
            tuple(args.longcot_domains.split(",")), per_domain=args.longcot_per_domain
        )
        return [
            Task(
                task_id=q.question_id,
                context=q.prompt,
                question=q.prompt,
                meta={"domain": q.domain},
                payload=q,
            )
            for q in questions
        ]

    def base_llm_prompt(self, task):
        return task.question

    def score(self, task, answer):
        from research.eval.longcot import score_response

        value = score_response(
            task.payload, answer, llm_fallback=getattr(self, "_llm_fallback", False)
        )
        return Score(value, value >= 1.0)


# ---------------------------------------------------------------------------
# Synthetic (offline smoke tests; no data download)
# ---------------------------------------------------------------------------


class SyntheticCountBenchmark(Benchmark):
    """Count lines that mention a word. Exists to test the pipeline offline."""

    name = "synthetic"
    primary_metric = "score (exact = 1, partial credit 0.75^|diff|)"
    WORDS = ("apple", "river", "stone", "cloud", "ember", "maple")

    def describe(self, args):
        return {"num_examples": args.num_examples, "task_seed": args.task_seed}

    def load(self, args):
        rng = random.Random(args.task_seed)
        tasks = []
        for i in range(args.num_examples or 8):
            word = rng.choice(self.WORDS)
            lines = [f"item {j}: {rng.choice(self.WORDS)} {rng.randint(0, 999)}" for j in range(60)]
            gold = sum(1 for line in lines if word in line)
            tasks.append(
                Task(
                    task_id=f"synthetic_{i:03d}",
                    context="\n".join(lines),
                    question=f"How many lines mention the word '{word}'? Answer with a number only.",
                    meta={"word": word},
                    payload=gold,
                )
            )
        return tasks

    def score(self, task, answer):
        match = re.search(r"-?\d+", answer or "")
        if not match:
            return Score(0.0, False)
        diff = abs(int(match.group(0)) - int(task.payload))
        value = 1.0 if diff == 0 else 0.75**diff
        return Score(value, diff == 0, {"predicted": int(match.group(0)), "gold": task.payload})


BENCHMARKS: dict[str, type[Benchmark]] = {
    cls.name: cls
    for cls in (
        OolongBenchmark,
        OolongPairsBenchmark,
        CodeQABenchmark,
        LongCoTBenchmark,
        SyntheticCountBenchmark,
    )
}


def get_benchmark(name: str) -> Benchmark:
    if name not in BENCHMARKS:
        raise ValueError(f"unknown benchmark {name!r}; choose from {sorted(BENCHMARKS)}")
    return BENCHMARKS[name]()

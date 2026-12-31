"""Scoring correctness for CodeQA, OOLONG-Pairs, the scaling sweep, and LongCoT."""

import json
import random
from collections import defaultdict

import pytest

from research.eval.codeqa import CodeQATask, extract_choice, score_answer, score_answer_lenient
from research.eval.oolong_pairs import (
    count_gold_pairs,
    gold_membership,
    load_pairs_tasks,
    parse_labeled_users,
    parse_predicted_pairs,
    score_pairs,
    score_pairs_by_membership,
    task_definitions,
)

LABELS = [
    "description and abstract concept",
    "entity",
    "human being",
    "numeric value",
    "location",
    "abbreviation",
]

# ---------------------------------------------------------------------------
# CodeQA
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [
        ("2", "2"),
        (" (2) ", "2"),
        ("B", "1"),
        ("Answer: 2", "2"),
        ("FINAL(3)", "3"),
        ("FINAL_VAR('A')", "0"),
        ("The answer is 2", "2"),
        ("Option C is right", "2"),
        ("Choice 2: HYPRE", "2"),
        ("I pick FINAL(0) even though one could argue 2", "0"),
        ("answer is a solver", None),
        ("It uses 2 solvers and 3 options", None),
        ("2023 release", None),
        ("", None),
    ],
)
def test_codeqa_extract_choice(text, expected):
    assert extract_choice(text) == expected


def test_codeqa_strict_scorer_does_not_accept_any_match():
    gold_a = CodeQATask("t", "q", ["w", "x", "y", "z"], "0", "A", "ctx", "prompt")
    answer = "The tool is a wrapper around PETSc. FINAL(2)"
    # The historical scorer matched "is a" -> "A" and scored this correct.
    assert score_answer_lenient(gold_a, answer) == 1.0
    assert score_answer(gold_a, answer) == 0.0
    assert score_answer(gold_a, "FINAL(0)") == 1.0


# ---------------------------------------------------------------------------
# OOLONG-Pairs parsing
# ---------------------------------------------------------------------------


def test_pairs_parser_ignores_prose_numbers_and_self_pairs():
    text = "Found 1,234 candidate pairs in 2023, 5 batches.\n(10, 3)\n(7, 7)\n[4, 5]"
    assert parse_predicted_pairs(text) == {("3", "10"), ("4", "5")}


def test_pairs_parser_line_fallback():
    assert parse_predicted_pairs("1, 2\n3 4\n") == {("1", "2"), ("3", "4")}


def test_pairs_parser_empty():
    assert parse_predicted_pairs("") == set()
    assert parse_predicted_pairs("[]") == set()


# ---------------------------------------------------------------------------
# Gold construction: membership scoring equals brute force for all 20 tasks
# ---------------------------------------------------------------------------


def _synthetic_pairs_file(tmp_path, n_users=40, seed=7):
    rng = random.Random(seed)
    labeled, raw = [], []
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]
    for u in range(n_users):
        uid = str(1000 + u * 7)
        for _ in range(rng.randint(1, 6)):
            date = f"{rng.choice(months)} {rng.randint(1, 28):02d}, 2023"
            label = rng.choice(LABELS)
            labeled.append(f"Date: {date} || User: {uid} || Instance: question? || Label: {label}")
            raw.append(f"Date: {date} || User: {uid} || Instance: question?")
    path = tmp_path / "pairs.json"
    path.write_text(
        json.dumps({"context": "\n".join(raw), "context_with_labels": "\n".join(labeled)}),
        encoding="utf-8",
    )
    return path, "\n".join(labeled)


def test_membership_scoring_matches_brute_force_for_every_task(tmp_path):
    path, labeled = _synthetic_pairs_file(tmp_path)
    tasks = {t.task_id: t for t in load_pairs_tasks(path)}
    users_map = parse_labeled_users(labeled)
    rng = random.Random(0)
    all_users = sorted(users_map, key=int)
    for definition in task_definitions():
        gold = tasks[definition["id"]].gold_pairs
        users_a, users_b = gold_membership(definition, users_map)
        assert count_gold_pairs(users_a, users_b) == len(gold), definition["id"]

        # A prediction that mixes true pairs and random pairs.
        pred = set(list(gold)[: max(1, len(gold) // 2)])
        for _ in range(30):
            a, b = rng.sample(all_users, 2)
            pred.add((min(a, b, key=int), max(a, b, key=int)))
        brute = score_pairs(pred, gold)
        fast = score_pairs_by_membership(pred, users_a, users_b)
        for key in ("precision", "recall", "f1"):
            assert fast[key] == pytest.approx(brute[key]), (definition["id"], key)


def test_scaling_sweep_scorer_uses_official_predicates(tmp_path):
    from research.legacy.run_scaling_sweep import score_pairs_fast

    path, labeled = _synthetic_pairs_file(tmp_path, n_users=60, seed=11)
    tasks = {t.task_id: t for t in load_pairs_tasks(path)}
    users_map = defaultdict(list, parse_labeled_users(labeled))
    user_ids = sorted(users_map, key=int)
    # 8, 15, and 17 had wrong predicates in the old sweep scorer.
    for task_id in (1, 8, 15, 17, 19, 20):
        gold = tasks[task_id].gold_pairs
        result = score_pairs_fast(task_id, set(gold), users_map, user_ids)
        assert result["gold_count"] == len(gold), task_id
        if gold:
            assert result["f1"] == pytest.approx(1.0), task_id


# ---------------------------------------------------------------------------
# LongCoT
# ---------------------------------------------------------------------------


def test_longcot_single_normalization():
    longcot = pytest.importorskip("research.eval.longcot")
    try:
        mods = longcot._longcot_modules()
    except Exception as exc:  # verifier dependencies (rdkit, chess) missing
        pytest.skip(f"LongCoT verifier unavailable: {exc}")
    question = mods["Question"](
        question_id="t",
        domain="cs",
        difficulty="easy",
        prompt="p",
        problem={"template": "CodeTrace"},
        answer=42,
    )
    assert longcot.normalize_response("42") == "solution = 42"
    assert longcot.normalize_response("solution = 42") == "solution = 42"
    assert longcot.score_response(question, "42") == 1.0
    assert longcot.score_response(question, "41") == 0.0
    assert longcot.score_response(question, None) == 0.0

"""Tests for query-structure routing, targeted verification, and their RLM integration."""

import json
from unittest.mock import Mock, patch

import pytest

import rlm.core.rlm as rlm_module
from rlm import RLM
from rlm.core.types import ModelUsageSummary, UsageSummary
from rlm.guardrails import (
    DEFAULT_DEPTH_POLICY,
    QueryRouter,
    TargetedVerifier,
    build_advisory,
    classify_query_rules,
    parse_depth_policy,
)
from rlm.guardrails.verifier import format_trace, sanity_issues

PAIRS_QUERY = (
    "In the above data, list all pairs of user IDs (no duplicate pairs, list lower ID first) "
    "such that one user has exactly one instance with entity."
)


def _json(**kw) -> str:
    return json.dumps(kw)


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------


def test_llm_router_parses_reply_and_applies_policy():
    calls = []

    def lm(messages):
        calls.append(messages)
        return _json(category="nonmonotonic_predicate", confidence="high", rationale="pairs")

    decision = QueryRouter().route(PAIRS_QUERY, context="a\nb\nc", completion_fn=lm)
    assert decision.source == "llm"
    assert decision.effective_category == "nonmonotonic_predicate"
    assert decision.depth == DEFAULT_DEPTH_POLICY["nonmonotonic_predicate"] == 2
    assert decision.attempts == 1
    assert "[Routing note]" in decision.advisory
    assert len(calls) == 1


def test_llm_router_accepts_fenced_json_with_prose():
    reply = 'Sure.\n```json\n{"category": "evidence_grounded", "confidence": "medium", "rationale": "repo"}\n```'
    decision = QueryRouter().route("Does this repository support X?", "ctx", lambda m: reply)
    assert decision.effective_category == "evidence_grounded"
    assert decision.depth == 1


def test_llm_router_repairs_invalid_reply_once():
    replies = iter(
        ["not json", _json(category="format_completeness", confidence="high", rationale="x")]
    )
    seen = []

    def lm(messages):
        seen.append(messages)
        return next(replies)

    decision = QueryRouter().route("Give the answer in the form solution = ...", "ctx", lm)
    assert decision.source == "llm" and decision.attempts == 2
    assert decision.effective_category == "format_completeness"
    assert seen[1][-2] == {"role": "assistant", "content": "not json"}


def test_llm_router_falls_back_without_using_rules():
    decision = QueryRouter(max_attempts=2).route(
        PAIRS_QUERY, "ctx", lambda m: '{"category": "bogus"}'
    )
    # The rules would say nonmonotonic_predicate; the fallback must not.
    assert decision.source == "fallback"
    assert decision.effective_category == "none"
    assert decision.depth == DEFAULT_DEPTH_POLICY["none"]
    assert decision.error


def test_llm_router_retries_api_errors_then_falls_back():
    lm = Mock(side_effect=RuntimeError("503"))
    decision = QueryRouter(max_attempts=3).route("q", "ctx", lm)
    assert lm.call_count == 3
    assert decision.source == "fallback" and "503" in decision.error


def test_low_confidence_is_treated_as_none():
    reply = _json(category="nonmonotonic_predicate", confidence="low", rationale="unsure")
    decision = QueryRouter(min_confidence="medium").route(PAIRS_QUERY, "ctx", lambda m: reply)
    assert decision.category == "nonmonotonic_predicate"
    assert decision.effective_category == "none"
    assert decision.depth == 1
    assert decision.advisory == ""


def test_router_sees_size_facts_but_not_the_context():
    secret = "SECRET-CONTEXT-TEXT " * 50
    messages = QueryRouter().build_messages("How many users?", secret)
    text = " ".join(m["content"] for m in messages)
    assert "SECRET-CONTEXT-TEXT" not in text
    assert str(len(secret)) in text
    preview = QueryRouter(preview_chars=20).build_messages("How many users?", secret)
    assert "SECRET-CONTEXT-TEXT" in preview[1]["content"]


def test_depth_policy_parsing():
    policy = parse_depth_policy("nonmonotonic_predicate=1, evidence=2")
    assert policy["nonmonotonic_predicate"] == 1 and policy["evidence_grounded"] == 2
    with pytest.raises(ValueError):
        parse_depth_policy("unknown=1")
    assert QueryRouter(default_depth=0).depth_policy["none"] == 0


def test_rules_baseline_uses_only_the_question():
    assert classify_query_rules(PAIRS_QUERY)[0] == "nonmonotonic_predicate"
    codeqa = "You are a helpful assistant that can answer questions about code repositories."
    assert classify_query_rules(codeqa)[0] == "evidence_grounded"
    assert (
        classify_query_rules("Return your answer as solution = <value>.")[0]
        == "format_completeness"
    )
    assert classify_query_rules("Summarize the story.")[0] == "none"
    decision = QueryRouter(mode="rules").route(PAIRS_QUERY)
    assert decision.source == "rules" and decision.depth == 2


def test_advisory_mentions_rlm_query_only_with_recursion():
    assert "rlm_query" not in build_advisory("nonmonotonic_predicate", 1)
    assert "rlm_query" in build_advisory("nonmonotonic_predicate", 2)
    assert "llm_query" not in build_advisory("nonmonotonic_predicate", 0)
    assert build_advisory("none", 2) == ""
    reply = _json(category="nonmonotonic_predicate", confidence="high", rationale="x")
    assert QueryRouter(apply_advisory=False).route("q", "c", lambda m: reply).advisory == ""


# ---------------------------------------------------------------------------
# Verifier
# ---------------------------------------------------------------------------


def _never_called(messages):
    raise AssertionError("LLM check should not run")


def test_sanity_checks_catch_empty_error_and_template():
    assert sanity_issues("") and sanity_issues("Error: boom")
    assert sanity_issues("solution = {pairs}", namespace_names={"pairs"})
    # A brace word that is not a REPL variable is not flagged.
    assert sanity_issues("solution = {pairs}", namespace_names=set()) == []
    result = TargetedVerifier().verify("q", "   ", "none", completion_fn=_never_called)
    assert result.should_bounce and result.record.stage == "sanity"


def test_untargeted_category_is_skipped():
    result = TargetedVerifier().verify("q", "42", "none", completion_fn=_never_called)
    assert not result.should_bounce
    assert result.record.verdict == "skipped" and result.record.targeted is False


def test_json_check_for_json_questions():
    v = TargetedVerifier()
    bad = v.verify(
        "Return JSON.", "solution = {'a': 1,", "format_completeness", completion_fn=_never_called
    )
    assert bad.should_bounce and bad.record.stage == "deterministic"
    not_json = v.verify(
        "Return JSON.", "forty two", "format_completeness", completion_fn=_never_called
    )
    assert not_json.should_bounce


def test_smiles_check_uses_rdkit_when_available():
    pytest.importorskip("rdkit")
    v = TargetedVerifier(llm_check=False)
    bad = v.verify("Provide the SMILES string.", "solution = C1CC", "format_completeness")
    assert bad.should_bounce and "RDKit" in bad.record.issues[0]
    good = v.verify("Provide the SMILES string.", "solution = CCO", "format_completeness")
    assert not good.should_bounce


def test_llm_check_accept_and_revise():
    v = TargetedVerifier()
    accept = v.verify(
        "q",
        "42",
        "nonmonotonic_predicate",
        completion_fn=lambda m: _json(verdict="accept", issues=[]),
    )
    assert not accept.should_bounce and accept.record.stage == "llm"
    revise = v.verify(
        "q",
        "42",
        "nonmonotonic_predicate",
        completion_fn=lambda m: _json(verdict="revise", issues=["'exactly one' coded as >= 1"]),
    )
    assert revise.should_bounce
    assert "1. 'exactly one' coded as >= 1" in revise.message
    assert "no further verification" in revise.message


def test_llm_check_failure_never_bounces():
    v = TargetedVerifier()
    garbage = v.verify("q", "42", "evidence_grounded", completion_fn=lambda m: "no json here")
    assert not garbage.should_bounce and garbage.record.verdict == "error"
    raising = v.verify(
        "q", "42", "evidence_grounded", completion_fn=Mock(side_effect=RuntimeError("x"))
    )
    assert not raising.should_bounce and raising.record.verdict == "error"


def test_all_categories_targets_none():
    v = TargetedVerifier(categories="all")
    result = v.verify("q", "42", "none", completion_fn=lambda m: _json(verdict="accept", issues=[]))
    assert result.record.targeted and result.record.stage == "llm"


def test_trace_keeps_most_recent_cells_within_budget():
    cells = [
        {"turn": i, "code": f"x{i} = {i}", "stdout": "o" * 50, "stderr": ""} for i in range(50)
    ]
    text = format_trace(cells, max_chars=600)
    assert "x49 = 49" in text and "x0 = 0" not in text and "earlier cell(s) omitted" in text


# ---------------------------------------------------------------------------
# RLM integration
# ---------------------------------------------------------------------------


def _mock_lm(responses):
    lm = Mock()
    lm.model_name = "mock-model"
    lm.completion.side_effect = list(responses)
    usage = UsageSummary(
        model_usage_summaries={
            "mock-model": ModelUsageSummary(
                total_calls=1, total_input_tokens=5, total_output_tokens=5
            )
        }
    )
    lm.get_usage_summary.return_value = usage
    lm.get_last_usage.return_value = usage.model_usage_summaries["mock-model"]
    return lm


def _final(content):
    return f"```repl\nanswer['content'] = {content!r}\nanswer['ready'] = True\n```"


def _run(responses, **rlm_kwargs):
    with patch.object(rlm_module, "get_client") as get_client:
        lm = _mock_lm(responses)
        get_client.return_value = lm
        rlm = RLM(backend="openai", backend_kwargs={"model_name": "m"}, **rlm_kwargs)
        result = rlm.completion("line 1\nline 2", root_prompt=PAIRS_QUERY)
    return result, lm


def test_router_sets_depth_prompt_and_advisory():
    router_reply = _json(category="nonmonotonic_predicate", confidence="high", rationale="pairs")
    probe = "```repl\nprint('HAS_RLM_QUERY', 'rlm_query' in dir())\n```"
    result, lm = _run(
        [router_reply, probe, _final("done")],
        router=QueryRouter(),
        max_depth=1,
        system_prompt_by_depth={
            1: "PROMPT-D1 {custom_tools_section}",
            2: "PROMPT-D2 {custom_tools_section}",
        },
        orchestrator=False,
    )
    assert result.response == "done"
    assert result.max_depth_used == 2
    assert result.routing["effective_category"] == "nonmonotonic_predicate"
    root_messages = lm.completion.call_args_list[1].args[0]
    assert root_messages[0]["content"].startswith("PROMPT-D2")
    assert any("[Routing note]" in m["content"] for m in root_messages)
    # The depth-2 REPL exposes rlm_query even though max_depth was 1.
    after_probe = " ".join(m["content"] for m in lm.completion.call_args_list[2].args[0])
    assert "HAS_RLM_QUERY True" in after_probe


def test_router_apply_depth_false_keeps_configured_depth():
    reply = _json(category="nonmonotonic_predicate", confidence="high", rationale="pairs")
    probe = "```repl\nprint('HAS_RLM_QUERY', 'rlm_query' in dir())\n```"
    result, lm = _run(
        [reply, probe, _final("ok")],
        router=QueryRouter(apply_depth=False, apply_advisory=False),
        max_depth=1,
        paper_mode=True,
    )
    assert result.max_depth_used == 1
    assert result.routing["depth"] == 2  # recorded, not applied
    after_probe = " ".join(m["content"] for m in lm.completion.call_args_list[2].args[0])
    assert "HAS_RLM_QUERY False" in after_probe
    assert not any(
        "[Routing note]" in m["content"] for m in lm.completion.call_args_list[1].args[0]
    )


def test_verifier_bounces_once_and_records_draft_and_final():
    revise = _json(verdict="revise", issues=["threshold coded wrong"])
    result, lm = _run(
        [
            _json(category="nonmonotonic_predicate", confidence="high", rationale="x"),  # router
            _final("draft"),
            revise,  # verifier
            _final("fixed"),  # accepted without a second verification
        ],
        router=QueryRouter(apply_depth=False, apply_advisory=False),
        verifier=TargetedVerifier(),
    )
    v = result.verification
    assert result.response == "fixed"
    assert v["bounced"] and v["draft_answer"] == "draft" and v["final_answer"] == "fixed"
    assert v["answer_changed"] is True and v["turns_after_bounce"] == 1
    last_root_messages = lm.completion.call_args_list[3].args[0]
    assert "threshold coded wrong" in last_root_messages[-2]["content"]
    assert lm.completion.call_count == 4


def test_verifier_accept_and_error_do_not_bounce():
    accept, _ = _run(
        [_final("x"), _json(verdict="accept", issues=[])],
        verifier=TargetedVerifier(categories="all"),
    )
    assert accept.response == "x" and accept.verification["bounced"] is False
    error, _ = _run([_final("y"), "garbage"], verifier=TargetedVerifier(categories="all"))
    assert error.response == "y" and error.verification["verdict"] == "error"


def test_verifier_sees_question_not_context():
    from rlm.guardrails.prompts import VERIFIER_SYSTEM_PROMPT

    seen = {}

    def responder(messages):
        if isinstance(messages, list) and messages[0]["content"] == VERIFIER_SYSTEM_PROMPT:
            seen["text"] = messages[1]["content"]
            return _json(verdict="accept", issues=[])
        return _final("ok")

    with patch.object(rlm_module, "get_client") as get_client:
        lm = _mock_lm([])
        lm.completion.side_effect = responder
        get_client.return_value = lm
        rlm = RLM(
            backend="openai",
            backend_kwargs={"model_name": "m"},
            verifier=TargetedVerifier(categories="all"),
        )
        result = rlm.completion("HUGE CONTEXT " * 200, root_prompt="Does this repo support X?")
    assert result.response == "ok"
    assert "Does this repo support X?" in seen["text"]
    assert "HUGE CONTEXT" not in seen["text"]


def test_call_counts_are_recorded():
    code = "```repl\nr = llm_query('hi')\nprint(r)\n```"
    result, _ = _run([code, "sub-answer", _final("done")])
    assert result.call_counts["llm_query"] == 1
    assert result.iterations == 2


def test_router_rejects_persistent_mode():
    with pytest.raises(ValueError):
        RLM(
            backend="openai",
            backend_kwargs={"model_name": "m"},
            router=QueryRouter(),
            persistent=True,
        )

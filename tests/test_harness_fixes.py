"""Regression tests for harness bugs that affected baseline runs.

Covers: opt-in coverage gate, end-of-cell answer capture, stale answer.txt,
effective execution timeouts, depth-0 tool exposure, and the M2 query text.
"""

import time
from unittest.mock import Mock, patch

import rlm.core.rlm as rlm_module
from rlm import RLM
from rlm.core.types import ModelUsageSummary, UsageSummary
from rlm.environments.local_repl import LocalREPL


def _mock_lm(responses: list[str]) -> Mock:
    mock = Mock()
    mock.model_name = "mock-model"
    mock.completion.side_effect = list(responses)
    usage = UsageSummary(
        model_usage_summaries={
            "mock-model": ModelUsageSummary(
                total_calls=1, total_input_tokens=10, total_output_tokens=10
            )
        }
    )
    mock.get_usage_summary.return_value = usage
    mock.get_last_usage.return_value = usage.model_usage_summaries["mock-model"]
    return mock


def _final(content: str) -> str:
    return f"```repl\nanswer['content'] = {content!r}\nanswer['ready'] = True\n```"


# ---------------------------------------------------------------------------
# Coverage gate
# ---------------------------------------------------------------------------


def test_coverage_gate_is_off_by_default():
    with patch.object(rlm_module, "get_client") as get_client:
        lm = _mock_lm([_final("42")])
        get_client.return_value = lm
        result = RLM(backend="openai", backend_kwargs={"model_name": "m"}).completion(
            "line one\nline two\nline three"
        )
    assert result.response == "42"
    assert result.bounce_triggered is False
    assert lm.completion.call_count == 1


def test_coverage_gate_bounces_once_when_enabled():
    with patch.object(rlm_module, "get_client") as get_client:
        lm = _mock_lm([_final("first"), _final("second")])
        get_client.return_value = lm
        result = RLM(
            backend="openai", backend_kwargs={"model_name": "m"}, coverage_gate=True
        ).completion("line one\nline two\nline three")
    assert result.response == "second"
    assert result.bounce_triggered is True
    assert lm.completion.call_count == 2


# ---------------------------------------------------------------------------
# Answer capture
# ---------------------------------------------------------------------------


def test_answer_update_is_captured():
    repl = LocalREPL()
    try:
        result = repl.execute_code("answer.update({'content': 'via update', 'ready': True})")
        assert result.final_answer == "via update"
    finally:
        repl.cleanup()


def test_content_set_after_ready_in_same_cell_is_used():
    repl = LocalREPL()
    try:
        result = repl.execute_code("answer['ready'] = True\nanswer['content'] = 'late content'")
        assert result.final_answer == "late content"
    finally:
        repl.cleanup()


def test_ready_reset_within_cell_is_not_a_submission():
    repl = LocalREPL()
    try:
        result = repl.execute_code(
            "answer['content'] = 'draft'\nanswer['ready'] = True\nanswer['ready'] = False"
        )
        assert result.final_answer is None
    finally:
        repl.cleanup()


def test_submission_is_consumed_after_capture():
    repl = LocalREPL()
    try:
        first = repl.execute_code("answer['content'] = 'x'\nanswer['ready'] = True")
        assert first.final_answer == "x"
        second = repl.execute_code("y = 1")
        assert second.final_answer is None
    finally:
        repl.cleanup()


def test_stale_answer_file_is_not_resubmitted():
    repl = LocalREPL()
    try:
        first = repl.execute_code("with open('answer.txt', 'w') as f:\n    f.write('from file')")
        assert first.final_answer == "from file"
        second = repl.execute_code("z = 2")
        assert second.final_answer is None
    finally:
        repl.cleanup()


# ---------------------------------------------------------------------------
# Execution timeout
# ---------------------------------------------------------------------------


def test_execution_timeout_returns_control():
    repl = LocalREPL(execution_timeout=1.0)
    try:
        start = time.perf_counter()
        result = repl.execute_code("x = 0\nwhile True:\n    x += 1")
        elapsed = time.perf_counter() - start
        assert elapsed < 10, f"timeout did not return control ({elapsed:.1f}s)"
        assert "TimeoutError" in result.stderr
        # The REPL stays usable and keeps state from before the timeout.
        after = repl.execute_code("print('still alive', x > 0)")
        assert "still alive True" in after.stdout
    finally:
        repl.cleanup()


def test_system_exit_in_model_code_is_contained():
    repl = LocalREPL()
    try:
        result = repl.execute_code("raise SystemExit(3)")
        assert "SystemExit" in result.stderr
    finally:
        repl.cleanup()


# ---------------------------------------------------------------------------
# Tool exposure
# ---------------------------------------------------------------------------


def test_depth0_paper_mode_exposes_no_lm_functions():
    repl = LocalREPL(paper_mode=True, max_depth=0)
    try:
        for name in ("llm_query", "llm_query_batched", "llm_batch", "rlm_query"):
            assert name not in repl.globals, name
    finally:
        repl.cleanup()


def test_paper_mode_rlm_query_requires_recursion_callback():
    without = LocalREPL(paper_mode=True, max_depth=1)
    with_cb = LocalREPL(paper_mode=True, max_depth=2, subcall_fn=lambda *a: None)
    try:
        assert "rlm_query" not in without.globals
        assert "rlm_query" in with_cb.globals
        assert "llm_query" in without.globals
    finally:
        without.cleanup()
        with_cb.cleanup()


# ---------------------------------------------------------------------------
# M2 sees the question, not the context payload
# ---------------------------------------------------------------------------


def test_m2_receives_root_prompt_as_query_text():
    seen: dict[str, str] = {}

    def fake_evaluate(**kwargs):
        from rlm.guardrails.m2_intercepts import M2InterceptResult

        seen["query_text"] = kwargs["query_text"]
        return M2InterceptResult(should_bounce=False)

    with (
        patch.object(rlm_module, "get_client") as get_client,
        patch("rlm.guardrails.m2_intercepts.evaluate_m2_intercept", side_effect=fake_evaluate),
    ):
        get_client.return_value = _mock_lm([_final("ok")])
        RLM(
            backend="openai",
            backend_kwargs={"model_name": "m"},
            enable_m2=True,
            m1_m2_context_metadata={"context_type": "codebase"},
        ).completion("HUGE CONTEXT " * 100, root_prompt="Does this repo support X?")

    assert seen["query_text"] == "Does this repo support X?"

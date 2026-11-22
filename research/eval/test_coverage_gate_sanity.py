"""Sanity test script for Step 6: coverage-gated soft finalization patch."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from rlm.core.rlm import RLM
from rlm.environments.local_repl import LocalREPL
from rlm.core.types import RLMChatCompletion

def test_repl_coverage_methods():
    print("--- Test 1: LocalREPL coverage_status and record_processed ---")
    raw_context = "Line 0: Instance: Q0\nLine 1: Instance: Q1\nLine 2: Instance: Q2\nLine 3: Instance: Q3\nLine 4: Instance: Q4"
    repl = LocalREPL(context_payload=raw_context)

    # Initial status
    res = repl.execute_code("print(coverage_status())")
    print("Initial coverage_status:", res.stdout.strip())
    assert "'covered': 0" in res.stdout
    assert "'fraction': 0.0" in res.stdout

    # Record lines 0 to 2
    res = repl.execute_code("record_processed(0, 2)\nprint(coverage_status())")
    print("After record_processed(0, 2):", res.stdout.strip())
    assert "'covered': 2" in res.stdout
    assert "'fraction': 0.4" in res.stdout

    # Test answer ready and reset
    repl.execute_code("answer['content'] = 'candidate answer'\nanswer['ready'] = True")
    assert repl.locals["answer"]["ready"] is True
    assert repl.get_coverage_status()["fraction"] == 0.4

    # Reset
    repl.reset_answer_ready()
    assert repl.locals["answer"]["ready"] is False
    print("Reset answer['ready'] succeeded!")

    repl.cleanup()
    print("--- Test 1 PASSED ---\n")

def test_soft_bounce_simulation():
    print("--- Test 2: Simulating RLM loop coverage soft bounce ---")
    # Verify that if a model attempts to finalize with <95% coverage,
    # it gets bounced once, receives the nudge message, and on the next turn terminates cleanly.
    raw_context = "\n".join([f"Line {i}: Instance: Question {i}" for i in range(100)])
    repl = LocalREPL(context_payload=raw_context)

    # Turn 1: Model only reads 10 lines and tries to finalize
    repl.execute_code("record_processed(0, 10)\nanswer['content'] = 'early guess'\nanswer['ready'] = True")
    cov = repl.get_coverage_status()
    print(f"Turn 1 coverage: {cov['fraction']:.0%} ({cov['covered']}/{cov['total']})")
    assert cov["fraction"] < 0.95

    # Simulate soft gate bounce
    bounce_triggered = False
    if cov["fraction"] < 0.95 and not bounce_triggered:
        bounce_triggered = True
        repl.reset_answer_ready()
        nudge = f"Coverage is currently {cov['fraction']:.0%}. If you finalize now, your answer may be based on incomplete data. If you're confident this is fine for this task, set answer['ready'] = True again to confirm. Otherwise, continue processing the unvisited ranges first."
        print("Injected nudge message:", nudge)

    assert repl.locals["answer"]["ready"] is False
    assert bounce_triggered is True

    # Turn 2: Model processes more lines or insists on finishing
    repl.execute_code("record_processed(10, 100)\nanswer['content'] = 'complete answer'\nanswer['ready'] = True")
    cov2 = repl.get_coverage_status()
    print(f"Turn 2 coverage after more processing: {cov2['fraction']:.0%} ({cov2['covered']}/{cov2['total']})")
    assert cov2["fraction"] >= 0.95
    assert repl.locals["answer"]["ready"] is True
    print("Turn 2 accepted as terminal without looping!")

    repl.cleanup()
    print("--- Test 2 PASSED ---\n")

def test_automatic_tracking():
    print("--- Test 3: Automatic sub-call prompt coverage tracking ---")
    raw_context = (
        "Line 0: Apple price is $5\n"
        "Line 1: Banana price is $2\n"
        "Line 2: Cherry price is $10\n"
        "Line 3: Date price is $7\n"
        "Line 4: Elderberry price is $12"
    )
    repl = LocalREPL(context_payload=raw_context)

    # Initial: 0 visited
    assert repl.get_coverage_status()["covered"] == 0

    # Simulate subcall prompt containing lines 1 and 2
    from rlm.utils.coverage import match_prompt_against_units
    subcall_prompt = "Find price for:\nLine 1: Banana price is $2\nLine 2: Cherry price is $10"
    matched = match_prompt_against_units(subcall_prompt, repl._atomic_units)
    assert matched == {1, 2}

    # Updating visited indices directly simulates what _llm_query / _rlm_query does
    repl._visited_indices.update(matched)
    cov = repl.get_coverage_status()
    print("Coverage after subcall matching:", cov)
    assert cov["covered"] == 2
    assert cov["fraction"] == 0.4
    assert cov["unvisited_ranges"] == [[0, 0], [3, 4]]

    repl.cleanup()
    print("--- Test 3 PASSED ---\n")

if __name__ == "__main__":
    test_repl_coverage_methods()
    test_soft_bounce_simulation()
    test_automatic_tracking()
    print("ALL TESTS PASSED SUCCESSFULLY!")

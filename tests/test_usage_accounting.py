"""Usage accounting: same-named root/sub clients and recursive child RLMs."""

from unittest.mock import patch

import rlm.core.rlm as rlm_module
from rlm import RLM
from rlm.core.lm_handler import LMHandler
from tests.mock_lm import MockLM


def test_handler_sums_clients_that_share_a_model_name():
    root = MockLM(model_name="same", responses=["r"] * 3)
    sub = MockLM(model_name="same", responses=["s"] * 3)
    handler = LMHandler(root, other_backend_client=sub)
    handler.register_client(sub.model_name, sub)
    for _ in range(3):
        root.completion("x")
    sub.completion("y")
    usage = handler.get_usage_summary()
    # Before the fix this reported 1 call: the root client's usage was dropped.
    assert usage.total_calls == 4
    assert usage.total_input_tokens == 40


def test_child_rlm_usage_is_included_in_root_usage():
    def respond(messages):
        meta = messages[1]["content"] if isinstance(messages, list) and len(messages) > 1 else ""
        if "Answer the following: child task" in meta:
            return "```repl\nanswer['content'] = 'child done'\nanswer['ready'] = True\n```"
        turns = sum(1 for m in messages if m.get("role") == "assistant")
        if turns == 0:
            return "```repl\nr = rlm_query(context, 'child task')\nprint(r)\n```"
        return "```repl\nanswer['content'] = 'root done'\nanswer['ready'] = True\n```"

    created: list[MockLM] = []

    def fresh_client(backend, kwargs):
        client = MockLM(model_name="mock", response_fn=respond)
        created.append(client)
        return client

    with patch.object(rlm_module, "get_client", side_effect=fresh_client):
        result = RLM(
            backend="openai", backend_kwargs={"model_name": "mock"}, max_depth=2
        ).completion("ctx", root_prompt="root task")
    assert result.response == "root done"
    assert result.call_counts["rlm_query"] == 1
    total_calls = sum(c._call_count for c in created)
    # Root: 2 turns. Child: 1 turn. Every call must be in the reported usage.
    assert total_calls == 3
    assert result.usage_summary.total_calls == total_calls

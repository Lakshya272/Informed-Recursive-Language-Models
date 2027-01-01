from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from rlm.clients.vertex_gemini import (
    VertexGeminiClient,
    cost_usd,
    extract_candidate_text,
    parse_usage_metadata,
    vertex_openai_base_url,
    vertex_openai_model,
)


def _response(text: str | None, finish_reason: str, prompt: int, completion: int):
    return SimpleNamespace(
        model="gemini-3.8-flash",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=text),
                finish_reason=finish_reason,
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=prompt + completion,
            completion_tokens_details=None,
            prompt_tokens_details=None,
        ),
    )


class VertexOpenAIHelpersTests(unittest.TestCase):
    def test_base_url_and_model_id(self) -> None:
        url = vertex_openai_base_url("YOUR_GCP_PROJECT_ID", "global")
        self.assertEqual(
            url,
            "https://aiplatform.googleapis.com/v1/projects/YOUR_GCP_PROJECT_ID/"
            "locations/global/endpoints/openapi",
        )
        self.assertEqual(vertex_openai_model("gemini-3.8-flash"), "google/gemini-3.8-flash")
        self.assertEqual(vertex_openai_model("google/gemini-3.8-flash"), "google/gemini-3.8-flash")

    def test_usage_normalizes_openai_shape(self) -> None:
        parsed = parse_usage_metadata(
            {
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "total_tokens": 120,
            }
        )
        self.assertEqual(parsed["prompt_tokens"], 100)
        self.assertEqual(parsed["output_tokens"], 20)
        self.assertEqual(parsed["total_tokens"], 120)

    def test_usage_preserves_reasoning_tokens_without_double_counting(self) -> None:
        parsed = parse_usage_metadata(
            {
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "completion_tokens_details": {"reasoning_tokens": 7},
                "total_tokens": 120,
            }
        )
        self.assertEqual(parsed["thoughts_tokens"], 7)
        self.assertEqual(parsed["candidates_tokens"], 13)
        self.assertEqual(parsed["output_tokens"], 20)

    def test_cost_uses_stated_rates(self) -> None:
        self.assertAlmostEqual(cost_usd(1_000_000, 1_000_000), 0.75 + 3.75)
        self.assertAlmostEqual(cost_usd(0, 0), 0.0)

    def test_extract_text_and_reject_malformed_response(self) -> None:
        self.assertEqual(
            extract_candidate_text(_response("```repl\nprint(1)\n```", "stop", 1, 2)),
            "```repl\nprint(1)\n```",
        )
        with self.assertRaisesRegex(ValueError, "MALFORMED_FUNCTION_CALL"):
            extract_candidate_text(_response(None, "MALFORMED_FUNCTION_CALL", 1, 2))


class VertexOpenAIClientTests(unittest.TestCase):
    def test_client_forwards_openai_messages_to_official_vertex_endpoint(self) -> None:
        fake = Mock()
        fake.chat.completions.create.return_value = _response(
            "```repl\nprint(1)\n```", "stop", 10, 5
        )
        with patch("rlm.clients.vertex_gemini.openai.OpenAI", return_value=fake) as factory:
            client = VertexGeminiClient(
                api_key="test",
                project_id="test-project",
                location="global",
                model_name="gemini-3.8-flash",
            )
            result = client.completion(
                [
                    {"role": "system", "content": "system instruction"},
                    {"role": "user", "content": "write a repl block"},
                ]
            )

        self.assertIn("```repl", result)
        factory.assert_called_once()
        ctor = factory.call_args.kwargs
        self.assertEqual(
            ctor["base_url"],
            "https://aiplatform.googleapis.com/v1/projects/test-project/"
            "locations/global/endpoints/openapi",
        )
        # A non-OAuth key is sent as X-Goog-Api-Key, not as a bearer token.
        self.assertEqual(ctor["api_key"], "none")
        self.assertEqual(ctor["http_client"].headers["X-Goog-Api-Key"], "test")
        self.assertEqual(ctor["max_retries"], 3)
        request = fake.chat.completions.create.call_args.kwargs
        self.assertEqual(request["model"], "google/gemini-3.8-flash")
        self.assertEqual(request["messages"][0]["role"], "system")
        self.assertEqual(
            request["extra_body"]["google"]["thinking_config"]["thinking_level"], "low"
        )
        self.assertNotIn("tools", request)
        self.assertNotIn("tool_choice", request)

    def test_malformed_function_call_is_retried_and_all_usage_is_counted(self) -> None:
        fake = Mock()
        fake.chat.completions.create.side_effect = [
            _response(None, "MALFORMED_FUNCTION_CALL", 10, 5),
            _response("```repl\nprint(1)\n```", "stop", 11, 6),
        ]
        with patch("rlm.clients.vertex_gemini.openai.OpenAI", return_value=fake):
            client = VertexGeminiClient(
                api_key="test",
                project_id="test-project",
                model_name="gemini-3.8-flash",
                malformed_retry_delay=0,
            )
            result = client.completion("write a repl block")

        self.assertIn("```repl", result)
        self.assertEqual(fake.chat.completions.create.call_count, 2)
        usage = client.get_usage_summary().model_usage_summaries["gemini-3.8-flash"]
        self.assertEqual(usage.total_calls, 2)
        self.assertEqual(usage.total_input_tokens, 21)
        self.assertEqual(usage.total_output_tokens, 11)
        last_usage = client.get_last_usage()
        self.assertEqual(last_usage.total_calls, 2)
        self.assertEqual(last_usage.total_input_tokens, 21)
        self.assertEqual(last_usage.total_output_tokens, 11)


if __name__ == "__main__":
    unittest.main()

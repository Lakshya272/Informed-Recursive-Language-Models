"""Deterministic offline LM for ``run_ablation.py --dry-run``.

It exercises every code path (routing, root REPL turns, sub-calls, verifier
bounce, resubmission) without network access. Its answers are scripted; scores
from a dry run say nothing about any real model.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from rlm.clients.base_lm import BaseLM
from rlm.core.types import ModelUsageSummary, UsageSummary
from rlm.guardrails.prompts import ROUTER_SYSTEM_PROMPT, VERIFIER_SYSTEM_PROMPT
from rlm.guardrails.router import classify_query_rules

_WORD = re.compile(r"mention the word '(\w+)'")


def _stable_bit(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16) % 2


class ScriptedLM(BaseLM):
    def __init__(self, model_name: str = "dry-run-model", **kwargs: Any):
        super().__init__(model_name=model_name)
        self._calls = 0
        self._in = 0
        self._out = 0
        self._last = (0, 0)

    # ------------------------------------------------------------------
    def _reply(self, prompt: Any) -> str:
        messages = (
            prompt if isinstance(prompt, list) else [{"role": "user", "content": str(prompt)}]
        )
        system = messages[0]["content"] if messages and messages[0].get("role") == "system" else ""
        if system == ROUTER_SYSTEM_PROMPT:
            question = messages[1]["content"].split("CONTEXT FACTS:")[0]
            category, _, _ = classify_query_rules(question)
            return json.dumps({"category": category, "confidence": "high", "rationale": "dry run"})
        if system == VERIFIER_SYSTEM_PROMPT:
            body = messages[1]["content"]
            if _stable_bit(body) == 1:
                return json.dumps({"verdict": "revise", "issues": ["dry-run: recount in code"]})
            return json.dumps({"verdict": "accept", "issues": []})
        if system:  # root (or child) RLM turn
            return self._rlm_turn(messages)
        return "dry-run sub-call response"  # llm_query or base LLM

    def _rlm_turn(self, messages: list[dict[str, Any]]) -> str:
        transcript = "\n".join(str(m.get("content", "")) for m in messages)
        assistant_turns = sum(1 for m in messages if m.get("role") == "assistant")
        bounced = "verification pass flagged" in transcript
        word = _WORD.search(transcript)
        if assistant_turns == 0:
            return "Inspecting the context.\n```repl\nprint(type(context), len(context))\n```"
        if word:
            w = word.group(1)
            # First draft is off by one on half of the tasks, so the verifier has
            # something to fix; after a bounce the count is computed exactly.
            # The probe's printed context length differs per task, so this varies.
            last_output = str(messages[-2].get("content", "")) if len(messages) >= 2 else ""
            offset = 0 if bounced else _stable_bit(last_output)
            code = (
                f"n = sum(1 for line in str(context).splitlines() if '{w}' in line) + {offset}\n"
                "answer['content'] = str(n)\nanswer['ready'] = True"
            )
        else:
            code = "answer['content'] = '0'\nanswer['ready'] = True"
        return f"Submitting.\n```repl\n{code}\n```"

    # ------------------------------------------------------------------
    def completion(self, prompt: Any, model: str | None = None) -> str:
        text = self._reply(prompt)
        tokens_in = max(1, len(str(prompt)) // 4)
        tokens_out = max(1, len(text) // 4)
        self._calls += 1
        self._in += tokens_in
        self._out += tokens_out
        self._last = (tokens_in, tokens_out)
        return text

    async def acompletion(self, prompt: Any, model: str | None = None) -> str:
        return self.completion(prompt, model)

    def get_usage_summary(self) -> UsageSummary:
        return UsageSummary(
            model_usage_summaries={
                self.model_name: ModelUsageSummary(
                    total_calls=self._calls,
                    total_input_tokens=self._in,
                    total_output_tokens=self._out,
                )
            }
        )

    def get_last_usage(self) -> ModelUsageSummary:
        return ModelUsageSummary(
            total_calls=1, total_input_tokens=self._last[0], total_output_tokens=self._last[1]
        )


def install_dry_run() -> None:
    """Route every client the runner creates to ScriptedLM (process-local)."""
    import rlm.clients as clients
    import rlm.core.rlm as rlm_core

    def _fake_get_client(backend: str, backend_kwargs: dict[str, Any]) -> BaseLM:
        return ScriptedLM(model_name=str((backend_kwargs or {}).get("model_name", "dry-run-model")))

    rlm_core.get_client = _fake_get_client
    clients.get_client = _fake_get_client

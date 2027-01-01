import time
from collections.abc import Callable
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from rlm.clients import BaseLM, get_client
from rlm.core.lm_handler import LMHandler
from rlm.core.types import (
    ClientBackend,
    CodeBlock,
    EnvironmentType,
    REPLResult,
    RLMChatCompletion,
    RLMIteration,
    RLMMetadata,
    UsageSummary,
)
from rlm.environments import BaseEnv, SupportsPersistence, get_environment
from rlm.logger import RLMLogger, VerbosePrinter
from rlm.utils.exceptions import (
    BudgetExceededError,
    CancellationError,
    ErrorThresholdExceededError,
    TimeoutExceededError,
    TokenLimitExceededError,
)
from rlm.utils.parsing import (
    find_code_blocks,
    format_iteration,
)
from rlm.utils.prompts import (
    RLM_SYSTEM_PROMPT,
    QueryMetadata,
    build_rlm_system_prompt,
    build_user_prompt,
)
from rlm.utils.rlm_query_args import stitch_query_and_context
from rlm.utils.rlm_utils import filter_sensitive_keys
from rlm.utils.token_utils import count_tokens, get_context_limit

if TYPE_CHECKING:
    from rlm.guardrails import QueryRouter, TargetedVerifier


class RLM:
    """
    Recursive Language Model class that the user instantiates and runs on their tasks.

    Each completion() call spawns its own environment and LM handler, which are
    cleaned up when the call completes.
    """

    def __init__(
        self,
        backend: ClientBackend = "openai",
        backend_kwargs: dict[str, Any] | None = None,
        environment: EnvironmentType = "local",
        environment_kwargs: dict[str, Any] | None = None,
        depth: int = 0,
        max_depth: int = 1,
        max_iterations: int = 30,
        max_budget: float | None = None,
        max_timeout: float | None = None,
        max_tokens: int | None = None,
        max_errors: int | None = None,
        custom_system_prompt: str | None = None,
        other_backends: list[ClientBackend] | None = None,
        other_backend_kwargs: list[dict[str, Any]] | None = None,
        logger: RLMLogger | None = None,
        verbose: bool = False,
        persistent: bool = False,
        custom_tools: dict[str, Any] | None = None,
        custom_sub_tools: dict[str, Any] | None = None,
        compaction: bool = False,
        compaction_threshold_pct: float = 0.85,
        max_concurrent_subcalls: int = 4,
        on_subcall_start: Callable[[int, str, str], None] | None = None,
        on_subcall_complete: Callable[[int, str, float, str | None], None] | None = None,
        on_iteration_start: Callable[[int, int], None] | None = None,
        on_iteration_complete: Callable[[int, int, float], None] | None = None,
        sampling_args: dict[str, Any] | None = None,
        sub_sampling_args: dict[str, Any] | None = None,
        orchestrator: bool = True,
        user_prologue: str | None = None,
        paper_mode: bool = False,
        coverage_gate: bool = False,
        router: "QueryRouter | None" = None,
        verifier: "TargetedVerifier | None" = None,
        system_prompt_by_depth: dict[int, str] | None = None,
    ):
        """
        Args:
            backend: The backend to use for the RLM.
            backend_kwargs: The kwargs to pass to the backend.
            environment: The environment to use for the RLM.
            environment_kwargs: The kwargs to pass to the environment.
            depth: The current depth of the RLM (0-indexed).
            max_depth: The maximum depth of recursion. When depth >= max_depth, falls back to plain LM completion.
            max_iterations: The maximum number of iterations of the RLM.
            max_budget: Maximum budget in USD. Execution stops if exceeded. Requires cost-tracking backend (e.g., OpenRouter).
            max_timeout: Maximum execution time in seconds. Execution stops if exceeded, returning best answer if available.
            max_tokens: Maximum total tokens (input + output). Execution stops if exceeded, returning best answer if available.
            max_errors: Maximum consecutive errors before stopping. Execution stops if exceeded, returning best answer if available.
            custom_system_prompt: The custom system prompt to use for the RLM.
            other_backends: A list of other client backends that the environments can use to make sub-calls.
            other_backend_kwargs: The kwargs to pass to the other client backends (ordered to match other_backends).
            logger: The logger to use for the RLM.
            verbose: Whether to print verbose output in rich to console.
            persistent: If True, reuse the environment across completion() calls for multi-turn conversations.
            custom_tools: Dict of custom functions/tools available in the REPL. Keys are function names,
                values are callable functions. These are injected into the REPL globals.
            custom_sub_tools: Dict of custom tools for sub-agents (llm_query calls). If None, inherits
                from custom_tools. Pass an empty dict {} to disable tools for sub-agents.
            compaction: If True, keep full root model history in REPL variable `history` and compact
                when root context reaches compaction_threshold_pct of the model's context limit.
            compaction_threshold_pct: When compaction is on, trigger summarization when root
                message token count reaches this fraction of the model context limit (default 0.85).
            max_concurrent_subcalls: Maximum number of parallel threads for rlm_query_batched subcalls.
                Each child RLM runs in its own thread. Default 4.
            on_subcall_start: Callback fired when a child RLM starts. Args: (depth, model, prompt_preview).
            on_subcall_complete: Callback fired when a child RLM completes. Args: (depth, model, duration, error_or_none).
            on_iteration_start: Callback fired when an iteration starts. Args: (depth, iteration_num).
            on_iteration_complete: Callback fired when an iteration completes. Args: (depth, iteration_num, duration).
            paper_mode: If True, the REPL exposes only the tools described in the RLM paper's
                Appendix C prompts (``llm_query`` at depth >= 1, ``rlm_query`` only when recursion is
                enabled; no ``SHOW_VARS`` or batched helpers). It does not change finalization.
            coverage_gate: If True, the first finalization is bounced once when fewer than 95% of
                the context lines were sent to sub-calls. Off by default: it is an experimental
                intervention, not part of the baseline RLM loop.
            router: Optional ``rlm.guardrails.QueryRouter``. Runs once per root completion before
                the REPL is created. When ``router.apply_depth`` is True its decision sets the
                recursion depth for that completion (``max_depth`` is then only the value used
                without a router); when ``router.apply_advisory`` is True a strategy note is added.
                The decision is returned in ``RLMChatCompletion.routing``.
            verifier: Optional ``rlm.guardrails.TargetedVerifier``. Checks the first submitted
                answer once and may send it back with concrete problems; the next submission is
                accepted. The record (draft, issues, final) is in ``RLMChatCompletion.verification``.
            system_prompt_by_depth: Optional per-depth system prompts, used when the router picks
                the depth (e.g. {0: depth0_prompt, 1: depth1_prompt, 2: depth2_prompt}). Falls back
                to ``custom_system_prompt``.
        """
        # Sampling args plumbed into backend_kwargs / other_backend_kwargs
        # before the clients are constructed, so they reach the chat-completions
        # call (e.g. temperature, top_p, max_tokens, seed). ``sampling_args``
        # applies to the root model (depth=0); ``sub_sampling_args`` to
        # depth=1 sub-LLM calls. If ``sub_sampling_args`` is set without an
        # ``other_backends``, we mirror the root backend so depth=1 routes
        # through a separate client with its own sampling args.
        if sampling_args is not None:
            backend_kwargs = dict(backend_kwargs or {})
            existing = dict(backend_kwargs.get("sampling_args") or {})
            existing.update(sampling_args)
            backend_kwargs["sampling_args"] = existing
        if sub_sampling_args is not None:
            if other_backends is None:
                other_backends = [backend]
                other_backend_kwargs = [dict(backend_kwargs or {})]
            else:
                other_backend_kwargs = [dict(kw or {}) for kw in (other_backend_kwargs or [{}])]
            first = dict(other_backend_kwargs[0])
            existing = dict(first.get("sampling_args") or {})
            existing.update(sub_sampling_args)
            first["sampling_args"] = existing
            other_backend_kwargs[0] = first

        # Store config for spawning per-completion
        self.backend = backend
        self.backend_kwargs = backend_kwargs
        self.environment_type = environment
        self.environment_kwargs = (
            environment_kwargs.copy() if environment_kwargs is not None else {}
        )
        # Validate other_backends: currently only support one additional backend
        if other_backends is not None:
            if len(other_backends) != 1:
                raise ValueError(
                    "We currently only support one additional backend for the recursive sub-calls! "
                    "This model will be the model used for recursive sub-calls, but this will change in the future"
                )

        self.other_backends = other_backends
        self.other_backend_kwargs = other_backend_kwargs

        # Custom tools: functions available in the REPL environment
        self.custom_tools = custom_tools
        # Sub-tools: if None, inherit from custom_tools; if {}, no tools for sub-agents
        self.custom_sub_tools = custom_sub_tools if custom_sub_tools is not None else custom_tools

        self.compaction = compaction
        self.compaction_threshold_pct = compaction_threshold_pct
        self.max_concurrent_subcalls = max_concurrent_subcalls

        self.depth = depth
        self.max_depth = max_depth
        self.max_iterations = max_iterations
        self.max_budget = max_budget
        self.max_timeout = max_timeout
        self.max_tokens = max_tokens
        self.max_errors = max_errors
        self.system_prompt = custom_system_prompt if custom_system_prompt else RLM_SYSTEM_PROMPT
        self.orchestrator = orchestrator
        self.paper_mode = paper_mode
        self.coverage_gate = coverage_gate
        self.router = router
        self.verifier = verifier
        self.system_prompt_by_depth = dict(system_prompt_by_depth or {})
        if router is not None and persistent:
            raise ValueError(
                "router cannot be combined with persistent=True: the REPL is created once, so a "
                "per-completion depth cannot be applied."
            )
        # Depth and system prompt actually used by the current completion. They
        # differ from max_depth / system_prompt only when a router sets the depth.
        self._active_max_depth = max_depth
        self._active_system_prompt = self.system_prompt
        # Optional user-prologue message inserted between the metadata user
        # message and the iter-0 turn prompt. Mirrors RLMTrainEnv's
        # ``user_prologue`` so canonical inference can match envs that
        # depend on a task-specific tips message (e.g. BC+).
        self.user_prologue = user_prologue
        self.logger = logger
        self.verbose = VerbosePrinter(enabled=verbose)

        # Event callbacks for live tree display
        self.on_subcall_start = on_subcall_start
        self.on_subcall_complete = on_subcall_complete
        self.on_iteration_start = on_iteration_start
        self.on_iteration_complete = on_iteration_complete

        # Tracking (cumulative across all calls including children)
        self._cumulative_cost: float = 0.0
        self._consecutive_errors: int = 0
        self._last_error: str | None = None
        self._best_partial_answer: str | None = None
        self._completion_start_time: float | None = None  # Set when completion() starts

        # Persistence support
        self.persistent = persistent
        self._persistent_env: SupportsPersistence | None = None

        # Validate persistence support at initialization
        if self.persistent:
            self._validate_persistent_environment_support()

        # Log metadata if logger is provided
        if self.logger or verbose:
            metadata = RLMMetadata(
                root_model=backend_kwargs.get("model_name", "unknown")
                if backend_kwargs
                else "unknown",
                max_depth=max_depth,
                max_iterations=max_iterations,
                backend=backend,
                backend_kwargs=filter_sensitive_keys(backend_kwargs) if backend_kwargs else {},
                environment_type=environment,
                environment_kwargs=filter_sensitive_keys(environment_kwargs)
                if environment_kwargs
                else {},
                other_backends=other_backends,
            )
            if self.logger:
                self.logger.log_metadata(metadata)
            self.verbose.print_metadata(metadata)

    @contextmanager
    def _spawn_completion_context(
        self, prompt: str | dict[str, Any], root_prompt: str | None = None
    ):
        """
        Spawn an LM handler and environment for a single completion call.

        When persistent=True, the environment is reused across calls.
        When persistent=False (default), creates fresh environment each call.
        If a router is configured, it runs after the LM handler starts and before
        the environment is created, so its depth decides which REPL tools exist.
        Yields ``(lm_handler, environment, routing_decision_or_None)``.
        """
        # Create client and wrap in handler
        client: BaseLM = get_client(self.backend, self.backend_kwargs)

        # Create other_backend_client if provided (for depth=1 routing)
        other_backend_client: BaseLM | None = None
        if self.other_backends and self.other_backend_kwargs:
            other_backend_client = get_client(self.other_backends[0], self.other_backend_kwargs[0])

        lm_handler = LMHandler(client, other_backend_client=other_backend_client)

        # Register other clients to be available as sub-call options (by model name).
        # Reuse other_backend_client for the first entry so each (backend, kwargs)
        # pair is instantiated exactly once.
        if other_backend_client is not None:
            lm_handler.register_client(other_backend_client.model_name, other_backend_client)
            for backend, kwargs in zip(
                self.other_backends[1:],
                self.other_backend_kwargs[1:],
                strict=True,
            ):
                other_client: BaseLM = get_client(backend, kwargs)
                lm_handler.register_client(other_client.model_name, other_client)

        lm_handler.start()
        try:
            routing = self._route(prompt, root_prompt, lm_handler)
            run_depth = self.max_depth
            if routing is not None and self.router is not None and self.router.apply_depth:
                run_depth = routing.depth
            self._active_max_depth = run_depth
            self._active_system_prompt = self.system_prompt_by_depth.get(
                run_depth, self.system_prompt
            )
            environment = self._make_environment(prompt, lm_handler, run_depth)
        except BaseException:
            lm_handler.stop()
            raise

        try:
            yield lm_handler, environment, routing
        finally:
            lm_handler.stop()
            if not self.persistent and hasattr(environment, "cleanup"):
                environment.cleanup()

    def _guardrail_client(self, lm_handler: LMHandler, which: str):
        """(completion_fn, usage_fn) for router/verifier calls on the chosen client.

        Calls go straight to the client, so their tokens count toward the
        handler's usage summary like any other call.
        """
        client = lm_handler.default_client if which == "root" else lm_handler.get_client(None, 1)

        def completion_fn(messages: list[dict[str, str]]) -> str:
            return client.completion(messages)

        def usage_fn() -> dict[str, Any]:
            usage = client.get_last_usage()
            return {
                "model": client.model_name,
                "input_tokens": usage.total_input_tokens,
                "output_tokens": usage.total_output_tokens,
                "cost_usd": usage.total_cost or 0.0,
            }

        return completion_fn, usage_fn

    @staticmethod
    def _query_text(prompt: str | dict[str, Any], root_prompt: str | None) -> str:
        """The question shown to the router and verifier (never the context payload)."""
        if root_prompt:
            return str(root_prompt)
        return prompt if isinstance(prompt, str) else ""

    def _route(self, prompt, root_prompt, lm_handler: LMHandler):
        if self.router is None or self.depth > 0:
            return None
        completion_fn, usage_fn = self._guardrail_client(lm_handler, self.router.client)
        return self.router.route(
            self._query_text(prompt, root_prompt),
            context=prompt,
            completion_fn=completion_fn if self.router.mode == "llm" else None,
            usage_fn=usage_fn,
        )

    def _make_environment(
        self, prompt: str | dict[str, Any], lm_handler: LMHandler, run_depth: int
    ) -> BaseEnv:
        # Environment: reuse if persistent, otherwise create fresh
        if self.persistent and self._persistent_env is not None:
            environment = self._persistent_env
            # Defensive check: ensure environment supports persistence methods
            if not self._env_supports_persistence(environment):
                raise RuntimeError(
                    f"Persistent environment of type '{type(environment).__name__}' does not "
                    f"implement required methods (update_handler_address, add_context, get_context_count). "
                    f"This should have been caught at initialization."
                )
            environment.update_handler_address((lm_handler.host, lm_handler.port))
            environment.add_context(prompt)
        else:
            env_kwargs = self.environment_kwargs.copy()
            env_kwargs["lm_handler_address"] = (lm_handler.host, lm_handler.port)
            env_kwargs["context_payload"] = prompt
            env_kwargs["depth"] = self.depth + 1  # Environment depth is RLM depth + 1
            env_kwargs["max_depth"] = run_depth
            # For environments that support recursive RLM calls, pass the subcall
            # callback when max_depth > 1. local/ipython invoke it in-process;
            # docker invokes it via its host-side proxy (/rlm_query endpoints).
            if self.environment_type in ("local", "ipython", "docker") and run_depth > 1:
                env_kwargs["subcall_fn"] = self._subcall
            # Pass custom tools to the environment
            if self.custom_tools is not None:
                env_kwargs["custom_tools"] = self.custom_tools
            if self.custom_sub_tools is not None:
                env_kwargs["custom_sub_tools"] = self.custom_sub_tools
            if self.compaction and self.environment_type in ("local", "docker"):
                env_kwargs["compaction"] = True
            env_kwargs["max_concurrent_subcalls"] = self.max_concurrent_subcalls
            env_kwargs["paper_mode"] = self.paper_mode
            environment: BaseEnv = get_environment(self.environment_type, env_kwargs)

            if self.persistent:
                self._persistent_env = environment
        return environment

    def _setup_prompt(
        self,
        prompt: str | dict[str, Any],
        root_prompt: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        Setup the system prompt for the RLM. Also include metadata about the prompt and build
        up the initial message history.
        """
        metadata = QueryMetadata(prompt)
        message_history = build_rlm_system_prompt(
            system_prompt=self._active_system_prompt or self.system_prompt,
            query_metadata=metadata,
            custom_tools=self.custom_tools,
            root_prompt=root_prompt,
            orchestrator=self.orchestrator,
        )
        if self.user_prologue:
            message_history.append({"role": "user", "content": self.user_prologue})
        if self.compaction:
            message_history[0]["content"] += (
                "\n\nThe full conversation history (trajectory segments and any summaries) "
                "is available in the REPL variable `history` as a list."
            )
        return message_history

    def completion(
        self, prompt: str | dict[str, Any], root_prompt: str | None = None
    ) -> RLMChatCompletion:
        """
        Recursive Language Model completion call. This is the main entry point for querying an RLM, and
        can replace a regular LM completion call.

        Spawns its own environment and LM handler for the duration of this call.

        Args:
            prompt: A single string or dictionary of messages to pass as context to the model.
            root_prompt: We allow the RLM's root LM to see a (small) prompt that the user specifies. A common example of this
            is if the user is asking the RLM to answer a question, we can pass the question as the root prompt.
        Returns:
            A final answer as a string.
        """
        time_start = time.perf_counter()
        self._completion_start_time = time_start

        # Reset tracking state for this completion
        self._consecutive_errors = 0
        self._last_error = None
        self._best_partial_answer = None
        # If we're a child RLM at max depth, fallback to the regular LM.
        if self.depth > 0 and self.depth >= self.max_depth:
            return self._fallback_answer(prompt)

        if self.logger:
            self.logger.clear_iterations()

        with self._spawn_completion_context(prompt, root_prompt) as (
            lm_handler,
            environment,
            routing,
        ):
            message_history = self._setup_prompt(prompt, root_prompt=root_prompt)
            if routing is not None:
                if routing.advisory:
                    message_history.append({"role": "user", "content": routing.advisory})
                if self.verbose.enabled and self.verbose.console:
                    self.verbose.console.print(
                        f"\n[Router] {routing.effective_category} (raw: {routing.category}, "
                        f"{routing.confidence}, source: {routing.source}) -> depth {self._active_max_depth}\n"
                    )

            bounce_triggered: bool = False
            bounce_turn: int | None = None
            bounce_resulted_in_more_processing: bool = False
            subcalls_at_bounce: int = 0
            coverage_at_final: float = 0.0

            # Root REPL cells (for the verifier) and sub-call counts by type.
            cells: list[dict[str, Any]] = []
            call_counts: dict[str, int] = {"llm_query": 0, "rlm_query": 0}
            # rlm_query runs on clients outside this handler (child RLMs, max-depth
            # fallbacks), so their usage must be added to the handler's usage.
            child_usage: list[UsageSummary] = []
            verification = None  # VerificationRecord once the verifier has run
            verifier_calls_at_bounce = 0

            def _record_iteration(iteration: RLMIteration, turn: int) -> None:
                for block in iteration.code_blocks:
                    result = block.result
                    cells.append(
                        {
                            "turn": turn,
                            "code": block.code,
                            "stdout": result.stdout if result else "",
                            "stderr": result.stderr if result else "",
                        }
                    )
                    for call in (result.rlm_calls if result else []) or []:
                        key = call.call_type or "llm_query"
                        call_counts[key] = call_counts.get(key, 0) + 1
                        if key == "rlm_query" and call.usage_summary is not None:
                            child_usage.append(call.usage_summary)

            def _finish_records(final_text: str | None, turns_used: int) -> None:
                if verification is None:
                    return
                verification.final_answer = final_text
                if verification.bounced:
                    verification.answer_changed = (final_text or "").strip() != (
                        verification.draft_answer or ""
                    ).strip()
                    verification.turns_after_bounce = turns_used - (verification.bounce_turn or 0)
                    total = call_counts.get("llm_query", 0) + call_counts.get("rlm_query", 0)
                    verification.subcalls_after_bounce = total - verifier_calls_at_bounce

            def _result(final_text: str | None, turns_used: int, time_end: float, usage):
                _finish_records(final_text, turns_used)
                usage = UsageSummary.merge(usage, *child_usage)
                traj_metadata = self.logger.get_trajectory() if self.logger else None
                if traj_metadata is not None:
                    traj_metadata["coverage_at_final"] = coverage_at_final
                    traj_metadata["bounce_triggered"] = bounce_triggered
                    traj_metadata["bounce_resulted_in_more_processing"] = (
                        bounce_resulted_in_more_processing
                    )
                return RLMChatCompletion(
                    root_model=self.backend_kwargs.get("model_name", "unknown")
                    if self.backend_kwargs
                    else "unknown",
                    prompt=prompt,
                    response=final_text,
                    usage_summary=usage,
                    execution_time=time_end - time_start,
                    metadata=traj_metadata,
                    coverage_at_final=coverage_at_final,
                    bounce_triggered=bounce_triggered,
                    bounce_resulted_in_more_processing=bounce_resulted_in_more_processing,
                    routing=routing.to_dict() if routing is not None else None,
                    verification=verification.to_dict() if verification is not None else None,
                    call_counts=dict(call_counts),
                    iterations=turns_used,
                    max_depth_used=self._active_max_depth,
                )

            def _bounce(iteration: RLMIteration, turn: int, message: str) -> None:
                """Reject the submission, record the turn, and inject ``message``."""
                nonlocal message_history
                iteration.final_answer = None
                if hasattr(environment, "reset_answer_ready"):
                    environment.reset_answer_ready()
                if iteration.response and iteration.response.strip():
                    self._best_partial_answer = iteration.response
                if self.logger:
                    self.logger.log(iteration)
                self.verbose.print_iteration(iteration, turn)
                new_messages = format_iteration(iteration)
                message_history.extend(new_messages)
                nudge_msg = {"role": "user", "content": message}
                message_history.append(nudge_msg)
                if self.compaction and hasattr(environment, "append_compaction_entry"):
                    environment.append_compaction_entry(new_messages)
                    environment.append_compaction_entry([nudge_msg])

            compaction_count = 0
            last_had_no_code = False
            try:
                for i in range(self.max_iterations):
                    # Check timeout before each iteration
                    self._check_timeout(i, time_start)

                    # Compaction: check if context needs summarization
                    if self.compaction and hasattr(environment, "append_compaction_entry"):
                        current_tokens, threshold_tokens, max_tokens = self._get_compaction_status(
                            message_history
                        )
                        self.verbose.print_compaction_status(
                            current_tokens, threshold_tokens, max_tokens
                        )
                        if current_tokens >= threshold_tokens:
                            compaction_count += 1
                            self.verbose.print_compaction()
                            message_history = self._compact_history(
                                lm_handler, environment, message_history, compaction_count
                            )

                    context_count = (
                        environment.get_context_count()
                        if isinstance(environment, SupportsPersistence)
                        else 1
                    )
                    history_count = (
                        environment.get_history_count()
                        if isinstance(environment, SupportsPersistence)
                        else 0
                    )
                    # Fully prefixed trajectory: persist the per-turn user prompt
                    # into message_history so the model sees a single continuous
                    # [system, metadata, user_0, assistant_0, repl_0, user_1, ...]
                    # chain across turns.
                    user_msg = build_user_prompt(
                        root_prompt,
                        i,
                        context_count,
                        history_count,
                        max_iterations=self.max_iterations,
                    )
                    if last_had_no_code:
                        reminder = (
                            "Reminder: You did not execute any Python code in the previous turn. The dataset is already stored in the REPL variable `context`. "
                            "Execute a ```repl``` block (e.g. `print(type(context), len(context))`) to inspect the data and proceed with your analysis.\n\n"
                        )
                        user_msg["content"] = reminder + user_msg["content"]
                    message_history.append(user_msg)

                    iteration: RLMIteration = self._completion_turn(
                        prompt=message_history,
                        lm_handler=lm_handler,
                        environment=environment,
                    )
                    _record_iteration(iteration, i + 1)

                    # Check error/budget/token limits after each iteration
                    self._check_iteration_limits(iteration, i, lm_handler)

                    # The REPL signals completion by populating
                    # ``answer["content"]`` and setting ``answer["ready"] = True``.
                    # Each environment surfaces that on ``REPLResult.final_answer``.
                    final_answer = None
                    for block in iteration.code_blocks:
                        if getattr(block.result, "final_answer", None) is not None:
                            final_answer = block.result.final_answer
                            break
                    iteration.final_answer = final_answer
                    last_had_no_code = len(iteration.code_blocks) == 0 and final_answer is None

                    # Targeted verification: the first submission only (one bounce at most).
                    if final_answer is not None and self.verifier is not None and verification is None:
                        completion_fn, usage_fn = self._guardrail_client(
                            lm_handler, self.verifier.client
                        )
                        namespace = getattr(environment, "locals", {}) or {}
                        result = self.verifier.verify(
                            query=self._query_text(prompt, root_prompt),
                            draft_answer=final_answer,
                            category=routing.effective_category if routing is not None else None,
                            cells=cells,
                            namespace_names=[k for k in namespace if not str(k).startswith("_")],
                            completion_fn=completion_fn,
                            usage_fn=usage_fn,
                        )
                        verification = result.record
                        if result.should_bounce and result.message:
                            verification.bounced = True
                            verification.bounce_turn = i + 1
                            verifier_calls_at_bounce = call_counts.get(
                                "llm_query", 0
                            ) + call_counts.get("rlm_query", 0)
                            if self.verbose.enabled and self.verbose.console:
                                self.verbose.console.print(
                                    f"\n[Verifier] {verification.stage}: {len(verification.issues)} issue(s); answer sent back once.\n"
                                )
                            _bounce(iteration, i + 1, result.message)
                            continue

                    # Coverage-gated soft finalization check (opt-in, see ``coverage_gate``)
                    if final_answer is not None and self.coverage_gate:
                        cov = (
                            environment.get_coverage_status()
                            if hasattr(environment, "get_coverage_status")
                            else {"fraction": 1.0, "covered": 0, "total": 0, "unvisited_ranges": []}
                        )
                        cov_fraction = cov.get("fraction", 1.0)
                        coverage_at_final = cov_fraction

                        # If fraction < 0.95 and not bounce_triggered: soft bounce
                        if cov_fraction < 0.95 and not bounce_triggered:
                            bounce_triggered = True
                            bounce_turn = i + 1
                            subcalls_at_bounce = getattr(
                                lm_handler.get_usage_summary(), "total_calls", 0
                            )
                            if self.verbose.enabled and self.verbose.console:
                                self.verbose.console.print(
                                    f"\n[Coverage Gate] Soft bounce triggered (coverage {cov_fraction:.0%}). Injected nudge into history.\n"
                                )
                            _bounce(
                                iteration,
                                i + 1,
                                f"Coverage is currently {cov_fraction:.0%}. If you finalize now, your answer may be based on incomplete data. "
                                "If you're confident this is fine for this task, set answer['ready'] = True again to confirm. "
                                "Otherwise, continue processing the unvisited ranges first.",
                            )
                            continue

                    # Store as best partial answer (most recent response with content)
                    if iteration.response and iteration.response.strip():
                        self._best_partial_answer = iteration.response

                    # If logger is used, log the iteration.
                    if self.logger:
                        self.logger.log(iteration)

                    # Verbose output for this iteration
                    self.verbose.print_iteration(iteration, i + 1)

                    if final_answer is not None:
                        time_end = time.perf_counter()
                        usage = lm_handler.get_usage_summary()
                        if bounce_triggered:
                            current_subcalls = getattr(usage, "total_calls", 0)
                            bounce_resulted_in_more_processing = (
                                current_subcalls > subcalls_at_bounce
                            )
                        self.verbose.print_final_answer(final_answer)
                        self.verbose.print_summary(i + 1, time_end - time_start, usage.to_dict())

                        # Store message history in persistent environment
                        if self.persistent and isinstance(environment, SupportsPersistence):
                            environment.add_history(message_history)

                        return _result(final_answer, i + 1, time_end, usage)

                    # Format the iteration for the next prompt.
                    new_messages = format_iteration(iteration)

                    # Update message history with the new messages.
                    message_history.extend(new_messages)
                    if self.compaction and hasattr(environment, "append_compaction_entry"):
                        environment.append_compaction_entry(new_messages)

            except KeyboardInterrupt:
                self.verbose.print_limit_exceeded("cancelled", "User interrupted execution")
                raise CancellationError(
                    partial_answer=self._best_partial_answer,
                    message="Execution cancelled by user (Ctrl+C)",
                ) from None

            # Default behavior: we run out of iterations, provide one final answer
            time_end = time.perf_counter()
            final_answer = self._default_answer(message_history, lm_handler)
            usage = lm_handler.get_usage_summary()
            self.verbose.print_final_answer(final_answer)
            self.verbose.print_summary(self.max_iterations, time_end - time_start, usage.to_dict())

            # Store message history in persistent environment
            if self.persistent and isinstance(environment, SupportsPersistence):
                environment.add_history(message_history)

            if self.coverage_gate:
                cov = (
                    environment.get_coverage_status()
                    if hasattr(environment, "get_coverage_status")
                    else {"fraction": 1.0}
                )
                coverage_at_final = cov.get("fraction", 0.0)
            if bounce_triggered:
                current_subcalls = lm_handler.get_usage_summary().total_calls
                bounce_resulted_in_more_processing = current_subcalls > subcalls_at_bounce

            return _result(final_answer, self.max_iterations, time_end, usage)

    def _check_timeout(self, iteration: int, time_start: float) -> None:
        """Raise TimeoutExceededError if the timeout has been exceeded."""
        if self.max_timeout is None:
            return
        elapsed = time.perf_counter() - time_start
        if elapsed > self.max_timeout:
            self.verbose.print_limit_exceeded(
                "timeout",
                f"{elapsed:.1f}s of {self.max_timeout:.1f}s",
            )
            raise TimeoutExceededError(
                elapsed=elapsed,
                timeout=self.max_timeout,
                partial_answer=self._best_partial_answer,
                message=(
                    f"Timeout exceeded after iteration {iteration}: "
                    f"{elapsed:.1f}s of {self.max_timeout:.1f}s limit"
                ),
            )

    def _check_iteration_limits(
        self, iteration: RLMIteration, iteration_num: int, lm_handler: LMHandler
    ) -> None:
        """Check error tracking, budget, and token limits after an iteration.

        Raises ErrorThresholdExceededError, BudgetExceededError, or TokenLimitExceededError
        if the respective limits are exceeded.
        """
        # Track errors from code execution (check stderr for errors)
        iteration_had_error = False
        for code_block in iteration.code_blocks:
            if code_block.result and code_block.result.stderr:
                iteration_had_error = True
                self._last_error = code_block.result.stderr
                break

        if iteration_had_error:
            self._consecutive_errors += 1
        else:
            self._consecutive_errors = 0  # Reset on success

        # Check error threshold
        if self.max_errors is not None and self._consecutive_errors >= self.max_errors:
            self.verbose.print_limit_exceeded(
                "errors",
                f"{self._consecutive_errors} consecutive errors (limit: {self.max_errors})",
            )
            raise ErrorThresholdExceededError(
                error_count=self._consecutive_errors,
                threshold=self.max_errors,
                last_error=self._last_error,
                partial_answer=self._best_partial_answer,
                message=(
                    "Error threshold exceeded: "
                    f"{self._consecutive_errors} consecutive errors "
                    f"(limit: {self.max_errors})"
                ),
            )

        # Check budget
        if self.max_budget is not None:
            current_usage = lm_handler.get_usage_summary()
            current_cost = current_usage.total_cost or 0.0
            self._cumulative_cost = current_cost
            if self._cumulative_cost > self.max_budget:
                self.verbose.print_budget_exceeded(self._cumulative_cost, self.max_budget)
                raise BudgetExceededError(
                    spent=self._cumulative_cost,
                    budget=self.max_budget,
                    message=(
                        f"Budget exceeded after iteration {iteration_num + 1}: "
                        f"spent ${self._cumulative_cost:.6f} "
                        f"of ${self.max_budget:.6f} budget"
                    ),
                )

        # Check token limit
        if self.max_tokens is not None:
            current_usage = lm_handler.get_usage_summary()
            total_tokens = current_usage.total_input_tokens + current_usage.total_output_tokens
            if total_tokens > self.max_tokens:
                self.verbose.print_limit_exceeded(
                    "tokens",
                    f"{total_tokens:,} of {self.max_tokens:,} tokens",
                )
                raise TokenLimitExceededError(
                    tokens_used=total_tokens,
                    token_limit=self.max_tokens,
                    partial_answer=self._best_partial_answer,
                    message=(
                        f"Token limit exceeded after iteration {iteration_num + 1}: "
                        f"{total_tokens:,} of {self.max_tokens:,} tokens"
                    ),
                )

    def _get_compaction_status(self, message_history: list[dict[str, Any]]) -> tuple[int, int, int]:
        """Return (current_tokens, threshold_tokens, max_tokens) for compaction."""
        model_name = (
            self.backend_kwargs.get("model_name", "unknown") if self.backend_kwargs else "unknown"
        )
        max_tokens = get_context_limit(model_name)
        current_tokens = count_tokens(message_history, model_name)
        threshold_tokens = int(self.compaction_threshold_pct * max_tokens)
        return current_tokens, threshold_tokens, max_tokens

    def _should_compact(self, message_history: list[dict[str, Any]]) -> bool:
        """True when root message history is at or over the compaction threshold."""
        current_tokens, threshold_tokens, _ = self._get_compaction_status(message_history)
        return current_tokens >= threshold_tokens

    def _compact_history(
        self,
        lm_handler: LMHandler,
        environment: BaseEnv,
        message_history: list[dict[str, Any]],
        compaction_count: int = 1,
    ) -> list[dict[str, Any]]:
        """
        Summarize current trajectory, append summary to REPL history, and return
        a short message_history with the summary as the new starting point.
        """
        summary_prompt = message_history + [
            {
                "role": "user",
                "content": (
                    "Summarize your progress so far. Include:\n"
                    "1. Which steps/sub-tasks you have completed and which remain.\n"
                    "2. Any concrete intermediate results (numbers, values, variable names) "
                    "you computed — preserve these exactly.\n"
                    "3. What your next action should be.\n"
                    "Be concise (1–3 paragraphs) but preserve all key results and your "
                    "current position in the task."
                ),
            }
        ]
        summary = lm_handler.completion(summary_prompt)
        if hasattr(environment, "append_compaction_entry"):
            environment.append_compaction_entry({"type": "summary", "content": summary})
        # Keep system + initial assistant (metadata), then summary + continue
        new_history = message_history[:2] + [
            {"role": "assistant", "content": summary},
            {
                "role": "user",
                "content": (
                    f"Your conversation has been compacted {compaction_count} time(s). "
                    "Continue from the above summary. Do NOT repeat work you have already "
                    "completed. Use SHOW_VARS() to check which REPL variables exist, "
                    "and check `history` for full context. "
                    "Your next action:"
                ),
            },
        ]
        return new_history

    def _completion_turn(
        self,
        prompt: str | dict[str, Any],
        lm_handler: LMHandler,
        environment: BaseEnv,
    ) -> RLMIteration:
        """
        Perform a single iteration of the RLM, including prompting the model
        and code execution + tool execution.
        """
        iter_start = time.perf_counter()
        response = lm_handler.completion(prompt)
        code_block_strs = find_code_blocks(response)
        code_blocks = []

        for code_block_str in code_block_strs:
            code_result: REPLResult = environment.execute_code(code_block_str)
            code_blocks.append(CodeBlock(code=code_block_str, result=code_result))

        iteration_time = time.perf_counter() - iter_start
        return RLMIteration(
            prompt=prompt,
            response=response,
            code_blocks=code_blocks,
            iteration_time=iteration_time,
        )

    def _default_answer(self, message_history: list[dict[str, Any]], lm_handler: LMHandler) -> str:
        """
        Default behavior if the RLM runs out of iterations and does not find a final answer.
        It will take the message history, and try to generate a final answer from it.
        """
        current_prompt = message_history + [
            {
                "role": "user",
                "content": "Please provide a final answer to the user's question based on the information provided.",
            }
        ]
        response = lm_handler.completion(current_prompt)

        if self.logger:
            self.logger.log(
                RLMIteration(
                    prompt=current_prompt,
                    response=response,
                    final_answer=response,
                    code_blocks=[],
                )
            )

        return response

    def _fallback_answer(self, message: str | dict[str, Any]) -> str:
        """
        Fallback behavior if the RLM is actually at max depth, and should be treated as an LM.
        """
        client: BaseLM = get_client(self.backend, self.backend_kwargs)
        response = client.completion(message)
        return response

    def _subcall(
        self, prompt: str, model: str | None = None, query: str | None = None
    ) -> RLMChatCompletion:
        """
        Handle a subcall from the environment, potentially spawning a child RLM.

        Paper-style ``rlm_query(context, query)`` maps to:
        ``prompt`` = child REPL ``context``, ``query`` = child ``root_prompt``.

        When depth allows, it spawns a child RLM with its own REPL. At max depth,
        it falls back to a plain LM completion of query+context.

        Args:
            prompt: Child REPL context (paper ``rlm_query`` first argument).
            model: Optional model name. If specified, the child RLM will use this model
                instead of inheriting the parent's default backend.
            query: Child question (paper ``rlm_query`` second argument).

        Returns:
            The full RLMChatCompletion from either a child RLM or plain LM completion.
            On error, returns a completion with the error message as the response.
        """
        next_depth = self.depth + 1
        active_max_depth = self._active_max_depth
        leaf_prompt = stitch_query_and_context(prompt, query)

        # Determine which backend/kwargs to use (model override or parent's default)
        if model is not None:
            child_backend_kwargs = (self.backend_kwargs or {}).copy()
            child_backend_kwargs["model_name"] = model
        else:
            child_backend_kwargs = self.backend_kwargs
        resolved_model = model or (child_backend_kwargs or {}).get("model_name", "unknown")

        # If we'd hit/exceed the cap, do a normal LM completion (no REPL)
        if next_depth >= active_max_depth:
            # Use other_backend if available, otherwise use main backend
            if self.other_backends and self.other_backend_kwargs:
                client = get_client(self.other_backends[0], self.other_backend_kwargs[0])
            else:
                client = get_client(self.backend, child_backend_kwargs or {})
            root_model = model or client.model_name
            start_time = time.perf_counter()
            try:
                response = client.completion(leaf_prompt)
                end_time = time.perf_counter()
                model_usage = client.get_last_usage()
                usage_summary = UsageSummary(model_usage_summaries={root_model: model_usage})
                return RLMChatCompletion(
                    root_model=root_model,
                    prompt=leaf_prompt,
                    response=response,
                    usage_summary=usage_summary,
                    execution_time=end_time - start_time,
                )
            except Exception as e:
                end_time = time.perf_counter()
                return RLMChatCompletion(
                    root_model=root_model,
                    prompt=leaf_prompt,
                    response=f"Error: LM query failed at max depth - {e}",
                    usage_summary=UsageSummary(model_usage_summaries={}),
                    execution_time=end_time - start_time,
                )

        # Calculate remaining budget for child (if budget tracking enabled)
        remaining_budget = None
        if self.max_budget is not None:
            remaining_budget = self.max_budget - self._cumulative_cost
            if remaining_budget <= 0:
                return RLMChatCompletion(
                    root_model=resolved_model,
                    prompt=prompt,
                    response=(
                        "Error: Budget exhausted "
                        f"(spent ${self._cumulative_cost:.6f} of ${self.max_budget:.6f})"
                    ),
                    usage_summary=UsageSummary(model_usage_summaries={}),
                    execution_time=0.0,
                )

        # Calculate remaining timeout for child (if timeout tracking enabled)
        remaining_timeout = None
        if self.max_timeout is not None and self._completion_start_time is not None:
            elapsed = time.perf_counter() - self._completion_start_time
            remaining_timeout = self.max_timeout - elapsed
            if remaining_timeout <= 0:
                return RLMChatCompletion(
                    root_model=resolved_model,
                    prompt=prompt,
                    response=f"Error: Timeout exhausted ({elapsed:.1f}s of {self.max_timeout:.1f}s)",
                    usage_summary=UsageSummary(model_usage_summaries={}),
                    execution_time=0.0,
                )

        # Resolve the model name for callbacks
        preview_src = query or prompt
        prompt_preview = preview_src[:80] if len(preview_src) > 80 else preview_src

        # Fire subcall start callback
        if self.on_subcall_start:
            try:
                self.on_subcall_start(next_depth, str(resolved_model), prompt_preview)
            except Exception:
                pass  # Don't let callback errors break execution

        subcall_start = time.perf_counter()
        error_msg: str | None = None

        # Spawn a child RLM with its own LocalREPL
        child = RLM(
            backend=self.backend,
            backend_kwargs=child_backend_kwargs,
            environment=self.environment_type,
            environment_kwargs=self.environment_kwargs,
            depth=next_depth,
            max_depth=active_max_depth,
            max_iterations=self.max_iterations,
            max_budget=remaining_budget,
            max_timeout=remaining_timeout,
            max_tokens=self.max_tokens,
            max_errors=self.max_errors,
            custom_system_prompt=self._active_system_prompt or self.system_prompt,
            other_backends=self.other_backends,
            other_backend_kwargs=self.other_backend_kwargs,
            # Give child its own logger so its trajectory is captured in metadata
            logger=RLMLogger() if self.logger else None,
            verbose=False,
            # Propagate custom tools to children (sub_tools become the child's tools)
            custom_tools=self.custom_sub_tools,
            custom_sub_tools=self.custom_sub_tools,
            # Propagate concurrency settings to children
            max_concurrent_subcalls=self.max_concurrent_subcalls,
            # Propagate callbacks to children for nested tracking
            on_subcall_start=self.on_subcall_start,
            on_subcall_complete=self.on_subcall_complete,
            paper_mode=self.paper_mode,
            coverage_gate=self.coverage_gate,
        )
        try:
            result = child.completion(prompt, root_prompt=query or None)
            # Track child's cost in parent's cumulative cost
            if result.usage_summary and result.usage_summary.total_cost:
                self._cumulative_cost += result.usage_summary.total_cost
            return result
        except BudgetExceededError as e:
            # Propagate child's spending to parent
            self._cumulative_cost += e.spent
            error_msg = f"Budget exceeded - {e}"
            return RLMChatCompletion(
                root_model=resolved_model,
                prompt=prompt,
                response=f"Error: Child RLM budget exceeded - {e}",
                usage_summary=UsageSummary(model_usage_summaries={}),
                execution_time=time.perf_counter() - subcall_start,
            )
        except Exception as e:
            error_msg = str(e)
            return RLMChatCompletion(
                root_model=resolved_model,
                prompt=prompt,
                response=f"Error: Child RLM completion failed - {e}",
                usage_summary=UsageSummary(model_usage_summaries={}),
                execution_time=time.perf_counter() - subcall_start,
            )
        finally:
            # Ensure child resources are cleaned up
            child.close()
            # Fire subcall complete callback
            if self.on_subcall_complete:
                try:
                    duration = time.perf_counter() - subcall_start
                    self.on_subcall_complete(next_depth, str(resolved_model), duration, error_msg)
                except Exception:
                    pass  # Don't let callback errors break execution

    def _validate_persistent_environment_support(self) -> None:
        """
        Validate that the configured environment type supports persistent mode.

        Persistent mode requires environments to implement:
        - update_handler_address(address): Update LM handler address between calls
        - add_context(payload, index): Add new context for multi-turn conversations
        - get_context_count(): Return the number of loaded contexts

        Currently 'local', 'ipython', and 'docker' support these methods.

        Raises:
            ValueError: If the environment type does not support persistent mode.
        """
        # Known environments that support persistence
        persistent_supported_environments = {"local", "ipython", "docker"}

        if self.environment_type not in persistent_supported_environments:
            raise ValueError(
                f"persistent=True is not supported for environment type '{self.environment_type}'. "
                f"Persistent mode requires environments that implement update_handler_address(), "
                f"add_context(), and get_context_count(). "
                f"Supported environments: {sorted(persistent_supported_environments)}"
            )

    @staticmethod
    def _env_supports_persistence(env: BaseEnv) -> bool:
        """Check if an environment instance supports persistent mode methods."""
        return isinstance(env, SupportsPersistence)

    def close(self) -> None:
        """Clean up persistent environment. Call when done with multi-turn conversations."""
        if self._persistent_env is not None:
            if hasattr(self._persistent_env, "cleanup"):
                self._persistent_env.cleanup()
            self._persistent_env = None

    def __enter__(self) -> "RLM":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.close()
        return False

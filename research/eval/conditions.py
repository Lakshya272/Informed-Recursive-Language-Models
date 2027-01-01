"""Experimental conditions as explicit factors.

Each preset sets four factors (depth source, router, advisory, verifier). Presets
that are meant to be compared differ in one factor, as noted next to each one.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Condition:
    name: str
    kind: str = "rlm"  # "rlm" | "base_llm" | "router_eval"
    depth: int | str = 1  # 0, 1, 2, or "routed"
    router: str = "none"  # "none" | "llm" | "rules"
    advisory: bool = False
    verifier: str = "none"  # "none" | "targeted" | "all"
    description: str = ""

    def __post_init__(self):
        if self.kind not in ("rlm", "base_llm", "router_eval"):
            raise ValueError(f"bad kind {self.kind!r}")
        if self.depth not in (0, 1, 2, "routed"):
            raise ValueError(f"bad depth {self.depth!r}")
        if self.router not in ("none", "llm", "rules"):
            raise ValueError(f"bad router {self.router!r}")
        if self.verifier not in ("none", "targeted", "all"):
            raise ValueError(f"bad verifier {self.verifier!r}")
        if self.depth == "routed" and self.router == "none":
            raise ValueError("depth='routed' needs a router")
        if self.advisory and self.router == "none":
            raise ValueError("advisory needs a router")
        if self.kind == "router_eval" and self.router == "none":
            raise ValueError("router_eval needs a router")

    def to_dict(self) -> dict:
        return asdict(self)


PRESETS: dict[str, Condition] = {
    c.name: c
    for c in [
        Condition(
            "base_llm",
            kind="base_llm",
            depth=0,
            description="Direct LM call with the full context; no REPL.",
        ),
        Condition("rlm_d0", depth=0, description="REPL only, no LM sub-calls."),
        Condition("rlm_d1", depth=1, description="REPL + llm_query (reference)."),
        Condition("rlm_d2", depth=2, description="REPL + llm_query + rlm_query."),
        Condition(
            "router",
            depth="routed",
            router="llm",
            advisory=True,
            description="LLM router sets depth and adds the advisory; no verifier.",
        ),
        Condition(
            "router_depth_only",
            depth="routed",
            router="llm",
            description="LLM router sets depth only (vs router: isolates the advisory).",
        ),
        Condition(
            "router_rules",
            depth="routed",
            router="rules",
            advisory=True,
            description="Regex router baseline (vs router: LLM vs rules).",
        ),
        Condition(
            "verify_d1",
            depth=1,
            router="llm",
            verifier="targeted",
            description="Depth 1 + targeted verifier; router only classifies (vs rlm_d1).",
        ),
        Condition(
            "verify_d2",
            depth=2,
            router="llm",
            verifier="targeted",
            description="Depth 2 + targeted verifier; router only classifies (vs rlm_d2).",
        ),
        Condition(
            "verify_untargeted_d1",
            depth=1,
            verifier="all",
            description="Depth 1 + verifier on every task, no routing (vs verify_d1).",
        ),
        Condition(
            "full",
            depth="routed",
            router="llm",
            advisory=True,
            verifier="targeted",
            description="Router (depth + advisory) + targeted verifier (vs router).",
        ),
        Condition(
            "full_rules",
            depth="routed",
            router="rules",
            advisory=True,
            verifier="targeted",
            description="Rules router + targeted verifier (vs full).",
        ),
        Condition(
            "router_eval",
            kind="router_eval",
            depth="routed",
            router="llm",
            description="Run only the LLM router on every task (routing accuracy, cheap).",
        ),
    ]
}


def resolve_condition(
    name: str,
    depth: str | None = None,
    router: str | None = None,
    advisory: bool | None = None,
    verifier: str | None = None,
) -> Condition:
    """Return a preset, or build ``custom`` from explicit factors."""
    if name != "custom":
        if name not in PRESETS:
            raise ValueError(f"unknown condition {name!r}; choose from {sorted(PRESETS)} or custom")
        if any(v is not None for v in (depth, router, advisory, verifier)):
            raise ValueError(
                "factor flags (--depth/--router/--advisory/--verifier) need --condition custom"
            )
        return PRESETS[name]
    parsed_depth: int | str = (
        "routed" if depth == "routed" else int(depth if depth is not None else 1)
    )
    return Condition(
        name="custom",
        depth=parsed_depth,
        router=router or "none",
        advisory=bool(advisory),
        verifier=verifier or "none",
        description="custom factor combination",
    )


def condition_label(c: Condition) -> str:
    """Stable directory name; custom conditions encode their factors."""
    if c.name != "custom":
        return c.name
    return f"custom_d{c.depth}_r{c.router}_a{int(c.advisory)}_v{c.verifier}"

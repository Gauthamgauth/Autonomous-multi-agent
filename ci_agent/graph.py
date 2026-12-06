"""
LangGraph wiring + the public entry points run_pipeline() / stream_pipeline().

Flow: resolver runs first, then two branches run in parallel:
planner -> researcher -> verifier, and pricing. Both join at writer, then END.
"""
import time
from collections.abc import Iterator
from functools import lru_cache

from langgraph.graph import END, StateGraph
from langsmith import traceable

from . import config as settings
from .nodes import (
    AgentState,
    initial_state,
    planner_node,
    pricing_node,
    researcher_node,
    resolver_node,
    verifier_node,
    writer_node,
)
from .tracking import RunTracker

NODE_LABELS = {
    "resolver": "Resolving official websites",
    "planner": "Planning sub-questions",
    "researcher": "Researching (open web + official sites)",
    "pricing": "Extracting pricing from official pricing pages",
    "verifier": "Verifying every claim",
    "writer": "Writing the report",
}


@lru_cache(maxsize=1)
def build_graph():
    g = StateGraph(AgentState)
    g.add_node("resolver", resolver_node)
    g.add_node("planner", planner_node)
    g.add_node("researcher", researcher_node)
    g.add_node("pricing", pricing_node)
    g.add_node("verifier", verifier_node)
    g.add_node("writer", writer_node)

    g.set_entry_point("resolver")
    g.add_edge("resolver", "planner")
    g.add_edge("resolver", "pricing")          # pricing runs in parallel with planning/research
    g.add_edge("planner", "researcher")
    g.add_edge("researcher", "verifier")
    g.add_edge(["verifier", "pricing"], "writer")  # writer waits for both branches
    g.add_edge("writer", END)
    return g.compile()


def stream_pipeline(
    goal: str,
    companies: list[str] | None = None,
    team_sizes: list[int] | None = None,
    billing: str = "annual",
    budget_usd: float | None = None,
    tracker: RunTracker | None = None,
) -> Iterator[tuple[str, dict]]:
    """Yields (node_name, update) as each agent finishes, then ("__done__", result).
    Run it on the caller's thread, so a UI can update after every step."""
    tracker = tracker or RunTracker(budget_usd=budget_usd or settings.MAX_BUDGET_USD)
    state: dict = initial_state(goal, companies, team_sizes, billing)
    start = time.time()
    run_config = {"configurable": {"tracker": tracker}, "run_name": "competitive_intel_pipeline"}

    for chunk in build_graph().stream(state, config=run_config, stream_mode="updates"):
        for node, update in chunk.items():
            if update:
                state.update(update)
            yield node, update or {}

    state["usage"] = tracker.summary()
    state["elapsed_seconds"] = round(time.time() - start, 1)
    yield "__done__", state


@traceable(name="run_pipeline")
def run_pipeline(goal: str, **kwargs) -> dict:
    """Blocking version: returns the final state dict (report, cost_comparison, usage, ...)."""
    result: dict = {}
    for node, payload in stream_pipeline(goal, **kwargs):
        if node == "__done__":
            result = payload
    return result

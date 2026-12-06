"""Autonomous Competitive Intelligence Agent."""

from .tracking import BudgetExceededError, RunTracker

__all__ = ["BudgetExceededError", "RunTracker", "run_pipeline", "stream_pipeline"]


def __getattr__(name):
    # Lazy import so `import ci_agent.domains` in tests doesn't pull in LangGraph/OpenAI.
    if name in {"run_pipeline", "stream_pipeline"}:
        from . import graph

        return getattr(graph, name)
    raise AttributeError(name)

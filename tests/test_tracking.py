"""Per-run budget tracking - the fix for the shared global tracker."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from ci_agent.tracking import BudgetExceededError, RunTracker


def test_cost_math_gpt_4o_mini():
    t = RunTracker(model="gpt-4o-mini", budget_usd=5)
    t.track_llm(1_000_000, 1_000_000)
    assert round(t.llm_cost_usd, 3) == 0.75


def test_budget_exceeded_raises():
    t = RunTracker(budget_usd=0.001, model="gpt-4o-mini")
    with pytest.raises(BudgetExceededError):
        t.track_llm(100_000, 0)


def test_two_runs_do_not_share_budget():
    a, b = RunTracker(), RunTracker()
    a.track_llm(10_000, 1_000)
    assert b.llm_calls == 0 and b.llm_cost_usd == 0.0


def test_thread_safe_counting():
    t = RunTracker(budget_usd=100)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda _: t.track_llm(10, 10), range(500)))
    assert t.llm_calls == 500 and t.input_tokens == 5000


def test_tavily_credits_and_payg():
    t = RunTracker()
    t.track_tavily(1)
    t.track_tavily(2)
    s = t.summary()
    assert s["tavily_calls"] == 2 and s["tavily_credits"] == 3 and s["tavily_payg_cost_usd"] == 0.024


def test_unknown_model_flags_price_unknown():
    t = RunTracker(model="some-future-model")
    t.track_llm(1000, 1000)
    assert t.summary()["llm_price_known"] is False and t.llm_cost_usd > 0


def test_response_without_usage_metadata():
    class Resp:
        usage_metadata = None

    t = RunTracker()
    t.track_llm_response(Resp())
    assert t.llm_calls == 1 and t.llm_cost_usd == 0.0

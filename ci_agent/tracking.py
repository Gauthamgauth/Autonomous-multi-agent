"""
Per-run cost tracking.

Every pipeline run creates its own RunTracker and passes it explicitly to the
functions that spend money. Nothing is global, so two simultaneous API or
Streamlit users can never share or reset each other's budget.
"""

import threading
from dataclasses import dataclass, field

from . import config


class BudgetExceededError(Exception):
    """Raised when a single run's estimated LLM cost exceeds its budget."""


@dataclass
class RunTracker:
    budget_usd: float = config.MAX_BUDGET_USD
    model: str = config.LLM_MODEL
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    llm_cost_usd: float = 0.0
    tavily_calls: int = 0
    tavily_credits: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def price_known(self) -> bool:
        return self.model in config.MODEL_PRICES_PER_1M

    def _prices(self) -> tuple[float, float]:
        return config.MODEL_PRICES_PER_1M.get(
            self.model, config.MODEL_PRICES_PER_1M["gpt-4o-mini"]
        )

    def track_llm(self, input_tokens: int, output_tokens: int) -> None:
        price_in, price_out = self._prices()
        cost = input_tokens / 1_000_000 * price_in + output_tokens / 1_000_000 * price_out
        with self._lock:
            self.llm_calls += 1
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens
            self.llm_cost_usd += cost
            over = self.llm_cost_usd > self.budget_usd
            total, calls = self.llm_cost_usd, self.llm_calls
        if over:
            raise BudgetExceededError(
                f"Run stopped: estimated LLM cost ${total:.4f} exceeded the "
                f"${self.budget_usd:.2f} budget after {calls} calls."
            )

    def track_llm_response(self, response) -> None:
        usage = getattr(response, "usage_metadata", None) or {}
        self.track_llm(usage.get("input_tokens", 0), usage.get("output_tokens", 0))

    def track_tavily(self, credits: int) -> None:
        with self._lock:
            self.tavily_calls += 1
            self.tavily_credits += credits

    @property
    def tavily_payg_cost_usd(self) -> float:
        return self.tavily_credits * config.TAVILY_PAYG_PRICE_PER_CREDIT

    def summary(self) -> dict:
        with self._lock:
            return {
                "model": self.model,
                "llm_calls": self.llm_calls,
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "llm_cost_usd": round(self.llm_cost_usd, 5),
                "llm_price_known": self.price_known,
                "tavily_calls": self.tavily_calls,
                "tavily_credits": self.tavily_credits,
                "tavily_payg_cost_usd": round(self.tavily_payg_cost_usd, 4),
                "budget_usd": self.budget_usd,
            }

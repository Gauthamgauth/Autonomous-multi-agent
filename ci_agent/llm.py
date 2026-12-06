"""
Every LLM call goes through this module, so cost tracking and tracing happen
in exactly one place. The client is created lazily, which means importing the
package (e.g. in unit tests) never needs an API key.
"""

from functools import lru_cache
from typing import TypeVar

from langchain_openai import ChatOpenAI
from langsmith import traceable
from pydantic import BaseModel

from . import config
from .tracking import RunTracker

T = TypeVar("T", bound=BaseModel)


@lru_cache(maxsize=4)
def get_llm(model: str = config.LLM_MODEL) -> ChatOpenAI:
    return ChatOpenAI(model=model, temperature=config.LLM_TEMPERATURE)


@traceable(name="llm_call")
def call_llm(prompt: str, tracker: RunTracker) -> str:
    response = get_llm(tracker.model).invoke(prompt)
    tracker.track_llm_response(response)
    return response.content if isinstance(response.content, str) else str(response.content)


@traceable(name="llm_structured_call")
def call_structured(prompt: str, schema: type[T], tracker: RunTracker) -> T | None:
    """Ask for output matching a Pydantic schema. Returns None if parsing fails."""
    runnable = get_llm(tracker.model).with_structured_output(schema, include_raw=True)
    result = runnable.invoke(prompt)
    raw = result.get("raw")
    if raw is not None:
        tracker.track_llm_response(raw)
    return result.get("parsed")

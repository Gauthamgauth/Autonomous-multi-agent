"""
Tavily search and extract, with hard timeouts and per-run credit tracking.
A failed or hung call returns [] instead of freezing the run or inventing data.
"""

import logging
import math
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from functools import lru_cache

from langchain_tavily import TavilyExtract, TavilySearch
from langsmith import traceable

from . import config
from .tracking import RunTracker

log = logging.getLogger(__name__)

_executor = ThreadPoolExecutor(max_workers=8, thread_name_prefix="tavily")


@lru_cache(maxsize=8)
def _search_tool(max_results: int) -> TavilySearch:
    return TavilySearch(max_results=max_results)


@lru_cache(maxsize=1)
def _extract_tool() -> TavilyExtract:
    return TavilyExtract()


def _run_with_timeout(fn, payload: dict, label: str):
    future = _executor.submit(fn, payload)
    try:
        return future.result(timeout=config.SEARCH_TIMEOUT_SECONDS)
    except FutureTimeoutError:
        log.warning("[TIMEOUT] %s took longer than %ss - skipped", label, config.SEARCH_TIMEOUT_SECONDS)
    except Exception as exc:  # network errors, API errors, bad keys
        log.warning("[SEARCH ERROR] %s failed: %s - skipped", label, exc)
    return None


@traceable(name="tavily_search")
def web_search(
    query: str,
    tracker: RunTracker,
    include_domains: list[str] | None = None,
    max_results: int = config.OPEN_WEB_RESULTS,
    depth: str = "basic",
) -> list[dict]:
    """Returns a list of {"url", "title", "content", "score"} dicts (possibly empty)."""
    payload: dict = {"query": query, "search_depth": depth}
    if include_domains:
        payload["include_domains"] = list(include_domains)
    tracker.track_tavily(config.TAVILY_CREDITS.get(depth, 1))  # billed per attempt
    raw = _run_with_timeout(_search_tool(max_results).invoke, payload, f"search '{query}'")
    if not isinstance(raw, dict):
        return []
    return [r for r in raw.get("results", []) if isinstance(r, dict) and r.get("url")]


@traceable(name="tavily_extract")
def extract_pages(urls: list[str], tracker: RunTracker) -> list[dict]:
    """Fetch full page text. Returns [{"url", "raw_content"}]."""
    urls = [u for u in urls if u][:5]
    if not urls:
        return []
    tracker.track_tavily(math.ceil(len(urls) / config.TAVILY_EXTRACT_URLS_PER_CREDIT))
    raw = _run_with_timeout(_extract_tool().invoke, {"urls": urls}, f"extract {urls}")
    if not isinstance(raw, dict):
        return []
    return [r for r in raw.get("results", []) if isinstance(r, dict) and r.get("raw_content")]

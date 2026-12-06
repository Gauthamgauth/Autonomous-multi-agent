"""
Rerank merged web results before the researcher LLM sees them.

  - a cross-encoder (ms-marco-MiniLM) scores each result against the question
  - results from this run's resolved official domains get a score boost
  - the model loads lazily, once; if sentence-transformers isn't installed
    (or USE_RERANKER=false) it falls back to a simple official-first ordering
"""

import logging
import threading

from . import config
from .domains import get_domain, is_official

log = logging.getLogger(__name__)

_model = None
_model_failed = False
_model_lock = threading.Lock()

# Results from these hosts are never worth showing to the LLM.
DROP_DOMAINS = {"tavily.com"}


def _get_model():
    global _model, _model_failed
    if not config.USE_RERANKER or _model_failed:
        return None
    with _model_lock:
        if _model is None and not _model_failed:
            try:
                from sentence_transformers import CrossEncoder

                _model = CrossEncoder(config.RERANKER_MODEL)
            except Exception as exc:
                log.warning("Reranker unavailable (%s) - using official-first ordering", exc)
                _model_failed = True
    return _model


def dedupe(results: list[dict]) -> list[dict]:
    seen, out = set(), []
    for r in results:
        key = (r.get("url") or "").split("#")[0].rstrip("/")
        if key and key not in seen:
            seen.add(key)
            out.append(r)
    return out


def rerank(
    query: str,
    results: list[dict],
    official_domains: list[str],
    top_k: int = config.MAX_REFS_PER_QUESTION,
) -> list[dict]:
    results = [r for r in dedupe(results) if get_domain(r.get("url", "")) not in DROP_DOMAINS]
    if not results:
        return []

    model = _get_model()
    if model is not None:
        pairs = [(query, (r.get("content") or r.get("title") or "")[:2000]) for r in results]
        base_scores = [float(s) for s in model.predict(pairs)]
    else:
        base_scores = [float(r.get("score") or 0.0) for r in results]

    for r, score in zip(results, base_scores):
        official = is_official(get_domain(r.get("url", "")), official_domains)
        r["_official"] = official
        r["_rerank_score"] = score + (config.OFFICIAL_DOMAIN_BOOST if official else 0.0)

    results.sort(key=lambda r: r["_rerank_score"], reverse=True)
    return results[:top_k]

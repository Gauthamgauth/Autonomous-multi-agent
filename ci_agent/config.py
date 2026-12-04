"""
Central configuration. Every tunable number lives here (or in an env var),
so nothing important is buried inside a node function.
"""

import os

from dotenv import load_dotenv

load_dotenv()


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


            
            # Model 

LLM_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
LLM_TEMPERATURE = 0.0


MODEL_PRICES_PER_1M = {
    "gpt-4o-mini": (0.150, 0.600),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
}

             # Guardrails

MAX_SUB_QUESTIONS = int(os.getenv("MAX_SUB_QUESTIONS", "4"))
MAX_COMPANIES = int(os.getenv("MAX_COMPANIES", "4"))
SEARCH_TIMEOUT_SECONDS = float(os.getenv("SEARCH_TIMEOUT_SECONDS", "20"))
MAX_BUDGET_USD = float(os.getenv("MAX_BUDGET_USD", "0.50"))


OPEN_WEB_RESULTS = 5          
OFFICIAL_RESULTS = 4          
MAX_REFS_PER_QUESTION = 8     #researcher LLM sees
MAX_PRICING_PAGE_CHARS = 15000



            #Tavily billings

TAVILY_CREDITS = {"basic": 1, "advanced": 2}
TAVILY_EXTRACT_URLS_PER_CREDIT = 5
TAVILY_PAYG_PRICE_PER_CREDIT = 0.008



            #Reranker
USE_RERANKER = _env_bool("USE_RERANKER", True)
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
OFFICIAL_DOMAIN_BOOST = 2.0   # cross-encoder logits are roughly -10..10

                # cost comparison
DEFAULT_TEAM_SIZES = [5, 10, 25]

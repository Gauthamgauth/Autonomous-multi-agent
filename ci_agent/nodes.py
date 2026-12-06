"""
The six agents. Each node has one job and returns only the state keys it owns,
which lets LangGraph run the researcher and pricing branches in parallel.

Flow: resolver runs first, then two branches run in parallel:
planner -> researcher -> verifier, and pricing. Both join at writer.
"""

import logging
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypedDict

from langchain_core.runnables import RunnableConfig
from langsmith import traceable
from pydantic import BaseModel, Field

from . import config as settings
from .domains import (
    NEVER_OFFICIAL,
    base_domain,
    company_slug,
    get_domain,
    is_official,
    label_domain,
    pick_official_domain,
    same_org,
)
from .guardrails import (
    count_tags,
    fix_cross_company_verified,
    fix_invalid_verified_tags,
    sanitize_snippet,
    substitute_refs,
)
from .llm import call_llm, call_structured
from .pricing import CompanyPricing, PlanWithSource, compare_costs, comparison_markdown
from .rerank import rerank
from .search import extract_pages, web_search
from .tracking import RunTracker
from .verifier import verify_findings

log = logging.getLogger(__name__)


class AgentState(TypedDict, total=False):
    goal: str
    team_sizes: list[int]
    billing: str
    companies_input: list[str]          
    companies: list[dict]               
    official_domains: list[str]
    sub_questions: list[str]
    findings: list[dict]                
    verified: list[str]
    plans: list[dict]                   
    cost_comparison: list[dict]
    report: str
    tag_stats: dict


def _tracker(cfg: RunnableConfig) -> RunTracker:
    return cfg["configurable"]["tracker"]



                             # resolver


class CompanyGuess(BaseModel):
    name: str = Field(description="Company or product name as written in the goal")
    likely_domain: str | None = Field(default=None, description="Your best guess of its official website domain")


class CompanyList(BaseModel):
    companies: list[CompanyGuess] = Field(default_factory=list)


def confirm_domain(name: str, domain: str, tracker: RunTracker) -> bool:
    """
    The LLM's domain guess is only accepted if a search limited to that site
    returns pages from it that mention the company. A hallucinated or wrong
    domain returns nothing (or nothing about the company) and is rejected.
    """
    if not domain or base_domain(domain) in NEVER_OFFICIAL:
        return False
    first_word = company_slug(name.split()[0]) if name.split() else ""
    for r in web_search(name, tracker, include_domains=[domain], max_results=3):
        if not same_org(get_domain(r["url"]), domain):
            continue
        text = company_slug(f"{r.get('url', '')} {r.get('title', '')} {(r.get('content') or '')[:500]}")
        if first_word and first_word in text:
            return True
    return False


def resolve_one(name: str, guess: str | None, tracker: RunTracker) -> dict:
    # LLM proposes, codeconfirms. Open-web searches like Slack official website
    # often dont return slack.com at all, so the guess is tried first
    if guess:
        g = base_domain(get_domain(guess) if "/" in guess or "://" in guess else guess.lower())
        if confirm_domain(name, g, tracker):
            log.info("[RESOLVER] %s -> %s (confirmed guess)", name, g)
            return {"name": name, "domain": g}
    # Fallback open-web search, then strict brand matching in code
    results = web_search(f"{name} homepage", tracker, max_results=6)
    urls = [r["url"] for r in results]
    domain = pick_official_domain(name, urls, None)
    log.info("[RESOLVER] %s -> %s (from %s)", name, domain, [get_domain(u) for u in urls[:4]])
    return {"name": name, "domain": domain}


@traceable(name="resolver_node")
def resolver_node(state: AgentState, config: RunnableConfig) -> dict:
    tracker = _tracker(config)
    given = [c.strip() for c in state.get("companies_input") or [] if c.strip()]
    if given:
        prompt = ("Give the official website domain (e.g. slack.com, zoom.us) for each of these "
                  "companies or products. Keep the names exactly as written.\n\n" + "\n".join(given))
    else:
        prompt = ("List every company or product the research goal below compares or asks about. "
                  "Give each one's official website domain if you know it.\n\nGoal: " + state["goal"])
    parsed = call_structured(prompt, CompanyList, tracker)
    guesses = parsed.companies if parsed else []
    if given:
        # Keep the users names and order only take domain guesses from the LLM
        by_name = {company_slug(g.name): g.likely_domain for g in guesses}
        guesses = [CompanyGuess(name=c, likely_domain=by_name.get(company_slug(c))) for c in given]

    guesses = guesses[: settings.MAX_COMPANIES]
    with ThreadPoolExecutor(max_workers=max(1, len(guesses))) as pool:
        companies = list(pool.map(lambda g: resolve_one(g.name, g.likely_domain, tracker), guesses))

    official = [c["domain"] for c in companies if c["domain"]]
    return {"companies": companies, "official_domains": official}





                                #planner


@traceable(name="planner_node")
def planner_node(state: AgentState, config: RunnableConfig) -> dict:
    tracker = _tracker(config)
    names = ", ".join(c["name"] for c in state.get("companies", [])) or "the companies in the goal"
    text = call_llm(
        f"Break this research goal into 2-{settings.MAX_SUB_QUESTIONS} specific, web-searchable "
        f"sub-questions. Each one must name the company or companies it is about ({names}). "
        "Cover exactly what the goal asks about (features, integrations, security, pricing, ...). "
        "Only if the goal names no specific aspect, cover key features, integrations, security and target customer. "
        "Return ONLY the sub-questions, one per line, no numbering.\n\n"
        f"Goal: {state['goal']}",
        tracker,
    )
    questions = [q.strip(" -*0123456789.)\t") for q in text.splitlines()]
    questions = [q for q in questions if len(q) > 8]
    if not wants_pricing(state["goal"]):
        # The LLM adds a pricing question even when nobody asked - drop it in code.
        questions = [q for q in questions if not wants_pricing(q)] or questions
    questions = questions[: settings.MAX_SUB_QUESTIONS]
    if not questions:
        questions = [state["goal"]]
    return {"sub_questions": questions}




                                # researcher


RESEARCH_PROMPT = (
    "Question: {question}\n\nNumbered sources:\n{refs}\n\n"
    "Answer the question using ONLY these sources. For EVERY factual claim (price, plan, "
    "limit, feature, rating):\n"
    "1. Cite the source number like [REF:2]. Never write a domain name yourself.\n"
    "2. If an OFFICIAL source states the fact, cite the OFFICIAL source - even when a "
    "third-party source says the same thing. Use third-party sources only for facts no "
    "OFFICIAL source states. A company's OFFICIAL site counts only for facts about THAT "
    "company, never for facts about a competitor.\n"
    "3. If no numbered source supports a claim, tag it [REF:NONE] - or better, leave it out.\n"
    "4. Only write CONTRADICTION when sources disagree on the SAME fact (same plan, same billing "
    "period). Monthly vs annual price for one plan is NOT a contradiction - list both.\n"
    "5. For a real disagreement write: 'CONTRADICTION on <fact>: <X> [REF:1], <Y> [REF:3]'.\n"
    "Be concise: short sentences, one claim per sentence."
)


def research_one(question: str, official_domains: list[str], tracker: RunTracker) -> dict:
    results = web_search(question, tracker, max_results=settings.OPEN_WEB_RESULTS)
    if official_domains:
        # fix for "everything comes back LIKELY" always look on the official sites too
        results += web_search(
            question, tracker, include_domains=official_domains, max_results=settings.OFFICIAL_RESULTS
        )
    ranked = rerank(question, results, official_domains)

    ref_domains: dict[int, str] = {}
    refs, blocks = [], []
    for i, r in enumerate(ranked, start=1):
        domain = get_domain(r.get("url", ""))
        ref_domains[i] = domain
        label = label_domain(domain, official_domains)
        refs.append({"n": i, "url": r.get("url"), "domain": domain, "label": label})
        tag = "OFFICIAL" if label == "PRIMARY" else "third-party"
        blocks.append(f"[REF:{i}] ({domain}, {tag}): {sanitize_snippet(r.get('content') or '')[:1500]}")

    if not blocks:
        text = "No search results were found for this question. Source: NONE"
    else:
        answer = call_llm(RESEARCH_PROMPT.format(question=question, refs="\n\n".join(blocks)), tracker)
        text = substitute_refs(answer, ref_domains, official_domains)
    return {"question": question, "text": f"Q: {question}\nA: {text}", "refs": refs}


@traceable(name="researcher_node")
def researcher_node(state: AgentState, config: RunnableConfig) -> dict:
    tracker = _tracker(config)
    questions = state.get("sub_questions") or []
    official = state.get("official_domains") or []
    with ThreadPoolExecutor(max_workers=max(1, len(questions))) as pool:
        findings = list(pool.map(lambda q: research_one(q, official, tracker), questions))
    return {"findings": findings}




                                         #pricing


PRICING_WORDS_RE = re.compile(
    r"\b(price[sd]?|pricing|costs?|cheap(er|est)?|expensive|afford\w*|plans?|fees?|budget|"
    r"subscriptions?|billing|tco)\b",
    re.IGNORECASE,
)


def wants_pricing(goal: str) -> bool:
    """Only run the pricing branch when the goal asks about money - saves credits and keeps the report on topic."""
    return bool(PRICING_WORDS_RE.search(goal or ""))


PRICING_PROMPT = (
    "Extract every pricing plan for {company} from the numbered sources below.\n"
    "Rules:\n"
    "- Only use numbers that literally appear in the sources. Never guess or use memory.\n"
    "- price_annual_billing is the per-month figure when billed yearly; "
    "price_monthly_billing is the month-to-month figure. Use null when a figure is not shown.\n"
    "- Per user / per member / per seat prices are pricing_model 'per_seat'. "
    "'Contact sales' plans are 'custom' with null prices. $0 plans are 'free'.\n"
    "- Copy prices exactly as written. Never divide, multiply or calculate a price.\n"
    "- Set source_ref to the [REF:n] the price came from.\n"
    "- Ignore plans of other companies.\n\n"
    "Sources:\n{refs}"
)


PRICE_RE = re.compile(r"[$€£₹]\s?\d")
NOT_PRICING_HOSTS = ("news.", "blog.", "community.", "support.", "help.", "investors.", "developer.", "docs.")
NOT_PRICING_PATHS = ("/docs/", "/api/")   # API docs contain sample plans ("Plan 1 $5") - not real prices


def _has_prices(text: str) -> bool:
    """A pricing page shows several prices. Length alone isn't enough (salesforce.com/pricing has none)."""
    return len(PRICE_RE.findall(text or "")) >= 3


def _is_pricing_page(url: str) -> bool:
    """slack.com/pricing yes; news.zoom.us/...pricing-plans (press release) no."""
    url = (url or "").lower()
    host = url.split("://", 1)[-1].split("/", 1)[0].removeprefix("www.")
    return (("pricing" in url or "plans" in url) and not host.startswith(NOT_PRICING_HOSTS)
            and not any(p in url for p in NOT_PRICING_PATHS))


def _pricing_sources(company: dict, tracker: RunTracker) -> list[dict]:
    """
    1. The company's own /pricing page, if it actually shows prices.
    2. Else: search the official site, extract up to 2 real pricing pages that show prices.
    3. Else: open-web snippets (third-party -> LIKELY at best).
    Pages that load prices with JavaScript can't be read; those companies end up at step 3.
    """
    name, domain = company["name"], company.get("domain")
    cap = settings.MAX_PRICING_PAGE_CHARS
    if domain:
        pages = extract_pages([f"https://{domain}/pricing"], tracker)
        if pages and _has_prices(pages[0]["raw_content"]):
            return [{"url": pages[0]["url"], "content": pages[0]["raw_content"][:cap]}]
        hits = web_search(f"{name} pricing plans per user per month", tracker,
                          include_domains=[domain], max_results=5)
        urls = [h["url"] for h in hits if _is_pricing_page(h["url"])][:2]
        if urls:
            good = [p for p in extract_pages(urls, tracker) if _has_prices(p["raw_content"])]
            if good:
                return [{"url": p["url"], "content": p["raw_content"][:cap]} for p in good]
    return web_search(f"{name} pricing per user per month plans", tracker, max_results=5)

def _price_in_text(value: float, text: str) -> bool:
    """Is this number literally on the page? (8.55 matches '$8.55', 39 matches '$39')"""
    for s in {f"{value:g}", f"{value:.2f}"}:
        if re.search(rf"(?<![\d.]){re.escape(s)}(?!\d)", text):
            return True
    return False


def _price_problem(plan, source_text: str) -> str | None:
    """Return a reason if the extracted price can't be trusted, else None."""
    prices = [v for v in (plan.price_monthly_billing, plan.price_annual_billing) if v]
    for v in prices:
        if not _price_in_text(v, source_text):
            return f"price {v:g} not found in source"
    if plan.pricing_model == "per_seat" and any(v < 1 for v in prices):
        return "implausible per-seat price"
    if (plan.price_monthly_billing and plan.price_annual_billing
            and plan.price_annual_billing > plan.price_monthly_billing):
        return "annual price higher than monthly, likely swapped"
    return None


def price_one(company: dict, official_domains: list[str], tracker: RunTracker) -> list[dict]:
    sources = _pricing_sources(company, tracker)
    if not sources:
        return []
    ref_domains = {i: get_domain(s.get("url", "")) for i, s in enumerate(sources, start=1)}
    refs = "\n\n".join(
        f"[REF:{i}] ({ref_domains[i]}): {(s.get('content') or '')[: settings.MAX_PRICING_PAGE_CHARS]}"
        for i, s in enumerate(sources, start=1)
    )
    parsed = call_structured(PRICING_PROMPT.format(company=company["name"], refs=refs), CompanyPricing, tracker)
    if not parsed:
        return []

    plans = []
    for p in parsed.plans:
        if p.price_monthly_billing is not None and not 0 <= p.price_monthly_billing < 100_000:
            continue
        if p.price_annual_billing is not None and not 0 <= p.price_annual_billing < 100_000:
            continue
        ref = p.source_ref or (1 if len(sources) == 1 else None)  # one page it came from that page 
        domain = ref_domains.get(ref) if ref else None
        if domain is None:
            confidence = "UNCERTAIN"
        elif is_official(domain, official_domains):
            confidence = "VERIFIED"
        else:
            confidence = "LIKELY"

        source_text = (sources[ref - 1].get("content") or "") if ref and ref <= len(sources) else \
            " ".join(s.get("content") or "" for s in sources)
        problem = _price_problem(p, source_text)
        if problem:
            confidence = "UNCERTAIN"
            p.notes = f"{p.notes}; {problem}" if p.notes else problem

        plan = PlanWithSource(**p.model_dump(), company=company["name"], source_domain=domain,
                              confidence=confidence).model_dump()
        plan["flagged"] = bool(problem)
        plans.append(plan)
    return plans


@traceable(name="pricing_node")
def pricing_node(state: AgentState, config: RunnableConfig) -> dict:
    if not wants_pricing(state.get("goal", "")):
        return {"plans": [], "cost_comparison": []}
    tracker = _tracker(config)
    companies = state.get("companies") or []
    official = state.get("official_domains") or []
    with ThreadPoolExecutor(max_workers=max(1, len(companies))) as pool:
        per_company = list(pool.map(lambda c: price_one(c, official, tracker), companies))

    plans = [p for plans in per_company for p in plans]
    by_company = {c["name"]: [PlanWithSource(**p) for p in plans
                              if p["company"] == c["name"] and not p.get("flagged")] for c in companies}
    comparison = compare_costs(
        by_company, state.get("team_sizes") or settings.DEFAULT_TEAM_SIZES, state.get("billing", "annual")
    )
    # Attach the confidence of each chosen plan so the UI can show it next to the number.
    for row in comparison:
        for company, entry in row["companies"].items():
            match = next((p for p in by_company.get(company, []) if p.plan_name == entry["plan"]), None)
            entry["confidence"] = match.confidence if match else None
            entry["source_domain"] = match.source_domain if match else None
            # Say WHY there's no number: nothing found vs. found but rejected by the price checks.
            if entry["monthly_cost"] is None and any(p["company"] == company and p.get("flagged") for p in plans):
                entry["note"] = "plans found but failed price checks"
    return {"plans": plans, "cost_comparison": comparison}




                                            # verifier


@traceable(name="verifier_node")
def verifier_node(state: AgentState, config: RunnableConfig) -> dict:
    tracker = _tracker(config)
    texts = [f["text"] for f in state.get("findings") or []]
    return {"verified": verify_findings(texts, state.get("official_domains") or [], tracker)}




                                       ## writer 


WRITER_PROMPT = (
    "Write a clear, structured comparison report answering: {goal}\n\n"
    "Use ONLY the confidence-tagged findings below as your source of truth.\n\n"
    "{findings}\n\n"
    "Pricing plans extracted from pricing pages (tag in brackets):\n{plans}\n\n"
    "RULES:\n"
    "- Keep every inline tag exactly as written ([VERIFIED: ...], [LIKELY: ...], [UNCERTAIN: ...]) "
    "right after the claim it belongs to.\n"
    "- [VERIFIED] claims: state as fact. [LIKELY] claims: say it comes from a third-party source. "
    "[UNCERTAIN] claims: hedge in the same sentence ('reportedly', 'sources disagree').\n"
    "- Tags describe how well a claim is sourced, NOT how good a product is. Never say a feature is "
    "better, more robust or more reliable because its claim is VERIFIED. Compare products only on what the claims say.\n"
    "- Never claim a product LACKS a feature unless a tagged finding says so. If the findings don't "
    "cover something for one company, write 'not covered by our sources' - never 'does not have'.\n"
    "- Never mention 'the findings' or 'the sources provided' in the report.\n"
    "- Do not invent any number that isn't in the findings or plans.\n"
    "- Do NOT write a cost table or a 'Cost comparison' section - one calculated in code "
    "is appended automatically. You may refer to it ('see the cost comparison below').\n"
    "- Sections: Summary, then one section per aspect the goal asks about, then Recommendation "
    "(which option suits which team). Add a 'Pricing & plans' section only if the goal mentions price or cost.\n"
)


def _plans_for_prompt(plans: list[dict]) -> str:
    if not plans:
        return "(no pricing plans could be extracted)"
    lines = []
    for p in plans:
        price = []
        if p.get("price_annual_billing") is not None:
            price.append(f"${p['price_annual_billing']}/mo billed annually")
        if p.get("price_monthly_billing") is not None:
            price.append(f"${p['price_monthly_billing']}/mo billed monthly")
        unit = " per seat" if p["pricing_model"] == "per_seat" else ""
        tag = p["confidence"] + (f": {p['source_domain']}" if p.get("source_domain") else "")
        lines.append(f"- {p['company']} {p['plan_name']} ({p['pricing_model']}): "
                     f"{', '.join(price) or 'no public price'}{unit} [{tag}]")
    return "\n".join(lines)


@traceable(name="writer_node")
def writer_node(state: AgentState, config: RunnableConfig) -> dict:
    tracker = _tracker(config)
    official = state.get("official_domains") or []
    verified = state.get("verified") or []
    narrative = call_llm(
        WRITER_PROMPT.format(
            goal=state["goal"],
            findings="\n\n".join(verified) or "(no findings)",
            plans=_plans_for_prompt(state.get("plans") or []) if wants_pricing(state["goal"])
            else "(pricing was not asked about - do NOT write a pricing section)",
        ),
        tracker,
    )
    report = fix_invalid_verified_tags(narrative, official)
    report = fix_cross_company_verified(report, state.get("companies") or [])
    if not wants_pricing(state["goal"]):
        # The LLM sometimes writes a pricing section anyway  remove it in code.
        report = re.sub(r"\n#+\s*Pricing[^\n]*\n.*?(?=\n#+\s|\Z)", "", report, flags=re.S | re.I)
    table = comparison_markdown(state.get("cost_comparison") or [])
    if table:
        report += "\n\n## Cost comparison\n\n" + table
        missing = [f"{p['company']} {p['plan_name']}" for p in state.get("plans") or []
                   if p["pricing_model"] in ("per_seat", "flat")
                   and p.get("price_monthly_billing") is None and p.get("price_annual_billing") is None]
        if missing:
            report += (f"\n\n_Price not found for: {', '.join(missing)}. "
                       "That company's cheapest option may be lower than shown._")

    stats = count_tags("\n".join(verified))
    plan_conf: dict[str, int] = {"VERIFIED": 0, "LIKELY": 0, "UNCERTAIN": 0}
    for p in state.get("plans") or []:
        plan_conf[p["confidence"]] += 1
    stats["pricing_plans"] = plan_conf
    return {"report": report, "tag_stats": stats}


def initial_state(goal: str, companies: list[str] | None, team_sizes: list[int] | None, billing: str) -> dict[str, Any]:
    return {
        "goal": goal,
        "companies_input": companies or [],
        "team_sizes": sorted({int(s) for s in (team_sizes or settings.DEFAULT_TEAM_SIZES) if int(s) > 0}),
        "billing": billing,
    }

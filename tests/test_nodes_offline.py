"""
Agent nodes with search and LLM replaced by fakes: tests the wiring and the
code-level trust logic without spending a cent.
"""

import pytest

from ci_agent import nodes
from ci_agent import verifier as verifier_mod
from ci_agent.nodes import CompanyGuess, CompanyList
from ci_agent.pricing import CompanyPricing, PricingPlan
from ci_agent.tracking import RunTracker


@pytest.fixture
def cfg():
    return {"configurable": {"tracker": RunTracker(budget_usd=10)}}


def test_planner_caps_and_cleans_questions(monkeypatch, cfg):
    monkeypatch.setattr(nodes, "call_llm", lambda p, t: "1. Q one about A?\n- Q two about B?\n\nQ3 x?\nQ4 about C?\nQ5 about D?\nQ6 about E?")
    out = nodes.planner_node({"goal": "g", "companies": [{"name": "A"}]}, cfg)
    assert len(out["sub_questions"]) == 4
    assert out["sub_questions"][0] == "Q one about A?"


def test_planner_drops_pricing_questions_when_goal_has_no_pricing(monkeypatch, cfg):
    monkeypatch.setattr(nodes, "call_llm", lambda p, t: (
        "Key features of Zoom and Meet?\nWhat are the pricing structures of Zoom and Meet?\nSecurity of Zoom and Meet?"))
    out = nodes.planner_node({"goal": "Compare Zoom and Google Meet for remote meetings", "companies": []}, cfg)
    assert out["sub_questions"] == ["Key features of Zoom and Meet?", "Security of Zoom and Meet?"]
    # ...but kept when the goal does ask about money
    out = nodes.planner_node({"goal": "Compare Zoom and Google Meet pricing", "companies": []}, cfg)
    assert len(out["sub_questions"]) == 3


def test_planner_falls_back_to_goal(monkeypatch, cfg):
    monkeypatch.setattr(nodes, "call_llm", lambda p, t: "")
    assert nodes.planner_node({"goal": "Compare A and B", "companies": []}, cfg)["sub_questions"] == ["Compare A and B"]


def _site_search(pages):
    """Fake Tavily: site-limited searches return `pages[domain]`, open-web searches return pages[None]."""
    def search(q, t, include_domains=None, **k):
        key = include_domains[0] if include_domains else None
        return pages.get(key, [])
    return search


def test_resolver_confirms_llm_guess_and_keeps_user_names(monkeypatch, cfg):
    monkeypatch.setattr(nodes, "call_structured", lambda p, s, t: CompanyList(companies=[
        CompanyGuess(name="slack", likely_domain="slack.com"),
        CompanyGuess(name="Microsoft Teams", likely_domain="https://www.microsoft.com/teams"),
    ]))
    monkeypatch.setattr(nodes, "web_search", _site_search({
        "slack.com": [{"url": "https://slack.com/pricing", "title": "Slack pricing"}],
        "microsoft.com": [{"url": "https://www.microsoft.com/en/microsoft-teams", "title": "Microsoft Teams"}],
    }))
    out = nodes.resolver_node({"goal": "g", "companies_input": ["Slack", "Microsoft Teams"]}, cfg)
    assert [c["name"] for c in out["companies"]] == ["Slack", "Microsoft Teams"]
    assert out["official_domains"] == ["slack.com", "microsoft.com"]


def test_resolver_rejects_hallucinated_guess_and_falls_back(monkeypatch, cfg):
    monkeypatch.setattr(nodes, "call_structured", lambda p, s, t: CompanyList(companies=[
        CompanyGuess(name="Slack", likely_domain="slackhq-app.io"),   # made up: site search finds nothing
    ]))
    monkeypatch.setattr(nodes, "web_search", _site_search({
        None: [{"url": "https://www.g2.com/slack"}, {"url": "https://slack.com/"}],
    }))
    out = nodes.resolver_node({"goal": "g", "companies_input": ["Slack"]}, cfg)
    assert out["official_domains"] == ["slack.com"]


def test_resolver_rejects_guess_whose_pages_are_not_about_the_company(monkeypatch, cfg):
    monkeypatch.setattr(nodes, "call_structured", lambda p, s, t: CompanyList(companies=[
        CompanyGuess(name="Acme", likely_domain="parked-domains.com"),
    ]))
    monkeypatch.setattr(nodes, "web_search", _site_search({
        "parked-domains.com": [{"url": "https://parked-domains.com/", "title": "Buy this domain"}],
    }))
    out = nodes.resolver_node({"goal": "g", "companies_input": ["Acme"]}, cfg)
    assert out["official_domains"] == []


def test_resolver_drops_unresolvable_company(monkeypatch, cfg):
    monkeypatch.setattr(nodes, "call_structured", lambda p, s, t: CompanyList(companies=[CompanyGuess(name="Nobodyco")]))
    monkeypatch.setattr(nodes, "web_search", lambda q, t, **k: [{"url": "https://www.capterra.com/nobodyco"}])
    out = nodes.resolver_node({"goal": "g"}, cfg)
    assert out["companies"] == [{"name": "Nobodyco", "domain": None}]
    assert out["official_domains"] == []


def test_researcher_searches_official_sites_and_labels_in_code(monkeypatch, cfg):
    calls = []

    def fake_search(q, t, include_domains=None, **k):
        calls.append(include_domains)
        if include_domains:
            return [{"url": "https://www.notion.com/pricing", "content": "Plus $10", "score": 0.1}]
        return [{"url": "https://www.g2.com/notion", "content": "Plus $12", "score": 0.9}]

    monkeypatch.setattr(nodes, "web_search", fake_search)
    monkeypatch.setattr(nodes, "rerank", lambda q, r, o: r)
    monkeypatch.setattr(nodes, "call_llm", lambda p, t: "CONTRADICTION on Plus: $12 [REF:1], $10 [REF:2]. Made up [REF:7].")
    out = nodes.researcher_node({"sub_questions": ["Notion Plus price?"], "official_domains": ["notion.com"]}, cfg)
    assert calls == [None, ["notion.com"]]
    text = out["findings"][0]["text"]
    assert "Source: g2.com (SECONDARY)" in text
    assert "Source: notion.com (PRIMARY)" in text
    assert "Made up Source: NONE" in text


def test_researcher_no_results(monkeypatch, cfg):
    monkeypatch.setattr(nodes, "web_search", lambda *a, **k: [])
    out = nodes.researcher_node({"sub_questions": ["q?"], "official_domains": []}, cfg)
    assert "Source: NONE" in out["findings"][0]["text"]


def test_pricing_confidence_comes_from_source_domain(monkeypatch, cfg):
    monkeypatch.setattr(nodes, "_pricing_sources", lambda c, t: [
        {"url": "https://notion.com/pricing", "content": "Plus $10 per seat/month billed yearly"},
        {"url": "https://vendr.com/notion", "content": "Business costs $18 per user"},
    ])
    monkeypatch.setattr(nodes, "call_structured", lambda p, s, t: CompanyPricing(plans=[
        PricingPlan(plan_name="Plus", pricing_model="per_seat", price_annual_billing=10, source_ref=1),
        PricingPlan(plan_name="Business", pricing_model="per_seat", price_annual_billing=18, source_ref=2),
        PricingPlan(plan_name="Mystery", pricing_model="per_seat", price_annual_billing=5),
        PricingPlan(plan_name="Absurd", pricing_model="per_seat", price_annual_billing=10_000_000, source_ref=1),
    ]))
    plans = nodes.price_one({"name": "Notion", "domain": "notion.com"}, ["notion.com"], cfg["configurable"]["tracker"])
    by_name = {p["plan_name"]: p["confidence"] for p in plans}
    assert by_name == {"Plus": "VERIFIED", "Business": "LIKELY", "Mystery": "UNCERTAIN"}


def test_pricing_sanity_check_flags_calculated_price(monkeypatch, cfg):
    # The real Microsoft bug: page says $8.55/month, LLM "divided by 12" and returned 0.71.
    monkeypatch.setattr(nodes, "_pricing_sources", lambda c, t: [
        {"url": "https://www.microsoft.com/teams/enterprise", "content": "Teams Enterprise $8.55 user/month"},
    ])
    monkeypatch.setattr(nodes, "call_structured", lambda p, s, t: CompanyPricing(plans=[
        PricingPlan(plan_name="Teams Enterprise", pricing_model="per_seat",
                    price_monthly_billing=8.55, price_annual_billing=0.71, source_ref=1),
    ]))
    plans = nodes.price_one({"name": "Microsoft Teams", "domain": "microsoft.com"}, ["microsoft.com"],
                            cfg["configurable"]["tracker"])
    assert plans[0]["confidence"] == "UNCERTAIN" and plans[0]["flagged"] is True
    assert "0.71 not found" in plans[0]["notes"]


def test_verifier_output_guardrail(monkeypatch):
    monkeypatch.setattr(verifier_mod, "call_llm", lambda p, t: "$10 [VERIFIED: notion.com]. $12 [VERIFIED: g2.com].")
    out = verifier_mod.verify_text("Plus $10. Source: notion.com (PRIMARY). Plus $12. Source: g2.com (SECONDARY).",
                                   ["notion.com"], RunTracker())
    assert "[VERIFIED: notion.com]" in out and "[VERIFIED: g2.com]" not in out


def test_verifier_prompt_receives_corrected_labels(monkeypatch):
    seen = {}

    def fake(prompt, t):
        seen["prompt"] = prompt
        return ""

    monkeypatch.setattr(verifier_mod, "call_llm", fake)
    verifier_mod.verify_text("Price $18. Source: vendr.com (PRIMARY).", ["notion.com"], RunTracker())
    assert "Source: vendr.com (SECONDARY)" in seen["prompt"]
    assert "vendr.com (PRIMARY)" not in seen["prompt"]


def test_writer_appends_code_table_and_downgrades_tags(monkeypatch, cfg):
    monkeypatch.setattr(nodes, "call_llm", lambda p, t: "Summary [VERIFIED: g2.com].")
    state = {
        "goal": "g", "official_domains": ["notion.com"],
        "verified": ["$10 [VERIFIED: notion.com] and [LIKELY: g2.com]"],
        "plans": [{"company": "Notion", "plan_name": "Plus", "pricing_model": "per_seat",
                   "price_annual_billing": 10, "price_monthly_billing": 12,
                   "confidence": "VERIFIED", "source_domain": "notion.com"}],
        "cost_comparison": [{"team_size": 5, "billing": "annual", "companies": {"Notion": {"monthly_cost": 50.0, "plan": "Plus"}},
                             "cheapest": None, "saving_pct": None, "monthly_saving": None, "annual_saving": None}],
    }
    out = nodes.writer_node(state, cfg)
    assert "[VERIFIED: g2.com]" not in out["report"]
    assert "## Cost comparison" in out["report"]
    assert out["tag_stats"]["VERIFIED"] == 1 and out["tag_stats"]["pricing_plans"]["VERIFIED"] == 1


def test_pricing_uses_direct_pricing_page_first(monkeypatch):
    urls = []
    monkeypatch.setattr(nodes, "extract_pages", lambda u, t: urls.extend(u) or [
        {"url": u[0], "raw_content": "Pro $7.25 per user/month " * 50}])
    monkeypatch.setattr(nodes, "web_search", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no search needed")))
    sources = nodes._pricing_sources({"name": "Slack", "domain": "slack.com"}, RunTracker())
    assert urls == ["https://slack.com/pricing"]
    assert sources[0]["url"] == "https://slack.com/pricing"


def test_pricing_page_without_prices_falls_back_to_official_search(monkeypatch):
    # The real Salesforce case: /pricing exists and is long, but shows no prices.
    page_text = {
        "https://salesforce.com/pricing": "Find the right Salesforce product for you. " * 50,
        "https://www.salesforce.com/sales/pricing": "Starter $25 Pro $100 Enterprise $175",
    }
    extracted = []

    def fake_extract(urls, t):
        extracted.append(urls)
        return [{"url": u, "raw_content": page_text[u]} for u in urls if u in page_text]

    monkeypatch.setattr(nodes, "extract_pages", fake_extract)
    monkeypatch.setattr(nodes, "web_search", lambda q, t, include_domains=None, **k: [
        {"url": "https://news.salesforce.com/new-pricing-plans"},    # press release -> skipped
        {"url": "https://www.salesforce.com/sales/pricing"},
        {"url": "https://www.salesforce.com/careers"},                # not a pricing URL -> skipped
    ])
    sources = nodes._pricing_sources({"name": "Salesforce", "domain": "salesforce.com"}, RunTracker())
    assert extracted[1] == ["https://www.salesforce.com/sales/pricing"]
    assert [s["url"] for s in sources] == ["https://www.salesforce.com/sales/pricing"]


@pytest.mark.parametrize("url,expected", [
    ("https://slack.com/pricing", True),
    ("https://www.salesforce.com/sales/pricing/", True),
    ("https://www.dropbox.com/plans", True),
    ("https://news.zoom.us/new-cx-enhancements-and-pricing-plans", False),   # press release
    ("https://zoomcares.zoom.us", False),
    ("https://blog.hubspot.com/sales/pricing-strategy", False),
    ("https://developer.paypal.com/docs/subscriptions/plans", False),     # API sample data
    ("https://stripe.com/docs/billing/prices-guide", False),
])
def test_is_pricing_page(url, expected):
    assert nodes._is_pricing_page(url) is expected


@pytest.mark.parametrize("text,expected", [
    ("Pro $7.25, Business $12.50, Enterprise €20", True),
    ("Find the right product for you. Contact sales.", False),
    ("Only $5 once", False),
])
def test_has_prices(text, expected):
    assert nodes._has_prices(text) is expected


@pytest.mark.parametrize("goal,expected", [
    ("Compare Slack and Microsoft Teams integrations and security compliance", False),
    ("Compare Notion and Asana features for project management", False),
    ("Compare Slack and Microsoft Teams pricing for a 10-person startup", True),
    ("Zoom vs Webex: which is more cost efficient?", True),
    ("Which is cheaper, Canva or Figma?", True),
    ("Dropbox vs Box business plans", True),
    ("Stripe vs PayPal transaction fees", True),
])
def test_wants_pricing(goal, expected):
    assert nodes.wants_pricing(goal) is expected


def test_pricing_node_skips_when_goal_has_no_pricing(monkeypatch, cfg):
    monkeypatch.setattr(nodes, "price_one", lambda *a: (_ for _ in ()).throw(AssertionError("should not price")))
    out = nodes.pricing_node({"goal": "Compare Slack and Teams security", "companies": [{"name": "Slack"}]}, cfg)
    assert out == {"plans": [], "cost_comparison": []}


def test_writer_removes_pricing_section_when_not_asked(monkeypatch, cfg):
    monkeypatch.setattr(nodes, "call_llm", lambda p, t: (
        "# Report\n\n## Integrations\nCanva has Slack.\n\n"
        "## Pricing & Plans\nPricing was not requested (see the cost comparison below).\n\n"
        "## Recommendation\nPick one."))
    out = nodes.writer_node({"goal": "Compare Canva and Figma collaboration features", "companies": []}, cfg)
    assert "Pricing" not in out["report"]
    assert "## Integrations\nCanva has Slack." in out["report"] and "## Recommendation\nPick one." in out["report"]

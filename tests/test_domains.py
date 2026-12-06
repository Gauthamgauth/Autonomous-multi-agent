"""Domain parsing and trust decisions - pure code, no API calls."""

import pytest

from ci_agent.domains import (
    base_domain,
    get_domain,
    is_official,
    label_domain,
    pick_official_domain,
    same_org,
)


@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://www.notion.com/pricing", "notion.com"),
        ("https://Notion.COM/pricing?ref=x", "notion.com"),
        ("http://monday.com", "monday.com"),
        ("monday.com/pricing", "monday.com"),
        ("https://platform.openai.com/docs/pricing", "platform.openai.com"),
        ("https://user:pw@docs.stripe.com:443/billing", "docs.stripe.com"),
        ("https://www.bbc.co.uk/news", "bbc.co.uk"),
        ("", "unknown"),
        ("not a url", "unknown"),
        (None, "unknown"),
        ("https://localhost/x", "unknown"),
    ],
)
def test_get_domain(url, expected):
    assert get_domain(url) == expected


@pytest.mark.parametrize(
    "domain,expected",
    [
        ("platform.openai.com", "openai.com"),
        ("docs.anthropic.com", "anthropic.com"),
        ("a.b.c.slack.com", "slack.com"),
        ("bbc.co.uk", "bbc.co.uk"),
        ("shop.bbc.co.uk", "bbc.co.uk"),
        ("store.atlassian.com.au", "atlassian.com.au"),
        ("www.zoho.co.in", "zoho.co.in"),
        ("monday.com/pricing", "monday.com"),
        ("notion.so", "notion.so"),
    ],
)
def test_base_domain(domain, expected):
    assert base_domain(domain) == expected


@pytest.mark.parametrize(
    "a,b,expected",
    [
        ("notion.so", "notion.com", True),        # same brand, sibling TLD
        ("www.notion.so", "notion.com", True),
        ("help.monday.com", "monday.com", True),
        ("platform.openai.com", "openai.com", True),
        ("slack.com", "slack.io", True),
        ("g2.com", "monday.com", False),
        ("vendr.com", "notion.com", False),
        ("notion-tips.com", "notion.com", False),  # lookalike, different brand
        ("notion.com.evil.net", "notion.com", False),
        ("bbc.co.uk", "bbc.com", False),           # co.uk is not a sibling TLD
        ("unknown", "notion.com", False),
        ("", "notion.com", False),
    ],
)
def test_same_org(a, b, expected):
    assert same_org(a, b) is expected


@pytest.mark.parametrize(
    "domain,official,label",
    [
        ("notion.com", ["notion.com", "monday.com"], "PRIMARY"),
        ("www.notion.so", ["notion.com"], "PRIMARY"),
        ("support.monday.com", ["notion.com", "monday.com"], "PRIMARY"),
        ("g2.com", ["notion.com", "monday.com"], "SECONDARY"),
        ("capterra.com", ["monday.com"], "SECONDARY"),
        ("notion.com", [], "SECONDARY"),
        ("zoom.us", ["zoom.us"], "PRIMARY"),
        ("zoom.com", ["zoom.us"], "PRIMARY"),
    ],
)
def test_label_domain(domain, official, label):
    assert label_domain(domain, official) == label


def test_is_official_empty_whitelist_never_trusts():
    assert not is_official("anything.com", [])


@pytest.mark.parametrize(
    "company,urls,guess,expected",
    [
        ("Slack", ["https://www.g2.com/slack", "https://slack.com/"], None, "slack.com"),
        ("Notion", ["https://en.wikipedia.org/wiki/Notion", "https://www.notion.com/"], None, "notion.com"),
        ("Monday.com", ["https://tavily.com/x", "https://monday.com/"], None, "monday.com"),
        ("Microsoft Teams", ["https://www.microsoft.com/en-us/microsoft-teams"], "microsoft.com", "microsoft.com"),
        ("Google Workspace", ["https://workspace.google.com/pricing"], "google.com", "google.com"),
        ("Asana", ["https://www.capterra.com/asana", "https://www.trustpilot.com/asana"], None, None),
        ("ClickUp", ["https://clickup.com/pricing", "https://www.g2.com/clickup"], None, "clickup.com"),
        ("HubSpot", ["https://www.hubspot.com/pricing"], None, "hubspot.com"),
        ("Zoom", ["https://zoom.us/pricing"], None, "zoom.us"),
        ("Acme", ["https://random-blog.com/acme-review"], "acme.com", None),  # guess not seen in results
        ("Notion", ["https://createwithnotion.com/templates"], None, None),   # contains the brand, not the brand's site
        ("Microsoft Teams", ["https://www.microsoft.com/en-us/microsoft-teams"], None, "microsoft.com"),
    ],
)
def test_pick_official_domain(company, urls, guess, expected):
    assert pick_official_domain(company, urls, guess) == expected

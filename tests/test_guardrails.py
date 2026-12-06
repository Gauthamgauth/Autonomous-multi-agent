"""Code-level guardrails - the deterministic half of the anti-hallucination design."""

import pytest

from ci_agent.guardrails import (
    count_tags,
    fix_cross_company_verified,
    fix_invalid_verified_tags,
    fix_mislabeled_sources,
    fix_overcautious_no_source,
    fix_unsourced_verified,
    invalid_verified_domains,
    substitute_refs,
)

OFFICIAL = ["notion.com", "monday.com"]


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Price $10 [REF:1].", "Price $10 Source: notion.com (PRIMARY)."),
        ("Rating 4.7 [REF:2].", "Rating 4.7 Source: g2.com (SECONDARY)."),
        ("No idea [REF:NONE].", "No idea Source: NONE."),
        ("Bad ref [REF:9].", "Bad ref Source: NONE."),            # cited a ref that doesn't exist
        ("Lowercase [ref:1].", "Lowercase Source: notion.com (PRIMARY)."),
        ("Spaces [REF: 2 ].", "Spaces Source: g2.com (SECONDARY)."),
        ("Two [REF:1] and [REF:3].", "Two Source: notion.com (PRIMARY) and Source: help.monday.com (PRIMARY)."),
        ("Unknown domain [REF:4].", "Unknown domain Source: NONE."),
    ],
)
def test_substitute_refs(text, expected):
    refs = {1: "notion.com", 2: "g2.com", 3: "help.monday.com", 4: "unknown"}
    assert substitute_refs(text, refs, OFFICIAL) == expected


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Source: vendr.com (PRIMARY)", "Source: vendr.com (SECONDARY)"),
        ("Source: notion.com (SECONDARY)", "Source: notion.com (PRIMARY)"),
        ("Source: notion.so (SECONDARY)", "Source: notion.so (PRIMARY)"),
        ("Source: monday.com/pricing (PRIMARY)", "Source: monday.com/pricing (PRIMARY)"),
        ("Source: g2.com (PRIMARY)", "Source: g2.com (SECONDARY)"),
        ("Source:  capterra.com  (PRIMARY)", "Source: capterra.com (SECONDARY)"),
        ("Source: NONE", "Source: NONE"),
        ("no labels here", "no labels here"),
    ],
)
def test_fix_mislabeled_sources(text, expected):
    assert fix_mislabeled_sources(text, OFFICIAL) == expected


@pytest.mark.parametrize(
    "text,kept",
    [
        ("$10 [VERIFIED: notion.com]", True),
        ("$10 [VERIFIED: www.notion.com]", True),
        ("$10 [VERIFIED: help.monday.com - note: g2.com reports $12]", True),
        ("$10 [VERIFIED: notion.so]", True),
        ("$10 [VERIFIED: g2.com]", False),
        ("$10 [VERIFIED: vendr.com - note: x]", False),
        ("$10 [VERIFIED: notion-tips.com]", False),
        ("$10 [VERIFIED: monday.com.evil.io]", False),
    ],
)
def test_fix_invalid_verified_tags(text, kept):
    out = fix_invalid_verified_tags(text, OFFICIAL)
    if kept:
        assert out == text
    else:
        assert "[VERIFIED" not in out and "[LIKELY:" in out


def test_fix_invalid_verified_tags_with_no_official_domains_downgrades_everything():
    out = fix_invalid_verified_tags("A [VERIFIED: notion.com]. B [VERIFIED: g2.com].", [])
    assert "[VERIFIED" not in out
    assert out.count("[LIKELY:") == 2


def test_invalid_verified_domains():
    text = "A [VERIFIED: notion.com]. B [VERIFIED: g2.com]. C [VERIFIED: vendr.com - note]."
    assert invalid_verified_domains(text, OFFICIAL) == ["g2.com", "vendr.com"]


@pytest.mark.parametrize(
    "text,v,l,u,ratio",
    [
        ("", 0, 0, 0, 0.0),
        ("a [VERIFIED: x] b [LIKELY: y] c [UNCERTAIN: z]", 1, 1, 1, 0.333),
        ("[VERIFIED: a][VERIFIED: b]", 2, 0, 0, 1.0),
        ("[LIKELY: a] [LIKELY: b] [UNCERTAIN: c] [VERIFIED: d]", 1, 2, 1, 0.25),
        ("VERIFIED without bracket does not count", 0, 0, 0, 0.0),
    ],
)
def test_count_tags(text, v, l, u, ratio):
    c = count_tags(text)
    assert (c["VERIFIED"], c["LIKELY"], c["UNCERTAIN"], c["verified_ratio"]) == (v, l, u, ratio)


COMPANIES = [{"name": "Slack", "domain": "slack.com"}, {"name": "Microsoft Teams", "domain": "microsoft.com"}]


@pytest.mark.parametrize(
    "text,stays_verified",
    [
        # Slack's site describing Teams -> not proof about Teams (the real bug from test #2)
        ("Microsoft Teams connects through the Graph API [VERIFIED: slack.com].", False),
        # Slack's site describing Slack -> fine
        ("Slack Connect lets partners share channels [VERIFIED: slack.com].", True),
        # Sentence names both companies -> a vendor's claim about its competitor isn't proof
        ("Slack has more apps than Microsoft Teams [VERIFIED: slack.com].", False),
        ("Slack's Workflow Builder is built in, while Teams requires Power Automate [VERIFIED: slack.com].", False),
        # No company named -> can't tell, leave it
        ("Both platforms encrypt data at rest [VERIFIED: slack.com].", True),
        # Teams' own site describing Teams -> fine
        ("Microsoft Teams supports eDiscovery [VERIFIED: microsoft.com].", True),
        # Short names: writers say "Teams", not "Microsoft Teams"
        ("Teams integrates deeply with Microsoft 365 [VERIFIED: slack.com].", False),
        ("Slack supports SSO while Teams uses Entra ID [VERIFIED: microsoft.com].", False),
    ],
)
def test_cross_company_verified(text, stays_verified):
    out = fix_cross_company_verified(text, COMPANIES)
    assert ("[VERIFIED: slack.com]" in out or "[VERIFIED: microsoft.com]" in out) is stays_verified


def test_cross_company_only_touches_the_wrong_sentence_and_keeps_layout():
    text = ("## Integrations\n\nSlack Connect is secure [VERIFIED: slack.com].\n"
            "Microsoft Teams uses the Graph API [VERIFIED: slack.com].")
    out = fix_cross_company_verified(text, COMPANIES)
    assert out.startswith("## Integrations\n\nSlack Connect is secure [VERIFIED: slack.com].\n")
    assert "Graph API [LIKELY: slack.com, Slack's site, not Microsoft Teams's]" in out


# --- VERIFIED must name a domain that was actually cited (eval V005: LLM invented monday.com) ---

@pytest.mark.parametrize(
    "finding,output,stays_verified",
    [
        ("CONTRADICTION on Standard price: $12 per capterra.com (SECONDARY), $14 per softwareadvice.com (SECONDARY).",
         "Standard is $14 [VERIFIED: monday.com - note: capterra.com reports $12].", False),
        ("Plus $10. Source: notion.com (PRIMARY).", "Plus costs $10 [VERIFIED: notion.com].", True),
        ("Plus $10. Source: www.notion.com/pricing (PRIMARY).", "Plus costs $10 [VERIFIED: notion.com].", True),
        ("Docs say so. Source: help.notion.com (PRIMARY).", "Docs say so [VERIFIED: notion.com].", True),
    ],
)
def test_unsourced_verified(finding, output, stays_verified):
    out = fix_unsourced_verified(output, finding)
    assert ("[VERIFIED:" in out) is stays_verified
    if not stays_verified:
        assert "[UNCERTAIN: monday.com was not a source for this claim]" in out


# --- single SECONDARY source but LLM said "no source cited" (eval V039, V067) ---

@pytest.mark.parametrize(
    "finding,expected_tag",
    [
        ("Figma Professional: $17/user/month. Source: pcmag.com (SECONDARY).",
         "[LIKELY: pcmag.com, unconfirmed by official source]"),
        # two sources -> can't know which claim was meant, leave it
        ("A $1. Source: g2.com (SECONDARY). B $2. Source: vendr.com (SECONDARY).", "[UNCERTAIN: no source cited]"),
        # an explicit NONE in the input -> "no source" may be correct, leave it
        ("A $1. Source: g2.com (SECONDARY). B launched 2016. Source: NONE.", "[UNCERTAIN: no source cited]"),
        # the one source is PRIMARY -> not this rule's job
        ("A $1. Source: figma.com (PRIMARY).", "[UNCERTAIN: no source cited]"),
    ],
)
def test_overcautious_no_source(finding, expected_tag):
    out = fix_overcautious_no_source("Claim [UNCERTAIN: no source cited].", finding)
    assert expected_tag in out

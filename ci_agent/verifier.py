"""
The verifier: rewrites a finding with an inline confidence tag on every claim.

The pipeline and the eval harness both import verify_text() from here, so the
eval always tests the code that actually runs - not a stale copy of it.
"""

from concurrent.futures import ThreadPoolExecutor

from langsmith import traceable

from .guardrails import (
    fix_invalid_verified_tags,
    fix_mislabeled_sources,
    fix_overcautious_no_source,
    fix_unsourced_verified,
)
from .llm import call_llm
from .tracking import RunTracker


def build_verifier_prompt(finding_text: str, official_domains: list[str]) -> str:
    domains_str = ", ".join(official_domains) if official_domains else "(none - nothing may be VERIFIED)"
    return (
        "You rewrite a research finding, attaching an inline confidence tag to EVERY specific "
        "factual claim (price, plan, limit, feature, rating, date).\n\n"
        f"Official domains for this run: {domains_str}\n"
        "Only these domains (and their subdomains) may ever appear in a VERIFIED tag. "
        "Every other domain - review sites, aggregators, blogs, resellers - is SECONDARY, "
        "whatever label it arrived with. The labels in the text have already been "
        "recomputed in code, so trust '(PRIMARY)' and '(SECONDARY)' exactly as written.\n\n"
        "Apply these MECHANICAL rules in order. Never judge by how confident a sentence sounds:\n"
        "1. CONTRADICTION where one of the values has a PRIMARY source -> state the PRIMARY value "
        "as the fact: [VERIFIED: <primary domain> - note: <other domain> reports <other value>].\n"
        "2. CONTRADICTION with NO primary source -> "
        "[UNCERTAIN: sources disagree - <domain A> says <X>, <domain B> says <Y>].\n"
        "3. A claim with 'Source: <domain> (PRIMARY)' -> [VERIFIED: <domain>].\n"
        "4. A claim with 'Source: <domain> (SECONDARY)' and no contradiction -> "
        "[LIKELY: <domain>, unconfirmed by official source].\n"
        "5. A claim with 'Source: NONE' or no source at all -> [UNCERTAIN: no source cited].\n\n"
        "Further rules:\n"
        "- Monthly vs annual prices for the same plan are NOT a contradiction. Keep both, each tagged.\n"
        "- If one sentence holds several claims with different sources, tag each claim separately.\n"
        "- Keep every number exactly as written. Do not add facts, do not drop facts.\n"
        "- Write the domain only (e.g. monday.com), never a URL path, inside tags.\n\n"
        "Example input:  Plus plan: $10/seat/month. Source: notion.com (PRIMARY). "
        "Rated 4.7/5. Source: g2.com (SECONDARY).\n"
        "Example output: The Plus plan costs $10/seat/month [VERIFIED: notion.com]. "
        "It is rated 4.7/5 [LIKELY: g2.com, unconfirmed by official source].\n\n"
        "Finding to rewrite:\n" + finding_text
    )


@traceable(name="verify_text")
def verify_text(finding_text: str, official_domains: list[str], tracker: RunTracker) -> str:
    cleaned = fix_mislabeled_sources(finding_text, official_domains)     # input-side guardrail
    output = call_llm(build_verifier_prompt(cleaned, official_domains), tracker)
    # output-side guardrails
    output = fix_invalid_verified_tags(output, official_domains)   # VERIFIED only for official domains
    output = fix_unsourced_verified(output, cleaned)                # ...that were actually cited
    return fix_overcautious_no_source(output, cleaned)              # single SECONDARY source -> LIKELY, not "no source"


def verify_findings(findings: list[str], official_domains: list[str], tracker: RunTracker) -> list[str]:
    """Verify each finding separately and in parallel - shorter prompts, fewer missed claims."""
    if not findings:
        return []
    with ThreadPoolExecutor(max_workers=min(8, len(findings))) as pool:
        return list(pool.map(lambda f: verify_text(f, official_domains, tracker), findings))

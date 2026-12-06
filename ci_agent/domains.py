"""
Domain handling, done in code and never typed by an LLM.

Key idea: a source is PRIMARY only if it belongs to the same organisation as
one of this run's resolved official domains. "Same organisation" means:
  - same registrable domain (docs.stripe.com == stripe.com), or
  - same brand name on a common alternate TLD (notion.so == notion.com).
"""

import re
from urllib.parse import urlparse

# Two-part public suffixes 
# fixes the classic bug where "bbc.co.uk" collapsed to "co.uk".
MULTI_PART_SUFFIXES = {
    "co.uk", "org.uk", "ac.uk", "gov.uk", "me.uk",
    "com.au", "net.au", "org.au",
    "co.in", "net.in", "org.in",
    "co.jp", "ne.jp", "or.jp",
    "com.br", "com.mx", "com.ar", "com.cn", "com.sg", "com.hk", "com.tr",
    "co.nz", "co.za", "co.kr", "co.id",
}

                    ## many companies use more than 1 domain (notion.so , notion.com)
SIBLING_TLDS = {"com", "so", "io", "co", "ai", "app", "net", "org", "dev", "tech", "us"}

# Never an "official site" for someone else's company.
NEVER_OFFICIAL = {
    "tavily.com", "wikipedia.org", "wikidata.org", "trustpilot.com", "g2.com",
    "capterra.com", "getapp.com", "softwareadvice.com", "trustradius.com",
    "crunchbase.com", "linkedin.com", "facebook.com", "x.com", "twitter.com",
    "youtube.com", "reddit.com", "medium.com", "quora.com", "glassdoor.com",
    "producthunt.com", "zoominfo.com", "bloomberg.com", "forbes.com",
    "github.com", "apps.apple.com", "play.google.com", "amazon.com",
}


def get_domain(url: str) -> str:
    """'https://www.Notion.com/pricing?x=1' -> 'notion.com'. Returns 'unknown' on junk."""
    if not url or not isinstance(url, str):
        return "unknown"
    candidate = url.strip()
    if "://" not in candidate:
        candidate = "http://" + candidate
    try:
        netloc = urlparse(candidate).netloc.lower()
    except ValueError:
        return "unknown"
    netloc = netloc.rsplit("@", 1)[-1].split(":", 1)[0].strip(".")
    if netloc.startswith("www."):
        netloc = netloc[4:]
    if not netloc or "." not in netloc or not re.fullmatch(r"[a-z0-9.\-]+", netloc):
        return "unknown"
    return netloc


def strip_path(domain_or_url: str) -> str:
    """'monday.com/pricing' -> 'monday.com' (sources are sometimes written with a path)."""
    return get_domain(domain_or_url)


def base_domain(domain: str) -> str:
    """Registrable root: platform.openai.com -> openai.com, shop.bbc.co.uk -> bbc.co.uk."""
    domain = strip_path(domain) if ("/" in domain or ":" in domain) else domain.lower().strip(".")
    if domain.startswith("www."):
        domain = domain[4:]
    parts = domain.split(".")
    if len(parts) >= 3 and ".".join(parts[-2:]) in MULTI_PART_SUFFIXES:
        return ".".join(parts[-3:])
    if len(parts) >= 2:
        return ".".join(parts[-2:])
    return domain


def brand_name(domain: str) -> str:
    """notion.so -> 'notion', bbc.co.uk -> 'bbc'."""
    return base_domain(domain).split(".")[0]


def _tld(domain: str) -> str:
    base = base_domain(domain)
    return base.split(".", 1)[1] if "." in base else ""


def same_org(domain_a: str, domain_b: str) -> bool:
    a, b = base_domain(domain_a), base_domain(domain_b)
    if not a or not b or a == "unknown" or b == "unknown":
        return False
    if a == b:
        return True
    return (
        brand_name(a) == brand_name(b)
        and _tld(a) in SIBLING_TLDS
        and _tld(b) in SIBLING_TLDS
    )


def is_official(domain: str, official_domains: list[str]) -> bool:
    return any(same_org(domain, d) for d in official_domains)


def label_domain(domain: str, official_domains: list[str]) -> str:
    return "PRIMARY" if is_official(domain, official_domains) else "SECONDARY"


def company_slug(company: str) -> str:
    return re.sub(r"[^a-z0-9]", "", company.lower())


def pick_official_domain(company: str, candidate_urls: list[str], guess: str | None = None) -> str | None:
    """
    Choose the official domain for `company` from search-result URLs.
    1. Drop aggregators / social / wiki domains.
    2. Prefer a domain whose brand name matches the company (slack -> slack.com).
    3. Otherwise accept the LLM's guess only if it shows up in the results.
    4. Otherwise give up (None) - an unknown official site is better than a wrong one.
    """
    slug = company_slug(company)
    candidates: list[str] = []
    for url in candidate_urls:
        d = get_domain(url)
        if d == "unknown" or base_domain(d) in NEVER_OFFICIAL:
            continue
        if base_domain(d) not in candidates:
            candidates.append(base_domain(d))

    if slug:
        for d in candidates:
            if brand_name(d) == slug:
                return d
        for d in candidates:
            name = brand_name(d).replace("-", "")
            # prefix match only: "microsoftteams" -> microsoft.com is fine, but
            # "createwithnotion.com" must not count as Notion's site
            if len(slug) >= 3 and len(name) >= 3 and (name.startswith(slug) or slug.startswith(name)):
                return d

    if guess:
        g = base_domain(strip_path(guess) if "/" in guess else guess)
        if any(same_org(g, c) for c in candidates):
            return g
    return None

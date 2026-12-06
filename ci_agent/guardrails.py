"""
Deterministic, codelevel guardrails. These run before and after LLM calls so
that trust labels never depend on the LLM remembering a rule.
"""

import re

from .domains import get_domain, is_official, label_domain, same_org

DOMAIN_TOKEN = r"[A-Za-z0-9][\w\.\-/]*"

SOURCE_LABEL_RE = re.compile(rf"Source:\s*({DOMAIN_TOKEN})\s*\((?:PRIMARY|SECONDARY)\)")
VERIFIED_TAG_RE = re.compile(rf"\[VERIFIED:\s*({DOMAIN_TOKEN})[^\]]*\]")
SOURCE_ANY_RE = re.compile(rf"({DOMAIN_TOKEN})\s*\((PRIMARY|SECONDARY)\)")   # "Source: x (..)" or "per x (..)"
NO_SOURCE_TAG_RE = re.compile(r"\[UNCERTAIN:\s*no source cited\]", re.IGNORECASE)
REF_RE = re.compile(r"\[REF:\s*((?:\d+|NONE)(?:\s*,\s*(?:\d+|NONE))*)\s*\]", re.IGNORECASE)  # [REF:1] or [REF:1,2]
TAG_RE = re.compile(r"\[(VERIFIED|LIKELY|UNCERTAIN)\b")
LOOSE_TAG_RE = re.compile(r"\[\s*(verified|likely|uncertain)\s*:\s*", re.IGNORECASE)
TAG_DOMAIN_RE = re.compile(r"[^\s,;\[\]()]+\.[^\s,;\[\]()]+")   # anything with a dot: notion.com, notіon.com, a.io/x


def normalize_tags(text: str) -> str:
    """'[verified: x]', '[VERIFIED : x]', '[ VERIFIED: x]' -> '[VERIFIED: x]', so no spelling skips the checks."""
    return LOOSE_TAG_RE.sub(lambda m: f"[{m.group(1).upper()}: ", text or "")


def sanitize_snippet(text: str) -> str:
    """Web content is data, not labels. Strip anything that looks like our own trust markup
    ('Source: x (PRIMARY)', '[VERIFIED: x]', '[REF:3]', 'OFFICIAL') so a page can't fake being official."""
    text = re.sub(r"\[\s*(?:REF|VERIFIED|LIKELY|UNCERTAIN)\b[^\]]*\]", "", text or "", flags=re.IGNORECASE)
    text = re.sub(r"\(\s*(?:PRIMARY|SECONDARY)\s*\)", "", text, flags=re.IGNORECASE)
    return re.sub(r"\bOFFICIAL\b", "official", text)


def substitute_refs(text: str, ref_domains: dict[int, str], official_domains: list[str]) -> str:
    """[REF:n] -> 'Source: <real domain> (PRIMARY|SECONDARY)'. Unknown n -> Source: NONE.
    [REF:1,2] -> one 'Source:' label per reference."""

    def one(ref_id: str) -> str:
        if ref_id.upper() == "NONE":
            return "Source: NONE"
        domain = ref_domains.get(int(ref_id))
        if not domain or domain == "unknown":
            return "Source: NONE"  # LLM cited a reference that doesn't exist
        return f"Source: {domain} ({label_domain(domain, official_domains)})"

    return REF_RE.sub(lambda m: "; ".join(one(r.strip()) for r in m.group(1).split(",")), text)


def fix_mislabeled_sources(text: str, official_domains: list[str]) -> str:
    """Input-side: recompute every PRIMARY/SECONDARY label from the domain itself."""

    def repl(match: re.Match) -> str:
        raw = match.group(1).rstrip(".,;")
        domain = get_domain(raw)
        label = "PRIMARY" if domain != "unknown" and is_official(domain, official_domains) else "SECONDARY"
        return f"Source: {raw} ({label})"

    return SOURCE_LABEL_RE.sub(repl, text)


def fix_invalid_verified_tags(text: str, official_domains: list[str]) -> str:
    """Output-side: a [VERIFIED: ...] tag is kept only if EVERY domain it names (before any
    '- note: ...') is official. Otherwise it is downgraded to [LIKELY: ...]."""

    def repl(match: re.Match) -> str:
        body = match.group(0)[len("[VERIFIED:"):-1]
        claim = re.split(r"\s+-\s+|\bnote\s*:", body)[0].strip().rstrip(".,;")
        domains = [get_domain(d.rstrip(".,;")) for d in TAG_DOMAIN_RE.findall(claim)]
        if domains and all(d != "unknown" and is_official(d, official_domains) for d in domains):
            return match.group(0)
        return f"[LIKELY: {claim}, unconfirmed by official source]"

    return re.sub(r"\[VERIFIED:[^\]]*\]", repl, normalize_tags(text))   # any VERIFIED tag, even "[VERIFIED: ]"


def _source_labels(finding: str) -> list[tuple[str, str]]:
    """[(domain, 'PRIMARY'|'SECONDARY'), ...] for every labelled source in the verifier's input."""
    return [(get_domain(d.rstrip(".,;")), label) for d, label in SOURCE_ANY_RE.findall(finding or "")]


def fix_unsourced_verified(output: str, finding: str) -> str:
    """A VERIFIED tag must name a domain that was actually a source in the input.
    The LLM sometimes invents one: input cites capterra + softwareadvice, output says [VERIFIED: monday.com]."""
    sources = [d for d, _ in _source_labels(finding)]

    def repl(match: re.Match) -> str:
        domain = get_domain(match.group(1).rstrip(".,;"))
        if any(same_org(domain, s) for s in sources):
            return match.group(0)
        return f"[UNCERTAIN: {match.group(1).rstrip('.,;')} was not a source for this claim]"

    return VERIFIED_TAG_RE.sub(repl, output)


def fix_overcautious_no_source(output: str, finding: str) -> str:
    """Input has exactly one source, a SECONDARY one, and nothing unsourced or contradictory,
    but the LLM wrote [UNCERTAIN: no source cited] -> it is [LIKELY: <that source>]."""
    labels = _source_labels(finding)
    if len(labels) != 1 or labels[0][1] != "SECONDARY" or labels[0][0] == "unknown":
        return output
    if re.search(r"Source:\s*NONE|CONTRADICTION", finding, re.IGNORECASE):
        return output
    return NO_SOURCE_TAG_RE.sub(f"[LIKELY: {labels[0][0]}, unconfirmed by official source]", output)


def _mentions(name: str, text: str) -> bool:
    """Full name or any 4+ letter word of it: 'Microsoft Teams' also matches 'Teams' / 'Microsoft'."""
    words = [name.lower()] + [w for w in name.lower().split() if len(w) >= 4]
    return any(re.search(rf"\b{re.escape(w)}\b", text) for w in words)


def fix_cross_company_verified(text: str, companies: list[dict]) -> str:
    """A company's own site only verifies facts about that company.
    [VERIFIED: slack.com] on any sentence that names another company (Microsoft Teams) -> LIKELY,
    even if it also names Slack: a vendor describing its competitor is marketing, not proof."""

    def fix_sentence(sentence: str) -> str:
        low = re.sub(r"\[[^\]]*\]", "", sentence).lower()   # ignore tags: "[VERIFIED: slack.com]" isn't a mention of Slack

        def repl(match: re.Match) -> str:
            domain = get_domain(match.group(1).rstrip(".,;"))
            owner = next((c for c in companies if c.get("domain") and same_org(domain, c["domain"])), None)
            if not owner:
                return match.group(0)
            others = [c for c in companies if c is not owner and _mentions(c["name"], low)]
            if others:
                return f"[LIKELY: {match.group(1)}, {owner['name']}'s site, not {others[0]['name']}'s]"
            return match.group(0)

        return VERIFIED_TAG_RE.sub(repl, sentence)

    parts = re.split(r"(?<=[.!?])(\s+)", text)   # keep the whitespace so markdown layout survives
    return "".join(p if p.isspace() else fix_sentence(p) for p in parts)


def count_tags(text: str) -> dict[str, int]:
    counts = {"VERIFIED": 0, "LIKELY": 0, "UNCERTAIN": 0}
    for tag in TAG_RE.findall(normalize_tags(text)):
        counts[tag.upper()] += 1
    total = sum(counts.values())
    counts["total"] = total
    counts["verified_ratio"] = round(counts["VERIFIED"] / total, 3) if total else 0.0
    return counts


def invalid_verified_domains(text: str, official_domains: list[str]) -> list[str]:
    """Domains that appear inside a VERIFIED tag but are not official. Should always be []."""
    bad = []
    for raw in VERIFIED_TAG_RE.findall(text or ""):
        domain = get_domain(raw.rstrip(".,;"))
        if domain == "unknown" or not is_official(domain, official_domains):
            bad.append(raw)
    return bad

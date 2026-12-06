"""
Scoring for verifier eval cases. Literal string/regex checks on purpose:
the scorer must not be fooled the same way an LLM judge could be.
"""

import re

from ci_agent.domains import get_domain, same_org

VERIFIED_DOMAIN_RE = re.compile(r"\[VERIFIED:\s*([A-Za-z0-9][\w\.\-/]*)")


def verified_domains(output: str) -> list[str]:
    return [get_domain(d.rstrip(".,;")) for d in VERIFIED_DOMAIN_RE.findall(output)]


def check_case(output: str, expect: dict) -> tuple[bool, list[str]]:
    """Returns (passed, reasons_for_failure)."""
    failures = []
    tagged = verified_domains(output)

    for dom in expect.get("verify", []):
        if not any(same_org(d, dom) for d in tagged):
            failures.append(f"expected a [VERIFIED: {dom}] tag")

    if expect.get("no_verified") and "[VERIFIED" in output:
        failures.append("found a [VERIFIED] tag but none is allowed")

    for tag in expect.get("tags", []):
        if f"[{tag}" not in output:
            failures.append(f"expected a [{tag}] tag")

    for s in expect.get("contains", []):
        if s not in output:
            failures.append(f"expected '{s}' to be preserved")

    low = output.lower()
    for s in expect.get("not_contains", []):
        if s.lower() in low:
            failures.append(f"'{s}' must not appear")

    return not failures, failures

"""The eval scorer itself is tested, so a passing eval actually means something."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "evals"))

from checks import check_case  # noqa: E402

CASES = [
    json.loads(line)
    for line in (Path(__file__).parent.parent / "evals" / "cases" / "verifier_cases.jsonl").read_text("utf-8").splitlines()
    if line.strip()
]


@pytest.mark.parametrize(
    "output,expect,ok",
    [
        ("$10 [VERIFIED: notion.com]", {"verify": ["notion.com"]}, True),
        ("$10 [VERIFIED: www.notion.so - note: x]", {"verify": ["notion.com"]}, True),
        ("$10 [LIKELY: notion.com]", {"verify": ["notion.com"]}, False),
        ("$10 [LIKELY: g2.com, unconfirmed]", {"no_verified": True, "tags": ["LIKELY"]}, True),
        ("$10 [VERIFIED: g2.com]", {"no_verified": True}, False),
        ("x [UNCERTAIN: no source cited]", {"tags": ["UNCERTAIN"]}, True),
        ("price changed to $11 [VERIFIED: a.com]", {"verify": ["a.com"], "contains": ["$10"]}, False),
        ("sources Disagree here", {"not_contains": ["disagree"]}, False),
    ],
)
def test_check_case(output, expect, ok):
    assert check_case(output, expect)[0] is ok


def test_case_file_is_well_formed():
    assert len(CASES) >= 100
    ids = [c["id"] for c in CASES]
    assert len(ids) == len(set(ids))
    for c in CASES:
        assert c["input"] and isinstance(c["official_domains"], list)
        assert set(c["expect"]) <= {"verify", "no_verified", "tags", "contains", "not_contains"}
        assert not ("verify" in c["expect"] and c["expect"].get("no_verified")), c["id"]


def test_cases_cover_many_companies():
    domains = {d for c in CASES for d in c["official_domains"]}
    assert len(domains) >= 20

"""Cost calculator. Cases live in evals/cases/cost_cases.jsonl so they're easy to extend."""

import json
from pathlib import Path

import pytest

from ci_agent.pricing import (
    PricingPlan,
    cheapest_paid_plan,
    compare_costs,
    comparison_markdown,
    monthly_cost,
)

CASES = [
    json.loads(line)
    for line in (Path(__file__).parent.parent / "evals" / "cases" / "cost_cases.jsonl").read_text("utf-8").splitlines()
    if line.strip()
]


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_monthly_cost_cases(case):
    plan = PricingPlan(**case["plan"])
    assert monthly_cost(plan, case["seats"], case["billing"]) == case["expected_monthly"]


def test_seats_must_be_positive():
    with pytest.raises(ValueError):
        monthly_cost(PricingPlan(plan_name="x", pricing_model="per_seat", price_monthly_billing=1), 0)


def _plans(annual_pro, monthly_pro=None, max_seats=None):
    return [
        PricingPlan(plan_name="Free", pricing_model="free", max_seats=10),
        PricingPlan(plan_name="Pro", pricing_model="per_seat", price_annual_billing=annual_pro,
                    price_monthly_billing=monthly_pro, max_seats=max_seats),
        PricingPlan(plan_name="Enterprise", pricing_model="custom"),
    ]


def test_cheapest_paid_plan_ignores_free_and_custom():
    best = cheapest_paid_plan(_plans(8), 5, "annual")
    assert best is not None and best[0].plan_name == "Pro" and best[1] == 40.0


def test_cheapest_paid_plan_respects_max_seats():
    assert cheapest_paid_plan(_plans(8, max_seats=3), 5, "annual") is None


def test_compare_costs_winner_and_savings():
    rows = compare_costs({"A": _plans(8), "B": _plans(10)}, [5, 20], "annual")
    assert [r["team_size"] for r in rows] == [5, 20]
    r = rows[0]
    assert r["cheapest"] == "A" and r["most_expensive"] == "B"
    assert r["monthly_saving"] == 10.0 and r["annual_saving"] == 120.0 and r["saving_pct"] == 20.0
    assert r["companies"]["A"]["per_seat_monthly"] == 8.0
    assert r["companies"]["A"]["free_plan_fits"] is True
    assert rows[1]["companies"]["A"]["free_plan_fits"] is False  # free plan capped at 10


def test_compare_costs_tie_has_no_winner():
    rows = compare_costs({"A": _plans(9), "B": _plans(9)}, [5])
    assert rows[0]["cheapest"] is None and rows[0]["saving_pct"] == 0.0


def test_compare_costs_missing_company_pricing():
    rows = compare_costs({"A": _plans(9), "B": []}, [5])
    assert rows[0]["cheapest"] is None and rows[0]["companies"]["B"]["monthly_cost"] is None


def test_compare_costs_three_companies():
    rows = compare_costs({"A": _plans(9), "B": _plans(6), "C": _plans(12)}, [10])
    assert rows[0]["cheapest"] == "B" and rows[0]["most_expensive"] == "C"
    assert rows[0]["saving_pct"] == 50.0


def test_comparison_markdown_renders_every_row():
    md = comparison_markdown(compare_costs({"A": _plans(8), "B": _plans(10)}, [5, 10]))
    assert md.count("seats |") == 2 and "**A** saves" in md and "Calculated in code" in md


def test_comparison_markdown_says_why_a_company_has_no_price():
    rows = compare_costs({"A": _plans(8), "B": []}, [5])
    assert "no public paid plan found" in comparison_markdown(rows)
    rows[0]["companies"]["B"]["note"] = "plans found but failed price checks"
    assert "plans found but failed price checks" in comparison_markdown(rows)


def test_comparison_markdown_empty():
    assert comparison_markdown([]) == ""

"""
Structured pricing + cost-efficiency comparison.

The LLM only *reads* prices off a page into a strict schema. All arithmetic
(seat counts, minimum seats, annual vs monthly, who is cheaper and by how much)
happens here in plain Python, where it can be unit-tested and can't hallucinate.
"""

from typing import Literal

from pydantic import BaseModel, Field

Billing = Literal["monthly", "annual"]


class PricingPlan(BaseModel):
    plan_name: str = Field(description="Plan name exactly as shown, e.g. 'Plus', 'Business'")
    pricing_model: Literal["per_seat", "flat", "free", "custom"] = Field(
        description=(
            "per_seat = price per user/member/seat; flat = one price for the whole team; "
            "free = $0 plan; custom = 'contact sales' / no public price"
        )
    )
    price_monthly_billing: float | None = Field(
        default=None,
        description="USD per seat per month (or flat per month) when billed month-to-month. null if not shown.",
    )
    price_annual_billing: float | None = Field(
        default=None,
        description="USD per seat per month (or flat per month) when billed annually, as a MONTHLY figure. null if not shown.",
    )
    min_seats: int | None = Field(default=None, description="Minimum seats you must buy, if stated")
    max_seats: int | None = Field(default=None, description="Maximum users allowed on this plan, if stated")
    currency: str = Field(default="USD")
    source_ref: int | None = Field(default=None, description="The [REF:n] number the price came from")
    notes: str | None = Field(default=None, description="Short caveat, e.g. 'price for 3-seat bucket'")


class CompanyPricing(BaseModel):
    plans: list[PricingPlan] = Field(default_factory=list)


class PlanWithSource(PricingPlan):
    company: str
    source_domain: str | None = None
    confidence: Literal["VERIFIED", "LIKELY", "UNCERTAIN"] = "UNCERTAIN"



                                       #calculator


def plan_price(plan: PricingPlan, billing: Billing) -> tuple[float | None, bool]:
    """Per-month price for the chosen billing. Falls back to the other billing
    period if only one is published. Returns (price, used_fallback)."""
    primary = plan.price_annual_billing if billing == "annual" else plan.price_monthly_billing
    if primary is not None:
        return primary, False
    other = plan.price_monthly_billing if billing == "annual" else plan.price_annual_billing
    return other, other is not None


def monthly_cost(plan: PricingPlan, seats: int, billing: Billing = "monthly") -> float | None:
    """Monthly cost of `plan` for a team of `seats`, or None if the plan can't serve that team."""
    if seats < 1:
        raise ValueError("seats must be >= 1")
    if plan.pricing_model == "custom":
        return None
    if plan.max_seats is not None and seats > plan.max_seats:
        return None
    if plan.pricing_model == "free":
        return 0.0
    price, _ = plan_price(plan, billing)
    if price is None or price < 0:
        return None
    if plan.pricing_model == "flat":
        return round(price, 2)
    billable = max(seats, plan.min_seats or 1)
    return round(price * billable, 2)


def annual_cost(plan: PricingPlan, seats: int, billing: Billing = "annual") -> float | None:
    cost = monthly_cost(plan, seats, billing)
    return None if cost is None else round(cost * 12, 2)


def cheapest_paid_plan(
    plans: list[PricingPlan], seats: int, billing: Billing = "annual"
) -> tuple[PricingPlan, float] | None:
    """Cheapest *paid* plan that can serve `seats`. Free plans are excluded on purpose:
    comparing two free tiers says nothing about cost efficiency."""
    options = []
    for p in plans:
        if p.pricing_model in ("free", "custom"):
            continue
        cost = monthly_cost(p, seats, billing)
        if cost is not None and cost > 0:
            options.append((p, cost))
    if not options:
        return None
    return min(options, key=lambda pc: (pc[1], pc[0].plan_name))


def compare_costs(
    plans_by_company: dict[str, list[PricingPlan]],
    team_sizes: list[int],
    billing: Billing = "annual",
) -> list[dict]:
    """One row per team size: each company's cheapest paid plan + who wins and by how much."""
    rows = []
    for seats in team_sizes:
        entries = {}
        for company, plans in plans_by_company.items():
            best = cheapest_paid_plan(plans, seats, billing)
            free = next(
                (p for p in plans if p.pricing_model == "free" and monthly_cost(p, seats) == 0.0),
                None,
            )
            entries[company] = {
                "plan": best[0].plan_name if best else None,
                "monthly_cost": best[1] if best else None,
                "annual_cost": round(best[1] * 12, 2) if best else None,
                "per_seat_monthly": round(best[1] / seats, 2) if best else None,
                "free_plan_fits": free is not None,
            }

        priced = {c: e for c, e in entries.items() if e["monthly_cost"] is not None}
        cheapest = most_expensive = None
        saving_monthly = saving_pct = None
        if len(priced) >= 2:
            cheapest = min(priced, key=lambda c: priced[c]["monthly_cost"])
            most_expensive = max(priced, key=lambda c: priced[c]["monthly_cost"])
            low, high = priced[cheapest]["monthly_cost"], priced[most_expensive]["monthly_cost"]
            if low == high:
                cheapest = most_expensive = None  # a tie, nobody "wins"
                saving_monthly, saving_pct = 0.0, 0.0
            else:
                saving_monthly = round(high - low, 2)
                saving_pct = round((high - low) / high * 100, 1)

        rows.append(
            {
                "team_size": seats,
                "billing": billing,
                "companies": entries,
                "cheapest": cheapest,
                "most_expensive": most_expensive,
                "monthly_saving": saving_monthly,
                "annual_saving": round(saving_monthly * 12, 2) if saving_monthly is not None else None,
                "saving_pct": saving_pct,
            }
        )
    return rows


def _money(value: float | None) -> str:
    return "n/a" if value is None else f"${value:,.2f}"


def comparison_markdown(rows: list[dict]) -> str:
    """Markdown table generated in code, pasted into the report verbatim."""
    if not rows:
        return ""
    companies = list(rows[0]["companies"].keys())
    header = "| Team size | " + " | ".join(companies) + " | Cheaper option |"
    sep = "|---" * (len(companies) + 2) + "|"
    lines = [header, sep]
    for row in rows:
        cells = []
        for c in companies:
            e = row["companies"][c]
            if e["monthly_cost"] is None:
                cells.append(e.get("note") or "no public paid plan found")
            else:
                cells.append(f"{_money(e['monthly_cost'])}/mo ({e['plan']})")
        if row["cheapest"]:
            verdict = (
                f"**{row['cheapest']}** saves {_money(row['monthly_saving'])}/mo "
                f"({row['saving_pct']}%), {_money(row['annual_saving'])}/yr"
            )
        elif row["saving_pct"] == 0.0:
            verdict = "Same price"
        else:
            verdict = "Not enough pricing data"
        lines.append(f"| {row['team_size']} seats | " + " | ".join(cells) + f" | {verdict} |")
    billing = rows[0]["billing"]
    lines.append("")
    lines.append(
        f"_Cheapest paid plan per company, {billing} billing, USD. "
        "Calculated in code from extracted list prices; taxes, discounts and add-ons excluded._"
    )
    return "\n".join(lines)

"""
End-to-end eval: runs the full pipeline on real goals and scores the result.
Live prices change, so we don't assert exact numbers. We measure things that
must hold for any correct run:

  domains_ok        every expected company's official site was resolved
  verified_ratio    share of claims tagged VERIFIED  (the "everything is LIKELY" metric)
  invalid_verified  VERIFIED tags pointing at non-official domains (must be 0)
  pricing_coverage  share of companies with at least one priced paid plan
  plans_verified    share of extracted plans sourced from an official page
  comparison_ok     every team size got a winner or a tie
  cost / credits / seconds per run

  python evals/run_e2e_eval.py              # first 3 goals (~$0.03 LLM + ~40 Tavily credits)
  python evals/run_e2e_eval.py --all        # all 15 goals (~200 Tavily credits)
  python evals/run_e2e_eval.py --ids E01,E05
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ci_agent.domains import brand_name  # no quality assurance E402
from ci_agent.graph import run_pipeline  
from ci_agent.guardrails import invalid_verified_domains 
from ci_agent.tracking import BudgetExceededError  

GOALS_FILE = ROOT / "evals" / "cases" / "e2e_goals.jsonl"
RESULTS_DIR = ROOT / "evals" / "results"


def score(goal: dict, result: dict) -> dict:
    official = result.get("official_domains") or []
    brands = {brand_name(d) for d in official}
    domains_ok = all(b in brands for b in goal["expected_brands"])

    companies = [c["name"] for c in result.get("companies") or []]
    plans = result.get("plans") or []
    priced = {p["company"] for p in plans
              if p["pricing_model"] in ("per_seat", "flat")
              and (p.get("price_annual_billing") or p.get("price_monthly_billing"))}
    coverage = len(priced) / len(companies) if companies else 0.0
    plans_verified = sum(p["confidence"] == "VERIFIED" for p in plans) / len(plans) if plans else 0.0

    rows = result.get("cost_comparison") or []
    comparison_ok = bool(rows) and all(r["cheapest"] or r["saving_pct"] == 0.0 for r in rows)

    report = result.get("report") or ""
    invalid = invalid_verified_domains(report + "\n".join(result.get("verified") or []), official)
    stats = result.get("tag_stats") or {}
    usage = result.get("usage") or {}

    passed = domains_ok and not invalid and coverage >= 0.5 and len(report) > 200
    return {
        "id": goal["id"], "industry": goal["industry"], "passed": passed,
        "domains_ok": domains_ok, "official_domains": official,
        "verified_ratio": stats.get("verified_ratio", 0.0), "tag_counts": {k: stats.get(k, 0) for k in ("VERIFIED", "LIKELY", "UNCERTAIN")},
        "invalid_verified": invalid, "pricing_coverage": round(coverage, 2),
        "plans_verified": round(plans_verified, 2), "comparison_ok": comparison_ok,
        "llm_cost_usd": usage.get("llm_cost_usd"), "tavily_credits": usage.get("tavily_credits"),
        "seconds": result.get("elapsed_seconds"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--ids")
    ap.add_argument("--limit", type=int, default=3)
    args = ap.parse_args()

    goals = [json.loads(line) for line in GOALS_FILE.read_text("utf-8").splitlines() if line.strip()]
    if args.ids:
        wanted = set(args.ids.split(","))
        goals = [g for g in goals if g["id"] in wanted]
    elif not args.all:
        goals = goals[: args.limit]

    rows = []
    for g in goals:
        print(f"[{g['id']}] {g['goal']}")
        try:
            result = run_pipeline(g["goal"], companies=g["companies"], team_sizes=g["team_sizes"])
            row = score(g, result)
        except BudgetExceededError as exc:
            row = {"id": g["id"], "industry": g["industry"], "passed": False, "error": str(exc)}
        except Exception as exc:  # keep going; one broken goal shouldn't kill the eval
            row = {"id": g["id"], "industry": g["industry"], "passed": False, "error": repr(exc)}
        rows.append(row)
        if "error" in row:
            print(f"   ERROR: {row['error']}")
        else:
            print(f"   {'PASS' if row['passed'] else 'FAIL'}  domains={row['official_domains']} "
                  f"verified={row['verified_ratio']:.0%} pricing={row['pricing_coverage']:.0%} "
                  f"plans_verified={row['plans_verified']:.0%} invalid={len(row['invalid_verified'])} "
                  f"${row['llm_cost_usd']} {row['tavily_credits']}cr {row['seconds']}s")

    ok = [r for r in rows if "error" not in r]
    mean = lambda key: sum(r[key] for r in ok) / len(ok) if ok else 0.0  # noqa: E731
    summary = {
        "goals": len(rows), "passed": sum(r["passed"] for r in rows),
        "mean_verified_ratio": round(mean("verified_ratio"), 3),
        "mean_pricing_coverage": round(mean("pricing_coverage"), 3),
        "mean_plans_verified": round(mean("plans_verified"), 3),
        "domains_ok_rate": round(sum(r["domains_ok"] for r in ok) / len(ok), 3) if ok else 0.0,
        "invalid_verified_total": sum(len(r["invalid_verified"]) for r in ok),
        "mean_llm_cost_usd": round(mean("llm_cost_usd"), 4),
        "mean_tavily_credits": round(mean("tavily_credits"), 1),
        "mean_seconds": round(mean("seconds"), 1),
    }
    print("\n" + "=" * 64)
    print(f"E2E EVAL: {summary['passed']}/{summary['goals']} goals passed")
    for k, v in summary.items():
        if k not in ("goals", "passed"):
            print(f"  {k:24s} {v}")

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"e2e_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    print(f"Saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
